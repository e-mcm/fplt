"""Unit tests for ``fplt.analysis.players_export`` / ``fplt players`` (#783)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.analysis.players_export import (
    default_predict_selection,
    format_players_frame,
    run_players,
    scan_official_pointers,
)
from fplt.data.store import DataStore
from fplt.schemas.manifests import AsOfDeadline, OfficialPointer
from fplt.store.builds import build_from_staged
from fplt.store.runs import RunWriter

_TS = datetime(2026, 11, 27, 11, 30, tzinfo=UTC)
_SEASON = "2026-27"
_PRED = "r_20261127T120000Z_play01"
_PLAN = "r_20261127T120000Z_plan01"


def _deadline() -> AsOfDeadline:
    return AsOfDeadline(season=_SEASON, gw=13, deadline_utc=_TS)


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    exprs = [
        pl.col(name).cast(pl.Datetime("us", "UTC"))
        for name, dtype in frame.schema.items()
        if isinstance(dtype, pl.Datetime)
    ]
    return frame.with_columns(exprs) if exprs else frame


def _predictions() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["deadbeef"] * 5,
            "as_of_season": [_SEASON] * 5,
            "as_of_gw": [13] * 5,
            "target_season": [_SEASON] * 5,
            "target_gw": [13, 13, 15, 13, 15],
            "player_key": [100, 100, 100, 999, 999],
            "fixture_id": [1, 2, 3, 1, 3],
            "xpts": [4.0, 3.0, 5.0, 2.0, 1.0],
            "xpts_sd": [1.0] * 5,
            "p_played": [0.9, 0.8, 0.85, 0.5, 0.4],
            "p_60": [0.7, 0.6, 0.65, 0.3, 0.2],
            "p_goal": [0.3, 0.2, 0.25, 0.1, 0.05],
            "p_assist": [0.2, 0.15, 0.18, 0.05, 0.02],
            "p_cs": [0.4, 0.35, 0.3, 0.2, 0.1],
            "p_haul": [0.1] * 5,
        }
    )


def _plan() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["deadbeef"],
            "as_of_season": [_SEASON],
            "as_of_gw": [13],
            "target_gw": [13],
            "step": [0],
            "player_key": [100],
            "position": ["MID"],
            "team_key": [3],
            "in_xi": [True],
            "captain": [True],
            "vice": [False],
            "bought": [False],
            "sold": [False],
            "xpts": [7.0],
            "hit": [0.0],
        }
    )


def _seed_staged(data_dir: Path) -> str:
    store = DataStore(data_dir)
    store.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON],
                    "player_key": [100],
                    "element_id": [10],
                    "team_key": [3],
                    "position": ["MID"],
                    "web_name": ["Saka"],
                    "available_at": [_TS],
                    "source": ["fpl_api"],
                }
            )
        ),
    )
    store.write(
        "teams",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON, _SEASON],
                    "team_key": [3, 7],
                    "team_id": [1, 2],
                    "name": ["Arsenal", "Spurs"],
                    "short_name": ["ARS", "TOT"],
                    "available_at": [_TS, _TS],
                    "source": ["test", "test"],
                }
            )
        ),
    )
    store.write(
        "player_status",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON],
                    "player_key": [100],
                    "status": ["a"],
                    "news": [""],
                    "news_added": [None],
                    "price": [105],
                    "ep_next": [6.0],
                    "chance_of_playing": [100.0],
                    "chance_of_playing_this_round": [100.0],
                    "penalties_order": [1],
                    "corners_and_indirect_freekicks_order": [None],
                    "direct_freekicks_order": [None],
                    "available_at": [_TS],
                    "source": ["test"],
                }
            )
        ),
    )
    store.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON, _SEASON, _SEASON],
                    "fixture_id": [1, 2, 3],
                    "gw": [13, 13, 15],
                    "team_h_key": [3, 7, 3],
                    "team_a_key": [7, 3, 7],
                    "kickoff_time": [_TS, _TS, _TS],
                    "team_h_score": [None, None, None],
                    "team_a_score": [None, None, None],
                    "finished": [False, False, False],
                    "available_at": [_TS, _TS, _TS],
                    "source": ["test", "test", "test"],
                }
            )
        ),
    )
    store.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON],
                    "gw": [13],
                    "deadline_time": [_TS],
                    "finished": [False],
                    "data_checked": [False],
                    "available_at": [_TS],
                    "source": ["test"],
                }
            )
        ),
    )
    return build_from_staged(data_dir, code_sha="test", push=False).build_id


def _write_world(tmp_path: Path) -> str:
    build_id = _seed_staged(tmp_path)
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[_deadline()],
        horizon=3,
        code_sha="abc1234",
        code_dirty=False,
        lockfile_hash="b" * 64,
        host="test",
        raw_manifest_hash="c" * 64,
        staged_digests={},
        started_at=_TS,
        run_id=_PRED,
        build_id=build_id,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", _predictions())

    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="plan",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[_deadline()],
        horizon=3,
        plan_horizon=3,
        code_sha="abc1234",
        code_dirty=False,
        lockfile_hash="b" * 64,
        host="test",
        raw_manifest_hash="c" * 64,
        staged_digests={},
        started_at=_TS,
        run_id=_PLAN,
        build_id=build_id,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("plans/plan.parquet", _plan())

    base = tmp_path / "official" / f"season={_SEASON}" / "gw=13" / "checkpoint=T-90m"
    base.mkdir(parents=True)
    (base / "line=v4_h3.json").write_text(
        OfficialPointer(
            predict_run_id=_PRED,
            plan_run_id=_PLAN,
            role="primary",
            squad_mode="real",
            written_at=_TS,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    return build_id


def test_run_players_top_position_and_formats(tmp_path: Path) -> None:
    _write_world(tmp_path)
    export = run_players(
        tmp_path, run_id=_PRED, gw=13, horizon=1, position="MID", top=1
    )
    assert export.mode == "single_gw"
    assert export.frame.height == 1
    assert export.frame["player_key"].to_list() == [100]
    assert "TOT" in str(export.frame["opp"][0])
    assert export.frame["web_name"].to_list() == ["Saka"]

    md = format_players_frame(export.frame, "md")
    assert "Saka" in md
    assert "|" in md
    csv = format_players_frame(export.frame, "csv")
    assert "web_name" in csv.splitlines()[0]
    js = format_players_frame(export.frame, "json")
    assert "100" in js


def test_run_players_horizon_sums_dgw(tmp_path: Path) -> None:
    _write_world(tmp_path)
    export = run_players(tmp_path, run_id=_PRED, gw=13, horizon=3)
    assert export.mode == "table"
    saka = export.frame.filter(pl.col("player_key") == 100).to_dicts()[0]
    assert saka["xpts_gw13"] == pytest.approx(7.0)
    assert saka["xpts_gw14"] == pytest.approx(0.0)
    assert saka["total_xpts"] == pytest.approx(12.0)


def test_run_players_my_squad_and_default_run(tmp_path: Path) -> None:
    _write_world(tmp_path)
    pointers = scan_official_pointers(tmp_path)
    assert not pointers.is_empty()
    sel = default_predict_selection(tmp_path)
    assert sel.predict_run_id == _PRED
    export = run_players(tmp_path, my_squad=True, top=5)
    assert export.run_id == _PRED
    assert export.frame["player_key"].to_list() == [100]


def test_run_players_drilldown(tmp_path: Path) -> None:
    _write_world(tmp_path)
    export = run_players(tmp_path, run_id=_PRED, player_key=100, gw=13)
    assert export.mode == "drilldown"
    assert export.frame.filter(pl.col("target_gw") == 13).height == 2


def test_default_predict_selection_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="official"):
        default_predict_selection(tmp_path)


def test_run_players_rejects_bad_args(tmp_path: Path) -> None:
    _write_world(tmp_path)
    with pytest.raises(ValueError, match="horizon"):
        run_players(tmp_path, run_id=_PRED, horizon=0)
    with pytest.raises(ValueError, match="position"):
        run_players(tmp_path, run_id=_PRED, position="STR")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="top"):
        run_players(tmp_path, run_id=_PRED, top=0)


def test_scan_skips_bad_layout_and_invalid_pointer(tmp_path: Path) -> None:
    root = tmp_path / "official"
    bad = root / "season=2026-27" / "not-gw"
    bad.mkdir(parents=True)
    (bad / "line=orphan.json").write_text("{}", encoding="utf-8")
    good = root / f"season={_SEASON}" / "gw=13" / "checkpoint=T-24h"
    good.mkdir(parents=True)
    (good / "line=broken.json").write_text("{not-json", encoding="utf-8")
    assert scan_official_pointers(tmp_path).is_empty()


def test_default_predict_selection_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_world(tmp_path)
    monkeypatch.setattr(
        "fplt.analysis.players_export.default_official_selection",
        lambda *_a, **_k: None,
    )
    with pytest.raises(ValueError, match="could not pick"):
        default_predict_selection(tmp_path)


def test_run_players_missing_manifest(tmp_path: Path) -> None:
    _write_world(tmp_path)
    with pytest.raises(FileNotFoundError, match="missing or incomplete"):
        run_players(tmp_path, run_id="r_does_not_exist")


def test_run_players_my_squad_recovers_plan_and_missing_plan(
    tmp_path: Path,
) -> None:
    _write_world(tmp_path)
    # Explicit --run so selection is None; --my-squad recovers plan via pointers.
    export = run_players(tmp_path, run_id=_PRED, my_squad=True)
    assert export.frame["player_key"].to_list() == [100]

    # Point at a plan run that has no parquet → empty squad, not a crash.
    base = tmp_path / "official" / f"season={_SEASON}" / "gw=13" / "checkpoint=T-90m"
    (base / "line=v4_h3.json").write_text(
        OfficialPointer(
            predict_run_id=_PRED,
            plan_run_id="r_missing_plan",
            role="primary",
            squad_mode="real",
            written_at=_TS,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    empty_squad = run_players(tmp_path, run_id=_PRED, my_squad=True)
    assert empty_squad.frame.is_empty()


def test_format_players_frame_empty_and_cell_types() -> None:
    empty = format_players_frame(pl.DataFrame({"a": []}), "md")
    assert empty.startswith("_No rows.")
    frame = pl.DataFrame(
        {
            "name": ["A", None],
            "x": [1.25, None],
            "flag": [True, False],
            "n": [1, 2],
        }
    )
    md = format_players_frame(frame, "md")
    assert "true" in md
    assert "false" in md
    assert "1.25" in md
    assert "|  |" in md or "||" in md.replace(" | ", "|")


def test_curated_tables_missing_build_and_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.analysis import players_export as pe

    assert pe._curated_tables(tmp_path, None)["players"].is_empty()

    def boom(_dir: Path, _build: str) -> object:
        raise FileNotFoundError("gone")

    monkeypatch.setattr(pe.CuratedBuildSource, "load", staticmethod(boom))
    assert pe._curated_tables(tmp_path, "missing")["teams"].is_empty()

    class _Src:
        def table(self, name: str) -> object:
            if name == "fixtures":
                raise FileNotFoundError("no fixtures")

            class _Lazy:
                def collect(self) -> pl.DataFrame:
                    return pl.DataFrame({"player_key": [1]})

            return _Lazy()

    monkeypatch.setattr(
        pe.CuratedBuildSource, "load", staticmethod(lambda *_a, **_k: _Src())
    )
    tables = pe._curated_tables(tmp_path, "build")
    assert tables["fixtures"].is_empty()
    assert tables["players"]["player_key"].to_list() == [1]


def test_as_of_context_and_applied_line_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from fplt.analysis import players_export as pe
    from fplt.schemas.manifests import RunManifest

    _write_world(tmp_path)
    # Manifest without as_of → ValueError (bypass schema min_length via construct).
    bare = RunManifest.model_construct(run_id="r_x", as_of=[])
    with pytest.raises(ValueError, match="no as_of"):
        pe._as_of_context(bare, selection=None, gw=None)
    # Also accept a duck-typed object with empty as_of.
    with pytest.raises(ValueError, match="no as_of"):
        pe._as_of_context(
            SimpleNamespace(run_id="r_y", as_of=[]),  # type: ignore[arg-type]
            selection=None,
            gw=None,
        )

    # Deadline falls back to first as_of when gw does not match.
    store = __import__("fplt.store.api", fromlist=["Store"]).Store(tmp_path)
    manifest = store.manifest(_PRED)
    assert manifest is not None
    season, gw, deadline = pe._as_of_context(manifest, selection=None, gw=99)
    assert season == _SEASON
    assert gw == 99
    assert deadline == _TS

    # applied.json missing / invalid / season mismatch.
    pointers = scan_official_pointers(tmp_path)
    assert pe._applied_line(tmp_path, season="2099-00", gw=1, pointers=pointers) is None
    assert pe._applied_line(tmp_path, season=_SEASON, gw=13, pointers=pointers) is None
    base = tmp_path / "official" / f"season={_SEASON}" / "gw=13" / "checkpoint=T-90m"
    (base / "applied.json").write_text("{bad", encoding="utf-8")
    assert pe._applied_line(tmp_path, season=_SEASON, gw=13, pointers=pointers) is None
    from fplt.schemas.manifests import AppliedRecord

    (base / "applied.json").write_text(
        AppliedRecord(
            line="v4_h3", plan_run_id=_PLAN, submitted_at=_TS
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    assert (
        pe._applied_line(tmp_path, season=_SEASON, gw=13, pointers=pointers) == "v4_h3"
    )


def test_plan_run_for_predict_edges(tmp_path: Path) -> None:
    from fplt.analysis import players_export as pe

    assert pe._plan_run_for_predict(tmp_path, _PRED) is None
    _write_world(tmp_path)
    assert pe._plan_run_for_predict(tmp_path, _PRED) == _PLAN
    assert pe._plan_run_for_predict(tmp_path, "r_other") is None


def test_read_pointer_missing_and_invalid(tmp_path: Path) -> None:
    from fplt.analysis import players_export as pe

    assert pe._read_pointer(tmp_path / "missing.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{nope", encoding="utf-8")
    assert pe._read_pointer(bad) is None
