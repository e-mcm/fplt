"""Weekly xpts vs FPL ep_next divergence report."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fplt.analysis.ep_next_divergence import (
    ep_next_at,
    ep_next_divergence,
    format_ep_next_divergence,
    load_official_inputs,
    run_ep_next_divergence,
)
from fplt.cli import main
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.schemas.manifests import OfficialPointer
from fplt.settings import get_settings
from fplt.store.official import pointer_path
from fplt.store.runs import run_dir, write_predict_run
from fplt.types import GWKey
from tests.builders import build_league

_KEY = GWKey("2024-25", 1)
_DEADLINE = datetime(2024, 8, 16, 17, tzinfo=UTC)


def _pred(rows: list[tuple[int, int, int, float, float | None]]) -> pl.DataFrame:
    """``(player_key, fixture_id, target_gw, xpts, p_cs)`` prediction rows."""
    return pl.DataFrame(
        {
            "model_id": ["m"] * len(rows),
            "as_of_season": ["2024-25"] * len(rows),
            "as_of_gw": [1] * len(rows),
            "target_season": ["2024-25"] * len(rows),
            "target_gw": [r[2] for r in rows],
            "player_key": [r[0] for r in rows],
            "fixture_id": [r[1] for r in rows],
            "xpts": [r[3] for r in rows],
            "xpts_sd": [None] * len(rows),
            "p_played": [None] * len(rows),
            "p_60": [None] * len(rows),
            "p_goal": [None] * len(rows),
            "p_assist": [None] * len(rows),
            "p_cs": [r[4] for r in rows],
            "p_haul": [None] * len(rows),
        },
        schema_overrides={
            **{c: pl.Int64 for c in ("target_gw", "player_key", "fixture_id")},
            **{
                c: pl.Float64
                for c in ("xpts", "xpts_sd", "p_played", "p_60", "p_goal")
                + ("p_assist", "p_cs", "p_haul")
            },
        },
    )


def _ep(rows: list[tuple[int, str | None, str | None, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [r[0] for r in rows],
            "web_name": [r[1] for r in rows],
            "position": [r[2] for r in rows],
            "ep_next": [r[3] for r in rows],
        },
        schema_overrides={"web_name": pl.Utf8, "position": pl.Utf8},
    )


def test_divergence_sums_doubles_ranks_and_aggregates() -> None:
    predictions = _pred(
        [
            (1, 10, 1, 3.0, 0.2),  # DGW: two fixtures sum to 7
            (1, 11, 1, 4.0, 0.3),
            (2, 12, 1, 1.0, 0.1),
            (2, 13, 2, 9.0, 0.1),  # later target: ignored
            (4, 14, 1, 2.0, 0.0),  # no ep_next: dropped
        ]
    )
    ep_next = _ep(
        [
            (1, "Dbl", "MID", 5.0),
            (2, "One", "DEF", 4.0),
            (3, "Blank", "FWD", 2.0),  # FPL lists him, we predict nothing
            (5, None, None, 0.0),  # unknown position: ALL only
        ]
    )
    components = pl.DataFrame(
        {
            "player_key": [1, 1, 2],
            "fixture_id": [10, 11, 12],
            "xmins": [80.0, 70.0, 90.0],
            "exp_goals": [0.2, 0.3, 0.0],
            "exp_assists": [0.1, 0.1, 0.05],
        }
    )
    report = ep_next_divergence(
        predictions, ep_next, model_id="m", key=_KEY, components=components, top_n=3
    )
    rows = report.rows
    assert rows["player_key"].to_list() == [2, 1, 3]
    assert rows["rank"].to_list() == [1, 2, 3]
    assert rows["diff"].to_list() == pytest.approx([-3.0, 2.0, -2.0])
    assert rows["n_fixtures"].to_list() == [1, 2, 0]
    dbl = rows.filter(pl.col("player_key") == 1).row(0, named=True)
    assert dbl["xpts"] == pytest.approx(7.0)
    assert dbl["xmins"] == pytest.approx(150.0)
    assert dbl["exp_goals"] == pytest.approx(0.5)
    assert dbl["exp_cs"] == pytest.approx(0.5)
    assert rows.filter(pl.col("player_key") == 3)["xmins"][0] is None

    summary = {r["position"]: r for r in report.summary.iter_rows(named=True)}
    assert set(summary) == {"ALL", "DEF", "FWD", "MID"}
    assert summary["ALL"]["n_players"] == 4
    assert summary["ALL"]["xpts_sum"] == pytest.approx(8.0)
    assert summary["ALL"]["ep_next_sum"] == pytest.approx(11.0)
    assert summary["ALL"]["ratio"] == pytest.approx(8.0 / 11.0)
    assert summary["MID"]["ratio"] == pytest.approx(7.0 / 5.0)
    assert summary["FWD"]["mean_abs_diff"] == pytest.approx(2.0)


def test_ratio_is_null_without_positive_fpl_sum_and_components_optional() -> None:
    report = ep_next_divergence(
        _pred([(1, 10, 1, 1.5, None)]),
        _ep([(1, "Neg", "DEF", -1.0)]),
        model_id="m",
        key=_KEY,
    )
    assert report.summary["ratio"].to_list() == [None, None]
    assert report.rows["xmins"][0] is None
    text = format_ep_next_divergence(report)
    assert "| ALL | 1 | 1.5 | -1.0 | - | 2.50 |" in text
    assert "| 1 | Neg | DEF | 1 | 1.50 | -1.00 | +2.50 | - | - | - | - |" in text


def test_format_falls_back_to_player_key_without_name() -> None:
    report = ep_next_divergence(
        _pred([]), _ep([(9, None, None, 1.0)]), model_id="m", key=_KEY
    )
    assert "| 1 | 9 | - | 0 | 0.00 | 1.00 | -1.00 |" in format_ep_next_divergence(
        report
    )


def _league(tmp_path: Path) -> DataStore:
    store = build_league(DataStore(tmp_path))
    status = store.read("player_status")
    late = status.with_columns(
        pl.lit(99.0).alias("ep_next"),
        pl.lit(_DEADLINE + timedelta(hours=1)).alias("available_at"),
    )
    vaastav = status.head(1).with_columns(
        pl.lit(500, dtype=pl.Int64).alias("player_key"),
        pl.lit("vaastav").alias("source"),
    )
    store.write("player_status", pl.concat([status, late, vaastav]))
    return store


def test_ep_next_at_reads_the_pit_visible_api_snapshot(tmp_path: Path) -> None:
    view = PITData(_league(tmp_path)).view(_KEY)
    got = ep_next_at(view).sort("player_key")
    assert got["player_key"].to_list() == [100, 200]
    assert got["ep_next"].to_list() == [6.5, 4.0]  # not the post-deadline 99
    assert got["web_name"].to_list() == ["A", "B"]
    assert got["position"].to_list() == ["MID", "FWD"]


def _official_run(
    tmp_path: Path, *, build_id: str | None = None, components: bool = True
) -> str:
    _league(tmp_path)
    spec = load_model_specs()["ep_next_v1"]
    frame = _pred([(100, 2, 1, 3.0, 0.4), (200, 2, 1, 7.0, 0.1)]).with_columns(
        pl.lit(spec.model_id).alias("model_id")
    )
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=_KEY,
        deadline_utc=_DEADLINE,
        horizon=1,
        frame=frame,
        build_id=build_id,
    )
    if components:
        part = run_dir(tmp_path, manifest.run_id) / "predictions" / "components"
        part.mkdir(parents=True, exist_ok=True)
        keys = {"target_gw": [1, 1], "fixture_id": [2, 2], "player_key": [100, 200]}
        pl.DataFrame({**keys, "xmins": [90.0, 45.0]}).write_parquet(
            part / "minutes.parquet"
        )
        pl.DataFrame(
            {**keys, "exp_goals": [0.4, 0.2], "exp_assists": [0.1, 0.0]}
        ).write_parquet(part / "involvement.parquet")
    path = pointer_path(tmp_path, season="2024-25", gw=1, line="L", checkpoint="T-90m")
    path.parent.mkdir(parents=True, exist_ok=True)
    pointer = OfficialPointer(
        predict_run_id=manifest.run_id,
        plan_run_id="r_plan",
        role="primary",
        squad_mode="real",
        written_at=_DEADLINE,
    )
    path.write_text(pointer.model_dump_json(), encoding="utf-8")
    return spec.model_id


def test_run_report_from_official_pointer(tmp_path: Path) -> None:
    model_id = _official_run(tmp_path)
    report = run_ep_next_divergence(tmp_path, _KEY, line="L", checkpoint="T-90m")
    rows = report.rows
    assert rows["model_id"].unique().to_list() == [model_id]
    assert rows["player_key"].to_list() == [100, 200]
    assert rows["diff"].to_list() == pytest.approx([-3.5, 3.0])
    assert rows["xmins"].to_list() == pytest.approx([90.0, 45.0])


def test_missing_components_and_non_local_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _official_run(tmp_path, build_id="not-here", components=False)
    inputs = load_official_inputs(tmp_path, _KEY, line="L", checkpoint="T-90m")
    assert inputs.components is None
    assert sorted(inputs.ep_next["ep_next"].to_list()) == [4.0, 6.5]
    assert "not local" in caplog.text


def test_curated_build_view_is_used_when_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _official_run(tmp_path, build_id="b1")
    seen: list[str] = []
    store_view = PITData(DataStore(tmp_path)).view(_KEY)

    def _from_build(
        _data_dir: Path, build_id: str, *, deadline: datetime, as_of: GWKey
    ) -> PITView:
        seen.append(build_id)
        assert deadline == _DEADLINE
        assert as_of == _KEY
        return store_view

    monkeypatch.setattr(PITView, "from_build", _from_build)
    load_official_inputs(tmp_path, _KEY, line="L", checkpoint="T-90m")
    assert seen == ["b1"]


def test_missing_pointer_run_or_bad_pointer_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no official pointer"):
        load_official_inputs(tmp_path, _KEY, line="L", checkpoint="T-90m")
    path = pointer_path(tmp_path, season="2024-25", gw=1, line="L", checkpoint="T-90m")
    path.parent.mkdir(parents=True)
    path.write_text('{"kind": "plan_checkpoint"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an official line pointer"):
        load_official_inputs(tmp_path, _KEY, line="L", checkpoint="T-90m")
    pointer = OfficialPointer(
        predict_run_id="r_gone",
        plan_run_id="r_plan",
        role="primary",
        squad_mode="real",
        written_at=_DEADLINE,
    )
    path.write_text(pointer.model_dump_json(), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="r_gone"):
        load_official_inputs(tmp_path, _KEY, line="L", checkpoint="T-90m")


def test_cli_prints_and_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _official_run(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    out = tmp_path / "out"
    main(
        [
            "ep-next-divergence",
            "--season",
            "2024-25",
            "--gw",
            "1",
            "--line",
            "L",
            "--output-dir",
            str(out),
        ]
    )
    get_settings.cache_clear()
    printed = capsys.readouterr().out
    assert "L vs FPL ep_next" in printed
    assert pl.read_parquet(out / "ep_next_divergence.parquet").height == 2
    assert pl.read_parquet(out / "ep_next_divergence_summary.parquet").height == 3


def test_cli_defaults_to_primary_line_and_exits_2_when_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    with pytest.raises(SystemExit) as excinfo:
        main(["ep-next-divergence", "--season", "2024-25", "--gw", "1"])
    get_settings.cache_clear()
    assert excinfo.value.code == 2
