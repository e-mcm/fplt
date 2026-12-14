"""Stage C fplt sql: DuckDB views over catalog + succeeded runs only."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from fplt.models.predictions import empty_predictions
from fplt.schemas.manifests import AsOfDeadline, OfficialPointer
from fplt.store.catalog import (
    catalog_runs_path,
    empty_runs_catalog,
    rebuild_runs_catalog,
)
from fplt.store.runs import RunWriter
from fplt.store.sql import (
    _concat_run_tables,
    _official_frame,
    _outcomes_frame,
    _register_frame,
    open_sql,
    run_sql,
    sql_repl,
)

_TS = datetime(2026, 11, 24, 12, 56, 1, tzinfo=UTC)


def _deadline() -> AsOfDeadline:
    return AsOfDeadline(season="2026-27", gw=12, deadline_utc=_TS)


def _writer(tmp_path: Path, run_id: str, **overrides: object) -> RunWriter:
    kwargs: dict[str, object] = {
        "kind": "adhoc",
        "mode": "live",
        "run_type": "predict",
        "spec_hash": "a" * 64,
        "spec_label": "demo",
        "model_id": "deadbeef",
        "as_of": [_deadline()],
        "horizon": 3,
        "code_sha": "abc1234",
        "code_dirty": False,
        "lockfile_hash": "b" * 64,
        "host": "test",
        "raw_manifest_hash": "c" * 64,
        "staged_digests": {},
        "started_at": _TS,
        "run_id": run_id,
    }
    kwargs.update(overrides)
    return RunWriter(tmp_path, **kwargs)  # type: ignore[arg-type]


def test_sql_views_empty_when_sources_missing(tmp_path: Path) -> None:
    frame = run_sql("SELECT * FROM runs", tmp_path)
    assert frame.is_empty()
    official = run_sql("SELECT * FROM official", tmp_path)
    assert official.is_empty()
    ledger = run_sql("SELECT * FROM ledger", tmp_path)
    assert ledger.is_empty()


def test_sql_hides_incomplete_runs(tmp_path: Path) -> None:
    good = "r_20261124T125601Z_sql001"
    with _writer(tmp_path, good) as writer:
        writer.write_parquet(
            "predictions/player_fixture.parquet",
            empty_predictions(),
        )
    incomplete = "r_20261124T125601Z_sql002"
    w = _writer(tmp_path, incomplete)
    w.__enter__()
    # Incomplete dir still has a predictions file, but no _SUCCESS.
    (tmp_path / "runs" / f"run={incomplete}" / "predictions").mkdir(
        parents=True, exist_ok=True
    )
    empty_predictions().write_parquet(
        tmp_path
        / "runs"
        / f"run={incomplete}"
        / "predictions"
        / "player_fixture.parquet"
    )
    rebuild_runs_catalog(tmp_path)

    runs = run_sql("SELECT run_id FROM runs ORDER BY run_id", tmp_path)
    assert runs["run_id"].to_list() == [good]
    # Incomplete run's parquet exists on disk but must not enter the view via
    # catalog (only _SUCCESS runs are scanned). View still opens.
    pf = run_sql("SELECT COUNT(*) AS n FROM player_fixture", tmp_path)
    assert pf["n"].to_list() == [empty_predictions().height]


def test_sql_official_and_rebuild_flag(tmp_path: Path) -> None:
    run_id = "r_20261124T125601Z_sql003"
    with _writer(tmp_path, run_id, kind="official", run_type="plan", plan_horizon=3):
        pass
    base = tmp_path / "official" / "season=2026-27" / "gw=12" / "checkpoint=T-90m"
    base.mkdir(parents=True)
    (base / "line=v4_h3.json").write_text(
        OfficialPointer(
            predict_run_id="r_pred",
            plan_run_id=run_id,
            role="primary",
            squad_mode="real",
            written_at=_TS,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    frame = run_sql(
        "SELECT line, plan_run_id FROM official",
        tmp_path,
        rebuild_catalog=True,
    )
    assert frame.to_dicts() == [{"line": "v4_h3", "plan_run_id": run_id}]
    con = open_sql(tmp_path)
    names = {
        row[0]
        for row in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_type = 'VIEW'"
        ).fetchall()
    }
    con.close()
    assert {
        "runs",
        "official",
        "player_fixture",
        "player_fixture_named",
        "minutes",
        "plans",
        "outcomes",
        "ledger",
    }.issubset(names)


def test_register_frame_zero_width_stub() -> None:
    import duckdb

    con = duckdb.connect(database=":memory:")
    _register_frame(con, "emptyish", pl.DataFrame())
    assert con.sql("SELECT * FROM emptyish").pl().columns == ["_empty"]
    con.close()


def test_sql_repl_quit_multiline_error_and_eof(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import duckdb

    con = duckdb.connect(database=":memory:")
    con.execute("CREATE VIEW runs AS SELECT 1 AS n")
    answers = iter(["SELECT", "1 AS n;", "not sql;", "quit"])

    monkeypatch.setattr("builtins.input", lambda _prompt="": next(answers))
    sql_repl(con)
    out = capsys.readouterr().out
    assert "fplt sql" in out
    assert "Error:" in out
    con.close()

    con = duckdb.connect(database=":memory:")

    def _eof(_prompt: str = "") -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", _eof)
    sql_repl(con)
    con.close()


def test_concat_skips_catalog_runs_without_success(tmp_path: Path) -> None:
    incomplete = "r_incomplete_sql"
    # Catalog row for a run that has parquet but no _SUCCESS marker.
    catalog_path = catalog_runs_path(tmp_path)
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    frame = pl.DataFrame(
        {
            "run_id": [incomplete],
            "kind": ["adhoc"],
            "mode": ["live"],
            "purpose": ["predict"],
            "experiment_id": [None],
            "arm": [None],
            "run_type": ["predict"],
            "spec_hash": ["a" * 64],
            "spec_label": ["demo"],
            "model_id": ["deadbeef"],
            "line": [None],
            "plan_horizon": [None],
            "squad_mode": [None],
            "prev_run_id": [None],
            "code_sha": ["abc1234"],
            "code_dirty": [False],
            "prod_tag": [None],
            "fplt_mc_version": [None],
            "lockfile_hash": ["b" * 64],
            "build_id": [None],
            "as_of_season": ["2026-27"],
            "as_of_gw": [12],
            "deadline_utc": [_TS],
            "n_as_of": [1],
            "horizon": [3],
            "checkpoint": [None],
            "host": ["test"],
            "started_at": [_TS],
            "finished_at": [_TS],
            "status": ["succeeded"],
            "parent_run_id": [None],
        },
        schema=empty_runs_catalog().schema,
    )
    frame.write_parquet(catalog_path)
    (tmp_path / "runs" / f"run={incomplete}" / "predictions").mkdir(parents=True)
    empty_predictions().write_parquet(
        tmp_path
        / "runs"
        / f"run={incomplete}"
        / "predictions"
        / "player_fixture.parquet"
    )
    out = _concat_run_tables(tmp_path, "predictions/player_fixture.parquet")
    assert out.columns == ["run_id"]
    assert out.is_empty()


def test_official_frame_skips_bad_paths_and_invalid_json(tmp_path: Path) -> None:
    root = tmp_path / "official"
    bad_layout = root / "season=2026-27" / "not-a-gw"
    bad_layout.mkdir(parents=True)
    (bad_layout / "line=orphan.json").write_text("{}", encoding="utf-8")
    good_dir = root / "season=2026-27" / "gw=12" / "checkpoint=T-90m"
    good_dir.mkdir(parents=True)
    (good_dir / "line=broken.json").write_text("{not-json", encoding="utf-8")
    frame = _official_frame(tmp_path)
    assert frame.is_empty()
    assert "season" in frame.columns


def test_outcomes_frame_prefers_nonempty_curated_build(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outcomes = pl.DataFrame({"player_key": [1], "fixture_id": [10], "points": [6]})

    class _Source:
        def table(self, _name: str) -> Any:
            return SimpleNamespace(collect=lambda: outcomes)

    monkeypatch.setattr("fplt.store.sql.latest_build_id", lambda _root: "build123")
    monkeypatch.setattr(
        "fplt.store.sql.CuratedBuildSource.load",
        lambda _root, _build_id: _Source(),
    )
    assert _outcomes_frame(tmp_path).equals(outcomes)


def test_outcomes_frame_falls_back_when_build_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = pl.DataFrame(schema={"player_key": pl.Int64()})
    staged = pl.DataFrame({"player_key": [2]})

    class _Source:
        def table(self, _name: str) -> Any:
            return SimpleNamespace(collect=lambda: empty)

    class _Store:
        def __init__(self, _root: Path) -> None:
            pass

        def read(self, _name: str) -> pl.DataFrame:
            return staged

    monkeypatch.setattr("fplt.store.sql.latest_build_id", lambda _root: "build123")
    monkeypatch.setattr(
        "fplt.store.sql.CuratedBuildSource.load",
        lambda _root, _build_id: _Source(),
    )
    monkeypatch.setattr("fplt.data.store.DataStore", _Store)
    assert _outcomes_frame(tmp_path).equals(staged)


def test_player_fixture_named_view_labels_and_opp(tmp_path: Path) -> None:
    from fplt.data.store import DataStore
    from fplt.store.builds import build_from_staged

    season = "2026-27"
    store = DataStore(tmp_path)
    store.write(
        "players",
        pl.DataFrame(
            {
                "season": [season],
                "player_key": [100],
                "element_id": [10],
                "team_key": [3],
                "position": ["MID"],
                "web_name": ["Saka"],
                "available_at": [_TS],
                "source": ["fpl_api"],
            }
        ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC"))),
    )
    store.write(
        "teams",
        pl.DataFrame(
            {
                "season": [season, season],
                "team_key": [3, 7],
                "team_id": [1, 2],
                "name": ["Arsenal", "Spurs"],
                "short_name": ["ARS", "TOT"],
                "available_at": [_TS, _TS],
                "source": ["test", "test"],
            }
        ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC"))),
    )
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [season, season],
                "fixture_id": [1, 2],
                "gw": [12, 12],
                "team_h_key": [3, 7],
                "team_a_key": [7, 3],
                "kickoff_time": [_TS, _TS],
                "team_h_score": [None, None],
                "team_a_score": [None, None],
                "finished": [False, False],
                "available_at": [_TS, _TS],
                "source": ["test", "test"],
            }
        ).with_columns(
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
            pl.col("kickoff_time").cast(pl.Datetime("us", "UTC")),
        ),
    )
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season],
                "gw": [12],
                "deadline_time": [_TS],
                "finished": [False],
                "data_checked": [False],
                "available_at": [_TS],
                "source": ["test"],
            }
        ).with_columns(
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
            pl.col("deadline_time").cast(pl.Datetime("us", "UTC")),
        ),
    )
    build_from_staged(tmp_path, code_sha="test", push=False)

    run_id = "r_20261124T125601Z_sqlnamed"
    preds = empty_predictions()
    # empty_predictions is schema-only; write two DGW rows manually.
    preds = pl.DataFrame(
        {
            "model_id": ["deadbeef", "deadbeef"],
            "run_kind": ["live", "live"],
            "as_of_season": [season, season],
            "as_of_gw": [12, 12],
            "target_season": [season, season],
            "target_gw": [12, 12],
            "horizon": [1, 1],
            "player_key": [100, 100],
            "position": ["MID", "MID"],
            "fixture_id": [1, 2],
            "xpts": [4.0, 3.0],
            "xpts_sd": [1.0, 1.0],
            "p_played": [0.9, 0.8],
            "p_60": [0.7, 0.6],
            "p_goal": [0.3, 0.2],
            "p_assist": [0.2, 0.1],
            "p_cs": [0.4, 0.3],
            "p_haul": [0.1, 0.1],
        }
    )
    with _writer(tmp_path, run_id) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", preds)
    rebuild_runs_catalog(tmp_path)

    frame = run_sql(
        "SELECT web_name, team, opp, is_home, xpts FROM player_fixture_named "
        "WHERE target_gw = 12 ORDER BY fixture_id",
        tmp_path,
    )
    assert frame.height == 2
    assert frame["web_name"].to_list() == ["Saka", "Saka"]
    assert frame["team"].to_list() == ["ARS", "ARS"]
    assert frame["opp"].to_list() == ["TOT", "TOT"]
    assert frame["is_home"].to_list() == [True, False]
    assert frame["xpts"].sum() == pytest.approx(7.0)


def test_snapshot_collect_cutoff_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.data.store import DataStore
    from fplt.store.builds import build_from_staged
    from fplt.store.snapshot_views import snapshot_source
    from fplt.store.sql import _snapshot_collect, open_sql
    from fplt.types import GWKey

    season = "2026-27"
    store = DataStore(tmp_path)
    early = _TS
    late = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    store.write(
        "players",
        pl.DataFrame(
            {
                "season": [season, season],
                "player_key": [100, 100],
                "element_id": [10, 10],
                "team_key": [3, 3],
                "position": ["MID", "MID"],
                "web_name": ["Early", "Late"],
                "available_at": [early, late],
                "source": ["fpl_api", "fpl_api"],
            }
        ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC"))),
    )
    store.write(
        "teams",
        pl.DataFrame(
            {
                "season": [season],
                "team_key": [3],
                "team_id": [1],
                "name": ["Arsenal"],
                "short_name": ["ARS"],
                "available_at": [early],
                "source": ["test"],
            }
        ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC"))),
    )
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [season],
                "fixture_id": [1],
                "gw": [12],
                "team_h_key": [3],
                "team_a_key": [7],
                "kickoff_time": [early],
                "team_h_score": [None],
                "team_a_score": [None],
                "finished": [False],
                "available_at": [early],
                "source": ["test"],
            }
        ).with_columns(
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
            pl.col("kickoff_time").cast(pl.Datetime("us", "UTC")),
        ),
    )
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season],
                "gw": [12],
                "deadline_time": [early],
                "finished": [False],
                "data_checked": [False],
                "available_at": [early],
                "source": ["test"],
            }
        ).with_columns(
            pl.col("available_at").cast(pl.Datetime("us", "UTC")),
            pl.col("deadline_time").cast(pl.Datetime("us", "UTC")),
        ),
    )
    build_from_staged(tmp_path, code_sha="test", push=False)
    source = snapshot_source(tmp_path)
    cut = _snapshot_collect(source, "players", cutoff=early)
    assert cut["web_name"].to_list() == ["Early"]

    # FileNotFoundError on collect → empty frame.
    class _Boom:
        def collect_schema(self) -> dict[str, object]:
            return {"available_at": pl.Datetime("us", "UTC")}

        def filter(self, *_a: object, **_k: object) -> _Boom:
            return self

        def collect(self) -> pl.DataFrame:
            raise FileNotFoundError("gone")

    class _Src:
        def frame(self, _name: str) -> _Boom:
            return _Boom()

    assert _snapshot_collect(_Src(), "players", cutoff=early).is_empty()  # type: ignore[arg-type]

    # open_sql with as_of exercises cutoff path while building player_fixture_named.
    con = open_sql(tmp_path, as_of=GWKey(season, 12))
    names = {
        row[0]
        for row in con.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_type = 'VIEW'"
        ).fetchall()
    }
    con.close()
    assert "player_fixture_named" in names


def test_concat_stamps_run_id_when_missing(tmp_path: Path) -> None:
    run_id = "r_20261124T125601Z_sqlrid"
    preds = pl.DataFrame(
        {
            "model_id": ["deadbeef"],
            "as_of_season": ["2026-27"],
            "as_of_gw": [12],
            "target_season": ["2026-27"],
            "target_gw": [12],
            "player_key": [100],
            "fixture_id": [1],
            "xpts": [4.0],
            "xpts_sd": [1.0],
            "p_played": [0.9],
            "p_60": [0.7],
            "p_goal": [0.3],
            "p_assist": [0.2],
            "p_cs": [0.4],
            "p_haul": [0.1],
        }
    )
    assert "run_id" not in preds.columns
    with _writer(tmp_path, run_id) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", preds)
    rebuild_runs_catalog(tmp_path)
    frame = _concat_run_tables(tmp_path, "predictions/player_fixture.parquet")
    assert frame["run_id"].to_list() == [run_id]
    # fill_null path: parquet already has a null run_id column.
    with_null = preds.with_columns(pl.lit(None).cast(pl.Utf8()).alias("run_id"))
    path = (
        tmp_path / "runs" / f"run={run_id}" / "predictions" / "player_fixture.parquet"
    )
    with_null.write_parquet(path)
    filled = _concat_run_tables(tmp_path, "predictions/player_fixture.parquet")
    assert filled["run_id"].to_list() == [run_id]
