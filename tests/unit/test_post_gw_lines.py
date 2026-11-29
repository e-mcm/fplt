"""Candidate-line decision rows for post_gw line_comparison (#496)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.post_gw import run_pending_post_gw, run_post_gw
from fplt.automation.post_gw_lines import (
    candidate_line_decisions,
    line_gw_decisions,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.plan import DecisionSchema
from fplt.store.official import pointer_path
from fplt.store.plan_runs import PLAN_TABLE
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.unit.test_post_gw import (
    _SEASON,
    _TS,
    _build,
    _decisions_for,
    _ops,
    _write_gameweeks,
)

_XI_PRIMARY = [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 6]
_XI_CAND = [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8]
_NO_OUTCOMES = pl.DataFrame(
    schema={
        "gw": pl.Int64(),
        "player_key": pl.Int64(),
        "actual_pts": pl.Int64(),
        "actual_minutes": pl.Int64(),
    }
)


def _ops_with(*lines: str) -> ProductionOps:
    base = _ops()
    extra = [
        OfficialLine(line=name, spec="rolling_mean_v1", horizon=3, role="candidate")
        for name in lines
    ]
    return ProductionOps(
        models=base.models,
        plan_horizon=3,
        pipeline=live_pipeline_defaults(model="rolling_mean_v1", horizon=3),
        lines=[*base.lines, *extra],
    )


def _write_outcomes(root: Path, decisions: list[pl.DataFrame], *, dgw: bool) -> None:
    """One outcome row per decision row (two fixtures each when ``dgw``)."""
    rows: list[dict[str, object]] = []
    for frame in decisions:
        for rec in frame.iter_rows(named=True):
            parts = [(rec["actual_pts"], rec["actual_minutes"])]
            if dgw:
                parts = [(rec["actual_pts"] - 1, 45), (1, 45)]
            for i, (pts, minutes) in enumerate(parts):
                rows.append(
                    {
                        "season": rec["season"],
                        "gw": rec["gw"],
                        "fixture_id": rec["gw"] * 100 + i,
                        "player_key": rec["player_key"],
                        "team_key": 1,
                        "pts": pts,
                        "minutes": minutes,
                        "goals": 0,
                        "assists": 0,
                        "clean_sheets": 0,
                        "available_at": _TS,
                        "schema_version": 1,
                        "source": "test",
                    }
                )
    DataStore(root).write("player_fixture_outcomes", pl.DataFrame(rows))


def _write_line(
    root: Path, line: str, frame: pl.DataFrame, *, with_plan: bool = True
) -> None:
    """Write a plan run + T-90m pointer for ``line`` at ``frame``'s GW."""
    gw = int(frame["gw"][0])
    run_id = f"plan-{line}-{gw}"
    plan = frame.select(
        "model_id",
        pl.col("season").alias("as_of_season"),
        pl.col("gw").alias("as_of_gw"),
        pl.col("gw").alias("target_gw"),
        pl.lit(0).alias("step"),
        "player_key",
        "position",
        pl.lit(1).alias("team_key"),
        "in_xi",
        "captain",
        "vice",
        "bought",
        "sold",
        "xpts",
        "hit",
        "chip",
    )
    if with_plan:
        path = run_dir(root, run_id) / PLAN_TABLE
        path.parent.mkdir(parents=True, exist_ok=True)
        plan.write_parquet(path)
    ptr = pointer_path(root, season=_SEASON, gw=gw, line=line)
    ptr.parent.mkdir(parents=True, exist_ok=True)
    ptr.write_text(
        json.dumps({"plan_run_id": run_id, "predict_run_id": "p"}), encoding="utf-8"
    )


def _cand(gw: int, xi: list[int], chip: str | None = None) -> pl.DataFrame:
    return _decisions_for(gw=gw, xi_pts=xi, chip=chip).with_columns(
        pl.lit("cand_model").alias("model_id"),
        pl.lit(chip, dtype=pl.Utf8).alias("chip"),
    )


def _cand_rows(root: Path, gw: int, *names: str) -> dict[str, pl.DataFrame]:
    return candidate_line_decisions(root, _ops_with(*names), GWKey(_SEASON, gw))


def test_candidate_rows_from_pointer_and_outcomes(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1, 2])
    frames = [_cand(1, _XI_CAND), _cand(2, _XI_CAND, chip="bboost")]
    _write_outcomes(tmp_path, frames, dgw=False)
    for frame in frames:
        _write_line(tmp_path, "cand", frame)
    out = _cand_rows(tmp_path, 2, "cand")
    assert set(out) == {"cand"}  # primary is never read here
    rows = out["cand"]
    DecisionSchema.validate(rows)
    assert sorted(rows["gw"].unique().to_list()) == [1, 2]
    assert rows.filter(pl.col("gw") == 2)["chip"][0] == "bboost"
    assert int(rows.filter(pl.col("gw") == 1)["actual_pts"].sum()) == int(
        frames[0]["actual_pts"].sum()
    )
    # Through-GW ceiling: the GW2 plan is ignored when analysing GW1.
    assert _cand_rows(tmp_path, 1, "cand")["cand"]["gw"].unique().to_list() == [1]


def test_double_gameweek_sums_fixtures(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=True)
    _write_line(tmp_path, "cand", frame)
    rows = _cand_rows(tmp_path, 1, "cand")["cand"]
    assert rows["actual_pts"].sum() == frame["actual_pts"].sum()
    assert set(rows["actual_minutes"].to_list()) == {90}


def test_missing_data_degrades_without_raising(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1, 2, 3, 4])
    frames = [_cand(g, _XI_CAND) for g in (1, 2, 3, 4)]
    _write_outcomes(tmp_path, frames[:3], dgw=False)  # GW4 has no outcomes
    _write_line(tmp_path, "cand", frames[0])
    _write_line(tmp_path, "cand", frames[1], with_plan=False)  # pointer, no plan
    _write_line(tmp_path, "cand", frames[2])
    pointer_path(tmp_path, season=_SEASON, gw=3, line="cand").write_text(
        "not json", encoding="utf-8"
    )
    _write_line(tmp_path, "cand", frames[3])
    out = _cand_rows(tmp_path, 4, "cand", "ghost")
    assert set(out) == {"cand"}  # "ghost" has no pointers at all
    assert out["cand"]["gw"].unique().to_list() == [1]


def test_no_outcomes_table_and_invalid_plan(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_line(tmp_path, "cand", frame)
    assert _cand_rows(tmp_path, 1, "cand") == {}  # no outcomes table at all
    bad = frame.with_columns(pl.lit("XX").alias("position"))
    _write_line(tmp_path, "cand", bad)
    outcomes = _NO_OUTCOMES.vstack(
        frame.select(
            "gw",
            "player_key",
            pl.col("actual_pts").cast(pl.Int64),
            pl.col("actual_minutes").cast(pl.Int64),
        )
    )
    assert (
        line_gw_decisions(tmp_path, GWKey(_SEASON, 1), line="cand", outcomes=outcomes)
        is None
    )


def test_pointer_missing_returns_none(tmp_path: Path) -> None:
    assert (
        line_gw_decisions(
            tmp_path, GWKey(_SEASON, 1), line="cand", outcomes=_NO_OUTCOMES
        )
        is None
    )


def test_player_without_outcome_gets_zero(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame.filter(pl.col("player_key") != 1)], dgw=False)
    _write_line(tmp_path, "cand", frame)
    rows = _cand_rows(tmp_path, 1, "cand")["cand"]
    assert rows.filter(pl.col("player_key") == 1)["actual_minutes"][0] == 0


def _post(root: Path, ops: ProductionOps, **kw: object) -> Path:
    res = run_post_gw(
        root,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=ops,
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
        **kw,  # type: ignore[arg-type]
    )
    assert res.run_id is not None
    return run_dir(root, res.run_id)


def test_post_gw_scores_candidate_and_is_deterministic(tmp_path: Path) -> None:
    frame = _cand(1, _XI_CAND)
    outs = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
        _write_outcomes(root, [frame], dgw=False)
        _write_line(root, "cand", frame)
        outs.append(_post(root, _ops_with("cand")))
    cmp = pl.read_parquet(outs[0] / "line_comparison.parquet")
    row = cmp.filter((pl.col("line") == "cand") & (~pl.col("chip_adjusted"))).row(
        0, named=True
    )
    assert int(row["weekly_diff"]) == 4  # captain x2
    assert cmp.equals(pl.read_parquet(outs[1] / "line_comparison.parquet"))


def test_primary_only_output_unchanged(tmp_path: Path) -> None:
    """Primary-only config: default (None) equals explicit ``{}`` (pre-#496)."""
    runs = []
    for name, extra in (("x", {}), ("y", {"line_decisions": {}})):
        root = tmp_path / name
        root.mkdir()
        _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
        runs.append(_post(root, _ops(), **extra))
    for table in ("line_comparison", "scorecard", "forecast_scores", "attribution"):
        left = pl.read_parquet(runs[0] / f"{table}.parquet")
        assert left.equals(pl.read_parquet(runs[1] / f"{table}.parquet"))
    assert set(pl.read_parquet(runs[0] / "line_comparison.parquet")["line"]) == {
        "primary"
    }


def test_candidate_without_data_leaves_primary_comparison(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    run = _post(tmp_path, _ops_with("cand"))  # candidate configured, no pointer
    cmp = pl.read_parquet(run / "line_comparison.parquet")
    assert set(cmp["line"]) == {"primary"}


def test_run_pending_threads_line_decisions(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    results = run_pending_post_gw(
        tmp_path,
        DataStore(tmp_path),
        _build(),
        ops=_ops(),
        notify=False,
        push=False,
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        line_decisions={"manual": _cand(1, _XI_CAND)},
    )
    assert len(results) == 1
    assert results[0].run_id is not None
    cmp = pl.read_parquet(
        run_dir(tmp_path, results[0].run_id) / "line_comparison.parquet"
    )
    assert "manual" in set(cmp["line"])


def test_unreadable_outcomes_table_degrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: DataStore, name: str) -> pl.DataFrame:
        raise OSError(name)

    monkeypatch.setattr(DataStore, "read", boom)
    assert _cand_rows(tmp_path, 1, "cand") == {}
