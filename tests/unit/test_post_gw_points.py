"""Point-forecast scoring for PMF-less / shadow_predict lines (#496)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fplt.automation import post_gw_points as pts
from fplt.automation.post_gw import run_post_gw
from fplt.automation.post_gw_points import (
    PointTarget,
    aggregate_point_scores,
    empty_point_agg,
    empty_point_scores,
    line_point_eval,
    point_targets,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.models.spec import load_model_specs
from fplt.schemas.forecast_scores import (
    ForecastPointAggSchema,
    ForecastPointScoresSchema,
)
from fplt.store.official import pointer_path
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.builders import write_test_post_gw_run
from tests.post_gw_slate import scored_slate
from tests.unit.test_biggest_misses import _fixtures, _outcomes
from tests.unit.test_post_gw import (
    _SEASON,
    _build,
    _decisions_for,
    _write_gameweeks,
)


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_KEY = GWKey(_SEASON, 1)
_SPECS = load_model_specs()
_NOW = datetime(2026, 8, 1, tzinfo=UTC)


def _ops(*, cand: bool = True, shadow: bool = True) -> ProductionOps:
    lines = [
        OfficialLine(
            line="primary",
            spec="rolling_mean_v1",
            horizon=3,
            role="primary",
            squad_mode="real",
        )
    ]
    if cand:
        lines.append(
            OfficialLine(line="base", spec="ep_next_v1", horizon=3, role="candidate")
        )
    if shadow:
        lines.append(
            OfficialLine(
                line="shadow_dc",
                spec="dc_layered_v3",
                horizon=1,
                role="shadow_predict",
            )
        )
    return ProductionOps(
        models=["rolling_mean_v1"],
        plan_horizon=3,
        pipeline=live_pipeline_defaults(model="rolling_mean_v1", horizon=3),
        lines=lines,
    )


def _write_predict(
    root: Path, run_id: str, spec: str, xpts: float, **kw: object
) -> None:
    out = run_dir(root, run_id) / "predictions"
    out.mkdir(parents=True)
    frame = pl.DataFrame(
        {
            "player_key": [1, 2],
            "fixture_id": [1, 1],
            "xpts": [xpts, 1.0],
            "target_season": [_SEASON] * 2,
            "target_gw": [1, 1],
            "model_id": [_SPECS[spec].model_id] * 2,
        }
    )
    if kw.get("p_played"):
        frame = frame.with_columns(pl.Series("p_played", [0.9, 0.2]))
    frame.write_parquet(out / "player_fixture.parquet")


def _pointer(root: Path, line: str, predict_id: str) -> None:
    path = pointer_path(root, season=_SEASON, gw=1, line=line)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"predict_run_id": predict_id, "plan_run_id": "p"}),
        encoding="utf-8",
    )


def _seed(root: Path) -> None:
    _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
    store = DataStore(root)
    store.write("fixtures", _fixtures(n=10))
    rows = [
        {"player_key": 1, "fixture_id": 1, "team_key": 1, "pts": 6, "minutes": 90},
        {"player_key": 2, "fixture_id": 1, "team_key": 1, "pts": 0, "minutes": 0},
    ]
    store.write("player_fixture_outcomes", _outcomes(rows))


def _catalog(*rows: tuple[str, str, str]) -> pl.DataFrame:
    """``(run_id, spec_label, checkpoint)`` official predict rows for GW1."""
    return pl.DataFrame(
        [
            {
                "run_id": rid,
                "kind": "official",
                "run_type": "predict",
                "spec_label": spec,
                "as_of_season": _SEASON,
                "as_of_gw": 1,
                "checkpoint": cp,
                "finished_at": _NOW + timedelta(minutes=i),
            }
            for i, (rid, spec, cp) in enumerate(rows)
        ]
    )


def test_targets_pointer_dedupe_and_catalog(tmp_path: Path) -> None:
    for line, pid in (("primary", "P"), ("base", "P2")):
        _pointer(tmp_path, line, pid)
    ops = _ops()
    cat = _catalog(
        ("old", "dc_layered_v3", "T-90m"),
        ("new", "dc_layered_v3", "T-90m"),
        ("wrong", "dc_layered_v3", "T-24h"),
    )
    got = point_targets(tmp_path, ops, _KEY, _SPECS, catalog=cat)
    assert [(t.line, t.predict_run_id) for t in got] == [
        ("primary", "P"),
        ("base", "P2"),
        ("shadow_dc", "new"),
    ]
    assert got[2].model_id == _SPECS["dc_layered_v3"].model_id
    # Shadow with no catalog match, empty catalog, no shadow lines.
    assert len(point_targets(tmp_path, ops, _KEY, _SPECS, catalog=_catalog())) == 2
    other = _catalog(("x", "rolling_mean_v1", "T-90m"))
    assert len(point_targets(tmp_path, ops, _KEY, _SPECS, catalog=other)) == 2
    assert len(point_targets(tmp_path, _ops(shadow=False), _KEY, _SPECS)) == 2
    # Same predict run under two lines is scored once; unknown spec dropped.
    _pointer(tmp_path, "base", "P")
    assert len(point_targets(tmp_path, _ops(shadow=False), _KEY, _SPECS)) == 1
    assert point_targets(tmp_path, _ops(shadow=False), _KEY, {}) == []


def test_scores_and_aggregation_values(tmp_path: Path) -> None:
    _seed(tmp_path)
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0, p_played=True)
    _write_predict(tmp_path, "B", "ep_next_v1", 5.0)  # no p_played column
    targets = [
        PointTarget("shadow_dc", _SPECS["dc_layered_v3"].model_id, "S"),
        PointTarget("base", _SPECS["ep_next_v1"].model_id, "B"),
    ]
    scores, agg = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=targets)
    ForecastPointScoresSchema.validate(scores)
    ForecastPointAggSchema.validate(agg)
    sh = scores.filter(pl.col("line") == "shadow_dc").sort("player_key")
    assert sh["sq_err"].to_list() == [4.0, 1.0]  # (4-6)^2, (1-0)^2
    assert sh["y_played"].to_list() == [1, 0]
    std = agg.filter(pl.col("gw").is_null()).filter(pl.col("line") == "shadow_dc")
    by_metric = {r["metric"]: r for r in std.iter_rows(named=True)}
    assert by_metric["rmse"]["value"] == pytest.approx(np.sqrt(2.5))
    assert by_metric["mean_bias"]["value"] == pytest.approx(-0.5)
    assert by_metric["brier_played"]["value"] == pytest.approx((0.01 + 0.04) / 2)
    base = agg.filter(pl.col("line") == "base")
    assert "brier_played" not in set(base["metric"])  # model has no p_played
    # Deterministic.
    again, agg2 = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=targets)
    assert again.equals(scores)
    assert agg2.equals(agg)


def test_season_to_date_uses_prior_runs(tmp_path: Path) -> None:
    _seed(tmp_path)
    _write_predict(tmp_path, "S", "dc_layered_v3", 6.0)
    prior = pl.DataFrame(
        {
            "line": ["shadow_dc"],
            "model_id": [_SPECS["dc_layered_v3"].model_id],
            "season": [_SEASON],
            "gw": [0],
            "player_key": [9],
            "fixture_id": [9],
            "y": [0],
            "mu_hat": [2.0],
            "sq_err": [4.0],
            "p_played": [None],
            "y_played": [0],
            "schema_version": [1],
        },
        schema_overrides={"p_played": pl.Float64},
    )
    write_test_post_gw_run(
        tmp_path,
        run_id="old",
        season=_SEASON,
        gw=1,
        tables={pts.POINT_SCORES_FILE: prior.with_columns(pl.lit(1).alias("gw"))},
    )
    bad = write_test_post_gw_run(
        tmp_path, run_id="bad", season=_SEASON, gw=1, tables={}
    )
    (bad / pts.POINT_SCORES_FILE).write_text("junk")
    key = GWKey(_SEASON, 2)  # prior GW1 row counts; GW2 current
    assert not pts._prior_point_scores(tmp_path, key).is_empty()
    assert pts._prior_point_scores(tmp_path, _KEY).is_empty()  # gw < 1: none


def test_degrades_on_missing_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0)
    good = PointTarget("a", _SPECS["dc_layered_v3"].model_id, "S")
    missing = PointTarget("b", "m", "nope")  # no predictions file
    scores, _ = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=[missing, good])
    assert set(scores["line"]) == {"a"}
    none, none_agg = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=[missing])
    assert none.is_empty()
    assert none_agg.is_empty()
    # Predictions for another GW join to nothing.
    out = run_dir(tmp_path, "W") / "predictions"
    out.mkdir(parents=True)
    pl.DataFrame(
        {
            "player_key": [1],
            "fixture_id": [1],
            "xpts": [1.0],
            "season": [_SEASON],
            "gw": [5],
        }
    ).write_parquet(out / "player_fixture.parquet")
    empty, _ = line_point_eval(
        tmp_path, _KEY, _ops(), _SPECS, targets=[PointTarget("w", "m", "W")]
    )
    assert empty.is_empty()

    def boom(self: DataStore, name: str) -> pl.DataFrame:
        raise OSError(name)

    monkeypatch.setattr(DataStore, "read", boom)
    broken, broken_agg = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=[good])
    assert broken.is_empty()
    assert broken_agg.is_empty()


def test_empty_helpers() -> None:
    assert empty_point_scores().is_empty()
    assert empty_point_agg().is_empty()
    assert aggregate_point_scores(empty_point_scores(), season=_SEASON).is_empty()


def test_run_post_gw_writes_point_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _write_predict(tmp_path, "P", "rolling_mean_v1", 5.0)
    _write_predict(tmp_path, "B", "ep_next_v1", 3.0)
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0)
    _pointer(tmp_path, "primary", "P")
    _pointer(tmp_path, "base", "B")
    monkeypatch.setattr(
        pts, "scan_succeeded_runs", lambda d: _catalog(("S", "dc_layered_v3", "T-90m"))
    )
    res = run_post_gw(
        tmp_path,
        _KEY,
        build=_build(),
        ops=_ops(),
        decisions=_decisions_for(gw=1),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    out = run_dir(tmp_path, res.run_id)
    scores = pl.read_parquet(out / pts.POINT_SCORES_FILE)
    assert set(scores["line"]) == {"primary", "base", "shadow_dc"}
    agg = pl.read_parquet(out / pts.POINT_AGG_FILE)
    assert {"rmse", "mean_bias"} <= set(agg["metric"])


def test_run_post_gw_without_any_predictions_writes_empty_tables(
    tmp_path: Path,
) -> None:
    _seed(tmp_path)
    res = run_post_gw(
        tmp_path,
        _KEY,
        build=_build(),
        ops=_ops(cand=False, shadow=False),
        decisions=_decisions_for(gw=1),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    out = run_dir(tmp_path, res.run_id)
    assert pl.read_parquet(out / pts.POINT_SCORES_FILE).is_empty()
    assert pl.read_parquet(out / pts.POINT_AGG_FILE).is_empty()
