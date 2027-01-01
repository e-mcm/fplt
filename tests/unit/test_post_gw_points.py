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
    haul_summary_lines,
    line_point_eval,
    point_targets,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.backtest.intervals import per_gw_losses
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
    if kw.get("p_haul"):
        frame = frame.with_columns(pl.Series("p_haul", kw["p_haul"]))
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


def _haul_scores(
    line: str, gw: int, p_haul: list[float | None], y: list[int], model_id: str = "m"
) -> pl.DataFrame:
    """``ForecastPointScoresSchema`` rows for one line's GW; only hauls matter."""
    n = len(y)
    return ForecastPointScoresSchema.validate(
        pl.DataFrame(
            {
                "line": [line] * n,
                "model_id": [model_id] * n,
                "season": [_SEASON] * n,
                "gw": [gw] * n,
                "player_key": list(range(1, n + 1)),
                "fixture_id": [1] * n,
                "y": y,
                "mu_hat": [2.0] * n,
                "sq_err": [0.0] * n,
                "p_played": [None] * n,
                "y_played": [1] * n,
                "p_haul": p_haul,
                "schema_version": [1] * n,
            },
            schema_overrides={"p_played": pl.Float64, "p_haul": pl.Float64},
        )
    )


def _metrics(agg: pl.DataFrame, line: str, gw: int | None) -> dict[str, dict]:
    """``metric -> row`` for one line, at one GW or season-to-date."""
    week = pl.col("gw").is_null() if gw is None else pl.col("gw") == gw
    part = agg.filter((pl.col("line") == line) & week)
    return {r["metric"]: r for r in part.iter_rows(named=True)}


def test_haul_scores_by_hand() -> None:
    """10 points is a haul and 9 is not; rows with no ``p_haul`` are left out.

    GW1: p .5 (y 10, haul), .1 (y 9, no haul), null (y 15).
      Brier (.25 + .01) / 2 = .13; log loss (ln 2 - ln .9) / 2.
    GW2: p .2 (y 12, haul): Brier .64; log loss ln 5.
    Season to date pools the three scored rows.
    """
    scores = pl.concat(
        [
            _haul_scores("a", 1, [0.5, 0.1, None], [10, 9, 15]),
            _haul_scores("a", 2, [0.2], [12]),
        ]
    )
    agg = aggregate_point_scores(scores, season=_SEASON)
    gw1, std = _metrics(agg, "a", 1), _metrics(agg, "a", None)
    assert gw1["brier_haul"]["value"] == pytest.approx(0.13)
    log_gw1 = np.log(2.0) - np.log(0.9)
    assert gw1["log_haul"]["value"] == pytest.approx(log_gw1 / 2)
    assert (gw1["brier_haul"]["n"], gw1["log_haul"]["n"], gw1["rmse"]["n"]) == (2, 2, 3)
    assert std["brier_haul"]["value"] == pytest.approx((0.26 + 0.64) / 3)
    assert std["log_haul"]["value"] == pytest.approx((log_gw1 + np.log(5.0)) / 3)
    assert std["log_haul"]["n"] == 3


@pytest.mark.parametrize("metric", ["brier_haul", "log_haul"])
def test_haul_scores_match_the_experiment_gate(metric: str) -> None:
    """The weekly score is the number the experiments are judged on.

    Includes a haul given a 0% chance, where the two would differ if either
    changed how it clips.
    """
    rng = np.random.default_rng(7)
    p = [0.0, *rng.uniform(0.0, 0.4, 59)]
    y = [13, *rng.integers(-2, 16, 59).tolist()]
    agg = aggregate_point_scores(_haul_scores("a", 3, p, y), season=_SEASON)
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * 60,
            "horizon": [1] * 60,
            "target_season": [_SEASON] * 60,
            "target_gw": [3] * 60,
            "xpts": [2.0] * 60,
            "p_haul": p,
            "actual_pts": y,
        }
    )
    gate = per_gw_losses(ledger, model_id="m", metric=metric)  # type: ignore[arg-type]
    got = _metrics(agg, "a", 3)[metric]["value"]
    assert got == pytest.approx(gate["loss"].item())


def test_haul_chance_is_read_from_the_predict_run(tmp_path: Path) -> None:
    """A line with ``p_haul`` is scored; one without the column is not."""
    _seed(tmp_path)
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0, p_haul=[0.3, 0.1])
    _write_predict(tmp_path, "B", "ep_next_v1", 5.0)
    targets = [
        PointTarget("shadow_dc", _SPECS["dc_layered_v3"].model_id, "S"),
        PointTarget("base", _SPECS["ep_next_v1"].model_id, "B"),
    ]
    scores, agg = line_point_eval(tmp_path, _KEY, _ops(), _SPECS, targets=targets)
    by_line = {k[0]: g for k, g in scores.sort("player_key").group_by("line")}
    assert by_line["shadow_dc"]["p_haul"].to_list() == [0.3, 0.1]
    assert by_line["base"]["p_haul"].to_list() == [None, None]
    # Neither player reached 10: Brier (.09 + .01) / 2.
    assert _metrics(agg, "shadow_dc", 1)["brier_haul"]["value"] == pytest.approx(0.05)
    assert not {"brier_haul", "log_haul"} & set(_metrics(agg, "base", 1))


def test_prior_run_without_p_haul_still_counts(tmp_path: Path) -> None:
    """Runs saved before ``p_haul`` keep their RMSE but add no haul score."""
    _seed(tmp_path)
    key = GWKey(_SEASON, 2)
    store = DataStore(tmp_path)
    rows = [{"player_key": 1, "fixture_id": 1, "team_key": 1, "pts": 11, "minutes": 90}]
    store.write(
        "player_fixture_outcomes", _outcomes(rows).with_columns(pl.lit(2).alias("gw"))
    )
    model_id = _SPECS["dc_layered_v3"].model_id
    old = _haul_scores("shadow_dc", 1, [None], [0], model_id).drop("p_haul")
    write_test_post_gw_run(
        tmp_path,
        run_id="old",
        season=_SEASON,
        gw=1,
        tables={pts.POINT_SCORES_FILE: old},
    )
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0, p_haul=[0.5, 0.1])
    path = run_dir(tmp_path, "S") / "predictions" / "player_fixture.parquet"
    pl.read_parquet(path).with_columns(pl.lit(2).alias("target_gw")).write_parquet(path)
    _, agg = line_point_eval(
        tmp_path,
        key,
        _ops(),
        _SPECS,
        targets=[PointTarget("shadow_dc", model_id, "S")],
    )
    std = _metrics(agg, "shadow_dc", None)
    assert std["rmse"]["n"] == 2
    assert std["log_haul"]["n"] == 1
    assert std["log_haul"]["value"] == pytest.approx(np.log(2.0))
    assert "log_haul" not in _metrics(agg, "shadow_dc", 1)


def test_haul_summary_compares_with_production() -> None:
    """Gains average the shared GWs: same model now, same number of players.

    One player a week, always a haul, so a week's log loss is -ln p and its
    Brier (1 - p)^2. ``new``: GW1 .2 vs .1 (better), GW2 .2 vs .3 (worse).
    Mean log-loss gain (ln 2 - ln 1.5) / 2 = .1438; Brier gain
    ((.81 - .64) + (.49 - .64)) / 2 = .01.
    """
    scores = pl.concat(
        [
            _haul_scores("prod", 1, [0.1], [10]),
            _haul_scores("prod", 2, [0.3], [10]),
            _haul_scores("new", 1, [0.2], [10], "n"),
            _haul_scores("new", 2, [0.2], [10], "n"),
            # GW1 was scored with an earlier model: only GW2 counts.
            _haul_scores("swapped", 1, [0.9], [10], "before"),
            _haul_scores("swapped", 2, [0.8], [10], "after"),
            # Two players against production's one: nothing to compare.
            _haul_scores("partial", 2, [0.5, 0.5], [10, 10]),
            # Publishes no chance at all: not listed.
            _haul_scores("silent", 2, [None], [10]),
        ]
    )
    agg = aggregate_point_scores(scores, season=_SEASON)
    assert haul_summary_lines(agg, primary="prod", gw=2) == [
        "- **prod**: 1.2040 (production)",
        "- **new**: 1.6094; gain over 2 GW: "
        "log loss +0.1438, Brier +0.01000, better in 1 of 2",
        "- **swapped**: 0.2231; gain over 1 GW: "
        "log loss +0.9808, Brier +0.45000, better in 1 of 1",
        "- **partial**: 0.6931 (no matching production score)",
    ]
    assert haul_summary_lines(agg, primary="prod", gw=3) == []
    assert haul_summary_lines(empty_point_agg(), primary="prod", gw=2) == []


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
    _write_predict(tmp_path, "P", "rolling_mean_v1", 5.0, p_haul=[0.2, 0.2])
    _write_predict(tmp_path, "B", "ep_next_v1", 3.0)
    _write_predict(tmp_path, "S", "dc_layered_v3", 4.0, p_haul=[0.1, 0.1])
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
    # No hauls: -ln .8 vs -ln .9, so the prediction-only line is better.
    summary = (out / "summary.md").read_text(encoding="utf-8")
    section = summary.split("## Big scores (chance of 10+ points)")[1]
    assert "- **primary**: 0.2231 (production)" in section
    assert "- **shadow_dc**: 0.1054; gain over 1 GW: log loss +0.1178" in section
    assert "**base**" not in section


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
    assert "## Big scores" not in (out / "summary.md").read_text(encoding="utf-8")
