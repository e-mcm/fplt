"""Golden tests: points-PMF scores and forecast aggregates against hand values.

Every expected number is worked out in the comments from a tiny input
(fail-loud plan, C1). The single-player PMF used throughout is::

    P(1) = .5    P(2) = .25    P(12) = .25          realised y = 2

    mean       = 1 * .5 + 2 * .25 + 12 * .25 = .5 + .5 + 3 = 4
    P(haul)    = P(>= 10) = .25
    P(blank)   = P(<= 2)  = .5 + .25 = .75
    CDF F(k)   = 0 (k <= 0), .5 (k = 1), .75 (k = 2..11), 1 (k >= 12)
    RPS        = sum_k (F(k) - [y <= k])^2
               = (.5 - 0)^2            (k = 1)
               + 10 * (.75 - 1)^2      (k = 2..11)
               = .25 + .625 = .875
    log score  = -ln P(2) = -ln .25
    MSE(mean)  = (4 - 2)^2 = 4
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.analysis.last_week import reliability_diagram
from fplt.backtest.forecast_scores import (
    aggregate_forecast_scores,
    compute_forecast_scores,
    fit_climatology,
    selection_conditional_bias,
)
from fplt.backtest.points_scores import (
    dense_pmf,
    discrete_rps,
    log_score_pmf,
    mse_mean_pmf,
    pmf_event_probs,
    randomised_pit,
    score_points_pmf,
)
from fplt.store.points_pmf import POINTS_PMF_MAX, POINTS_PMF_MIN
from fplt.types import GWKey
from fplt.utils.rng import seed_for

_WIDTH = POINTS_PMF_MAX - POINTS_PMF_MIN + 1
_SEASON = "2024-25"
_KEY = GWKey(_SEASON, 3)
_MODEL = "golden_model"


def _dense(cells: dict[int, float]) -> np.ndarray:
    dense = np.zeros(_WIDTH, dtype=np.float64)
    for points, prob in cells.items():
        dense[points - POINTS_PMF_MIN] = prob
    return dense


_PMF = _dense({1: 0.5, 2: 0.25, 12: 0.25})


class _FixedUniform:
    """Stand-in generator whose ``uniform()`` always returns ``v``."""

    def __init__(self, v: float) -> None:
        self.v = v

    def uniform(self) -> float:
        return self.v


# --- points_scores ----------------------------------------------------------


def test_discrete_rps_golden() -> None:
    """RPS = .875 for y = 2 (module docstring); outcomes clip into −5…30.

    y = 12: [12 <= k] is 0 for k < 12, so the gaps are .5^2 (k = 1) +
    10 * .75^2 (k = 2..11) = .25 + 5.625 = 5.875 (zero from k = 12 on).
    y = 40 clips to 30: the same 5.875 plus 18 * (1 - 0)^2 for k = 12..29
    = 23.875.
    """
    assert discrete_rps(_PMF, 2) == pytest.approx(0.875)
    assert discrete_rps(_PMF, 12) == pytest.approx(5.875)
    assert discrete_rps(_PMF, 40) == pytest.approx(23.875)


def test_log_and_mse_scores_golden() -> None:
    """log = -ln .25; MSE of the mean = (4 - 2)^2 = 4 and (4 - 12)^2 = 64."""
    assert log_score_pmf(_PMF, 2) == pytest.approx(-math.log(0.25))
    assert mse_mean_pmf(_PMF, 2) == pytest.approx(4.0)
    assert mse_mean_pmf(_PMF, 12) == pytest.approx(64.0)


def test_pmf_event_probs_golden() -> None:
    """P(haul) = .25, P(blank) = .75, mean = 4 (module docstring)."""
    got = pmf_event_probs(_PMF)
    assert got == pytest.approx({"p_haul": 0.25, "p_blank": 0.75, "mu_hat": 4.0})


def test_randomised_pit_golden() -> None:
    """u = F(y - 1) + V * p(y) with V fixed at .4.

    y = 2:  F(1) = .5,  p(2) = .25  -> .5 + .4 * .25 = .6
    y = 12: F(11) = .75, p(12) = .25 -> .75 + .4 * .25 = .85
    y = -9 clips to -5: F = 0, p(-5) = 0 -> 0
    """
    rng: Any = _FixedUniform(0.4)
    assert randomised_pit(_PMF, 2, rng) == pytest.approx(0.6)
    assert randomised_pit(_PMF, 12, rng) == pytest.approx(0.85)
    assert randomised_pit(_PMF, -9, rng) == pytest.approx(0.0)


def test_dense_pmf_merges_duplicates_and_renormalises() -> None:
    """Bins [1, 2, 1, 12], weights 1 each -> P(1) = 2/4, P(2) = P(12) = 1/4."""
    got = dense_pmf(
        np.array([1, 2, 1, 12], dtype=np.int64),
        np.array([1.0, 1.0, 1.0, 1.0]),
    )
    assert got.tolist() == pytest.approx(_PMF.tolist())


def test_dense_pmf_folds_tail_mass_into_edge_bins() -> None:
    """Mass past the grid folds into the ``30+`` / ``-5 or less`` edge bins.

    Bins [10, 40], weights .5 each -> P(10) = .5, P(30+) = .5, mean 20.
    Dropping the 40 and renormalising gave P(10) = 1 and mean 10.
    Bins [-8, 0], weights .25 / .75 -> P(-5 or less) = .25, P(0) = .75.
    """
    hi = dense_pmf(np.array([10, 40], dtype=np.int64), np.array([0.5, 0.5]))
    assert hi[10 - POINTS_PMF_MIN] == pytest.approx(0.5)
    assert hi[-1] == pytest.approx(0.5)
    assert pmf_event_probs(hi)["mu_hat"] == pytest.approx(20.0)
    lo = dense_pmf(np.array([-8, 0], dtype=np.int64), np.array([0.25, 0.75]))
    assert lo[0] == pytest.approx(0.25)
    assert lo[0 - POINTS_PMF_MIN] == pytest.approx(0.75)


@given(
    st.lists(
        st.tuples(
            st.integers(POINTS_PMF_MIN - 20, POINTS_PMF_MAX + 30),
            st.floats(0.0, 1.0, allow_nan=False),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_dense_pmf_conserves_mass_property(pairs: list[tuple[int, float]]) -> None:
    """No mass is lost: the dense PMF is the clipped input PMF, renormalised."""
    bins = np.array([b for b, _ in pairs], dtype=np.int64)
    probs = np.array([p for _, p in pairs], dtype=np.float64)
    got = dense_pmf(bins, probs)
    total = float(probs.sum())
    if total == 0.0:
        assert got.sum() == 0.0
        return
    assert got.sum() == pytest.approx(1.0)
    assert got[-1] == pytest.approx(float(probs[bins >= POINTS_PMF_MAX].sum()) / total)
    assert got[0] == pytest.approx(float(probs[bins <= POINTS_PMF_MIN].sum()) / total)
    # Metamorphic: clipping bins first gives the same PMF.
    clipped = np.clip(bins, POINTS_PMF_MIN, POINTS_PMF_MAX)
    assert got.tolist() == pytest.approx(dense_pmf(clipped, probs).tolist())


def _long_pmf(player_key: int, fixture_id: int, dense: np.ndarray) -> pl.DataFrame:
    bins = np.arange(POINTS_PMF_MIN, POINTS_PMF_MAX + 1)
    mask = dense > 0
    n = int(mask.sum())
    return pl.DataFrame(
        {
            "player_key": [player_key] * n,
            "fixture_id": [fixture_id] * n,
            "points_bin": bins[mask].tolist(),
            "probability": dense[mask].tolist(),
            "target_season": [_SEASON] * n,
            "target_gw": [_KEY.gw] * n,
        }
    )


def test_score_points_pmf_golden() -> None:
    """One player–fixture: RPS .875, log -ln .25, MSE 4 (module docstring)."""
    outcomes = pl.DataFrame({"player_key": [7], "fixture_id": [70], "pts": [2]})
    scored = score_points_pmf(_long_pmf(7, 70, _PMF), outcomes)
    row = scored.row(0, named=True)
    assert (row["player_key"], row["fixture_id"]) == (7, 70)
    assert row["rps"] == pytest.approx(0.875)
    assert row["log_score"] == pytest.approx(-math.log(0.25))
    assert row["mse_mean"] == pytest.approx(4.0)


# --- forecast_scores.compute_forecast_scores --------------------------------


def test_compute_forecast_scores_golden() -> None:
    """One scored row built from the module-docstring PMF.

    No predictions row, so event probabilities fall back: p_played = p_ge60 =
    .5, p_goal = p_assist = p_cs = 0, p_haul = P(>= 10) = .25, p_blank = .75,
    mu_hat = PMF mean 4. p_ge60 = .5 -> minutes bucket "1-59".

    Climatology for (MID, mid, 1-59) is a point mass at 0, so its CDF is 1 for
    k >= 0 while [y = 2 <= k] is 0 at k = 0, 1 -> rps_clim = 1 + 1 = 2.

    Outcomes: 90 minutes, 0 goals, 1 assist, 0 clean sheets, 2 pts ->
    y_played 1, y_ge60 1, y_goal 0, y_assist 1, y_cs 0, y_haul 0, y_blank 1.
    PIT: u = F(1) + V * p(2) = .5 + .25 * V, V the first uniform of the
    ``seed_for(model, key, fixture)`` stream.
    """
    outcomes = pl.DataFrame(
        {
            "season": [_SEASON],
            "gw": [_KEY.gw],
            "player_key": [7],
            "fixture_id": [70],
            "pts": [2],
            "minutes": [90],
            "goals": [0],
            "assists": [1],
            "clean_sheets": [0],
            "position": ["MID"],
            "price_band": ["mid"],
        }
    )
    climatology = pl.DataFrame(
        {
            "position": ["MID"],
            "price_band": ["mid"],
            "minutes_bucket": ["1-59"],
            "points_bin": [0],
            "probability": [1.0],
        }
    )
    scores = compute_forecast_scores(
        model_id=_MODEL,
        key=_KEY,
        points_pmf=_long_pmf(7, 70, _PMF),
        predictions=pl.DataFrame(),
        outcomes=outcomes,
        selected_by_line={"primary": {7}, "alt": {8}},
        climatology=climatology,
    )
    row = scores.row(0, named=True)
    v = float(seed_for(_MODEL, _KEY, 70).uniform())
    expected: dict[str, object] = {
        "y": 2,
        "mu_hat": 4.0,
        "rps": 0.875,
        "log_score": -math.log(0.25),
        "rps_clim": 2.0,
        "pit_u": 0.5 + 0.25 * v,
        "p_played": 0.5,
        "p_ge60": 0.5,
        "p_goal": 0.0,
        "p_assist": 0.0,
        "p_cs": 0.0,
        "p_haul": 0.25,
        "p_blank": 0.75,
        "minutes_bucket": "1-59",
        "y_played": 1,
        "y_ge60": 1,
        "y_goal": 0,
        "y_assist": 1,
        "y_cs": 0,
        "y_haul": 0,
        "y_blank": 1,
        "selected_lines": "primary",
    }
    for name, value in expected.items():
        if isinstance(value, float):
            assert row[name] == pytest.approx(value), name
        else:
            assert row[name] == value, name


def test_fit_climatology_golden() -> None:
    """Four MID/mid/60+ rows with pts [0, 2, 2, 40] -> P(0) = 1/4, P(2) = 2/4.

    40 clips to the top bin 30 -> P(30) = 1/4.
    """
    history = pl.DataFrame(
        {
            "position": ["MID"] * 4,
            "price_band": ["mid"] * 4,
            "minutes_bucket": ["60+"] * 4,
            "pts": [0, 2, 2, 40],
        }
    )
    got = fit_climatology(history).sort("points_bin")
    assert got["points_bin"].to_list() == [0, 2, 30]
    assert got["probability"].to_list() == pytest.approx([0.25, 0.5, 0.25])


# --- forecast_scores.aggregate_forecast_scores ------------------------------


def _score_row(gw: int, key: int, **values: object) -> dict[str, object]:
    row: dict[str, object] = {
        "model_id": _MODEL,
        "season": _SEASON,
        "gw": gw,
        "player_key": key,
        "fixture_id": 100 * gw + key,
        "position": "MID",
        "price_band": "mid",
        "minutes_bucket": "60+",
        "p_ge60": 0.5,
        "p_goal": 0.5,
        "p_assist": 0.5,
        "p_cs": 0.5,
        "p_haul": 0.5,
        "p_blank": 0.5,
        "y_ge60": 1,
        "y_goal": 0,
        "y_assist": 0,
        "y_cs": 0,
        "y_haul": 0,
        "y_blank": 0,
        "selected_lines": "",
        "schema_version": 1,
    }
    row.update(values)
    return row


def _agg_scores() -> pl.DataFrame:
    """Three rows over two GWs (all MID).

    ======  ====  ==  ===  =========  ====  ========  ========  =====
    GW/key   rps  mu   y   log_score  pit   rps_clim  p_played  sel
    ======  ====  ==  ===  =========  ====  ========  ========  =====
    1 / A    .2    3   1    1.0       .5    .4        .8 (y=1)  primary
    1 / B    .4    1   2    2.0       .95   .4        .5 (y=0)
    2 / C    .9    2   2    3.0       .05   1.8       .9 (y=1)
    ======  ====  ==  ===  =========  ====  ========  ========  =====
    """
    rows = [
        _score_row(
            1, 1, rps=0.2, mu_hat=3.0, y=1, log_score=1.0, pit_u=0.5,
            rps_clim=0.4, p_played=0.8, y_played=1, selected_lines="primary",
        ),
        _score_row(
            1, 2, rps=0.4, mu_hat=1.0, y=2, log_score=2.0, pit_u=0.95,
            rps_clim=0.4, p_played=0.5, y_played=0,
        ),
        _score_row(
            2, 3, rps=0.9, mu_hat=2.0, y=2, log_score=3.0, pit_u=0.05,
            rps_clim=1.8, p_played=0.9, y_played=1,
        ),
    ]  # fmt: skip
    return pl.DataFrame(rows)


def test_aggregate_forecast_scores_golden() -> None:
    """Season-to-date values are means of per-GW means, worked by hand.

    * mean_rps: GW1 (.2 + .4) / 2 = .3, GW2 .9 -> (.3 + .9) / 2 = .6
      (a pooled row mean would give .5).
    * mean_log_score: GW1 1.5, GW2 3.0 -> 2.25.
    * mse_mean: GW1 ((3-1)^2 + (1-2)^2) / 2 = 2.5, GW2 0 -> 1.25.
    * rps_skill_clim: GW1 1 - .6 / .8 = .25, GW2 1 - .9 / 1.8 = .5 -> .375.
    * pit_coverage_50 ([.25, .75]): GW1 .5 in, .95 out -> .5; GW2 .05 out
      -> 0; mean .25. pit_coverage_80 ([.1, .9]): same -> .25.
      pit_coverage_90 ([.05, .95], inclusive): all in -> 1.
    * brier_played: GW1 ((.8-1)^2 + (.5-0)^2) / 2 = (.04 + .25) / 2 = .145,
      GW2 (.9-1)^2 = .01 -> (.145 + .01) / 2 = .0775.
    * brier_ge60: every row (.5 - 1)^2 = .25.
    * spearman_within_pos: GW1 mu [3, 1] vs y [1, 2] -> rho = -1; GW2 has one
      MID row (skipped) -> -1.
    * top5_hit_rate: GW1 top-5 of 2 rows is both -> mean y 1.5; GW2 skipped.
    * mz: y = a + b mu on (3, 1), (1, 2), (2, 2): mu mean 2, y mean 5/3,
      Sxy = (1)(-2/3) + (-1)(1/3) + 0 = -1, Sxx = 2 -> b = -.5,
      a = 5/3 + .5 * 2 = 8/3.
    * selection_bias (line primary): only A selected, mu - y = 2 -> 2.
      selection_bias_delta: GW1 2 - mean(2, -1) = 2 - .5 = 1.5.
    * pit_hist: u = .5, .95, .05 -> bins 0.5-0.6, 0.9-1.0, 0.0-0.1 each 1/3.
    """
    agg = aggregate_forecast_scores(_agg_scores(), bootstrap_reps=50, bootstrap_seed=0)

    def value(metric: str, slice_name: str = "all") -> float:
        hit = agg.filter((pl.col("metric") == metric) & (pl.col("slice") == slice_name))
        assert hit.height == 1, (metric, slice_name)
        return float(hit["value"][0])

    expected = {
        "mean_rps": 0.6,
        "mean_log_score": 2.25,
        "mse_mean": 1.25,
        "rps_skill_clim": 0.375,
        "pit_coverage_50": 0.25,
        "pit_coverage_80": 0.25,
        "pit_coverage_90": 1.0,
        "brier_played": 0.0775,
        "brier_ge60": 0.25,
        "spearman_within_pos": -1.0,
        "top5_hit_rate": 1.5,
        "mz_intercept": 8.0 / 3.0,
        "mz_slope": -0.5,
    }
    for metric, want in expected.items():
        assert value(metric) == pytest.approx(want), metric
        # Single position: the MID slice equals "all".
        assert value(metric, "position=MID") == pytest.approx(want), metric
    assert value("selection_bias", "line=primary") == pytest.approx(2.0)
    assert value("selection_bias_delta", "line=primary") == pytest.approx(1.5)
    hist = {
        str(r["slice"]): float(r["value"])
        for r in agg.filter(pl.col("metric") == "pit_hist").iter_rows(named=True)
    }
    assert sum(hist.values()) == pytest.approx(1.0)
    for label in ("bin=0.0-0.1", "bin=0.5-0.6", "bin=0.9-1.0"):
        assert hist[label] == pytest.approx(1.0 / 3.0), label


def test_reliability_diagram_golden() -> None:
    """Two equal-width bins on p_played; the top bin includes p = 1.

    p = [.3, .4, .8, 1.0], y = [0, 1, 1, 1]:
    * bin 0.0-0.5: p .3, .4 -> mean_pred .35, observed (0 + 1) / 2 = .5.
    * bin 0.5-1.0: p .8, 1.0 -> mean_pred .9, observed 1.
    """
    scores = pl.DataFrame({"p_played": [0.3, 0.4, 0.8, 1.0], "y_played": [0, 1, 1, 1]})
    rel = reliability_diagram(scores, n_bins=2)
    got = {
        str(r["pred_bin"]): (r["mean_pred"], r["observed"], r["n"])
        for r in rel.iter_rows(named=True)
    }
    assert set(rel["event"].to_list()) == {"played"}
    assert got == {
        "0.0-0.5": pytest.approx((0.35, 0.5, 2)),
        "0.5-1.0": pytest.approx((0.9, 1.0, 2)),
    }


def test_selection_conditional_bias_golden() -> None:
    """Bias of selected rows and its gap to all rows (the three rows above).

    mu - y = [3 - 1, 1 - 2, 2 - 2] = [2, -1, 0]; overall mean = 1/3.
    Only row A carries ``primary`` -> selected mean 2, delta 2 - 1/3 = 5/3.
    Line ``alt`` selects nothing -> (0, 0 - 1/3).
    """
    scores = _agg_scores()
    assert selection_conditional_bias(scores) == pytest.approx((2.0, 5.0 / 3.0))
    assert selection_conditional_bias(scores, line="alt") == pytest.approx(
        (0.0, -1.0 / 3.0)
    )
