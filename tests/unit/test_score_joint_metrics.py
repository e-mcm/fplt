"""Hand-computed and property tests for the scoreline joint metrics."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.backtest.component_eval import SCORE_JOINT_METRICS, score_joint_metrics
from fplt.models.distributions import MAX_GOALS, ScorelineDist

_G = MAX_GOALS + 1


def _dist(cells: dict[tuple[int, int], float]) -> ScorelineDist:
    pmf = np.zeros((1, _G, _G))
    for (h, a), p in cells.items():
        pmf[0, h, a] = p
    return ScorelineDist(np.array([7]), pmf)


def _score(dist: ScorelineDist, h: float, a: float) -> dict[str, float]:
    out = score_joint_metrics(dist, [0], np.array([float(h)]), np.array([float(a)]))
    return {k: float(v[0]) for k, v in out.items()}


def test_hand_computed_values() -> None:
    # 0-0: .4, 1-0: .3, 1-1: .2, 0-2: .1
    dist = _dist({(0, 0): 0.4, (1, 0): 0.3, (1, 1): 0.2, (0, 2): 0.1})
    got = _score(dist, 1, 0)
    assert got["scoreline_logloss"] == math.log(1 / 0.3) or math.isclose(
        got["scoreline_logloss"], -math.log(0.3)
    )
    # home marginal: P(h=1)=.5 ; away marginal: P(a=0)=.7
    assert math.isclose(got["goals_logloss_home"], -math.log(0.5))
    assert math.isclose(got["goals_logloss_away"], -math.log(0.7))
    # total: P(0)=.4, P(1)=.3, P(2)=.2+.1=.3 ; realised total 1.
    # CDF pred 0:.4, 1:.7, >=2:1 ; observed 0,1,1... -> (.4)^2 + (.3)^2 + 0
    assert math.isclose(got["total_goals_rps"], 0.16 + 0.09)


def test_score_beyond_grid_is_floored_and_finite() -> None:
    dist = _dist({(0, 0): 1.0})
    got = _score(dist, MAX_GOALS + 3, 0)
    assert math.isclose(got["scoreline_logloss"], -math.log(1e-12))
    assert math.isclose(got["goals_logloss_home"], -math.log(1e-12))
    assert math.isclose(got["goals_logloss_away"], 0.0, abs_tol=1e-12)
    assert math.isfinite(got["total_goals_rps"])
    got = _score(dist, 0, MAX_GOALS + 3)
    assert math.isclose(got["goals_logloss_away"], -math.log(1e-12))


def test_nan_score_is_floored() -> None:
    dist = _dist({(0, 0): 1.0})
    got = _score(dist, 0, math.nan)
    assert math.isclose(got["scoreline_logloss"], -math.log(1e-12))
    assert math.isfinite(got["total_goals_rps"])


def test_empty_input_returns_empty_columns() -> None:
    dist = _dist({(0, 0): 1.0})
    out = score_joint_metrics(dist, [], np.array([]), np.array([]))
    assert set(out) == set(SCORE_JOINT_METRICS)
    assert all(v.shape == (0,) for v in out.values())


@settings(max_examples=50)
@given(
    weights=st.lists(st.floats(0.001, 1.0), min_size=9, max_size=9),
    h=st.integers(0, MAX_GOALS + 5),
    a=st.integers(0, MAX_GOALS + 5),
)
def test_metrics_finite_non_negative(weights: list[float], h: int, a: int) -> None:
    cells = {(i // 3, i % 3): w for i, w in enumerate(weights)}
    got = _score(_dist(cells), h, a)
    assert set(got) == set(SCORE_JOINT_METRICS)
    for value in got.values():
        assert math.isfinite(value)
        assert value >= 0.0
