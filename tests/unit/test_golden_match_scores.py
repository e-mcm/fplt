"""Golden tests: match-outcome and scoreline scorers against hand-worked values.

Every match-outcome scorer is checked on a home win, a draw and an away win
(fail-loud plan, C1). #602 shipped because the components scorer treated every
match as an away win, so CS Brier collapsed to ``p_CS^2``; the per-result
values below would have caught it.

One scoreline joint is used throughout::

    P(1-0) = .4   P(2-1) = .2   P(0-0) = .2   P(1-1) = .1   P(0-1) = .1

    P(home win) = .4 + .2 = .6     P(draw) = .2 + .1 = .3     P(away win) = .1
    P(home CS) = P(away scores 0) = P(1-0) + P(0-0) = .6
    P(away CS) = P(home scores 0) = P(0-0) + P(0-1) = .3
    home goals marginal: P(0) = .3, P(1) = .5, P(2) = .2
    away goals marginal: P(0) = .6, P(1) = .4
    total goals: P(0) = .2, P(1) = .5, P(2) = .1, P(3) = .2
      -> CDF .2, .7, .8, 1.0, 1.0, ...

Results: fixture 1 finishes 1-0 (home win), fixture 2 1-1 (draw), fixture 3
0-1 (away win).
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import polars as pl
import pytest

from fplt.backtest.component_eval import score_joint_metrics, scoreline_fixture_metrics
from fplt.backtest.components import ranked_probability_score
from fplt.models.distributions import MAX_GOALS, ScorelineDist
from fplt.types import GWKey

_G = MAX_GOALS + 1
_CELLS = {(1, 0): 0.4, (2, 1): 0.2, (0, 0): 0.2, (1, 1): 0.1, (0, 1): 0.1}
_FIXTURES = (1, 2, 3)
_RESULTS = {1: (1, 0), 2: (1, 1), 3: (0, 1)}

# Hand-worked expected values per fixture (home win, draw, away win).
#
# RPS (order home, draw, away; forecast CDF = (.6, .9)):
#   home win  observed CDF (1, 1): ((.6 - 1)^2 + (.9 - 1)^2) / 2 = (.16 + .01) / 2
#   draw      observed CDF (0, 1): ((.6 - 0)^2 + (.9 - 1)^2) / 2 = (.36 + .01) / 2
#   away win  observed CDF (0, 0): ((.6 - 0)^2 + (.9 - 0)^2) / 2 = (.36 + .81) / 2
# 1X2 log-loss: -ln P(realised outcome) = -ln .6, -ln .3, -ln .1.
# CS Brier home = (P(home CS) - [away scored 0])^2 with P = .6:
#   1-0 -> (.6 - 1)^2 = .16;  1-1 -> (.6 - 0)^2 = .36;  0-1 -> .36
# CS Brier away = (P(away CS) - [home scored 0])^2 with P = .3:
#   1-0 -> (.3 - 0)^2 = .09;  1-1 -> .09;  0-1 -> (.3 - 1)^2 = .49
# Scoreline log-loss: -ln P(exact score) = -ln .4, -ln .1, -ln .1.
# Goals log-loss home: -ln P(h) = -ln .5 (h=1), -ln .5 (h=1), -ln .3 (h=0).
# Goals log-loss away: -ln P(a) = -ln .6 (a=0), -ln .4 (a=1), -ln .4 (a=1).
# Total-goals RPS = sum_k (CDF(k) - [total <= k])^2:
#   total 1: (.2-0)^2 + (.7-1)^2 + (.8-1)^2 = .04 + .09 + .04 = .17
#   total 2: (.2-0)^2 + (.7-0)^2 + (.8-1)^2 = .04 + .49 + .04 = .57
#   total 1: .17
EXPECTED: dict[str, list[float]] = {
    "rps": [0.17 / 2, 0.37 / 2, 1.17 / 2],
    "logloss": [-math.log(0.6), -math.log(0.3), -math.log(0.1)],
    "brier_cs_home": [0.16, 0.36, 0.36],
    "brier_cs_away": [0.09, 0.09, 0.49],
    "scoreline_logloss": [-math.log(0.4), -math.log(0.1), -math.log(0.1)],
    "goals_logloss_home": [-math.log(0.5), -math.log(0.5), -math.log(0.3)],
    "goals_logloss_away": [-math.log(0.6), -math.log(0.4), -math.log(0.4)],
    "total_goals_rps": [0.17, 0.57, 0.17],
}


def _dist(fixture_ids: tuple[int, ...] = _FIXTURES) -> ScorelineDist:
    pmf = np.zeros((len(fixture_ids), _G, _G))
    for (h, a), p in _CELLS.items():
        pmf[:, h, a] = p
    return ScorelineDist(np.asarray(fixture_ids), pmf)


def test_ranked_probability_score_home_draw_away() -> None:
    """Forecast (.6, .3, .1) scored on a home win, a draw and an away win."""
    p_home = np.full(3, 0.6)
    p_draw = np.full(3, 0.3)
    p_away = np.full(3, 0.1)
    home = np.array([1.0, 1.0, 0.0])
    away = np.array([0.0, 1.0, 1.0])
    got = ranked_probability_score(p_home, p_draw, p_away, home, away)
    assert got.tolist() == pytest.approx(EXPECTED["rps"])  # .085, .185, .585


def test_score_joint_metrics_home_draw_away() -> None:
    """Joint-based scores for 1-0, 1-1 and 0-1 against the shared joint."""
    home = np.array([float(_RESULTS[f][0]) for f in _FIXTURES])
    away = np.array([float(_RESULTS[f][1]) for f in _FIXTURES])
    out = score_joint_metrics(_dist(), [0, 1, 2], home, away)
    for name in (
        "scoreline_logloss",
        "goals_logloss_home",
        "goals_logloss_away",
        "total_goals_rps",
    ):
        assert out[name].tolist() == pytest.approx(EXPECTED[name]), name


class _StubScoreModel:
    """Minimal fitted score component returning the shared joint."""

    def __init__(self) -> None:
        self.spec = SimpleNamespace(model_id="stub_score")

    def predict(self, view: object, fixtures: pl.DataFrame) -> ScorelineDist:
        del view
        ids = tuple(int(f) for f in fixtures["fixture_id"].to_list())
        return _dist(ids)


def _view(as_of: GWKey) -> Any:
    fixtures = pl.DataFrame(
        {
            "season": [as_of.season] * 3,
            "gw": [as_of.gw] * 3,
            "fixture_id": list(_FIXTURES),
            "team_h_key": [11, 12, 13],
            "team_a_key": [21, 22, 23],
        }
    )

    def latest(table: str, *, by: list[str]) -> pl.LazyFrame:
        assert table == "fixtures"
        del by
        return fixtures.lazy()

    return SimpleNamespace(as_of=as_of, latest=latest)


def _store(as_of: GWKey) -> Any:
    ts = datetime(2024, 9, 1, tzinfo=UTC)
    finished = pl.DataFrame(
        {
            "season": [as_of.season] * 3,
            "gw": [as_of.gw] * 3,
            "fixture_id": list(_FIXTURES),
            "finished": [True] * 3,
            "team_h_score": [_RESULTS[f][0] for f in _FIXTURES],
            "team_a_score": [_RESULTS[f][1] for f in _FIXTURES],
            "available_at": [ts] * 3,
        }
    )
    return SimpleNamespace(read=lambda name: finished)


def test_scoreline_fixture_metrics_home_draw_away() -> None:
    """Every per-fixture metric matches the hand-worked table above."""
    as_of = GWKey("2024-25", 5)
    scored = scoreline_fixture_metrics(
        _StubScoreModel(), cast(Any, _view(as_of)), as_of, cast(Any, _store(as_of))
    )
    assert scored is not None
    scored = scored.sort("fixture_id")
    assert scored["fixture_id"].to_list() == list(_FIXTURES)
    for name, expected in EXPECTED.items():
        assert scored[name].to_list() == pytest.approx(expected), name
