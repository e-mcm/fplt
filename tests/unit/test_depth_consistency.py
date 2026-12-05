"""Report depth columns agree with the simulator (xMins, goal / assist share)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.models.components.minutes.isotonic import played_and_long, rescale_minutes
from fplt.models.distributions import MINUTE_BINS, MinutesDist
from fplt.optimise.explain import (
    _format_depth_table,
    effective_shares,
    final_minutes_probs,
    projected_xmins,
)
from fplt.schemas.explain import PLAYER_DEPTH_COLUMNS


def _dist(rows: list[list[float]], keys: list[int]) -> MinutesDist:
    frame = pl.DataFrame({"player_key": keys, "fixture_id": [131] * len(keys)})
    return MinutesDist(frame, MINUTE_BINS, np.asarray(rows, dtype=np.float64))


# McGinn GW14 (v2): component P(play) 0.877, P(60) 0.675, xMins ≈ 62.
_MCGINN = [0.123, 0.08, 0.06, 0.062, 0.1, 0.2, 0.375]


def test_projected_xmins_matches_final_probabilities() -> None:
    """Regression: xMins came from the pre-projection PMF (62 vs P(60) 0.96)."""
    dist = _dist([_MCGINN], [122806])
    played, long = played_and_long(dist)
    assert float(played[0]) == pytest.approx(0.877)
    assert float(long[0]) == pytest.approx(0.675)
    raw = float(dist.expected_minutes()["xmins"][0])
    final = pl.DataFrame(
        {
            "player_key": [122806],
            "fixture_id": [131],
            "p_played": [0.986],
            "p_60": [0.961],
        }
    )
    out = float(projected_xmins(dist, final)["xmins"][0])
    want = rescale_minutes(dist, np.array([0.986]), np.array([0.961]))
    assert out == pytest.approx(float(want.expected_minutes()["xmins"][0]))
    # A P(60) of 0.96 needs at least 0.96 · 60 minutes on average.
    assert out >= 0.961 * 60
    assert out - raw > 10


def test_projected_xmins_keeps_rows_without_final() -> None:
    dist = _dist([_MCGINN, [0.0, 0, 0, 0, 0, 0, 1.0]], [1, 2])
    final = pl.DataFrame(
        {"player_key": [2], "fixture_id": [131], "p_played": [0.5], "p_60": [0.5]}
    )
    out = projected_xmins(dist, final).sort("player_key")
    raw = dist.expected_minutes().sort("player_key")
    assert float(out["xmins"][0]) == pytest.approx(float(raw["xmins"][0]))
    assert float(out["xmins"][1]) == pytest.approx(45.0)
    assert projected_xmins(dist, None).to_dicts() == dist.expected_minutes().to_dicts()
    empty = MinutesDist(
        pl.DataFrame(schema={"player_key": pl.Int64, "fixture_id": pl.Int64}),
        MINUTE_BINS,
        np.zeros((0, len(MINUTE_BINS))),
    )
    assert projected_xmins(empty, final).is_empty()


def test_projected_xmins_keeps_hard_zero() -> None:
    """A suspended player (P(play) exactly 0) stays at 0 whatever the sim says."""
    dist = _dist([[1.0, 0, 0, 0, 0, 0, 0]], [7])
    final = pl.DataFrame(
        {"player_key": [7], "fixture_id": [131], "p_played": [0.3], "p_60": [0.1]}
    )
    assert float(projected_xmins(dist, final)["xmins"][0]) == 0.0


def _weights(rows: list[tuple[int, int, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [r[0] for r in rows],
            "fixture_id": [131] * len(rows),
            "team_key": [r[1] for r in rows],
            "goal_weight": [r[2] for r in rows],
            "assist_weight": [r[3] for r in rows],
        }
    )


def test_effective_shares_renormalise_over_players_on_pitch() -> None:
    """Regression: raw squad weights (Σ=1 over 37 players) understated starters.

    Two fringe players hold half the squad weight but never play, so the
    starter's share of the team's goals is far above the raw weight.
    """
    weights = _weights(
        [
            (1, 7, 0.2, 0.1),  # starter
            (2, 7, 0.3, 0.4),  # starter
            (3, 7, 0.25, 0.25),  # fringe, 0 minutes
            (4, 7, 0.25, 0.25),  # fringe, 0 minutes
            (5, 3, 1.0, 1.0),  # other team
        ]
    )
    xmins = pl.DataFrame(
        {
            "player_key": [1, 2, 3, 4, 5],
            "fixture_id": [131] * 5,
            "xmins": [90.0, 45.0, 0.0, 0.0, 90.0],
        }
    )
    out = {r["player_key"]: r for r in effective_shares(xmins, weights).to_dicts()}
    assert out[1]["goal_share"] == pytest.approx(18 / (18 + 13.5))
    assert out[2]["goal_share"] == pytest.approx(13.5 / (18 + 13.5))
    assert out[1]["assist_share"] == pytest.approx(9 / (9 + 18))
    assert out[3]["goal_share"] == 0.0
    assert out[5]["goal_share"] == pytest.approx(1.0)
    assert out[1]["goal_share"] > 0.2


def test_effective_shares_null_when_team_never_plays() -> None:
    weights = _weights([(1, 7, 0.5, 0.0), (2, 7, 0.5, 0.0)])
    xmins = pl.DataFrame(
        {"player_key": [1, 2], "fixture_id": [131, 131], "xmins": [0.0, 30.0]}
    )
    out = effective_shares(xmins, weights).sort("player_key")
    assert out["goal_share"].to_list() == pytest.approx([0.0, 1.0])
    assert out["assist_share"].to_list() == [None, None]


@given(
    rows=st.lists(
        st.tuples(
            st.floats(min_value=0.0, max_value=1.0),
            st.floats(min_value=0.0, max_value=90.0),
        ),
        min_size=1,
        max_size=12,
    )
)
def test_effective_shares_sum_to_one(rows: list[tuple[float, float]]) -> None:
    """Shares are a distribution over the team whenever any rate is positive."""
    n = len(rows)
    weights = _weights([(i, 7, w, w) for i, (w, _) in enumerate(rows)])
    xmins = pl.DataFrame(
        {
            "player_key": list(range(n)),
            "fixture_id": [131] * n,
            "xmins": [m for _, m in rows],
        }
    )
    out = effective_shares(xmins, weights)
    total = sum(w * m for w, m in rows)
    if total > 0:
        assert float(out["goal_share"].sum()) == pytest.approx(1.0)
        assert out["goal_share"].min() >= 0.0
    else:
        assert out["goal_share"].null_count() == n


def test_final_minutes_probs_branches() -> None:
    assert final_minutes_probs(None, 14) is None
    assert final_minutes_probs(pl.DataFrame({"player_key": [1]}), 14) is None
    preds = pl.DataFrame(
        {
            "player_key": [1, 2, 3],
            "fixture_id": [131, 131, 140],
            "target_gw": [14, 14, 15],
            "p_played": [0.9, None, 0.8],
            "p_60": [0.8, 0.5, 0.7],
            "xpts": [5.0, 1.0, 4.0],
        }
    )
    out = final_minutes_probs(preds, 14)
    assert out is not None
    assert out.to_dicts() == [
        {"player_key": 1, "fixture_id": 131, "p_played": 0.9, "p_60": 0.8}
    ]
    assert final_minutes_probs(preds, 20) is None


def test_depth_table_header_names_shares() -> None:
    depth = pl.DataFrame(
        {
            "player_key": [1],
            "target_gw": [14],
            "fixture_id": [131],
            "is_home": [True],
            "team_key": [7],
            "opponent_team_key": [31],
            "team_eg": [2.64],
            "opp_eg": [0.9],
            "goal_share": [0.21],
            "assist_share": [0.18],
            "xmins": [84.0],
        },
        schema=PLAYER_DEPTH_COLUMNS,
    )
    text = _format_depth_table(depth, {1: "McGinn"})
    assert "Goal share | Assist share | xMins" in text
    assert "goal_w" not in text
    assert "| McGinn | 14 | 131 | H |" in text
