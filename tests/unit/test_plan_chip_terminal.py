"""Terminal value for chips left unused at the end of the planner horizon."""

from __future__ import annotations

import math

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.highs_options import HighsSolveOptions
from fplt.optimise.plan import (
    GameweekPlan,
    _chip_terminal_costs,  # pyright: ignore[reportPrivateUsage]
    plan_squad,
)
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipGrant, ChipRules

_EXACT = HighsSolveOptions(mip_rel_gap=0.0)
_TC_FIRST = ChipGrant(name="3xc", window="first")
_TC_SECOND = ChipGrant(name="3xc", window="second")
_BB_FIRST = ChipGrant(name="bboost", window="first")
_BEST_XPTS = 7.0  # club-6 DEF in ``_pool``: the Triple Captain gain per step.


def test_none_and_zero_values_leave_the_solve_unchanged() -> None:
    zeros = {grant: 0.0 for grant in ChipRules.for_season("2025-26").grants}
    assert _chip_terminal_costs(None, None, None, (1.0,)) == {}
    assert _chip_terminal_costs(zeros, None, None, (1.0,)) == {}
    base = _solve(gameweeks=[5, 6], decay=0.9, triple=1)
    for values in (None, zeros):
        other = _solve(gameweeks=[5, 6], decay=0.9, triple=1, terminal=values)
        assert other.chips == base.chips
        assert other.points == base.points
        assert other.picks.equals(base.picks)


def test_chip_is_held_when_its_value_beats_every_in_horizon_gain() -> None:
    off = _solve(gameweeks=[5, 6], decay=1.0)
    held = _solve(gameweeks=[5, 6], decay=1.0, triple=1, terminal={_TC_FIRST: 10.0})
    assert held.chips == (None, None)
    assert held.points == pytest.approx(off.points)


@pytest.mark.parametrize(
    ("scale", "value", "chips"),
    [
        # Flat gains: the step-0 play (weight 1) beats w_end * V = 0.81 * 8.
        ((1.0, 1.0, 1.0), 8.0, ("3xc", None, None)),
        # 0.81 * 9 = 7.29 > 7: holding beats the best weighted play.
        ((1.0, 1.0, 1.0), 9.0, (None, None, None)),
        # Step-2 gain 14 * 0.81 = 11.34 > 7 and > 0.81 * 10 = 8.1.
        ((1.0, 1.0, 2.0), 10.0, (None, None, "3xc")),
        # 0.81 * 15 = 12.15 > 11.34: held.
        ((1.0, 1.0, 2.0), 15.0, (None, None, None)),
    ],
)
def test_chip_is_played_at_the_best_weighted_step_only_when_it_beats_holding(
    scale: tuple[float, float, float],
    value: float,
    chips: tuple[str | None, ...],
) -> None:
    plan = _solve(
        gameweeks=[5, 6, 7],
        decay=0.9,
        triple=1,
        terminal={_TC_FIRST: value},
        scale=scale,
    )
    off = _solve(gameweeks=[5, 6, 7], decay=0.9, scale=scale)
    assert plan.chips == chips
    # ``points`` is the plan's expected points: the chip's weighted gain when
    # played, never the terminal value (w_end * V) of a held chip.
    gain = 0.0
    if "3xc" in chips:
        step = chips.index("3xc")
        gain = 0.9**step * _BEST_XPTS * scale[step]
    assert plan.points == pytest.approx(off.points + gain)


def test_two_chips_follow_their_own_values() -> None:
    tc_held = _solve(
        gameweeks=[5, 6],
        decay=1.0,
        bboost=1,
        triple=1,
        terminal={_TC_FIRST: 100.0, _BB_FIRST: 0.0},
    )
    assert "bboost" in tc_held.chips
    assert "3xc" not in tc_held.chips
    bb_held = _solve(
        gameweeks=[5, 6],
        decay=1.0,
        bboost=1,
        triple=1,
        terminal={_TC_FIRST: 0.0, _BB_FIRST: 100.0},
    )
    assert "3xc" in bb_held.chips
    assert "bboost" not in bb_held.chips


def test_straddling_horizon_values_each_use_by_its_own_window() -> None:
    both = _solve(gameweeks=[19, 20], decay=1.0, triple=2)
    assert both.chips == ("3xc", "3xc")
    # The GW20 use belongs to the second-window grant: only it is held.
    second_held = _solve(
        gameweeks=[19, 20], decay=1.0, triple=2, terminal={_TC_SECOND: 100.0}
    )
    assert second_held.chips == ("3xc", None)
    first_held = _solve(
        gameweeks=[17, 18], decay=1.0, triple=2, terminal={_TC_FIRST: 100.0}
    )
    assert first_held.chips == (None, None)


def test_terminal_costs_sit_on_the_grant_window_steps_at_the_last_weight() -> None:
    rules = ChipRules.for_season("2025-26")
    costs = _chip_terminal_costs(
        {_TC_SECOND: 4.0, _BB_FIRST: 0.0}, rules, [18, 19, 20], (1.0, 0.9, 0.5)
    )
    assert costs == {("3xc", 2): pytest.approx(-2.0)}
    two = _chip_terminal_costs(
        {_TC_FIRST: 2.0, _BB_FIRST: 3.0}, rules, [1, 2], (1.0, 0.25)
    )
    # GW1 is outside every 2025-26 window: no use binary to price.
    assert two == {("3xc", 1): -0.5, ("bboost", 1): -0.75}


@pytest.mark.parametrize("gameweeks", [[18, 19], [19, 20]])
def test_value_for_a_window_ending_inside_the_horizon_raises(
    gameweeks: list[int],
) -> None:
    with pytest.raises(ValueError, match="cannot be held past it"):
        _solve(gameweeks=gameweeks, decay=1.0, triple=2, terminal={_TC_FIRST: 1.0})


def test_forced_chip_and_no_chip_week_still_hold() -> None:
    windows = ChipUseWindows(
        allowed={"3xc": frozenset({5})},
        forced={"3xc": frozenset({5})},
        no_chip=frozenset({6}),
    )
    plan = _solve(
        gameweeks=[5, 6],
        decay=1.0,
        bboost=1,
        triple=1,
        terminal={_TC_FIRST: 100.0},
        chip_windows=windows,
    )
    assert plan.chips == ("3xc", None)


@pytest.mark.parametrize("value", [-1.0, math.nan, math.inf])
def test_invalid_values_raise(value: float) -> None:
    with pytest.raises(ValueError, match="must be >= 0"):
        _solve(gameweeks=[5], decay=1.0, triple=1, terminal={_TC_FIRST: value})


def test_unknown_grant_raises() -> None:
    season_bb = ChipGrant(name="bboost", window="season")
    with pytest.raises(ValueError, match="unknown grant bboost/season"):
        _solve(gameweeks=[5], decay=1.0, bboost=1, terminal={season_bb: 0.0})


def test_positive_value_without_chip_gameweeks_raises() -> None:
    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    with pytest.raises(ValueError, match="requires season and gameweeks"):
        plan_squad(
            pool.drop("xpts"),
            points,
            _state(1.0, ChipInventory()),
            initial=True,
            horizon=1,
            chip_terminal_values={_TC_FIRST: 1.0},
        )


def test_use_owned_by_two_windows_raises() -> None:
    rules = ChipRules.model_validate(
        {
            "one_chip_per_gameweek": True,
            "free_hit_keeps_free_transfers": True,
            "windows": [
                {"id": "half", "start_event": 2, "stop_event": 19},
                {"id": "season", "start_event": 2, "stop_event": 38},
            ],
            "grants": [
                {"name": "bboost", "window": "half"},
                {"name": "bboost", "window": "season"},
            ],
        }
    )
    grant = ChipGrant(name="bboost", window="season")
    with pytest.raises(ValueError, match="no single grant"):
        _chip_terminal_costs({grant: 1.0}, rules, [5], (1.0,))
    # The same grant prices weeks after the overlap ends.
    assert _chip_terminal_costs({grant: 1.0}, rules, [20], (1.0,)) == {
        ("bboost", 0): -1.0
    }


@pytest.mark.slow
@settings(max_examples=12, deadline=None)
@given(
    low=st.integers(min_value=0, max_value=12),
    bump=st.integers(min_value=0, max_value=12),
)
def test_raising_the_value_never_plays_the_chip_more_or_earlier(
    low: int, bump: int
) -> None:
    # Half-point values avoid exact ties with the integer weighted gains.
    first = _solve(
        gameweeks=[5, 6, 7],
        decay=0.9,
        triple=1,
        terminal={_TC_FIRST: low + 0.5},
        scale=(1.0, 1.0, 2.0),
    )
    second = _solve(
        gameweeks=[5, 6, 7],
        decay=0.9,
        triple=1,
        terminal={_TC_FIRST: low + bump + 0.5},
        scale=(1.0, 1.0, 2.0),
    )
    assert second.chips.count("3xc") <= first.chips.count("3xc")
    if "3xc" in second.chips:
        assert second.chips == first.chips


def _solve(
    *,
    gameweeks: list[int],
    decay: float,
    bboost: int = 0,
    triple: int = 0,
    terminal: dict[ChipGrant, float] | None = None,
    scale: tuple[float, ...] | None = None,
    chip_windows: ChipUseWindows | None = None,
) -> GameweekPlan:
    pool = _pool()
    factors = scale if scale is not None else (1.0,) * len(gameweeks)
    points = pl.concat(
        [
            pool.select(
                "player_key",
                pl.lit(step).alias("step"),
                pl.col("xpts") * factor,
            )
            for step, factor in enumerate(factors)
        ]
    )
    remaining = {"wildcard": 0, "freehit": 0, "bboost": bboost, "3xc": triple}
    return plan_squad(
        pool.drop("xpts"),
        points,
        _state(decay, ChipInventory.model_validate({"remaining": remaining})),
        initial=True,
        horizon=len(gameweeks),
        season="2025-26",
        gameweeks=gameweeks,
        chip_windows=chip_windows,
        chip_terminal_values=terminal,
        highs_options=_EXACT,
    )


def _state(decay: float, chips: ChipInventory) -> SquadState:
    return SquadState(
        bank=1000,
        free_transfers=1,
        ft_bank_cap=2,
        hit_cost=4,
        decay=decay,
        bench_weight=0.0,
        owned=[],
        chips=chips,
    )


def _pool() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    player = 1
    for club in range(1, 7):
        for position in ("GK", "DEF", "DEF", "MID", "FWD"):
            rows.append(
                {
                    "player_key": player,
                    "position": position,
                    "team_key": club,
                    "price": 40 + club,
                    "xpts": float(club + (1 if position == "DEF" else 0)),
                }
            )
            player += 1
    return pl.DataFrame(rows)
