"""Wildcard value: plan with the Wildcard forced now minus plan without it."""

from __future__ import annotations

import logging

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.optimise import wildcard_value as wv
from fplt.optimise.highs_options import HighsSolveOptions
from fplt.optimise.plan import GameweekPlan, plan_squad
from fplt.optimise.squad import _VICE_WEIGHT  # pyright: ignore[reportPrivateUsage]
from fplt.optimise.state import ChipInventory, OwnedPlayer, SquadState
from fplt.optimise.wildcard_value import (
    DEFAULT_WILDCARD_VALUE_HORIZON,
    WildcardHorizonError,
    WildcardUnavailableError,
    measure_wildcard_value,
    wildcard_value_horizon,
)
from tests.squad_builder import six_club_pool

_SEASON = "2025-26"
_EXACT = HighsSolveOptions(mip_rel_gap=0.0)
_BUDGET = 840
_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
# The MILP maximises points plus a vice-captain tie-break of _VICE_WEIGHT x
# the vice's xPts per step, so ``points`` (which leaves it out) can differ
# from the true optimum by at most that much. With mip_rel_gap=0 this is the
# whole tolerance.
_MAX_XPTS = 10.0


def _pool() -> pl.DataFrame:
    return six_club_pool().drop("xpts")


def _points(*steps: dict[int, float] | None) -> pl.DataFrame:
    """One row per player and step; ``None`` uses the pool's own xPts."""
    base = dict(six_club_pool().select("player_key", "xpts").iter_rows())
    rows = [
        {"player_key": key, "step": step, "xpts": float((xpts or base).get(key, x))}
        for step, xpts in enumerate(steps)
        for key, x in base.items()
    ]
    return pl.DataFrame(rows)


def _worst_squad() -> list[int]:
    """Lowest-xPts legal fifteen (positions, at most three per club)."""
    pool = six_club_pool().sort("xpts", "player_key")
    picked: list[int] = []
    clubs: dict[int, int] = {}
    left = dict(_QUOTA)
    for key, position, club in pool.select(
        "player_key", "position", "team_key"
    ).iter_rows():
        if left[position] and clubs.get(club, 0) < 3:
            picked.append(key)
            left[position] -= 1
            clubs[club] = clubs.get(club, 0) + 1
    assert len(picked) == 15
    return picked


def _state(
    owned: list[int],
    *,
    wildcards: int = 1,
    played: list[dict[str, object]] | None = None,
) -> SquadState:
    prices = dict(six_club_pool().select("player_key", "price").iter_rows())
    spent = sum(prices[key] for key in owned)
    chips = ChipInventory.model_validate(
        {
            "remaining": {"wildcard": wildcards, "freehit": 1, "bboost": 1, "3xc": 1},
            "played": played or [],
        }
    )
    return SquadState(
        bank=_BUDGET - spent,
        free_transfers=1,
        ft_bank_cap=2,
        hit_cost=4,
        decay=0.9,
        owned=[OwnedPlayer(player_key=key, selling_price=prices[key]) for key in owned],
        chips=chips,
    )


def _best_squad(points: pl.DataFrame) -> list[int]:
    """The draft a free rebuild would pick for ``points``' first step."""
    draft = plan_squad(
        _pool(),
        points.filter(pl.col("step") == 0),
        SquadState(bank=_BUDGET, free_transfers=1, ft_bank_cap=2),
        initial=True,
        horizon=1,
        highs_options=_EXACT,
        lineup_reopt=False,
    )
    return draft.picks.filter(~pl.col("sold"))["player_key"].to_list()


def _measure(points: pl.DataFrame, state: SquadState, **kwargs: object):
    return measure_wildcard_value(
        _pool(),
        points,
        state,
        season=_SEASON,
        gameweeks=[5, 6, 7, 8],
        highs_options=_EXACT,
        **kwargs,  # type: ignore[arg-type]
    )


def test_squad_with_several_bad_players_has_a_positive_gain() -> None:
    points = _points(None, None)
    value = _measure(points, _state(_worst_squad()))
    assert value.horizon == 2
    assert value.gameweek == 5
    assert value.gain == pytest.approx(
        value.objective_wildcard - value.objective_no_wildcard
    )
    # Without it the plan pays hits to upgrade; with it the upgrade is free.
    assert value.gain >= 4.0
    assert value.status_wildcard == value.status_no_wildcard == "kOptimal"
    assert value.gap_wildcard is not None
    assert value.gap_no_wildcard is not None


def test_already_optimal_squad_has_about_zero_gain() -> None:
    points = _points(None, None)
    value = _measure(points, _state(_best_squad(points)))
    assert value.gain == pytest.approx(0.0, abs=1e-6)


def test_wildcard_can_cost_a_banked_transfer_over_two_weeks() -> None:
    """The Wildcard resets next week's free transfers to 1 (documented caveat).

    Two owned forwards score 20 now and 0 next week. Without the Wildcard the
    squad rolls its transfer and swaps both next week for free; with it, the
    swap is either made a week early (losing their 20s) or costs a hit.
    """
    pool = six_club_pool()
    forwards = pool.filter(pl.col("position") == "FWD")["player_key"].to_list()
    hot = {key: 20.0 for key in forwards[-2:]}
    cold = {key: 0.0 for key in forwards[-2:]}
    base = dict(pool.select("player_key", "xpts").iter_rows())
    points = _points({**base, **hot}, {**base, **cold})
    owned = _best_squad(points)
    assert set(hot) <= set(owned)
    value = _measure(points, _state(owned), horizon=2)
    assert value.gain < 0.0


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=15, deadline=None)
@given(
    xpts=st.lists(
        st.floats(min_value=0.0, max_value=_MAX_XPTS, allow_nan=False),
        min_size=30,
        max_size=30,
    )
)
def test_one_week_gain_is_never_negative(xpts: list[float]) -> None:
    """With no hits in the Wildcard week, forcing it only widens the choice.

    Over one week every plan without it is also a plan with it (at no hit),
    so the gain is >= 0 up to the vice-captain tie-break the MILP also
    maximises (``_VICE_WEIGHT`` x the vice's xPts).
    """
    keys = six_club_pool()["player_key"].to_list()
    points = _points(dict(zip(keys, xpts, strict=True)))
    value = _measure(points, _state(_worst_squad()), horizon=1)
    assert value.horizon == 1
    assert value.gain >= -_VICE_WEIGHT * _MAX_XPTS - 1e-9


def test_initial_draft_raises() -> None:
    state = _state(_worst_squad()).model_copy(update={"owned": []})
    with pytest.raises(WildcardUnavailableError, match="initial draft"):
        _measure(_points(None), state)


def test_outside_every_wildcard_window_raises() -> None:
    # 2025-26 windows start at GW2: GW1 has no Wildcard.
    with pytest.raises(WildcardUnavailableError, match="outside every Wildcard"):
        measure_wildcard_value(
            _pool(),
            _points(None),
            _state(_worst_squad()),
            season=_SEASON,
            gameweeks=[1],
        )


@pytest.mark.parametrize(
    ("wildcards", "played"),
    [
        (0, []),
        # One left overall, but the first-half one went in GW3.
        (1, [{"name": "wildcard", "gw": 3}]),
    ],
)
def test_no_wildcard_left_in_the_window_raises(
    wildcards: int, played: list[dict[str, object]]
) -> None:
    state = _state(_worst_squad(), wildcards=wildcards, played=played)
    with pytest.raises(WildcardUnavailableError, match="no Wildcard left in window"):
        _measure(_points(None), state)


def test_horizon_beyond_the_forecasts_raises() -> None:
    with pytest.raises(WildcardHorizonError, match="cover 1 week"):
        _measure(_points(None), _state(_worst_squad()), horizon=2)


def test_step_weights_shorter_than_the_horizon_raise() -> None:
    with pytest.raises(WildcardHorizonError, match="step_weights cover 1"):
        _measure(_points(None, None), _state(_worst_squad()), step_weights=[1.0])


def test_no_gameweeks_raises() -> None:
    with pytest.raises(WildcardHorizonError, match="no gameweeks"):
        measure_wildcard_value(
            _pool(), _points(None), _state(_worst_squad()), season=_SEASON, gameweeks=[]
        )


def test_forced_solve_that_skips_the_wildcard_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake(*_args: object, **_kwargs: object) -> GameweekPlan:
        return GameweekPlan(pl.DataFrame(), (0.0,), (1,), 0.0, (None,))

    monkeypatch.setattr(wv, "plan_squad", fake)
    with pytest.raises(ValueError, match="did not play it"):
        _measure(_points(None), _state(_worst_squad()))


def test_measurement_logs_one_info_line(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.optimise.wildcard_value"):
        value = _measure(_points(None), _state(_worst_squad()))
    lines = [r.getMessage() for r in caplog.records if r.name == wv.__name__]
    assert len(lines) == 1
    assert lines[0].startswith(f"wildcard value gw=5 horizon=1 gain={value.gain:.2f}")


def test_default_horizon_is_the_forecast_range_capped() -> None:
    gws = list(range(5, 15))
    many = pl.DataFrame({"step": list(range(10))})
    assert wildcard_value_horizon(many, gws) == DEFAULT_WILDCARD_VALUE_HORIZON
    # Season end: the caller's gameweeks stop at 38.
    assert wildcard_value_horizon(many, [36, 37, 38]) == 3
    # Forecasts for steps 0-2 only; a gap at step 1 is a blank week.
    some = pl.DataFrame({"step": [0, 2]})
    assert wildcard_value_horizon(some, gws) == 1
    assert wildcard_value_horizon(some, gws, blank=frozenset({6})) == 3
    assert wildcard_value_horizon(some, gws, horizon=1) == 1


def test_no_forecast_at_all_raises() -> None:
    empty = pl.DataFrame({"step": []}, schema={"step": pl.Int64()})
    with pytest.raises(WildcardHorizonError, match="no forecasts for GW5"):
        wildcard_value_horizon(empty, [5, 6])
    with pytest.raises(WildcardHorizonError, match="Wildcard horizon 0"):
        wildcard_value_horizon(pl.DataFrame({"step": [0]}), [5], horizon=0)


def test_automation_never_turns_the_measurement_on() -> None:
    """Two extra long-horizon solves per plan: manual ``fplt plan`` only."""
    import inspect
    from pathlib import Path

    from fplt.optimise.decisions import run_plan

    assert inspect.signature(run_plan).parameters["wildcard_value"].default is False
    root = Path(wv.__file__).resolve().parents[1]
    for folder in ("automation", "ops"):
        for path in (root / folder).rglob("*.py"):
            assert "wildcard_value" not in path.read_text(encoding="utf-8"), path
