"""The ``feasible`` Free Hit gain: budget, club cap and squad rules respected."""

from __future__ import annotations

import itertools
from collections.abc import Mapping

import highspy
import numpy as np
import polars as pl
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from fplt.optimise import free_hit_gain
from fplt.optimise.chip_gate import best_xi_points, deadline_chip_gain
from fplt.optimise.free_hit_gain import (
    FreeHitInfeasibleError,
    FreeHitMarket,
    FreeHitMarketError,
    FreeHitSolveError,
    feasible_free_hit_points,
    feasible_free_hit_squad,
    free_hit_market,
)

_QUOTA = {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}
_XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
_XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
# Owned fifteen: keys 1..15, each 1 xPt, selling 40, one club each (1..15).
_OWNED = list(range(1, 16))
_OWNED_POS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3


def _world(
    extra: Mapping[int, tuple[str, int, int, float]], *, bank: int
) -> tuple[dict[int, float], dict[int, str], FreeHitMarket]:
    """Owned fifteen plus ``extra`` = key -> (position, club, price, xpts)."""
    xpts = {key: 1.0 for key in _OWNED}
    positions = dict(zip(_OWNED, _OWNED_POS, strict=True))
    clubs = {key: key for key in _OWNED}
    prices = {key: 45 for key in _OWNED}
    for key, (position, club, price, points) in extra.items():
        xpts[key], positions[key], clubs[key], prices[key] = (
            points,
            position,
            club,
            price,
        )
    market = FreeHitMarket(
        prices=prices,
        clubs=clubs,
        selling={key: 40 for key in _OWNED},
        bank=bank,
    )
    return xpts, positions, market


def _gains(
    xpts: Mapping[int, float], positions: Mapping[int, str], market: FreeHitMarket
) -> tuple[float, float]:
    """Return (feasible, unconstrained) Free Hit gains for the owned fifteen."""
    feasible = deadline_chip_gain(
        "freehit",
        week=xpts,
        positions=positions,
        owned=_OWNED,
        free_hit_gain="feasible",
        market=market,
    )
    loose = deadline_chip_gain("freehit", week=xpts, positions=positions, owned=_OWNED)
    return feasible, loose


def test_budget_binds() -> None:
    """A 10-xPt MID at 100 needs 60 more than selling one owned MID returns."""
    extra = {100: ("MID", 20, 100, 10.0)}
    feasible, loose = _gains(*_world(extra, bank=0))
    assert loose == pytest.approx(9.0)
    assert feasible == pytest.approx(0.0)
    feasible, loose = _gains(*_world(extra, bank=60))
    assert feasible == pytest.approx(loose) == pytest.approx(9.0)


def test_club_cap_binds() -> None:
    """Four cheap 10-xPt stars from one club: only three fit."""
    extra = {
        100: ("MID", 20, 40, 10.0),
        101: ("MID", 20, 40, 10.0),
        102: ("MID", 20, 40, 10.0),
        103: ("FWD", 20, 40, 10.0),
    }
    feasible, loose = _gains(*_world(extra, bank=500))
    assert loose == pytest.approx(36.0)
    assert feasible == pytest.approx(27.0)


def test_owned_player_kept_at_selling_price() -> None:
    """Keeping an owned player costs his selling price, not his list price."""
    xpts, positions, market = _world({100: ("MID", 20, 45, 10.0)}, bank=5)
    # Selling one owned MID (40) plus the bank (5) buys the star at 45.
    assert _gains(xpts, positions, market)[0] == pytest.approx(9.0)


def test_equals_unconstrained_when_nothing_binds() -> None:
    """One player per club and a huge bank: the bound is attained."""
    extra = {
        100 + i: (position, 100 + i, 130, 3.0 + i)
        for i, position in enumerate(["GK", "DEF", "DEF", "MID", "MID", "FWD"] * 3)
    }
    feasible, loose = _gains(*_world(extra, bank=10_000))
    assert loose > 0.0
    assert feasible == pytest.approx(loose)


def test_bench_is_filled_with_the_cheapest_legal_players() -> None:
    """Cheap fodder on the bench frees money for the XI."""
    extra = {
        100: ("MID", 20, 70, 10.0),
        # Four fodder players, one per position, cheaper than the owned 40s.
        101: ("GK", 21, 30, 0.0),
        102: ("DEF", 22, 30, 0.0),
        103: ("MID", 23, 30, 0.0),
        104: ("FWD", 24, 30, 0.0),
    }
    # Selling a MID (40) and four bench players (4 x 40) for fodder (4 x 30)
    # raises 40 + 40 = 80 >= 70 for the star.
    assert _gains(*_world(extra, bank=0))[0] == pytest.approx(9.0)


def test_unconstrained_default_ignores_market() -> None:
    """The default measure never needs a market; BB / TC never do."""
    xpts, positions, market = _world({100: ("MID", 20, 100, 10.0)}, bank=0)
    loose = deadline_chip_gain("freehit", week=xpts, positions=positions, owned=_OWNED)
    assert loose == pytest.approx(9.0)
    for chip in ("bboost", "3xc"):
        assert deadline_chip_gain(
            chip,
            week=xpts,
            positions=positions,
            owned=_OWNED,
            free_hit_gain="feasible",
        ) == deadline_chip_gain(chip, week=xpts, positions=positions, owned=_OWNED)
    assert market.bank == 0


def test_feasible_without_market_raises() -> None:
    xpts, positions, _ = _world({}, bank=0)
    with pytest.raises(FreeHitMarketError, match="needs a FreeHitMarket"):
        deadline_chip_gain(
            "freehit",
            week=xpts,
            positions=positions,
            owned=_OWNED,
            free_hit_gain="feasible",
        )


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"bank": None}, "bank and the owned selling prices"),
        ({"selling": None}, "bank and the owned selling prices"),
        ({"selling": {key: 40 for key in _OWNED[1:]}}, "owned player 1 has no"),
        ({"prices": {key: 45 for key in _OWNED}}, "pool player 100 has no price"),
    ],
)
def test_missing_market_data_raises(change: dict[str, object], match: str) -> None:
    xpts, positions, market = _world({100: ("MID", 20, 45, 2.0)}, bank=0)
    broken = FreeHitMarket(
        **{
            "prices": market.prices,
            "clubs": market.clubs,
            "selling": market.selling,
            "bank": market.bank,
            **change,
        }  # type: ignore[arg-type]
    )
    with pytest.raises(FreeHitMarketError, match=match):
        feasible_free_hit_points(
            xpts, positions, owned=_OWNED, pool=list(xpts), market=broken
        )


def test_unknown_position_and_illegal_squad_raise() -> None:
    xpts, positions, market = _world({100: ("MID", 20, 45, 2.0)}, bank=0)
    with pytest.raises(ValueError, match="player 100 has no GK/DEF/MID/FWD"):
        feasible_free_hit_points(
            xpts,
            {**positions, 100: "COACH"},
            owned=_OWNED,
            pool=list(xpts),
            market=market,
        )
    # Every owned player in one club and no one else to pick: no legal fifteen.
    one_club = FreeHitMarket(
        prices=market.prices,
        clubs={key: 1 for key in market.clubs},
        selling=market.selling,
        bank=0,
    )
    with pytest.raises(FreeHitInfeasibleError, match="no legal Free Hit fifteen"):
        feasible_free_hit_points(
            xpts, positions, owned=_OWNED, pool=[], market=one_club
        )


def test_other_solver_status_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A HiGHS stop that is neither optimal nor infeasible fails loudly."""

    class _Stopped(highspy.Highs):
        def getModelStatus(self) -> highspy.HighsModelStatus:
            return highspy.HighsModelStatus.kTimeLimit

    monkeypatch.setattr(free_hit_gain.highspy, "Highs", _Stopped)
    xpts, positions, market = _world({}, bank=0)
    with pytest.raises(FreeHitSolveError, match="kTimeLimit"):
        feasible_free_hit_points(xpts, positions, owned=_OWNED, pool=[], market=market)


def test_free_hit_market_from_candidates() -> None:
    candidates = pl.DataFrame(
        {
            "player_key": [7, 8],
            "position": ["MID", "GK"],
            "team_key": [3, 4],
            "price": [55, 40],
        }
    )
    market = free_hit_market(candidates, selling={7: 50}, bank=12)
    assert market == FreeHitMarket(
        prices={7: 55, 8: 40}, clubs={7: 3, 8: 4}, selling={7: 50}, bank=12
    )
    with pytest.raises(FreeHitMarketError, match=r"\['price'\]"):
        free_hit_market(candidates.drop("price"), selling={}, bank=0)


def _reference(
    xpts: Mapping[int, float],
    positions: Mapping[int, str],
    owned: list[int],
    market: FreeHitMarket,
) -> float | None:
    """Best XI of a legal fifteen: the plain MILP, no candidate cut.

    ``None`` when HiGHS proves no legal fifteen fits the budget.
    """
    assert market.selling is not None
    assert market.bank is not None
    keys = sorted(set(xpts) | set(owned))
    n = len(keys)
    cost = [market.selling[k] if k in owned else market.prices[k] for k in keys]
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("mip_rel_gap", 0.0)
    objective = np.concatenate([np.zeros(n), [xpts.get(k, 0.0) for k in keys]])
    solver.addCols(
        2 * n,
        objective,
        np.zeros(2 * n),
        np.ones(2 * n),
        0,
        np.zeros(2 * n, dtype=np.int32),
        np.zeros(0, dtype=np.int32),
        np.zeros(0),
    )
    solver.changeColsIntegrality(
        2 * n,
        np.arange(2 * n, dtype=np.int32),
        np.full(2 * n, int(highspy.HighsVarType.kInteger), dtype=np.uint8),
    )
    inf = solver.getInfinity()

    def row(low: float, high: float, cols: list[int], weights: list[float]) -> None:
        solver.addRow(
            low,
            high,
            len(cols),
            np.asarray(cols, dtype=np.int32),
            np.asarray(weights, dtype=np.float64),
        )

    for i in range(n):
        row(-inf, 0, [n + i, i], [1.0, -1.0])
    row(11, 11, list(range(n, 2 * n)), [1.0] * n)
    for position, quota in _QUOTA.items():
        members = [i for i, k in enumerate(keys) if positions[k] == position]
        row(quota, quota, members, [1.0] * len(members))
        row(
            _XI_MIN[position],
            _XI_MAX[position],
            [n + i for i in members],
            [1.0] * len(members),
        )
    for club in {market.clubs[k] for k in keys}:
        members = [i for i, k in enumerate(keys) if market.clubs[k] == club]
        row(0, 3, members, [1.0] * len(members))
    budget = market.bank + sum(market.selling[k] for k in owned)
    row(-inf, budget, list(range(n)), [float(c) for c in cost])
    solver.setMaximize()
    solver.run()
    status = solver.getModelStatus()
    if status == highspy.HighsModelStatus.kInfeasible:
        return None
    assert status == highspy.HighsModelStatus.kOptimal
    return float(solver.getInfo().objective_function_value)


def _brute(
    xpts: Mapping[int, float],
    positions: Mapping[int, str],
    owned: list[int],
    market: FreeHitMarket,
) -> float | None:
    """Best XI of a legal fifteen by enumerating every squad (tiny pools only).

    Solver-independent, so a MILP solver bug cannot hide in both sides of a
    comparison. ``None`` when no legal fifteen fits the budget.
    """
    assert market.selling is not None
    assert market.bank is not None
    cost = {k: market.selling[k] if k in owned else market.prices[k] for k in xpts}
    budget = market.bank + sum(market.selling[k] for k in owned)
    by_position = {p: [k for k in sorted(xpts) if positions[k] == p] for p in _QUOTA}
    formations = [
        (d, m, 10 - d - m)
        for d in range(_XI_MIN["DEF"], _XI_MAX["DEF"] + 1)
        for m in range(_XI_MIN["MID"], _XI_MAX["MID"] + 1)
        if _XI_MIN["FWD"] <= 10 - d - m <= _XI_MAX["FWD"]
    ]
    best: float | None = None
    for parts in itertools.product(
        *(itertools.combinations(by_position[p], q) for p, q in _QUOTA.items())
    ):
        squad = [k for part in parts for k in part]
        clubs = [market.clubs[k] for k in squad]
        if sum(cost[k] for k in squad) > budget or any(
            clubs.count(c) > 3 for c in clubs
        ):
            continue
        top = {
            p: sorted((xpts[k] for k in part), reverse=True)
            for p, part in zip(_QUOTA, parts, strict=True)
        }
        xi = top["GK"][0] + max(
            sum(top["DEF"][:d]) + sum(top["MID"][:m]) + sum(top["FWD"][:f])
            for d, m, f in formations
        )
        best = xi if best is None else max(best, xi)
    return best


_extra_player = st.tuples(
    st.sampled_from(["GK", "DEF", "MID", "FWD"]),
    st.integers(min_value=1, max_value=7),
    st.sampled_from([40, 45, 50, 60, 80, 100, 130]),
    st.sampled_from([0.0, 0.5, 1.0, 2.0, 3.5, 6.0, 9.0]),
)


_ZERO_OWNED = [0.0] * 15
_FODDER = [("GK", 1, 40, 0.0)] * 4


@pytest.mark.slow
@given(
    extras=st.lists(_extra_player, max_size=30),
    owned_xpts=st.lists(
        st.sampled_from([0.0, 1.0, 2.0, 4.0]), min_size=15, max_size=15
    ),
    bank=st.integers(min_value=0, max_value=120),
    selling=st.lists(st.integers(min_value=38, max_value=70), min_size=15, max_size=15),
)
# Falsifying examples from CI run 49185471111. highspy 1.16.0's MIP presolve
# gave the uncut reference a suboptimal 0.0 (true optimum 0.5) and called a
# feasible model (the owned fifteen fits) infeasible. The third only shrank
# into the 30 s test timeout while Hypothesis minimised the other two.
@example(
    extras=[
        *_FODDER,
        ("GK", 1, 40, 0.5),
        ("MID", 1, 40, 0.0),
        ("FWD", 1, 40, 0.0),
        ("DEF", 1, 40, 0.0),
        ("DEF", 1, 130, 0.0),
    ],
    owned_xpts=_ZERO_OWNED,
    bank=0,
    selling=[38, 38, 38, 38, 38, 50, 67, 38, 38, 38, 47, 70, 38, 48, 49],
)
@example(
    extras=[
        ("GK", 1, 40, 0.0),
        ("DEF", 1, 40, 0.0),
        ("DEF", 2, 130, 0.0),
        ("MID", 2, 40, 0.0),
        ("FWD", 1, 40, 0.0),
    ],
    owned_xpts=_ZERO_OWNED,
    bank=0,
    selling=[38, 38, 38, 38, 38, 50, 67, 38, 38, 38, 70, 47, 38, 48, 49],
)
@example(
    extras=[
        *_FODDER,
        ("MID", 1, 40, 0.0),
        ("FWD", 1, 40, 0.0),
        ("DEF", 1, 40, 0.0),
        ("GK", 1, 40, 6.0),
        ("DEF", 1, 130, 0.0),
    ],
    owned_xpts=_ZERO_OWNED,
    bank=0,
    selling=[38, 38, 38, 38, 38, 38, 67, 38, 38, 38, 70, 47, 38, 48, 49],
)
def test_feasible_gain_is_exact_and_below_the_bound(
    extras: list[tuple[str, int, int, float]],
    owned_xpts: list[float],
    bank: int,
    selling: list[int],
) -> None:
    """``0 <= feasible <= unconstrained``; it matches the uncut MILP."""
    xpts = dict(zip(_OWNED, owned_xpts, strict=True))
    positions = dict(zip(_OWNED, _OWNED_POS, strict=True))
    # Owned clubs 1..5, three each: a legal fifteen.
    clubs = {key: 1 + (key - 1) % 5 for key in _OWNED}
    prices = {key: 50 for key in _OWNED}
    for index, (position, club, price, points) in enumerate(extras):
        key = 100 + index
        xpts[key], positions[key], clubs[key], prices[key] = (
            points,
            position,
            club,
            price,
        )
    market = FreeHitMarket(
        prices=prices,
        clubs=clubs,
        selling=dict(zip(_OWNED, selling, strict=True)),
        bank=bank,
    )
    feasible = deadline_chip_gain(
        "freehit",
        week=xpts,
        positions=positions,
        owned=_OWNED,
        free_hit_gain="feasible",
        market=market,
    )
    loose = deadline_chip_gain("freehit", week=xpts, positions=positions, owned=_OWNED)
    assert -1e-9 <= feasible <= loose + 1e-9
    current = best_xi_points(xpts, positions, _OWNED)
    reference = _reference(xpts, positions, _OWNED, market)
    # The owned fifteen is legal and costs its selling value: never infeasible.
    assert reference is not None
    assert feasible + current == pytest.approx(reference, abs=1e-6)


@pytest.mark.slow
@given(
    extras=st.lists(
        st.tuples(
            st.sampled_from(["GK", "DEF", "MID", "FWD"]),
            st.integers(min_value=1, max_value=6),
            st.sampled_from([40, 45, 50, 60, 80, 100, 130]),
            st.sampled_from([0.0, 0.5, 1.0, 2.0, 3.5, 6.0, 9.0]),
        ),
        max_size=6,
    ),
    owned_xpts=st.lists(
        st.sampled_from([0.0, 1.0, 2.0, 4.0]), min_size=15, max_size=15
    ),
    owned_clubs=st.lists(
        st.integers(min_value=1, max_value=6), min_size=15, max_size=15
    ),
    bank=st.integers(min_value=0, max_value=60),
    selling=st.lists(st.integers(min_value=38, max_value=70), min_size=15, max_size=15),
)
# Four owned per club and nothing to swap in: no legal fifteen exists.
@example(
    extras=[],
    owned_xpts=_ZERO_OWNED,
    owned_clubs=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5],
    bank=0,
    selling=[40] * 15,
)
def test_feasible_squad_matches_brute_force(
    extras: list[tuple[str, int, int, float]],
    owned_xpts: list[float],
    owned_clubs: list[int],
    bank: int,
    selling: list[int],
) -> None:
    """Module and uncut MILP equal full enumeration, infeasible pools included.

    Owned clubs are drawn freely, so the owned fifteen may break the club cap
    and some pools have no legal fifteen: both solves must then say so.
    """
    xpts = dict(zip(_OWNED, owned_xpts, strict=True))
    positions = dict(zip(_OWNED, _OWNED_POS, strict=True))
    clubs = dict(zip(_OWNED, owned_clubs, strict=True))
    prices = {key: 50 for key in _OWNED}
    for index, (position, club, price, points) in enumerate(extras):
        key = 100 + index
        xpts[key], positions[key], clubs[key], prices[key] = (
            points,
            position,
            club,
            price,
        )
    market = FreeHitMarket(
        prices=prices,
        clubs=clubs,
        selling=dict(zip(_OWNED, selling, strict=True)),
        bank=bank,
    )
    pool = [key for key in xpts if key not in _OWNED]
    expected = _brute(xpts, positions, _OWNED, market)
    assert _reference(xpts, positions, _OWNED, market) == (
        None if expected is None else pytest.approx(expected, abs=1e-6)
    )
    if expected is None:
        with pytest.raises(FreeHitInfeasibleError):
            feasible_free_hit_squad(
                xpts, positions, owned=_OWNED, pool=pool, market=market
            )
        return
    squad = feasible_free_hit_squad(
        xpts, positions, owned=_OWNED, pool=pool, market=market
    )
    assert squad.points == pytest.approx(expected, abs=1e-6)


def test_squad_returns_the_fifteen_behind_the_points() -> None:
    """The squad solve's points are exactly ``feasible_free_hit_points``."""
    xpts, positions, market = _world({100: ("MID", 20, 45, 10.0)}, bank=5)
    pool = [key for key in xpts if key not in _OWNED]
    points = feasible_free_hit_points(
        xpts, positions, owned=_OWNED, pool=pool, market=market
    )
    squad = feasible_free_hit_squad(
        xpts, positions, owned=_OWNED, pool=pool, market=market
    )
    assert points == squad.points == pytest.approx(20.0)
    assert 100 in squad.xi
    assert len(squad.squad) == 15
    assert set(squad.xi) <= set(squad.squad)
    assert squad.points == pytest.approx(sum(xpts[key] for key in squad.xi))


@pytest.mark.slow
@given(
    extras=st.lists(_extra_player, max_size=30),
    owned_xpts=st.lists(
        st.sampled_from([0.0, 1.0, 2.0, 4.0]), min_size=15, max_size=15
    ),
    bank=st.integers(min_value=0, max_value=120),
)
def test_free_hit_squad_is_legal_and_within_budget(
    extras: list[tuple[str, int, int, float]], owned_xpts: list[float], bank: int
) -> None:
    """Quotas, club cap, formation and budget hold; XI xPts sum to points."""
    xpts = dict(zip(_OWNED, owned_xpts, strict=True))
    positions = dict(zip(_OWNED, _OWNED_POS, strict=True))
    clubs = {key: 1 + (key - 1) % 5 for key in _OWNED}
    prices = {key: 50 for key in _OWNED}
    for index, (position, club, price, points) in enumerate(extras):
        key = 100 + index
        xpts[key], positions[key], clubs[key], prices[key] = (
            points,
            position,
            club,
            price,
        )
    selling = {key: 45 for key in _OWNED}
    market = FreeHitMarket(prices=prices, clubs=clubs, selling=selling, bank=bank)
    pool = [key for key in xpts if key not in _OWNED]
    squad = feasible_free_hit_squad(
        xpts, positions, owned=_OWNED, pool=pool, market=market
    )
    cost = {**prices, **selling}
    assert sum(cost[key] for key in squad.squad) <= bank + sum(selling.values())
    assert len(set(squad.squad)) == 15
    for position, quota in _QUOTA.items():
        assert sum(positions[key] == position for key in squad.squad) == quota
        in_xi = sum(positions[key] == position for key in squad.xi)
        assert _XI_MIN[position] <= in_xi <= _XI_MAX[position]
    assert len(squad.xi) == 11
    assert set(squad.xi) <= set(squad.squad)
    for club in set(clubs.values()):
        assert sum(clubs[key] == club for key in squad.squad) <= 3
    assert squad.points == pytest.approx(sum(xpts[key] for key in squad.xi))
