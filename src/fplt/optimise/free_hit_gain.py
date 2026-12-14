"""The ``feasible`` Free Hit gain: best legal one-week squad's XI over the owned XI.

The hold gate's original Free Hit gain (``unconstrained``) is the best XI
from the pool plus the owned players minus the owned best XI. It ignores the
budget and the club cap, so it is an upper bound. ``feasible`` solves the
week's Free Hit as FPL allows it: a fifteen under the squad quotas and the
club cap, costing at most the bank plus the owned squad's selling value
(an owned player kept costs his selling price, a bought one his list
price), scored by its best XI. Squad rules come from ``fplt.optimise.squad``
(the planner's), prices and bank from the deadline's candidates and squad.

Solved exactly with HiGHS (``mip_rel_gap = 0``; ``highspy >= 1.16.1``,
since 1.16.0's MIP presolve returned suboptimal optima and false
infeasibility on small pools) after an exact cut: a player is left out of
the XI (bench) when enough same-position players that cost no more and
forecast no less (are cheaper) can always replace him (``_needed``). On
synthetic 660-player pools this leaves about 170 XI and 40 bench
candidates; see ``docs/design.md`` §5.5.1 for timings.

A legal owned fifteen is always a candidate (it costs exactly its selling
value), so the solve is then feasible and the gain is at least 0. Only an
owned squad that is itself illegal (say four from one club after a
transfer between clubs) with no legal fifteen in the pool can have none;
that raises ``FreeHitInfeasibleError`` rather than returning a number.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import highspy
import numpy as np
import polars as pl

from fplt.optimise.squad import (
    _MAX_PER_CLUB,  # pyright: ignore[reportPrivateUsage]
    _SQUAD,  # pyright: ignore[reportPrivateUsage]
    _XI_MAX,  # pyright: ignore[reportPrivateUsage]
    _XI_MIN,  # pyright: ignore[reportPrivateUsage]
    _XI_SIZE,  # pyright: ignore[reportPrivateUsage]
    _add_binaries,  # pyright: ignore[reportPrivateUsage]
    _at_most,  # pyright: ignore[reportPrivateUsage]
    _sum,  # pyright: ignore[reportPrivateUsage]
    _weighted,  # pyright: ignore[reportPrivateUsage]
)

FreeHitGainMeasure = Literal["unconstrained", "feasible"]
FREE_HIT_GAIN_MEASURES: tuple[FreeHitGainMeasure, ...] = ("unconstrained", "feasible")
_SQUAD_SIZE = sum(_SQUAD.values())
# Clubs other than a dropped player's that can sit at the cap in the rest of
# a squad: (15 - 1) // 3 = 4 (see ``_dominated``).
_FULL_CLUBS = (_SQUAD_SIZE - 1) // _MAX_PER_CLUB


@dataclass(frozen=True)
class FreeHitSquad:
    """The best legal Free Hit fifteen chosen by ``feasible_free_hit_squad``.

    Attributes:
        points: Summed xPts of the chosen XI (bench and armband not counted).
        xi: Player keys of the solver's XI, sorted.
        squad: Player keys of the fifteen (XI plus bench), sorted.
    """

    points: float
    xi: tuple[int, ...]
    squad: tuple[int, ...]


class FreeHitMarketError(ValueError):
    """The feasible Free Hit gain lacks a price, selling price, club or bank."""


class FreeHitInfeasibleError(ValueError):
    """No legal Free Hit fifteen fits the budget, quotas and club cap."""


class FreeHitSolveError(RuntimeError):
    """HiGHS ended the Free Hit solve without an optimum or a proof of none."""


@dataclass(frozen=True)
class FreeHitMarket:
    """What the ``feasible`` Free Hit gain needs beyond forecasts and positions.

    Prices are in tenths of a million (``CandidateSchema.price``).

    Attributes:
        prices: Player key to list price (the deadline's candidates).
        clubs: Player key to ``team_key`` (candidates; owned players too).
        selling: Owned player key to selling price; ``None`` when unknown.
        bank: Money in the bank; ``None`` when unknown.
    """

    prices: Mapping[int, int]
    clubs: Mapping[int, int]
    selling: Mapping[int, int] | None
    bank: int | None


def free_hit_market(
    candidates: pl.DataFrame,
    *,
    selling: Mapping[int, int] | None,
    bank: int | None,
) -> FreeHitMarket:
    """Build a ``FreeHitMarket`` from the deadline's candidates and squad.

    Missing pieces are checked when the feasible gain is computed, so a
    market can be built for every deadline and only a ``feasible`` gate
    needs it complete.

    Args:
        candidates: ``CandidateSchema`` rows (``player_key``, ``team_key``,
            ``price``; extra columns ignored).
        selling: Owned player key to selling price (``OwnedPlayer``).
        bank: The squad's bank (``SquadState.bank``).

    Returns:
        The market.

    Raises:
        FreeHitMarketError: ``candidates`` lacks ``team_key`` or ``price``.
    """
    missing = {"player_key", "team_key", "price"} - set(candidates.columns)
    if missing:
        raise FreeHitMarketError(
            f"feasible Free Hit gain needs candidates with {sorted(missing)}"
        )
    rows = candidates.select("player_key", "team_key", "price").iter_rows()
    prices: dict[int, int] = {}
    clubs: dict[int, int] = {}
    for key, club, price in rows:
        prices[int(key)] = int(price)
        clubs[int(key)] = int(club)
    return FreeHitMarket(prices=prices, clubs=clubs, selling=selling, bank=bank)


def feasible_free_hit_points(
    xpts: Mapping[int, float],
    positions: Mapping[int, str],
    *,
    owned: Iterable[int],
    pool: Iterable[int],
    market: FreeHitMarket,
) -> float:
    """Return the best XI xPts of the best legal Free Hit fifteen this week.

    ``feasible_free_hit_squad(...).points``.

    Args:
        xpts: Player key to xPts this week (missing key = 0).
        positions: Player key to ``GK`` / ``DEF`` / ``MID`` / ``FWD``.
        owned: Squad owned at the deadline (kept at selling price).
        pool: Purchasable player keys (bought at list price).
        market: Prices, clubs, selling prices and bank.

    Returns:
        Summed xPts of the chosen XI (bench and armband not counted).

    Raises:
        FreeHitMarketError: As ``feasible_free_hit_squad``.
        FreeHitInfeasibleError: As ``feasible_free_hit_squad``.
        FreeHitSolveError: As ``feasible_free_hit_squad``.
        ValueError: As ``feasible_free_hit_squad``.
    """
    return feasible_free_hit_squad(
        xpts, positions, owned=owned, pool=pool, market=market
    ).points


def feasible_free_hit_squad(
    xpts: Mapping[int, float],
    positions: Mapping[int, str],
    *,
    owned: Iterable[int],
    pool: Iterable[int],
    market: FreeHitMarket,
) -> FreeHitSquad:
    """Return the best legal Free Hit fifteen this week and its XI xPts.

    The same exact solve as ``feasible_free_hit_points``. The bench is any
    legal fill that keeps the squad within budget (bench xPts do not count),
    so callers that need a bench order choose it themselves.

    Args:
        xpts: Player key to xPts this week (missing key = 0).
        positions: Player key to ``GK`` / ``DEF`` / ``MID`` / ``FWD``.
        owned: Squad owned at the deadline (kept at selling price).
        pool: Purchasable player keys (bought at list price).
        market: Prices, clubs, selling prices and bank.

    Returns:
        The chosen fifteen, its XI and the XI's summed xPts.

    Raises:
        FreeHitMarketError: No bank or selling prices, an owned player
            without a selling price or club, or a pool player without a
            price or club.
        FreeHitInfeasibleError: No legal fifteen fits the budget (only
            possible when the owned fifteen is itself illegal).
        FreeHitSolveError: HiGHS stopped with another status.
        ValueError: A player has no position.
    """
    if market.bank is None or market.selling is None:
        raise FreeHitMarketError(
            "feasible Free Hit gain needs the bank and the owned selling prices"
        )
    squad = sorted(set(owned))
    cost: dict[int, int] = {}
    for key in squad:
        if key not in market.selling or key not in market.clubs:
            raise FreeHitMarketError(
                f"feasible Free Hit gain: owned player {key} has no selling "
                "price or club"
            )
        cost[key] = market.selling[key]
    for key in sorted(set(pool) - set(squad)):
        if key not in market.prices or key not in market.clubs:
            raise FreeHitMarketError(
                f"feasible Free Hit gain: pool player {key} has no price or club"
            )
        cost[key] = market.prices[key]
    keys = sorted(cost)
    for key in keys:
        if positions.get(key) not in _SQUAD:
            raise ValueError(f"player {key} has no GK/DEF/MID/FWD position")
    budget = market.bank + sum(market.selling[key] for key in squad)
    players = pl.DataFrame(
        {
            "player_key": keys,
            "position": [positions[key] for key in keys],
            "team_key": [market.clubs[key] for key in keys],
            "cost": [cost[key] for key in keys],
            "xpts": [float(xpts.get(key, 0.0)) for key in keys],
        },
        schema={
            "player_key": pl.Int64(),
            "position": pl.String(),
            "team_key": pl.Int64(),
            "cost": pl.Int64(),
            "xpts": pl.Float64(),
        },
    )
    return _solve(players, budget)


def _needed(players: pl.DataFrame, *, bench: bool) -> np.ndarray:
    """Flag players some optimal Free Hit squad may use in a role (exact cut).

    ``j`` replaces ``i`` (same position) in the XI when ``cost_j <= cost_i``
    and ``xpts_j >= xpts_i`` with one strict; on the bench, where xPts do not
    count, when ``j`` is cheaper (or as cheap with a lower key). Swapping in
    such a ``j`` keeps a squad legal and no worse unless ``j`` is already in
    it (at most ``q - 1`` others of the position, ``q`` its quota) or ``j``'s
    club is at the cap without ``i`` (at most ``_FULL_CLUBS`` clubs).
    Counting each replacement in ``i``'s own club once and each other club
    with one once, ``q + _FULL_CLUBS`` such units always leave a swap, so
    ``i`` is not needed in that role.

    Proof sketch: take an optimal squad with ``i`` in a role it is not
    needed in. The other ``q - 1`` same-position members block at most
    ``q - 1`` units; the other 14 players fill at most ``_FULL_CLUBS``
    clubs to the cap, each blocking at most one other-club unit, and ``i``'s
    own club has at most 2 others, so its units are never cap-blocked. One
    unit is left: swap its ``j`` into ``i``'s role. Quotas, formation and
    the cap hold, cost does not rise and XI xPts do not fall. Each swap
    strictly lowers (squad cost, minus XI xPts, sum of bench keys) in
    lexicographic order, so repeated swaps end in an optimal squad that
    uses every player only in a role he is needed in. Checked against the
    uncut MILP and a brute-force enumeration in ``test_free_hit_gain``.
    """
    needed = np.zeros(players.height, dtype=bool)
    positions = players["position"].to_numpy()
    cost = players["cost"].to_numpy()
    xpts = players["xpts"].to_numpy()
    clubs = players["team_key"].to_numpy()
    for position, quota in _SQUAD.items():
        rows = np.flatnonzero(positions == position)
        c, x, order = cost[rows], xpts[rows], np.arange(rows.shape[0])
        # better[a, b]: rows[b] can replace rows[a] (rows are sorted by key).
        if bench:
            better = (c[None, :] < c[:, None]) | (
                (c[None, :] == c[:, None]) & (order[None, :] < order[:, None])
            )
        else:
            better = (
                (c[None, :] <= c[:, None])
                & (x[None, :] >= x[:, None])
                & ((c[None, :] < c[:, None]) | (x[None, :] > x[:, None]))
            )
        _, club_index = np.unique(clubs[rows], return_inverse=True)
        one_hot = np.eye(int(club_index.max(initial=-1)) + 1, dtype=np.int64)
        per_club = better.astype(np.int64) @ one_hot[club_index]
        own = per_club[order, club_index]
        units = own + (per_club > 0).sum(axis=1) - (own > 0)
        needed[rows] = units < quota + _FULL_CLUBS
    return needed


def _solve(players: pl.DataFrame, budget: int) -> FreeHitSquad:
    """Return the best XI xPts of a legal fifteen within ``budget``, with it.

    One binary per needed (player, XI) and (player, bench) pair (``_needed``).
    """
    starters = np.flatnonzero(_needed(players, bench=False))
    reserves = np.flatnonzero(_needed(players, bench=True))
    rows = np.concatenate([starters, reserves])
    count = rows.shape[0]
    points = players["xpts"].to_numpy().astype(np.float64)
    objective = np.concatenate([points[starters], np.zeros(reserves.shape[0])])
    solver = highspy.Highs()
    solver.setOptionValue("output_flag", False)
    solver.setOptionValue("mip_rel_gap", 0.0)
    _add_binaries(solver, objective)
    columns = np.arange(count, dtype=np.int32)
    xi = columns < starters.shape[0]
    bench_column = {
        int(row): int(col) for row, col in zip(reserves, columns[~xi], strict=True)
    }
    for row, col in zip(starters, columns[xi], strict=True):
        if int(row) in bench_column:
            _at_most(solver, [int(col), bench_column[int(row)]], 1)
    _sum(solver, columns[xi], _XI_SIZE, _XI_SIZE)
    positions = players["position"].to_numpy()[rows]
    for position, quota in _SQUAD.items():
        member = positions == position
        _sum(solver, columns[member], quota, quota)
        _sum(solver, columns[member & xi], _XI_MIN[position], _XI_MAX[position])
    clubs = players["team_key"].to_numpy()[rows]
    for club in np.unique(clubs):
        _sum(solver, columns[clubs == club], 0, _MAX_PER_CLUB)
    prices = players["cost"].to_numpy().astype(np.float64)[rows]
    _weighted(solver, columns, prices, -solver.getInfinity(), float(budget))
    solver.setMaximize()
    solver.run()
    status = solver.getModelStatus()
    if status == highspy.HighsModelStatus.kInfeasible:
        raise FreeHitInfeasibleError(
            f"no legal Free Hit fifteen within budget {budget}, the squad quotas "
            "and the club cap"
        )
    if status != highspy.HighsModelStatus.kOptimal:
        raise FreeHitSolveError(f"Free Hit solve ended with HiGHS status {status}")
    chosen = np.asarray(solver.getSolution().col_value) > 0.5
    keys = players["player_key"].to_numpy()[rows]
    return FreeHitSquad(
        points=float(solver.getInfo().objective_function_value),
        xi=tuple(sorted(int(key) for key in keys[chosen & xi])),
        squad=tuple(sorted(int(key) for key in keys[chosen])),
    )
