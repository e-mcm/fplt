"""Shared rate helpers for involvement components."""

from __future__ import annotations

from typing import Literal

import polars as pl

from fplt.data.pit import PITView
from fplt.schemas.components import InvolvementSchema
from fplt.utils.frames import require_dataframe

MissFallback = Literal["any_null", "unordered_teams"]

POSITIONS = ("GK", "DEF", "MID", "FWD")


class MissingInvolvementRateError(ValueError):
    """A player who should have a goal / assist rate has none.

    Raised instead of forecasting him to never score or assist.
    """


def appearance_history(view: PITView) -> pl.DataFrame:
    """Visible player-fixture stats joined to the player's position.

    No club is attached: the latest ``players`` row is the player's club now,
    not at each past match (a mid-season mover's earlier matches were for
    another club), and no involvement rate reads it. ``predict`` takes the
    current club from ``current_teams``. Code that needs the club of a past
    match uses ``fplt.data.club_spells.with_club_at_fixture``.
    """
    stats = view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    if stats.is_empty():
        return stats
    roster = (
        view.latest("players", ["season", "player_key"])
        .select("season", "player_key", "position")
        .collect()
    )
    return stats.join(
        roster, on=["season", "player_key"], how="left", validate="m:1"
    ).sort(["player_key", "season", "gw", "fixture_id"])


def current_teams(view: PITView) -> pl.DataFrame:
    """Latest ``team_key`` per player at ``view``."""
    roster = (
        view.latest("players", ["season", "player_key"])
        .select("player_key", "team_key", "available_at")
        .collect()
    )
    if roster.is_empty():
        return pl.DataFrame(schema={"player_key": pl.Int64(), "team_key": pl.Int64()})
    return (
        roster.sort("available_at")
        .unique(subset=["player_key"], keep="last")
        .select("player_key", "team_key")
    )


def latest_rows(history: pl.DataFrame, window: int) -> pl.DataFrame:
    """Keep the last ``window`` rows per ``player_key`` in row order."""
    ranked = history.with_columns(
        pl.col("player_key").cum_count().over("player_key").cast(pl.Int64).alias("_i"),
        pl.len().over("player_key").cast(pl.Int64).alias("_n"),
    )
    return ranked.filter(pl.col("_i") > pl.col("_n") - window).drop("_i", "_n")


def position_goal_assist_rates(
    history: pl.DataFrame,
) -> dict[str, tuple[float, float]]:
    """Per-90 goal and assist rates by position from appearances with minutes."""
    played = history.filter(
        (pl.col("minutes") > 0) & pl.col("position").is_in(list(POSITIONS))
    )
    if played.is_empty():
        return {}
    totals = played.group_by("position").agg(
        pl.col("goals_scored").sum().alias("goals"),
        pl.col("assists").sum().alias("assists"),
        (pl.col("minutes") / 90.0).sum().alias("nineties"),
    )
    rates: dict[str, tuple[float, float]] = {}
    for row in totals.iter_rows(named=True):
        nineties = float(row["nineties"])
        rates[str(row["position"])] = (
            float(row["goals"]) / nineties,
            float(row["assists"]) / nineties,
        )
    return rates


def shrunk_rate(
    events: float, nineties: float, prior: float, shrinkage: float
) -> float:
    """Empirical Bayes shrink of ``events / nineties`` toward ``prior``."""
    denom = nineties + shrinkage
    if denom <= 0:
        return prior
    return (events + shrinkage * prior) / denom


def penalty_takers(
    view: PITView,
    history: pl.DataFrame,
    *,
    use_penalties_order: bool = True,
    miss_fallback: MissFallback = "any_null",
) -> set[int]:
    """Players who should get the penalty-taker goal bonus.

    When ``use_penalties_order`` is true (default), prefer the latest PIT
    ``player_status.penalties_order == 1``. When that order is null (vaastav
    and other snapshot gaps), fall back to anyone with a visible
    ``penalties_missed > 0``. A non-null order other than 1 gates off the
    miss heuristic for that player.

    ``miss_fallback`` scopes that fallback. ``"any_null"`` (v1 behaviour)
    applies it to every null order. ``"unordered_teams"`` applies it only to
    players whose team-season has no non-null order at all. In live FPL
    snapshots each team lists its takers and null means "not on the list",
    so the fallback there handed the bonus to non-takers with an old miss
    (#612). Vaastav seasons carry no orders, so they keep the fallback.

    When ``use_penalties_order`` is false, ignore order and use the miss
    heuristic only (A/B control / pre-W2 behaviour).
    """
    if not use_penalties_order:
        return _miss_takers(history)
    order_by_player = _latest_status_orders(view, "penalties_order")
    takers = {player for player, order in order_by_player.items() if order == 1}
    misses = _miss_takers(history)
    if miss_fallback == "unordered_teams":
        misses -= _players_on_ordered_teams(view, "penalties_order")
    for player in misses:
        if order_by_player.get(player) is None:
            takers.add(player)
    return takers


def set_piece_takers(view: PITView) -> set[int]:
    """Primary corner/indirect and direct free-kick takers from PIT status.

    Returns players with ``corners_and_indirect_freekicks_order == 1`` or
    ``direct_freekicks_order == 1`` on the latest visible ``player_status``
    row. Empty when those columns are all null (vaastav).
    """
    corners = _latest_status_orders(view, "corners_and_indirect_freekicks_order")
    freekicks = _latest_status_orders(view, "direct_freekicks_order")
    return {player for player, order in corners.items() if order == 1} | {
        player for player, order in freekicks.items() if order == 1
    }


def _latest_status_orders(view: PITView, column: str) -> dict[int, int | None]:
    """Latest PIT ``player_status`` order values keyed by ``player_key``."""
    status = (
        view.latest("player_status", ["season", "player_key"])
        .collect()
        .sort("available_at")
        .unique(subset=["player_key"], keep="last")
    )
    orders: dict[int, int | None] = {}
    if status.is_empty() or column not in status.columns:
        return orders
    for row in status.select("player_key", column).iter_rows(named=True):
        order = row[column]
        orders[int(row["player_key"])] = None if order is None else int(order)
    return orders


def _players_on_ordered_teams(view: PITView, column: str) -> set[int]:
    """Players on a team-season where some latest PIT ``column`` is non-null.

    Teams come from the latest ``players`` row per season, so a player who
    moved clubs counts against his club in each season he was staged.
    """
    roster = (
        view.latest("players", ["season", "player_key"])
        .select("season", "player_key", "team_key")
        .collect()
    )
    status = view.latest("player_status", ["season", "player_key"]).collect()
    if roster.is_empty() or status.is_empty() or column not in status.columns:
        return set()
    orders = status.select("season", "player_key", column)
    joined = roster.join(
        orders, on=["season", "player_key"], how="left", validate="1:1"
    )
    ordered = (
        joined.filter(pl.col(column).is_not_null())
        .select("season", "team_key")
        .unique()
    )
    on_ordered = joined.join(ordered, on=["season", "team_key"], how="semi")
    return {int(player) for player in on_ordered["player_key"]}


def _miss_takers(history: pl.DataFrame) -> set[int]:
    """Players with a visible ``penalties_missed > 0``."""
    if history.is_empty() or "penalties_missed" not in history.columns:
        return set()
    return {
        int(player)
        for player in history.filter(pl.col("penalties_missed") > 0)["player_key"]
    }


def mean_nineties(history: pl.DataFrame, window: int) -> dict[int, float]:
    """Mean minutes / 90 per fixture over each player's last ``window`` rows.

    Rows are ``appearance_history`` rows, zero-minute ones included (FPL
    lists unused squad members with 0 minutes), so this is the player's
    expected share of a fixture on the pitch over the same window that sets
    his rate. ``team_weights`` uses it to normalise team shares.
    """
    if history.is_empty():
        return {}
    grouped = (
        latest_rows(history, window)
        .group_by("player_key")
        .agg((pl.col("minutes").mean() / 90.0).alias("nineties"))
    )
    return {
        int(row["player_key"]): float(row["nineties"])
        for row in grouped.iter_rows(named=True)
    }


def team_weights(frame: pl.DataFrame) -> pl.DataFrame:
    """Add ``goal_weight`` / ``assist_weight``: rates over expected team involvement.

    Each per-90 rate is divided by its team-fixture's expected on-pitch total
    ``sum(rate * nineties)``, so the weights satisfy
    ``sum(weight * nineties) == 1`` in each team and fixture. Why: the
    simulator picks a scorer with probability proportional to
    ``goal_weight * minutes / 90`` against ``own_goal_weight`` (fitted as own
    goals per goal), so the on-pitch weights must total about 1 for that
    bucket to be calibrated. Dividing by the sum over every *listed* player
    instead let a squad member who never plays (position-prior rate, zero
    nineties) dilute every teammate's weight. With this normaliser such a
    player adds nothing to the total, so listing him leaves teammates
    unchanged, yet he keeps his own rate if a minutes draw puts him on.

    When nobody on the team has window minutes the plain rate share is used
    (e.g. Understat-only history), and when every rate is 0 the team splits
    evenly.

    Args:
        frame: Columns ``fixture_id``, ``team_key``, ``goal_rate``,
            ``assist_rate`` and ``nineties`` (``mean_nineties``).

    Returns:
        ``frame`` with ``goal_weight`` and ``assist_weight`` added.
    """
    team = ("fixture_id", "team_key")
    squad = pl.len().over(*team)
    weights: list[pl.Expr] = []
    for rate, name in (("goal_rate", "goal_weight"), ("assist_rate", "assist_weight")):
        on_pitch = (pl.col(rate) * pl.col("nineties")).sum().over(*team)
        listed = pl.col(rate).sum().over(*team)
        weights.append(
            pl.when(on_pitch > 0)
            .then(pl.col(rate) / on_pitch)
            .when(listed > 0)
            .then(pl.col(rate) / listed)
            .otherwise(1.0 / squad)
            .alias(name)
        )
    return frame.with_columns(weights)


def validated_involvement(frame: pl.DataFrame) -> pl.DataFrame:
    """Validate an involvement frame against ``InvolvementSchema``."""
    checked = InvolvementSchema.validate(frame)
    checked = require_dataframe(checked)
    return checked
