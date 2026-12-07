"""Crowd features from staged ``player_transfers`` (FPL ownership and transfers).

The crowd reacts to team news (injury, rotation, a dropped starter) before
the deadline, so net transfers into a gameweek carry availability signal that
history-only seasons have no flags for. Raw counts grow with the game, so
both columns are fractions of all managers: every squad has 15 players, so
``sum(selected) / 15`` is the manager count for that season and gameweek.
"""

from __future__ import annotations

import polars as pl

from fplt.data.pit import PITView
from fplt.features.registry import feature
from fplt.models.universe import player_fixtures
from fplt.schemas.features import CrowdTransfersFeatureSchema
from fplt.types import GWKey

CROWD_COLUMNS: list[str] = ["crowd_ownership", "crowd_net_transfers"]
_SQUAD_SIZE = 15


def crowd_shares(view: PITView) -> pl.DataFrame:
    """Per ``(season, gw, player_key)`` ownership and net transfers as shares.

    Args:
        view: Deadline view; only ``player_transfers`` rows visible in it count.

    Returns:
        Columns ``season``, ``gw``, ``player_key`` and ``CROWD_COLUMNS``
        (``PlayerTransfersSchema`` rows, latest per key, then normalised).
    """
    rows = (
        view.latest("player_transfers", by=["season", "gw", "player_key"])
        .select("season", "gw", "player_key", "transfers_balance", "selected")
        .collect()
    )
    managers = (pl.col("selected").sum().over("season", "gw") / _SQUAD_SIZE).cast(
        pl.Float64
    )
    return rows.select(
        pl.col("season").cast(pl.String),
        pl.col("gw").cast(pl.Int64),
        pl.col("player_key").cast(pl.Int64),
        pl.when(managers > 0)
        .then(pl.col("selected") / managers)
        .alias("crowd_ownership"),
        pl.when(managers > 0)
        .then(pl.col("transfers_balance") / managers)
        .alias("crowd_net_transfers"),
    ).sort("season", "player_key", "gw")


def attach_crowd(rows: pl.DataFrame, shares: pl.DataFrame) -> pl.DataFrame:
    """Join each row's latest crowd shares at or before its gameweek.

    Args:
        rows: Frame with ``season``, ``gw`` and ``player_key``.
        shares: Output of ``crowd_shares``.

    Returns:
        ``rows`` (same order) with ``CROWD_COLUMNS``; null where no share
        row exists for that player earlier in the season.
    """
    keyed = rows.with_columns(
        pl.col("season").cast(pl.String),
        pl.col("gw").cast(pl.Int64),
        pl.col("player_key").cast(pl.Int64),
        pl.int_range(pl.len()).alias("_row"),
    )
    joined = keyed.sort("gw").join_asof(
        shares.sort("gw"),
        on="gw",
        by=["season", "player_key"],
        strategy="backward",
        check_sortedness=False,  # both sides sorted on gw just above
    )
    return joined.sort("_row").drop("_row")


@feature(
    name="crowd_transfers",
    version=1,
    grain="player_fixture",
    inputs=["players", "player_transfers", "fixtures"],
    schema=CrowdTransfersFeatureSchema,
)
def crowd_transfers_v1(view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
    """Crowd ownership and net transfers for each horizon fixture.

    A target gameweek beyond the deadline gets the latest visible gameweek's
    shares (its own row is not published yet).
    """
    keys = player_fixtures(view, horizon).select(
        "season", "gw", "player_key", "fixture_id"
    )
    if keys.is_empty():
        return pl.DataFrame(
            schema={"player_key": pl.Int64(), "fixture_id": pl.Int64()}
            | {column: pl.Float64() for column in CROWD_COLUMNS}
        )
    return attach_crowd(keys, crowd_shares(view)).select(
        pl.col("player_key").cast(pl.Int64),
        pl.col("fixture_id").cast(pl.Int64),
        *CROWD_COLUMNS,
    )
