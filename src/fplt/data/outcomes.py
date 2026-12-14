"""Stage curated actuals for the ledger view (design §7.2 / data model §3.6).

``player_fixture_outcomes`` and ``fixture_outcomes`` are derived from staged
``player_fixture_stats`` / ``fixtures`` once the target gameweek is
``data_checked``. Corrections re-stage and land in a new curated build rather
than rewriting prediction rows.
"""

from __future__ import annotations

import logging

import polars as pl

from fplt.data.invariants import check_fixture_minutes
from fplt.data.store import DataStore
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.outcomes import FixtureOutcomesSchema, PlayerFixtureOutcomesSchema
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

_MAX_NAMED_PLAYERS = 20


class OutcomeClubError(ValueError):
    """An outcome row's club is unknown or is not a side of its fixture."""


def build_player_fixture_outcomes(store: DataStore) -> pl.DataFrame:
    """Build ``player_fixture_outcomes`` for data-checked gameweeks.

    Uses the latest ``player_fixture_stats`` row per
    ``(season, gw, player_key, fixture_id)`` (same semantics the old
    ``fill_actuals`` join used). ``team_key`` is the player's club in that
    fixture (design §7.2): the ``players`` row in force at kickoff or, when
    that club is not a side of the fixture, the one side that is among the
    player's clubs that season.

    Args:
        store: Staged tables including stats, gameweeks, players and fixtures.

    Returns:
        Rows matching ``PlayerFixtureOutcomesSchema`` (possibly empty).

    Raises:
        OutcomeClubError: A row's club cannot be proven from ``players`` and
            ``fixtures``.
        StagingInvariantError: A row has more than ``MAX_FIXTURE_MINUTES``
            minutes.
    """
    checked = _checked_gameweeks(store)
    if checked.is_empty():
        return pl.DataFrame(schema=_player_outcomes_polars())
    stats = (
        store.read("player_fixture_stats")
        .sort("available_at")
        .unique(subset=["season", "gw", "player_key", "fixture_id"], keep="last")
    )
    fixtures = store.read("fixtures")
    rows = stats.join(checked, on=["season", "gw"], how="inner", validate="m:1")
    frame = (
        _with_club_at_fixture(rows, store.read("players"), fixtures)
        .with_columns(pl.lit(SCHEMA_VERSION).alias("schema_version"))
        .select(
            "season",
            "gw",
            "fixture_id",
            "player_key",
            "team_key",
            pl.col("total_points").alias("pts"),
            "minutes",
            pl.col("goals_scored").alias("goals"),
            "assists",
            "clean_sheets",
            "available_at",
            "schema_version",
            "source",
        )
    )
    check_clubs_are_fixture_sides(frame, fixtures)
    check_fixture_minutes(frame, "player_fixture_outcomes")
    checked_frame = PlayerFixtureOutcomesSchema.validate(frame)
    checked_frame = require_dataframe(checked_frame)
    return checked_frame


def check_clubs_are_fixture_sides(
    outcomes: pl.DataFrame, fixtures: pl.DataFrame
) -> None:
    """Raise unless every outcome row's club is a side of its fixture.

    Kind guard for the club-as-of-fixture grain: a player's realised stats
    belong to the club he played for in that fixture, so ``team_key`` must be
    the fixture's home or away club. A null club (not provable) and a fixture
    that is not staged fail too.

    Args:
        outcomes: Rows with the ``PlayerFixtureOutcomesSchema`` key columns,
            ``gw`` and ``team_key`` (``team_key`` may still be null here).
        fixtures: Staged ``fixtures`` rows (``FixturesSchema``).

    Raises:
        OutcomeClubError: Naming the table, seasons, gameweeks and players.
    """
    bad = (
        outcomes.select("season", "gw", "fixture_id", "player_key", "team_key")
        .join(
            _fixture_sides(fixtures),
            on=["season", "fixture_id"],
            how="left",
            validate="m:1",
        )
        .filter(
            ~(
                (pl.col("team_key") == pl.col("team_h_key"))
                | (pl.col("team_key") == pl.col("team_a_key"))
            ).fill_null(False)
        )
        .sort("season", "gw", "player_key", "fixture_id")
    )
    if bad.is_empty():
        return
    gameweeks = [
        f"{season} GW{sorted(set(gws))} ({len(gws)} rows)"
        for season, gws in bad.group_by("season", maintain_order=True).agg("gw").rows()
    ]
    players = bad["player_key"].unique(maintain_order=True).to_list()
    more = len(players) - _MAX_NAMED_PLAYERS
    first = bad.row(0, named=True)
    raise OutcomeClubError(
        f"player_fixture_outcomes: {bad.height} rows for {len(players)} players "
        "have a club that is not a side of the fixture (None = no players row "
        "proves the club; vaastav seasons need players restaged at "
        "STAGING_VERSION 12+); "
        f"gameweeks: {'; '.join(gameweeks)}; "
        f"player_keys: {players[:_MAX_NAMED_PLAYERS]}"
        f"{f' and {more} more' if more > 0 else ''}; "
        f"first: {first['season']} GW{first['gw']} player_key "
        f"{first['player_key']} club {first['team_key']} fixture "
        f"{first['fixture_id']} ({first['team_h_key']} v {first['team_a_key']})"
    )


def _fixture_sides(fixtures: pl.DataFrame) -> pl.DataFrame:
    """Latest home club, away club and kickoff per ``(season, fixture_id)``."""
    return (
        fixtures.sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
        .select("season", "fixture_id", "team_h_key", "team_a_key", "kickoff_time")
    )


def _with_club_at_fixture(
    rows: pl.DataFrame, players: pl.DataFrame, fixtures: pl.DataFrame
) -> pl.DataFrame:
    """Add ``team_key``: each row's club in its fixture, null when not provable.

    ``players`` holds one row per capture or club spell, so the row in force
    at kickoff is the club the player turned out for. When that club is not a
    side of the fixture (no ``players`` row that early, or a move staged
    late), the club is still proven if exactly one side of the fixture is
    among the player's clubs that season. Using the latest ``players`` row
    for every fixture labelled a mover's earlier matches with his later club
    (grain bug).
    """
    spells = players.select(
        "season",
        "player_key",
        pl.col("team_key").alias("_club"),
        pl.col("available_at").alias("_club_at"),
    ).sort("_club_at")
    clubs = spells.group_by("season", "player_key").agg(
        pl.col("_club").unique().alias("_clubs")
    )
    home = pl.col("team_h_key")
    away = pl.col("team_a_key")
    was_home = pl.col("_clubs").list.contains(home).fill_null(False)
    was_away = pl.col("_clubs").list.contains(away).fill_null(False)
    return (
        rows.join(
            _fixture_sides(fixtures),
            on=["season", "fixture_id"],
            how="left",
            validate="m:1",
        )
        .sort("kickoff_time")
        .join_asof(
            spells,
            left_on="kickoff_time",
            right_on="_club_at",
            by=["season", "player_key"],
            strategy="backward",
            check_sortedness=False,  # both sides sorted on the time key above
        )
        .join(clubs, on=["season", "player_key"], how="left", validate="m:1")
        .with_columns(
            pl.when((pl.col("_club") == home) | (pl.col("_club") == away))
            .then(pl.col("_club"))
            .when(was_home & ~was_away)
            .then(home)
            .when(was_away & ~was_home)
            .then(away)
            .alias("team_key")
        )
    )


def build_fixture_outcomes(store: DataStore) -> pl.DataFrame:
    """Build ``fixture_outcomes`` for data-checked gameweeks with scores.

    Args:
        store: Staged tables including fixtures and gameweeks.

    Returns:
        Rows matching ``FixtureOutcomesSchema`` (possibly empty).
    """
    checked = _checked_gameweeks(store)
    if checked.is_empty():
        return pl.DataFrame(schema=_fixture_outcomes_polars())
    fixtures = (
        store.read("fixtures")
        .sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
        .filter(
            pl.col("team_h_score").is_not_null() & pl.col("team_a_score").is_not_null()
        )
    )
    frame = (
        fixtures.join(checked, on=["season", "gw"], how="inner", validate="m:1")
        .with_columns(pl.lit(SCHEMA_VERSION).alias("schema_version"))
        .select(
            "season",
            "gw",
            "fixture_id",
            "team_h_key",
            "team_a_key",
            "team_h_score",
            "team_a_score",
            "available_at",
            "schema_version",
            "source",
        )
    )
    checked_frame = FixtureOutcomesSchema.validate(frame)
    checked_frame = require_dataframe(checked_frame)
    return checked_frame


def stage_outcomes(store: DataStore) -> dict[str, pl.DataFrame]:
    """Write both outcomes tables into ``store`` and return the frames.

    Args:
        store: Staged data root to read from and write into.

    Returns:
        Mapping of table name to the staged frame (empty tables are skipped).
    """
    written: dict[str, pl.DataFrame] = {}
    player = build_player_fixture_outcomes(store)
    if not player.is_empty():
        written["player_fixture_outcomes"] = store.write(
            "player_fixture_outcomes", player
        )
    fixture = build_fixture_outcomes(store)
    if not fixture.is_empty():
        written["fixture_outcomes"] = store.write("fixture_outcomes", fixture)
    logger.info(
        "staged outcomes player_fixture=%s fixture=%s",
        written.get("player_fixture_outcomes", pl.DataFrame()).height,
        written.get("fixture_outcomes", pl.DataFrame()).height,
    )
    return written


def _checked_gameweeks(store: DataStore) -> pl.DataFrame:
    """Latest ``(season, gw)`` rows whose ``data_checked`` flag is true."""
    return (
        store.read("gameweeks")
        .filter(pl.col("data_checked"))
        .sort("available_at")
        .unique(subset=["season", "gw"], keep="last")
        .select("season", "gw")
    )


def _player_outcomes_polars() -> dict[str, pl.DataType]:
    from fplt.schemas.staged import POLARS_SCHEMAS

    return POLARS_SCHEMAS["player_fixture_outcomes"]


def _fixture_outcomes_polars() -> dict[str, pl.DataType]:
    from fplt.schemas.staged import POLARS_SCHEMAS

    return POLARS_SCHEMAS["fixture_outcomes"]
