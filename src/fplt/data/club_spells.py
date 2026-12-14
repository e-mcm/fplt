"""A player's club as of each past fixture, read through a ``PITView``.

``players`` is PIT-versioned: a mid-season mover has one row per club spell
(vaastav, design §4.5) or per capture (live FPL). ``view.latest("players",
["season", "player_key"])`` is his club *now*. Joining that onto past
``player_fixture_stats`` rows labels every match before the move with a club
he was not at, so home / away, opponent and team totals derived from it are
wrong (bug kind ``meaning``). History code attaches the club here instead.
"""

from __future__ import annotations

import polars as pl

from fplt.data.pit import PITView

_PLAYER = ["season", "player_key"]
_FIXTURE = ["season", "fixture_id"]


def club_spells(players: pl.DataFrame) -> pl.DataFrame:
    """Collapse ``players`` rows to one row per club spell.

    Args:
        players: Rows shaped like ``PlayersSchema`` (needs ``season``,
            ``player_key``, ``team_key`` and ``available_at``).

    Returns:
        ``season``, ``player_key``, ``team_key`` and ``spell_from`` (the
        ``available_at`` of the first row of the spell), sorted by
        ``spell_from``. A return to an earlier club is a new spell.
    """
    ordered = players.select(*_PLAYER, "team_key", "available_at").sort(
        [*_PLAYER, "available_at"]
    )
    changed = pl.col("team_key") != pl.col("team_key").shift(1).over(_PLAYER)
    return (
        ordered.filter(changed.fill_null(True))
        .rename({"available_at": "spell_from"})
        .sort("spell_from")
    )


def with_club_at_fixture(view: PITView, rows: pl.DataFrame) -> pl.DataFrame:
    """Add ``team_key``: each row's club in its fixture, null when not provable.

    Same rule as the outcome table (``fplt.data.outcomes``, design §7.2), read
    through the view. The club is the latest visible ``players`` spell that
    started at or before the kickoff: staging stamps a move at the deadline
    of the first gameweek at the new club (vaastav) or at the capture that
    saw it (live), both before that gameweek's kickoffs. When that club is
    not a side of the fixture (no ``players`` row that early, e.g. history
    backfilled before the first capture, or a move staged late), the club is
    still proven if exactly one side of the fixture is among the player's
    visible clubs that season. Otherwise ``team_key`` is null: callers drop
    the row or treat the side as unknown, never guess from the latest club.

    Args:
        view: PIT view exposing ``players`` (``team_key``) and ``fixtures``
            (``kickoff_time``, ``team_h_key``, ``team_a_key``).
        rows: Player-fixture rows with ``season``, ``player_key`` and
            ``fixture_id``; must not already carry ``team_key``.

    Returns:
        ``rows`` in the same order with ``team_key`` added.

    Raises:
        ValueError: ``rows`` already has a ``team_key`` column.
    """
    if "team_key" in rows.columns:
        raise ValueError("with_club_at_fixture: rows already carry team_key")
    spells = club_spells(view.table("players").collect()).rename({"team_key": "_club"})
    clubs = spells.group_by(_PLAYER).agg(pl.col("_club").unique().alias("_clubs"))
    sides = (
        view.latest("fixtures", _FIXTURE)
        .select(
            *_FIXTURE,
            pl.col("kickoff_time").alias("_kickoff"),
            pl.col("team_h_key").alias("_home"),
            pl.col("team_a_key").alias("_away"),
        )
        .collect()
    )
    home, away = pl.col("_home"), pl.col("_away")
    was_home = pl.col("_clubs").list.contains(home).fill_null(False)
    was_away = pl.col("_clubs").list.contains(away).fill_null(False)
    return (
        rows.with_row_index("_row")
        .join(sides, on=_FIXTURE, how="left", validate="m:1")
        .sort("_kickoff")
        .join_asof(
            spells,
            left_on="_kickoff",
            right_on="spell_from",
            by=_PLAYER,
            strategy="backward",
            check_sortedness=False,  # both sides sorted on the time key above
        )
        .join(clubs, on=_PLAYER, how="left", validate="m:1")
        .with_columns(
            pl.when((pl.col("_club") == home) | (pl.col("_club") == away))
            .then(pl.col("_club"))
            .when(was_home & ~was_away)
            .then(home)
            .when(was_away & ~was_home)
            .then(away)
            .alias("team_key")
        )
        .sort("_row")
        .drop("_row", "_kickoff", "_home", "_away", "_club", "_clubs", "spell_from")
    )
