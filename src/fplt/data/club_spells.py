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
    """Add ``team_key``: each row's club as of its fixture's kickoff.

    The club is the latest visible ``players`` spell that started at or
    before the kickoff. Staging stamps a move at the deadline of the first
    gameweek at the new club (vaastav) or at the capture that saw it (live),
    both before that gameweek's kickoffs. When no spell starts by the kickoff
    (history backfilled before the first capture, or a fixture without a
    kickoff time) the player's earliest visible spell in that season is used:
    it is the closest known club, and unlike the latest row it does not move
    when he later changes club.

    Args:
        view: PIT view exposing ``players`` (``team_key``) and ``fixtures``
            (``kickoff_time``).
        rows: Player-fixture rows with ``season``, ``player_key`` and
            ``fixture_id``; must not already carry ``team_key``.

    Returns:
        ``rows`` in the same order with ``team_key`` added (null when the
        player has no visible ``players`` row in that season).

    Raises:
        ValueError: ``rows`` already has a ``team_key`` column.
    """
    if "team_key" in rows.columns:
        raise ValueError("with_club_at_fixture: rows already carry team_key")
    spells = club_spells(view.table("players").collect())
    kickoffs = (
        view.latest("fixtures", _FIXTURE)
        .select(*_FIXTURE, pl.col("kickoff_time").alias("_kickoff"))
        .collect()
    )
    first = spells.unique(subset=_PLAYER, keep="first", maintain_order=True).select(
        *_PLAYER, pl.col("team_key").alias("_first_team")
    )
    keyed = rows.with_row_index("_row").join(
        kickoffs, on=_FIXTURE, how="left", validate="m:1"
    )
    return (
        keyed.sort("_kickoff")
        .join_asof(
            spells,
            left_on="_kickoff",
            right_on="spell_from",
            by=_PLAYER,
            strategy="backward",
            check_sortedness=False,
        )
        .join(first, on=_PLAYER, how="left", validate="m:1")
        .with_columns(pl.coalesce("team_key", "_first_team").alias("team_key"))
        .sort("_row")
        .drop("_row", "_kickoff", "spell_from", "_first_team")
    )
