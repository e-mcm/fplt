"""Conservation invariants for staged player–fixture rows (kind guard).

Checked where the rows are produced: ``stage_event_live``
(``player_fixture_stats``) and ``build_player_fixture_outcomes``
(``player_fixture_outcomes``). A broken invariant raises
``StagingInvariantError`` naming the table, season and gameweek; nothing is
dropped or repaired. Design: ``docs/design.md`` §4.5.
"""

from __future__ import annotations

import math
from typing import Any

import polars as pl

# FPL counts no stoppage time: a full match is 90 in every staged season
# (vaastav 2021-22..2025-26 and live 2026-27 GW1-15 all peak at exactly 90).
MAX_FIXTURE_MINUTES = 90


class StagingInvariantError(ValueError):
    """Staged player–fixture rows break a conservation invariant."""


def check_fixture_minutes(frame: pl.DataFrame, table: str) -> None:
    """Raise unless every row has at most ``MAX_FIXTURE_MINUTES`` minutes.

    A row above the bound holds more than one match: a whole-gameweek total
    staged on a fixture row, or two fixtures merged into one.

    Args:
        frame: Player–fixture rows with ``season``, ``gw``, ``player_key``,
            ``fixture_id`` and ``minutes`` (``PlayerFixtureStatsSchema`` or
            ``PlayerFixtureOutcomesSchema``).
        table: Staged table name, for the message.

    Raises:
        StagingInvariantError: Naming the table, seasons and gameweeks.
    """
    bad = frame.filter(pl.col("minutes") > MAX_FIXTURE_MINUTES).sort(
        "season", "gw", "player_key", "fixture_id"
    )
    if bad.is_empty():
        return
    where = "; ".join(
        f"{season} GW{sorted(set(gws))} ({len(gws)} rows)"
        for season, gws in bad.group_by("season", maintain_order=True).agg("gw").rows()
    )
    first = bad.row(0, named=True)
    raise StagingInvariantError(
        f"{table}: {bad.height} rows have more than {MAX_FIXTURE_MINUTES} "
        f"minutes in one fixture; {where}; first: {first['season']} "
        f"GW{first['gw']} player_key {first['player_key']} fixture "
        f"{first['fixture_id']} minutes {first['minutes']}"
    )


def check_rows_sum_to_total(
    rows: dict[int, dict[str, Any]], total: dict[str, Any], where: str
) -> None:
    """Raise unless a player's fixture rows sum to his gameweek total.

    Args:
        rows: Stat columns per ``fixture_id`` for one player and gameweek.
        total: The same stat columns for the whole gameweek. A null total
            needs every fixture value null.
        where: Table, season, gameweek and player, for the message.

    Raises:
        StagingInvariantError: Naming ``where``, the stat and both values.
    """
    for name, value in total.items():
        parts = {fixture_id: row[name] for fixture_id, row in rows.items()}
        present = [part for part in parts.values() if part is not None]
        if value is None:
            conserved = not present
        else:
            conserved = len(present) == len(parts) and math.isclose(
                sum(present), value, rel_tol=1e-9, abs_tol=1e-9
            )
        if not conserved:
            raise StagingInvariantError(
                f"{where}: fixture rows {name} {parts} do not sum to the "
                f"gameweek total {value}"
            )
