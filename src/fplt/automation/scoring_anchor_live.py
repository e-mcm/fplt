"""Fetch real public FPL teams and run the scoring anchor on staged outcomes.

The network half of the scoring anchor: read the top of a classic league
through ``FPLClient``, fetch each entry's public picks, transfers and
history, and hand them to ``reconcile_scoring`` with the staged ``players``
and outcomes of the season's checked gameweeks.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, cast

import polars as pl

from fplt.analysis.this_week import latest_rows
from fplt.automation.post_gw_lines import gw_outcomes
from fplt.automation.scoring_anchor import EntryPayloads, reconcile_scoring
from fplt.data.fpl_client import FPLAPIError, FPLClient
from fplt.data.overall_rank import OVERALL_LEAGUE_ID, page_for_rank
from fplt.data.store import DataStore
from fplt.types import GWKey

logger = logging.getLogger(__name__)

__all__ = ["fetch_entry_payloads", "run_scoring_anchor", "top_entries"]


def top_entries(client: FPLClient, *, league_id: int, teams: int) -> list[int]:
    """Return the entry ids of the top ``teams`` rows of a classic league.

    Args:
        client: FPL API client (public endpoints only).
        league_id: Classic league id (Overall is ``314``).
        teams: Number of entries, from rank 1 down.

    Returns:
        ``teams`` entry ids in standings order.

    Raises:
        FPLAPIError: ``teams`` is below 1, or the standings hold fewer rows.
    """
    if teams < 1:
        raise FPLAPIError(f"scoring anchor needs at least one team, got {teams}")
    ids: list[int] = []
    for page in range(1, page_for_rank(teams) + 1):
        payload = client.classic_league_standings(league_id, page_standings=page)
        standings = cast(dict[str, Any], payload.get("standings") or {})
        ids.extend(
            int(row["entry"])
            for row in cast(list[dict[str, Any]], standings.get("results") or [])
        )
    if len(ids) < teams:
        raise FPLAPIError(
            f"league {league_id} standings returned {len(ids)} entries, "
            f"fewer than the {teams} requested"
        )
    return ids[:teams]


def fetch_entry_payloads(
    client: FPLClient, entry_ids: Sequence[int], gws: Sequence[int]
) -> list[EntryPayloads]:
    """Fetch public picks, transfers and history for each entry.

    Args:
        client: FPL API client (public endpoints only).
        entry_ids: FPL manager entry ids.
        gws: Finished gameweeks to fetch picks for.

    Returns:
        One ``EntryPayloads`` per entry, in ``entry_ids`` order.

    Raises:
        FPLAPIError: Any request failed. Nothing is skipped: an entry with no
            picks for a gameweek fails the fetch.
    """
    out: list[EntryPayloads] = []
    for entry_id in entry_ids:
        logger.info("scoring anchor: fetching entry=%s gws=%s", entry_id, len(gws))
        out.append(
            EntryPayloads(
                entry_id=entry_id,
                picks_by_gw={gw: client.entry_picks(entry_id, gw) for gw in gws},
                transfers=client.entry_transfers(entry_id),
                history=client.entry_history(entry_id),
            )
        )
    return out


def run_scoring_anchor(
    store: DataStore,
    client: FPLClient,
    *,
    season: str,
    teams: int,
    league_id: int = OVERALL_LEAGUE_ID,
) -> pl.DataFrame:
    """Reconcile the repo scorer against FPL for the top teams of a league.

    Gameweeks are the season's staged ``gameweeks`` rows with
    ``data_checked`` true; outcomes are staged ``player_fixture_outcomes``
    summed per player-GW (the post_gw ``actual`` line's inputs).

    Args:
        store: Staged tables (``gameweeks``, ``players``,
            ``player_fixture_outcomes``).
        client: FPL API client (public endpoints only).
        season: Season label; must be the season the API is serving.
        teams: Number of entries from the top of the league.
        league_id: Classic league id (default: Overall).

    Returns:
        ``ScoringAnchorSchema`` rows, one per entry × gameweek, all ``match``.

    Raises:
        ScoringAnchorError: No checked gameweek for ``season``, or a
            team-gameweek is a mismatch or unscored.
        FPLAPIError: A fetch failed.
    """
    gameweeks = store.read("gameweeks").filter(
        (pl.col("season") == season) & pl.col("data_checked")
    )
    gws = sorted(int(gw) for gw in gameweeks["gw"].unique())
    entries = (
        fetch_entry_payloads(
            client, top_entries(client, league_id=league_id, teams=teams), gws
        )
        if gws
        else []
    )
    return reconcile_scoring(
        season=season,
        gws=gws,
        entries=entries,
        players=latest_rows(store.read("players"), "player_key", season=season),
        outcomes=gw_outcomes(store, GWKey(season, gws[-1] if gws else 1)),
    )
