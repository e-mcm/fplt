"""Scoring anchor: rescore real public FPL teams and compare with FPL's points.

Every decision metric in the repo rests on ``score_gameweek`` applied to
staged outcomes. FPL publishes the points of every team, so a real team's
picks give an independent truth: rescore them with the repo scorer and the
result must equal FPL's own gameweek points net of the transfer cost. A
difference means the scorer (autosubs, captaincy, chips), the staged
outcomes or the picks conversion is wrong.

``reconcile_scoring`` takes payloads that were already fetched; it reads no
network and no store. Nothing is skipped: every requested entry × gameweek
is a row, and a row that is not an exact match raises ``ScoringAnchorError``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import polars as pl

from fplt.automation.post_gw_actual import actual_decisions
from fplt.optimise.realised import score_gameweek
from fplt.schemas.scoring_anchor import (
    ANCHOR_MATCH,
    ANCHOR_MISMATCH,
    ANCHOR_UNSCORED,
    ScoringAnchorSchema,
)
from fplt.utils.frames import require_dataframe

__all__ = ["EntryPayloads", "ScoringAnchorError", "reconcile_scoring"]

_ERROR_EXAMPLES = 5


@dataclass(frozen=True)
class EntryPayloads:
    """Public FPL API payloads for one entry, as fetched.

    Attributes:
        entry_id: FPL manager entry id.
        picks_by_gw: ``{gw: entry/{id}/event/{gw}/picks payload}``.
        transfers: ``entry/{id}/transfers`` rows.
        history: ``entry/{id}/history`` payload (``current[]`` is read).
    """

    entry_id: int
    picks_by_gw: Mapping[int, Mapping[str, Any]]
    transfers: Sequence[Mapping[str, Any]]
    history: Mapping[str, Any]


class ScoringAnchorError(ValueError):
    """A team-gameweek did not rescore to FPL's points, or was not scored.

    Attributes:
        table: The full ``ScoringAnchorSchema`` table, matches included.
    """

    def __init__(self, message: str, table: pl.DataFrame) -> None:
        """Keep the reconciliation table beside the message."""
        super().__init__(message)
        self.table = table


def reconcile_scoring(
    *,
    season: str,
    gws: Sequence[int],
    entries: Sequence[EntryPayloads],
    players: pl.DataFrame,
    outcomes: pl.DataFrame,
) -> pl.DataFrame:
    """Rescore each entry × gameweek and compare with FPL's official points.

    Official points are ``points - event_transfers_cost`` from the entry
    history; rescored points are ``score_gameweek`` on the picks payload
    converted by ``actual_decisions`` (same autosubs, vice cover and chip).

    Args:
        season: Season label of ``players`` and ``outcomes``.
        gws: Gameweeks to reconcile (finished, with staged outcomes).
        entries: Fetched payloads, one per entry.
        players: Staged ``players`` rows for ``season``, one per
            ``player_key`` (``element_id``, ``player_key``, ``position``).
        outcomes: ``gw`` / ``player_key`` / ``actual_pts`` / ``actual_minutes``
            per player-GW (DGW fixtures summed).

    Returns:
        ``ScoringAnchorSchema`` rows, one per entry × gameweek, all ``match``.

    Raises:
        ScoringAnchorError: Nothing to reconcile, or a row is a ``mismatch``
            or ``unscored`` (names season, gameweek and entry; carries the
            full table as ``.table``).
    """
    staged_gws = set(outcomes["gw"].unique().to_list())
    rows = [
        _row(season, gw, entry, players, outcomes, staged=gw in staged_gws)
        for entry in entries
        for gw in gws
    ]
    table = require_dataframe(
        ScoringAnchorSchema.validate(
            pl.DataFrame(
                rows,
                schema={
                    "season": pl.Utf8(),
                    "gw": pl.Int64(),
                    "entry_id": pl.Int64(),
                    "chip": pl.Utf8(),
                    "official_points": pl.Int64(),
                    "rescored_points": pl.Int64(),
                    "diff": pl.Int64(),
                    "status": pl.Utf8(),
                    "reason": pl.Utf8(),
                },
            )
        )
    )
    if table.is_empty():
        raise ScoringAnchorError(
            f"scoring anchor {season}: no entry × gameweek to reconcile", table
        )
    bad = table.filter(pl.col("status") != ANCHOR_MATCH)
    if not bad.is_empty():
        examples = "; ".join(
            f"gw={r['gw']} entry={r['entry_id']} {r['status']}: "
            + (
                str(r["reason"])
                if r["status"] == ANCHOR_UNSCORED
                else f"rescored {r['rescored_points']} != "
                f"official {r['official_points']}"
            )
            for r in bad.head(_ERROR_EXAMPLES).iter_rows(named=True)
        )
        raise ScoringAnchorError(
            f"scoring anchor {season}: {bad.height} of {table.height} "
            f"team-gameweeks are not an exact match ({examples})",
            table,
        )
    return table


def _row(
    season: str,
    gw: int,
    entry: EntryPayloads,
    players: pl.DataFrame,
    outcomes: pl.DataFrame,
    *,
    staged: bool,
) -> dict[str, object]:
    """One entry × gameweek: official points, rescored points and status."""
    payload = entry.picks_by_gw.get(gw)
    official = _official_points(entry.history, gw)
    row: dict[str, object] = {
        "season": season,
        "gw": gw,
        "entry_id": entry.entry_id,
        "chip": (payload or {}).get("active_chip") or None,
        "official_points": official,
        "rescored_points": None,
        "diff": None,
        "status": ANCHOR_UNSCORED,
        "reason": None,
    }
    if official is None:
        return row | {
            "reason": "entry history has no points and transfer cost for the gameweek"
        }
    if payload is None:
        return row | {"reason": "no picks payload for the gameweek"}
    if not staged:
        return row | {"reason": "no staged outcomes for the gameweek"}
    try:
        # strict: an unusable week raises, so the frame is never ``None``.
        week = cast(
            pl.DataFrame,
            actual_decisions(
                season=season,
                picks_by_gw={gw: payload},
                transfers=entry.transfers,
                players=players,
                outcomes=outcomes,
                strict=True,
            ),
        )
        rescored = score_gameweek(week, hit=float(week["hit"][0]))
    except ValueError as exc:  # ActualLineError, or a squad with no valid XI
        return row | {"reason": str(exc)}
    diff = rescored - official
    return row | {
        "rescored_points": rescored,
        "diff": diff,
        "status": ANCHOR_MATCH if diff == 0 else ANCHOR_MISMATCH,
    }


def _official_points(history: Mapping[str, Any], gw: int) -> int | None:
    """FPL's points for ``gw`` net of the transfer cost (``None`` when absent)."""
    current = history.get("current")
    for item in cast(list[Any], current) if isinstance(current, list) else []:
        event = cast(dict[str, Any], item) if isinstance(item, dict) else {}
        if event.get("event") != gw:
            continue
        points, cost = event.get("points"), event.get("event_transfers_cost")
        # No default for a missing transfer cost: the row is unscored instead.
        return None if points is None or cost is None else int(points) - int(cost)
    return None
