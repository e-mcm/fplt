"""Pandera schema for the scoring anchor (rescored vs official team points)."""

from __future__ import annotations

import pandera.polars as pa

ANCHOR_MATCH = "match"
ANCHOR_MISMATCH = "mismatch"
ANCHOR_UNSCORED = "unscored"


class ScoringAnchorSchema(pa.DataFrameModel):
    """One row per season × gameweek × public FPL entry.

    Built by ``fplt.automation.scoring_anchor.reconcile_scoring``: the repo
    scorer's points for a real team beside FPL's own points for it.
    """

    season: str
    gw: int = pa.Field(ge=1, le=38)
    entry_id: int = pa.Field(description="FPL manager entry id (public).")
    chip: str = pa.Field(
        nullable=True, description="Chip active that gameweek per the picks payload."
    )
    official_points: int = pa.Field(
        nullable=True,
        description="FPL's gameweek points net of the transfer cost, from the "
        "entry history; null when the history has no points or no transfer "
        "cost for the gameweek.",
    )
    rescored_points: int = pa.Field(
        nullable=True,
        description="score_gameweek on the entry's picks and staged outcomes, "
        "net of the transfer cost; null when status is unscored.",
    )
    diff: int = pa.Field(
        nullable=True,
        description="rescored_points - official_points; null when either is null.",
    )
    status: str = pa.Field(
        isin=[ANCHOR_MATCH, ANCHOR_MISMATCH, ANCHOR_UNSCORED],
        description="match (diff 0), mismatch (diff not 0) or unscored (no "
        "comparison was possible; see reason).",
    )
    reason: str = pa.Field(
        nullable=True, description="Why the row is unscored; null otherwise."
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "entry_id"]  # noqa: RUF012
