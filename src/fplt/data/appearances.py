"""Collapse snapshot copies of ``player_fixture_stats`` to one row per appearance.

Live FPL captures restage every played fixture at each capture, so a visible
player-fixture can have hundreds of identical rows (#609). Anything that sums,
counts, or rolls over appearances must collapse those copies first.
"""

from __future__ import annotations

import polars as pl

APPEARANCE_KEYS: tuple[str, ...] = ("season", "player_key", "fixture_id")


def unique_appearances(stats: pl.DataFrame) -> pl.DataFrame:
    """Return one row per ``(season, player_key, fixture_id)``.

    Values come from the newest row, so a later FPL correction wins. The added
    ``first_seen_at`` column is the earliest ``available_at`` of the
    appearance. Sort on it, not on ``available_at``, to put appearances in
    match order: once a season is recaptured, every copy carries the latest
    capture stamp and ``available_at`` no longer orders fixtures.

    Args:
        stats: Rows shaped like ``PlayerFixtureStatsSchema`` (needs the three
            key columns and ``available_at``).

    Returns:
        The collapsed frame, sorted by ``player_key``, ``first_seen_at``,
        ``season``, ``gw``, ``fixture_id``.

    Raises:
        ValueError: A key column or ``available_at`` is missing.
    """
    keys = list(APPEARANCE_KEYS)
    missing = [c for c in (*keys, "available_at") if c not in stats.columns]
    if missing:
        raise ValueError(f"unique_appearances needs columns {missing}")
    collapsed = (
        stats.with_columns(
            pl.col("available_at").min().over(keys).alias("first_seen_at")
        )
        .sort("available_at", maintain_order=True)
        .unique(subset=keys, keep="last", maintain_order=True)
    )
    order = [
        c
        for c in ("player_key", "first_seen_at", "season", "gw", "fixture_id")
        if c in collapsed.columns
    ]
    return collapsed.sort(order)
