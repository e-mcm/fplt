"""unique_appearances collapses snapshot copies (#609)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from fplt.data.appearances import unique_appearances

_T = datetime(2026, 12, 1, 18, tzinfo=UTC)


def _stats(rows: list[tuple[int, int, int, int, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": ["2026-27"] * len(rows),
            "player_key": [r[0] for r in rows],
            "fixture_id": [r[1] for r in rows],
            "gw": [r[2] for r in rows],
            "total_points": [r[3] for r in rows],
            "available_at": [r[4] for r in rows],
        }
    )


def test_collapses_copies_and_keeps_newest_values() -> None:
    frame = _stats(
        [
            (1, 10, 1, 2, _T - timedelta(days=30)),
            (1, 10, 1, 2, _T),
            (1, 10, 1, 3, _T + timedelta(minutes=15)),  # FPL correction
            (2, 10, 1, 1, _T),
        ]
    )
    out = unique_appearances(frame)
    assert out.height == 2
    row = out.filter(pl.col("player_key") == 1).row(0, named=True)
    assert row["total_points"] == 3
    assert row["available_at"] == _T + timedelta(minutes=15)
    assert row["first_seen_at"] == _T - timedelta(days=30)


def test_first_seen_orders_fixtures_when_stamps_tie() -> None:
    # Recaptured season: every copy carries the latest stamp _T, so only the
    # first-seen stamp says GW1 came before GW2 (fixture ids out of GW order).
    frame = _stats(
        [
            (1, 20, 2, 5, _T - timedelta(days=7)),
            (1, 30, 1, 9, _T - timedelta(days=14)),
            (1, 20, 2, 5, _T),
            (1, 30, 1, 9, _T),
        ]
    )
    out = unique_appearances(frame)
    assert out["gw"].to_list() == [1, 2]
    assert out.sort("available_at", maintain_order=True)["available_at"].n_unique() == 1


def test_empty_frame_and_missing_columns() -> None:
    empty = _stats([])
    assert unique_appearances(empty).is_empty()
    assert "first_seen_at" in unique_appearances(empty).columns
    with pytest.raises(ValueError, match="available_at"):
        unique_appearances(empty.drop("available_at"))
