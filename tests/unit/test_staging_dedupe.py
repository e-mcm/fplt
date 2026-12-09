"""Stage-time collapse of unchanged player_fixture_stats copies (D2 / #609).

Live FPL captures restaged every played fixture at each capture, so a
player-fixture held hundreds of identical rows. Staging now keeps a row only
when its values change, with the earliest ``available_at`` of each unchanged
run. A later FPL correction remains a new row, so PIT reads are unchanged.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.data.store import DataStore, collapse_unchanged

_T = datetime(2026, 11, 1, 18, tzinfo=UTC)
_KEYS = ["season", "player_key", "fixture_id"]
# Minutes 0..41. Event times in the property test are integers in 0..40, so
# this is every distinct visibility the per-minute loop used to replay.
_CUTOFFS = pl.DataFrame(
    {"cutoff": [_T + timedelta(minutes=minute) for minute in range(42)]},
    schema={"cutoff": pl.Datetime("us", "UTC")},
)


def _stats(rows: list[tuple[int, int, int | None, datetime]]) -> pl.DataFrame:
    """``(player_key, total_points, bonus, available_at)`` rows for fixture 9."""
    return pl.DataFrame(
        {
            "season": ["2026-27"] * len(rows),
            "gw": [12] * len(rows),
            "player_key": [r[0] for r in rows],
            "fixture_id": [9] * len(rows),
            "minutes": [90] * len(rows),
            "total_points": [r[1] for r in rows],
            "bonus": [r[2] for r in rows],
            "available_at": [r[3] for r in rows],
            "source": ["fpl_api"] * len(rows),
        },
        schema_overrides={
            "bonus": pl.Int64(),
            "available_at": pl.Datetime("us", "UTC"),
        },
    )


def _latest_at_cutoffs(df: pl.DataFrame) -> pl.DataFrame:
    """Latest ``(player_key, total_points)`` at each precomputed cutoff.

    One cross join replaces replaying ``filter <= cutoff`` per minute. A
    cutoff with no visible row is absent on both sides, which matches two
    empty per-cutoff results.
    """
    return (
        df.select("player_key", "total_points", "available_at")
        .join(_CUTOFFS, how="cross")
        .filter(pl.col("available_at") <= pl.col("cutoff"))
        .sort("available_at")
        .group_by("cutoff", "player_key", maintain_order=True)
        .last()
        .sort("cutoff", "player_key")
        .select("cutoff", "player_key", "total_points")
    )


def test_collapse_keeps_earliest_copy_corrections_and_reverts() -> None:
    hours = [_T + timedelta(hours=h) for h in range(7)]
    frame = _stats(
        [
            (1, 6, None, hours[2]),  # copy (out of order on purpose)
            (1, 6, None, hours[0]),  # first seen
            (1, 6, None, hours[1]),  # copy
            (1, 8, 2, hours[3]),  # FPL correction: new row
            (1, 8, 2, hours[4]),  # copy of the correction
            (1, 6, None, hours[5]),  # revert to the old values: new row
            (2, 3, 0, hours[6]),  # another player
        ]
    )
    out = collapse_unchanged(frame, _KEYS)
    assert out.select("player_key", "total_points", "available_at").rows() == [
        (1, 6, hours[0]),
        (1, 8, hours[3]),
        (1, 6, hours[5]),
        (2, 3, hours[6]),
    ]


def test_collapse_nulls_equal_and_tiny_frames() -> None:
    one = _stats([(1, 6, None, _T)])
    assert collapse_unchanged(one, _KEYS).height == 1
    empty = one.clear()
    assert collapse_unchanged(empty, _KEYS).is_empty()
    # Null vs value is a change; null vs null is not.
    frame = _stats(
        [
            (1, 6, None, _T),
            (1, 6, None, _T + timedelta(hours=1)),
            (1, 6, 1, _T + timedelta(hours=2)),
        ]
    )
    assert collapse_unchanged(frame, _KEYS)["bonus"].to_list() == [None, 1]


def test_store_write_collapses_restaged_copies_incrementally(tmp_path: Path) -> None:
    """Regression for #609: each capture appended a full identical copy."""
    store = DataStore(tmp_path)
    for hour in range(4):
        store.write(
            "player_fixture_stats",
            _stats([(1, 6, 1, _T + timedelta(hours=hour))]),
        )
    staged = store.read("player_fixture_stats")
    assert staged.height == 1
    assert staged["available_at"].to_list() == [_T]  # earliest copy survives
    store.write("player_fixture_stats", _stats([(1, 9, 3, _T + timedelta(hours=5))]))
    staged = store.read("player_fixture_stats")
    assert staged["total_points"].to_list() == [6, 9]
    # As of before the correction the original values are still visible.
    before = staged.filter(pl.col("available_at") <= _T + timedelta(hours=4))
    assert before["total_points"].to_list() == [6]


def test_store_write_other_tables_keep_every_snapshot(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    for hour in range(3):
        store.write(
            "teams",
            pl.DataFrame(
                {
                    "season": ["2026-27"],
                    "team_key": [3],
                    "team_id": [1],
                    "name": ["Arsenal"],
                    "short_name": ["ARS"],
                    "available_at": [_T + timedelta(hours=hour)],
                    "source": ["fpl_api"],
                }
            ),
        )
    assert store.read("teams").height == 3


@settings(max_examples=60)
@given(
    st.lists(
        st.tuples(st.integers(1, 2), st.integers(0, 2), st.integers(0, 40)),
        min_size=1,
        max_size=25,
    )
)
def test_collapse_preserves_latest_visible_values_at_every_as_of(
    events: list[tuple[int, int, int]],
) -> None:
    """Property: PIT "latest row per appearance" is unchanged by the collapse."""
    rows: list[tuple[int, int, int | None, datetime]] = [
        (player, points, None, _T + timedelta(minutes=minute))
        for player, points, minute in events
    ]
    frame = _stats(rows).unique(
        subset=[*_KEYS, "available_at"], keep="last", maintain_order=True
    )
    out = collapse_unchanged(frame, _KEYS)
    assert out.height <= frame.height
    # Same as-of points as filtering each of the 42 cutoffs on its own: a
    # cutoff sees a row iff ``available_at <= cutoff``, and the latest row
    # per player is the last in ``available_at`` order.
    assert _latest_at_cutoffs(out).equals(_latest_at_cutoffs(frame))
