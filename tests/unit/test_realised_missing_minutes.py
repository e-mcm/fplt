"""Realised scoring of kept players with no realised row (null minutes).

Bug kind ``calc`` / ``meaning``: ``_pick_from_row`` read a null
``actual_minutes`` as one minute played, so a starter with no realised row
(club blank, missing data) scored 0 and was never auto-substituted, and a
captain with no row kept the armband. In a gameweek where any kept player has
minutes, a null now means not played; with no minutes data at all the legacy
"assume played" reading stays.
"""

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.optimise.realised import explain_gameweek, score_gameweek, summarise_decisions

_XI_POSITIONS = ["GK", "DEF", "DEF", "DEF", "MID", "MID", "MID", "MID", "FWD", "FWD"]
_XI_POSITIONS = [*_XI_POSITIONS, "FWD"]
_BENCH_POSITIONS = ["GK", "MID", "DEF", "FWD"]


def _picks(
    pts: list[int | None],
    mins: list[int | None],
    *,
    captain: int = 10,
    vice: int = 9,
) -> pl.DataFrame:
    """Fifteen kept rows: keys 1-11 the XI, 12-15 the bench in slot order."""
    positions = [*_XI_POSITIONS, *_BENCH_POSITIONS]
    return pl.DataFrame(
        {
            "player_key": list(range(1, 16)),
            "position": positions,
            "in_xi": [index < 11 for index in range(15)],
            "captain": [index == captain for index in range(15)],
            "vice": [index == vice for index in range(15)],
            "sold": [False] * 15,
            "actual_pts": pts,
            "actual_minutes": mins,
            "bench_slot": [None] * 11 + [1, 2, 3, 4],
        },
        schema_overrides={
            "actual_pts": pl.Int64,
            "actual_minutes": pl.Int64,
            "bench_slot": pl.Int64,
        },
    )


def _base() -> tuple[list[int | None], list[int | None]]:
    """Everyone played: XI 2 pts each, bench 1/3/4/5 pts."""
    pts: list[int | None] = [2] * 11 + [1, 3, 4, 5]
    mins: list[int | None] = [90] * 15
    return pts, mins


def test_blanking_starter_is_autosubbed_by_first_eligible_bench_player() -> None:
    pts, mins = _base()
    pts[5], mins[5] = None, None  # a MID with no realised row
    picks = _picks(pts, mins)
    # XI 10 × 2 = 20, MID 13 (3 pts) comes on, captain (2) doubled → 25.
    assert score_gameweek(picks) == 25
    assert "autosub" in explain_gameweek(picks)


def test_blanking_bench_player_is_skipped_for_the_next_one() -> None:
    pts, mins = _base()
    mins[5] = 0  # MID starter played no minutes
    pts[12], mins[12] = None, None  # first outfield bench player blanks
    pts[5] = 0
    # 20 + DEF 14 (4 pts) + captain extra 2 → 26 (before: the blank came on).
    assert score_gameweek(_picks(pts, mins)) == 26


@pytest.mark.parametrize(("chip", "expected"), [(None, 25), ("3xc", 27)])
def test_captain_with_no_row_passes_armband_to_vice(
    chip: str | None, expected: int
) -> None:
    pts, mins = _base()
    pts[10], mins[10] = None, None  # captain (FWD) has no realised row
    picks = _picks(pts, mins)
    # MID 13 (3 pts) replaces him: XI 10 × 2 + 3 = 23; the vice (2 pts)
    # takes the armband: ×2 → +2, Triple Captain ×3 → +4. Before: 20.
    assert score_gameweek(picks, chip=chip) == expected
    assert "vice armband extra" in explain_gameweek(picks, chip=chip)


def test_bench_boost_counts_only_bench_players_who_played() -> None:
    pts, mins = _base()
    pts[13], mins[13] = None, None  # DEF bench player blanks
    pts[5], mins[5] = None, None  # MID starter blanks too
    picks = _picks(pts, mins)
    # XI 10 × 2 + MID 13 (3 on) + captain 2 = 25; BB adds GK 1 + FWD 5.
    assert score_gameweek(picks, chip="bboost") == 31
    dump = explain_gameweek(picks, chip="bboost")
    assert "bench boost (+6)" in dump


def test_ledger_without_minutes_scores_as_before() -> None:
    """No kept player has minutes: a null still means the player appeared."""
    pts, _ = _base()
    pts[10] = None  # captain with no points row
    picks = _picks(pts, [None] * 15)
    # Nobody is autosubbed; captain (0 pts) keeps the armband → XI 10 × 2.
    assert score_gameweek(picks) == 20
    assert "vice armband extra" not in explain_gameweek(picks)


def test_sold_rows_do_not_count_as_minutes_data() -> None:
    pts, _ = _base()
    kept = _picks(pts, [None] * 15)
    sold = kept.head(1).with_columns(
        pl.lit(99, dtype=pl.Int64).alias("player_key"),
        pl.lit(value=True).alias("sold"),
        pl.lit(None, dtype=pl.Int64).alias("actual_pts"),
        pl.lit(90, dtype=pl.Int64).alias("actual_minutes"),
    )
    both = pl.concat([kept, sold])
    assert score_gameweek(both) == score_gameweek(kept) == 24


def test_summarise_decisions_applies_the_rule_per_gameweek() -> None:
    pts, mins = _base()
    gw1 = _picks(pts, [None] * 15)  # no minutes data: legacy reading
    pts[10], mins[10] = None, None  # GW2: captain has no realised row
    gw2 = _picks(pts, mins)
    frame = pl.concat(
        [
            part.with_columns(
                pl.lit("m").alias("model_id"),
                pl.lit("2025-26").alias("season"),
                pl.lit(gw, dtype=pl.Int64).alias("gw"),
                pl.lit(0.0).alias("hit"),
            )
            for gw, part in ((1, gw1), (2, gw2))
        ]
    )
    summary = summarise_decisions(frame)
    assert summary["per_gw"][0].to_list() == [24, 25]


@given(
    pts=st.lists(st.integers(min_value=-3, max_value=15), min_size=15, max_size=15),
    played=st.lists(st.booleans(), min_size=15, max_size=15),
    missing=st.lists(st.booleans(), min_size=15, max_size=15),
    armband=st.permutations(list(range(15))).map(lambda idx: idx[:2]),
    chip=st.sampled_from([None, "3xc", "bboost"]),
)
@settings(max_examples=80, deadline=None)
def test_null_row_scores_like_explicit_zero_when_gameweek_has_minutes(
    pts: list[int],
    played: list[bool],
    missing: list[bool],
    armband: list[int],
    chip: str | None,
) -> None:
    """Kind guard: a null-minutes kept row is a 0-minute / 0-point row."""
    if all(missing):
        missing = [False, *missing[1:]]  # the gameweek must carry minutes
    mins = [90 if ok else 0 for ok in played]
    with_nulls = _picks(
        [None if gone else value for value, gone in zip(pts, missing, strict=True)],
        [None if gone else value for value, gone in zip(mins, missing, strict=True)],
        captain=armband[0],
        vice=armband[1],
    )
    explicit = _picks(
        [0 if gone else value for value, gone in zip(pts, missing, strict=True)],
        [0 if gone else value for value, gone in zip(mins, missing, strict=True)],
        captain=armband[0],
        vice=armband[1],
    )
    assert score_gameweek(with_nulls, chip=chip) == score_gameweek(explicit, chip=chip)
