"""Season chip timing: BB / TC gain per week on the policy's own fifteen."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.optimise as optimise
from fplt.optimise import attainable
from fplt.optimise.attainable import component_regret
from fplt.optimise.chip_timing import (
    chip_capture,
    chip_grant_regret,
    chip_timing,
    spanned_windows,
)
from fplt.optimise.decisions import actual_rows_from_ledger
from fplt.schemas.attainable import (
    ChipCaptureSchema,
    ChipGrantRegretSchema,
    ChipTimingSchema,
)
from fplt.scoring.chips import ChipGrant, ChipRules, ChipWindow

_XI_POSITIONS = ["GK"] + ["DEF"] * 3 + ["MID"] * 4 + ["FWD"] * 3
_BENCH_POSITIONS = ["GK", "DEF", "DEF", "MID"]
_CAPTAIN_KEY = 11
_OTHER_XI_PTS = 2


def _rules(*, one_chip: bool = True) -> ChipRules:
    windows = [
        ChipWindow(id="first", start_event=1, stop_event=3),
        ChipWindow(id="second", start_event=4, stop_event=6),
    ]
    grants = [
        ChipGrant(name=name, window=window.id)
        for window in windows
        for name in ("wildcard", "freehit", "bboost", "3xc")
    ]
    return ChipRules(
        one_chip_per_gameweek=one_chip,
        wildcard_keeps_free_transfers=True,
        free_hit_keeps_free_transfers=True,
        windows=windows,
        grants=grants,
    )


def _week(
    gw: int,
    *,
    captain_pts: int = 2,
    bench_pts: tuple[int, int, int, int] = (0, 0, 0, 0),
    chip: str | None = None,
    blank: bool = False,
    sold_pts: int | None = None,
    model_id: str = "policy",
    season: str = "2025-26",
) -> pl.DataFrame:
    """One DecisionSchema gameweek: XI 1/3/4/3 + bench GK/DEF/DEF/MID."""
    rows: list[dict[str, object]] = []
    positions = _XI_POSITIONS + _BENCH_POSITIONS
    points = [_OTHER_XI_PTS] * 10 + [captain_pts, *bench_pts]
    for index, (position, pts) in enumerate(zip(positions, points, strict=True)):
        key = index + 1
        rows.append(
            {
                "player_key": key,
                "position": position,
                "in_xi": index < 11,
                "captain": key == _CAPTAIN_KEY,
                "vice": key == _CAPTAIN_KEY - 1,
                "sold": False,
                "actual_pts": 0 if blank else pts,
                "actual_minutes": 0 if blank else 90,
            }
        )
    if sold_pts is not None:
        rows.append(
            {
                "player_key": 99,
                "position": "MID",
                "in_xi": False,
                "captain": False,
                "vice": False,
                "sold": True,
                "actual_pts": sold_pts,
                "actual_minutes": 90,
            }
        )
    frame = pl.DataFrame(rows)
    return frame.with_columns(
        pl.lit(model_id).alias("model_id"),
        pl.lit(season).alias("season"),
        pl.lit(gw).alias("gw"),
        pl.lit(False).alias("bought"),
        pl.col("actual_pts").cast(pl.Float64).alias("xpts"),
        pl.lit(0.0).alias("hit"),
        pl.lit(1).alias("free_transfers"),
        pl.lit(chip, dtype=pl.Utf8).alias("chip"),
    )


def _season(*weeks: pl.DataFrame) -> pl.DataFrame:
    return pl.concat(weeks, how="vertical")


def _one(out: pl.DataFrame, chip: str, window: str) -> dict[str, Any]:
    rows = out.filter((pl.col("chip") == chip) & (pl.col("window") == window))
    assert rows.height == 1
    return rows.row(0, named=True)


def test_chip_timing_is_exported_from_optimise() -> None:
    assert optimise.chip_timing is chip_timing


def test_played_in_best_week_has_zero_regret() -> None:
    decisions = _season(
        _week(1, bench_pts=(1, 1, 1, 1)),
        _week(2, bench_pts=(3, 2, 2, 5), chip="bboost"),
        _week(3, bench_pts=(0, 0, 0, 2)),
    )
    row = _one(chip_timing(decisions, _rules()), "bboost", "first")
    # The played week scores its bench gain (the chip column must not leak
    # into the "no chip" baseline).
    assert row["played_gw"] == 2
    assert row["gain_at_played"] == 12
    assert row["best_gw"] == 2
    assert row["best_gain"] == 12
    assert row["regret_vs_best"] == 0
    assert row["median_gain"] == 4.0
    assert row["vs_median"] == 8.0
    assert row["n_weeks"] == 3


def test_played_in_worse_week_reports_exact_regret() -> None:
    decisions = _season(
        _week(1, captain_pts=3, chip="3xc"),
        _week(2, captain_pts=13),
        _week(3, captain_pts=6),
    )
    row = _one(chip_timing(decisions, _rules()), "3xc", "first")
    assert (row["played_gw"], row["gain_at_played"]) == (1, 3)
    assert (row["best_gw"], row["best_gain"]) == (2, 13)
    assert row["regret_vs_best"] == 10
    assert row["median_gain"] == 6.0
    assert row["vs_median"] == -3.0


def test_unplayed_chip_has_null_played_fields() -> None:
    decisions = _season(_week(1, captain_pts=4), _week(2, captain_pts=8))
    row = _one(chip_timing(decisions, _rules()), "3xc", "first")
    assert row["played_gw"] is None
    assert row["gain_at_played"] is None
    assert row["regret_vs_best"] is None
    assert row["vs_median"] is None
    assert (row["best_gw"], row["best_gain"]) == (2, 8)
    assert row["median_gain"] == 6.0


def _dgw_week(gw: int) -> pl.DataFrame:
    """Ledger GW whose captain plays twice (5 + 9 pts), summed by the ledger."""
    week = _week(gw, captain_pts=0)
    ledger_rows: list[dict[str, object]] = []
    fixtures = {key: [(100, 2)] for key in range(1, 16)}
    fixtures[_CAPTAIN_KEY] = [(100, 5), (101, 9)]
    for key, games in fixtures.items():
        for fixture_id, pts in games:
            ledger_rows.append(
                {
                    "model_id": "m",
                    "target_season": "2025-26",
                    "as_of_gw": gw,
                    "horizon": 1,
                    "target_gw": gw,
                    "player_key": key,
                    "fixture_id": fixture_id + key,
                    "actual_pts": 0 if key > 11 else pts,
                    "actual_minutes": 90,
                }
            )
    actuals = actual_rows_from_ledger(pl.DataFrame(ledger_rows), "m", "2025-26")
    return (
        week.drop("actual_pts", "actual_minutes")
        .join(actuals.drop("gw"), on="player_key", how="left", validate="1:1")
        .select(week.columns)
    )


def test_double_gameweek_sums_both_fixtures() -> None:
    """Captain's two DGW fixtures (5 + 9) give a Triple Captain gain of 14."""
    decisions = _season(_week(1, captain_pts=10), _dgw_week(2), _week(3, captain_pts=7))
    row = _one(chip_timing(decisions, _rules()), "3xc", "first")
    assert (row["best_gw"], row["best_gain"]) == (2, 14)


def test_blank_week_scores_zero_gain() -> None:
    decisions = _season(
        _week(1, blank=True, chip="bboost"),
        _week(2, bench_pts=(0, 0, 0, 6)),
        _week(3, bench_pts=(0, 0, 0, 2)),
    )
    out = chip_timing(decisions, _rules())
    bb = _one(out, "bboost", "first")
    assert (bb["played_gw"], bb["gain_at_played"]) == (1, 0)
    assert bb["regret_vs_best"] == 6
    assert bb["median_gain"] == 2.0
    tc = _one(out, "3xc", "first")
    # The Bench Boost week is not a legal Triple Captain week.
    assert (tc["best_gain"], tc["n_weeks"]) == (2, 2)
    loose = _one(chip_timing(decisions, _rules(one_chip=False)), "3xc", "first")
    # Blank week: captain and vice both blank, so TC adds nothing there.
    assert (loose["n_weeks"], loose["median_gain"]) == (3, 2.0)


def test_window_boundaries_are_respected() -> None:
    """A first-half chip is never compared with a second-half week."""
    decisions = _season(
        _week(2, bench_pts=(0, 0, 0, 3), chip="bboost"),
        _week(3, bench_pts=(0, 0, 0, 1)),
        _week(4, bench_pts=(9, 9, 9, 9)),
        _week(5, bench_pts=(0, 0, 0, 4), chip="bboost"),
    )
    out = chip_timing(decisions, _rules())
    first = _one(out, "bboost", "first")
    assert (first["played_gw"], first["best_gw"], first["regret_vs_best"]) == (
        2,
        2,
        0,
    )
    assert first["n_weeks"] == 2
    second = _one(out, "bboost", "second")
    assert (second["played_gw"], second["best_gw"]) == (5, 4)
    assert second["regret_vs_best"] == 32
    assert second["n_weeks"] == 2


def test_free_hit_weeks_are_always_excluded() -> None:
    decisions = _season(
        _week(1, bench_pts=(0, 0, 0, 2)),
        _week(2, bench_pts=(9, 9, 9, 9), chip="freehit"),
    )
    for one_chip in (True, False):
        row = _one(chip_timing(decisions, _rules(one_chip=one_chip)), "bboost", "first")
        assert (row["best_gw"], row["best_gain"], row["n_weeks"]) == (1, 2, 1)


def test_other_chip_weeks_follow_one_chip_per_gameweek() -> None:
    decisions = _season(
        _week(1, captain_pts=4),
        _week(2, captain_pts=12, chip="bboost"),
        _week(3, captain_pts=6, chip="wildcard"),
    )
    strict = _one(chip_timing(decisions, _rules()), "3xc", "first")
    assert (strict["best_gw"], strict["n_weeks"]) == (1, 1)
    loose = _one(chip_timing(decisions, _rules(one_chip=False)), "3xc", "first")
    assert (loose["best_gw"], loose["best_gain"], loose["n_weeks"]) == (2, 12, 3)


def test_ties_pick_the_earliest_week_and_sold_rows_are_ignored() -> None:
    decisions = _season(
        _week(1, captain_pts=5),
        _week(2, captain_pts=5, sold_pts=40),
    )
    out = chip_timing(decisions, _rules())
    tc = _one(out, "3xc", "first")
    assert (tc["best_gw"], tc["best_gain"]) == (1, 5)
    assert _one(out, "bboost", "first")["best_gain"] == 0


def test_window_without_ledger_weeks_has_no_row() -> None:
    out = chip_timing(_season(_week(1), _week(2)), _rules())
    assert set(out["window"].to_list()) == {"first"}
    assert sorted(out["chip"].to_list()) == ["3xc", "bboost"]


def test_rows_per_model_and_schema() -> None:
    decisions = _season(
        _week(1, model_id="a", captain_pts=4, chip="3xc"),
        _week(1, model_id="b", captain_pts=4),
    )
    out = chip_timing(decisions, _rules())
    ChipTimingSchema.validate(out)
    tc = out.filter(pl.col("chip") == "3xc").sort("model_id")
    assert tc["model_id"].to_list() == ["a", "b"]
    assert tc["played_gw"].to_list() == [1, None]
    assert set(out["season"].to_list()) == {"2025-26"}


def test_empty_input_returns_empty_schema_frame() -> None:
    out = chip_timing(_week(1).clear(), _rules())
    assert out.is_empty()
    assert out.columns == list(ChipTimingSchema.to_schema().columns)


def test_missing_columns_raise() -> None:
    with pytest.raises(ValueError, match=r"missing columns: \['chip'\]"):
        chip_timing(_week(1).drop("chip"), _rules())


def test_more_than_one_season_raises() -> None:
    decisions = _season(_week(1), _week(2, season="2024-25"))
    with pytest.raises(ValueError, match="needs one season"):
        chip_timing(decisions, _rules())


def test_chip_played_twice_in_a_window_raises() -> None:
    decisions = _season(_week(1, chip="3xc"), _week(2, chip="3xc"))
    with pytest.raises(ValueError, match=r"3xc played 2 times in one window"):
        chip_timing(decisions, _rules())


def test_chip_played_outside_its_windows_raises() -> None:
    rules = ChipRules(
        one_chip_per_gameweek=True,
        wildcard_keeps_free_transfers=True,
        free_hit_keeps_free_transfers=True,
        windows=[ChipWindow(id="late", start_event=2, stop_event=3)],
        grants=[ChipGrant(name="bboost", window="late")],
    )
    with pytest.raises(ValueError, match="played bboost in gw=1, outside"):
        chip_timing(_season(_week(1, chip="bboost"), _week(2)), rules)


@settings(max_examples=25, deadline=None)
@given(
    captain=st.lists(st.integers(0, 15), min_size=1, max_size=3),
    bench=st.lists(st.integers(-1, 8), min_size=3, max_size=3),
    tc_index=st.one_of(st.none(), st.integers(0, 2)),
)
def test_regret_is_non_negative_and_best_dominates(
    captain: list[int], bench: list[int], tc_index: int | None
) -> None:
    weeks = [
        _week(
            gw,
            captain_pts=pts,
            bench_pts=(bench[gw - 1], 0, 0, bench[gw - 1]),
            chip="3xc" if tc_index == gw - 1 else None,
        )
        for gw, pts in enumerate(captain, start=1)
    ]
    out = chip_timing(_season(*weeks), _rules(one_chip=False))
    tc = _one(out, "3xc", "first")
    assert tc["best_gain"] == max(captain)
    assert min(captain) <= tc["median_gain"] <= max(captain)
    assert tc["n_weeks"] == len(captain)
    if tc_index is None or tc_index >= len(captain):
        assert tc["regret_vs_best"] is None
    else:
        assert tc["regret_vs_best"] >= 0
        assert tc["regret_vs_best"] == max(captain) - captain[tc_index]
    bb = _one(out, "bboost", "first")
    gains = [2 * value for value in bench[: len(captain)]]
    assert bb["best_gain"] == max(gains)


def test_component_regret_charges_nothing_when_each_chip_hits_its_best_week() -> None:
    """Regression (bug:meaning): no-chip weeks were charged the bench as BB regret."""
    decisions = _season(
        _week(1, bench_pts=(1, 1, 1, 1)),
        _week(2, bench_pts=(3, 2, 2, 5), chip="bboost"),
        _week(3, bench_pts=(0, 0, 0, 2), captain_pts=9, chip="3xc"),
        _week(4, bench_pts=(1, 0, 0, 1)),
        _week(5, bench_pts=(4, 4, 4, 4), chip="bboost"),
        _week(6, captain_pts=7, chip="3xc"),
    )
    regret = component_regret(decisions, chip_rules=_rules())
    assert regret["chip_timing_regret"].to_list() == [0] * 6


def _chip_regret(decisions: pl.DataFrame, **kwargs: Any) -> dict[int, int | None]:
    out = component_regret(decisions, chip_rules=_rules(**kwargs))
    gws, values = out["gw"].to_list(), out["chip_timing_regret"].to_list()
    return dict(zip(gws, values, strict=True))


def test_late_play_is_charged_once_on_the_played_week() -> None:
    decisions = _season(
        _week(1, captain_pts=13, bench_pts=(0, 0, 0, 5)),
        _week(2, captain_pts=6, chip="3xc"),
        _week(3, captain_pts=2, chip="bboost"),
        _week(4, captain_pts=8, chip="3xc"),
        _week(5, bench_pts=(1, 1, 1, 1), chip="bboost"),
        _week(6),
    )
    # TC first: best 13 (GW1), played 6 → 7 on GW2. BB first: best 5, played
    # 0 → 5 on GW3. Second window: both chips on their best weeks.
    assert _chip_regret(decisions) == {1: 0, 2: 7, 3: 5, 4: 0, 5: 0, 6: 0}
    grants = chip_grant_regret(decisions, _rules())
    ChipGrantRegretSchema.validate(grants)
    assert grants.height == 4
    assert int(grants["regret"].sum()) == 12


def test_unplayed_grant_is_charged_its_best_gain_on_the_window_end() -> None:
    decisions = _season(
        _week(1, captain_pts=4, bench_pts=(0, 0, 0, 3)),
        _week(2, captain_pts=9, chip="wildcard"),
        _week(3, captain_pts=1, bench_pts=(0, 0, 0, 1)),
    )
    # A wildcard makes the season chips-on; TC (best 4, GW2 excluded) and BB
    # (best 3) expire unplayed and are charged to GW3, the window's last week.
    assert _chip_regret(decisions) == {1: 0, 2: 0, 3: 7}
    row = chip_grant_regret(decisions, _rules()).filter(pl.col("chip") == "3xc")
    assert row.select("played_gw", "best_gw", "charged_gw", "regret").row(0) == (
        None,
        1,
        3,
        4,
    )


def test_unplayed_grant_falls_back_to_the_last_ledger_week_in_its_window() -> None:
    decisions = _season(
        _week(1, chip="3xc"),
        _week(2, bench_pts=(0, 0, 0, 2)),
        _week(4),
        _week(6),
    )
    # GW3 is a league-wide blank (no ledger row); the window is still spanned.
    regret = _chip_regret(decisions)
    assert regret[2] == 2  # first-window BB expires: best 2, charged to GW2
    assert regret[6] == 2  # second window: BB best 0, TC best 2


def test_negative_best_gain_is_floored_at_zero() -> None:
    decisions = _season(
        _week(1, bench_pts=(-1, 0, 0, 0), chip="3xc"),
        _week(2, bench_pts=(-2, 0, 0, 0)),
        _week(3, bench_pts=(-1, 0, 0, 0)),
    )
    grants = chip_grant_regret(decisions, _rules())
    bb = grants.filter(pl.col("chip") == "bboost")
    assert (bb["best_gain"][0], bb["regret"][0]) == (-1, 0)


def test_window_not_spanned_gives_null_on_its_played_week() -> None:
    decisions = _season(
        _week(2, chip="bboost"),
        _week(3),
        _week(4, captain_pts=5, chip="3xc"),
        _week(5),
        _week(6, bench_pts=(0, 0, 0, 3)),
    )
    # The ledger starts after the first window opens: holding unknown.
    assert spanned_windows([2, 3, 4, 5, 6], _rules()) == {"second"}
    regret = _chip_regret(decisions)
    assert regret[2] is None
    assert regret[3] == 0
    assert regret[4] == 0
    assert regret[6] == 3  # BB second window expires (best 3); TC on its best
    assert set(chip_grant_regret(decisions, _rules())["window"]) == {"second"}


def test_chips_off_policy_is_null_beside_a_chips_on_policy() -> None:
    decisions = _season(
        *(_week(gw, model_id="off", bench_pts=(0, 0, 0, 4)) for gw in (1, 2, 3)),
        _week(1, model_id="on", chip="3xc"),
        *(_week(gw, model_id="on", bench_pts=(0, 0, 0, 4)) for gw in (2, 3)),
    )
    out = component_regret(decisions, chip_rules=_rules()).sort("model_id", "gw")
    assert out["chip_timing_regret"].to_list() == [None, None, None, 0, 0, 4]
    no_chip_column = component_regret(_week(1).drop("chip"), chip_rules=_rules())
    assert no_chip_column["chip_timing_regret"][0] is None


def test_spanned_windows_and_empty_grant_frame() -> None:
    assert spanned_windows([], _rules()) == set()
    assert spanned_windows([3, 1, 6], _rules()) == {"first", "second"}
    assert spanned_windows([1, 2], _rules()) == set()
    empty = chip_grant_regret(_week(1).clear(), _rules())
    assert empty.is_empty()
    assert empty.columns == list(ChipGrantRegretSchema.to_schema().columns)


@pytest.mark.slow
@pytest.mark.timeout(240)
@settings(max_examples=30, deadline=None)
@given(
    captain=st.lists(st.integers(-1, 15), min_size=6, max_size=6),
    bench=st.lists(st.integers(-1, 8), min_size=6, max_size=6),
    plays=st.lists(st.one_of(st.none(), st.integers(0, 2)), min_size=4, max_size=4),
)
def test_grant_regret_identities(
    captain: list[int], bench: list[int], plays: list[int | None]
) -> None:
    """Kind guard: regret is per grant, bounded by its best gain, zero at best."""
    chips = ("3xc", "bboost", "3xc", "bboost")
    played: dict[int, str] = {}
    for slot, (chip, offset) in enumerate(zip(chips, plays, strict=True)):
        if offset is not None and 3 * (slot // 2) + offset + 1 not in played:
            played[3 * (slot // 2) + offset + 1] = chip
    weeks = [
        _week(
            gw,
            captain_pts=captain[gw - 1],
            bench_pts=(bench[gw - 1], 0, 0, 0),
            chip=played.get(gw),
        )
        for gw in range(1, 7)
    ]
    decisions = _season(*weeks)
    if not played:
        decisions = decisions.with_columns(
            pl.when(pl.col("gw") == 1)
            .then(pl.lit("wildcard"))
            .otherwise(pl.col("chip"))
            .alias("chip")
        )
    per_week = attainable._chip_regret_by_week(decisions, _rules(one_chip=False))
    grants = chip_grant_regret(decisions, _rules(one_chip=False))
    assert grants.height == 4
    # Charged once per grant: the weekly column sums to the grant regrets.
    assert sum(v or 0 for v in per_week.values()) == int(grants["regret"].sum())
    assert None not in per_week.values()
    for row in grants.iter_rows(named=True):
        # Bounded by the best gain, plus any loss the played week itself made
        # (a Bench Boost on a negative bench).
        loss = max(0, -(row["gain_at_played"] or 0))
        assert 0 <= row["regret"] <= max(row["best_gain"], 0) + loss
    # Metamorphic: replaying every chip on its best week leaves zero regret.
    best = {row["best_gw"]: row["chip"] for row in grants.iter_rows(named=True)}
    if len(best) == 4:
        replay = _season(
            *(
                w.with_columns(pl.lit(best.get(gw), dtype=pl.Utf8).alias("chip"))
                for gw, w in enumerate(weeks, start=1)
            )
        )
        again = attainable._chip_regret_by_week(replay, _rules(one_chip=False))
        assert list(again.values()) == [0] * 6


def _capture(out: pl.DataFrame, chip: str, window: str) -> float | None:
    return _one(out, chip, window)["capture"]


def test_capture_ratio_for_best_worse_unplayed_and_zero_best() -> None:
    decisions = _season(
        _week(1, captain_pts=8),
        _week(2, captain_pts=2, chip="3xc"),
        _week(3, captain_pts=4, bench_pts=(0, 0, 0, 6), chip="bboost"),
        _week(4, captain_pts=5, chip="3xc"),
        _week(5),
        _week(6),
    )
    out = chip_capture(decisions, _rules())
    ChipCaptureSchema.validate(out)
    assert out.height == 4
    assert out["held"].all()
    assert _capture(out, "3xc", "first") == pytest.approx(2 / 8)
    assert _capture(out, "bboost", "first") == 1.0
    assert _capture(out, "3xc", "second") == 1.0
    # Second-window BB never played, but its benches all score 0: no ratio.
    assert _one(out, "bboost", "second")["best_gain"] == 0
    assert _capture(out, "bboost", "second") is None


def test_capture_is_zero_when_a_held_chip_expires_unplayed() -> None:
    decisions = _season(
        _week(1, captain_pts=3, chip="bboost"),
        _week(2, captain_pts=7),
        _week(3),
    )
    row = _one(chip_capture(decisions, _rules()), "3xc", "first")
    assert (row["held"], row["played_gw"], row["best_gw"]) == (True, None, 2)
    assert row["capture"] == 0.0


def test_capture_is_null_when_the_grant_was_not_held() -> None:
    decisions = _season(_week(2, captain_pts=9, chip="3xc"), _week(3, captain_pts=4))
    row = _one(chip_capture(decisions, _rules()), "3xc", "first")
    assert row["held"] is False
    assert (row["played_gw"], row["gain_at_played"], row["best_gain"]) == (2, 9, 9)
    assert row["capture"] is None


def test_capture_counts_both_double_gameweek_fixtures() -> None:
    """Captain's DGW fixtures (5 + 9) make GW2 the best TC week (gain 14)."""
    decisions = _season(_week(1, captain_pts=7, chip="3xc"), _dgw_week(2), _week(3))
    row = _one(chip_capture(decisions, _rules()), "3xc", "first")
    assert (row["best_gw"], row["best_gain"]) == (2, 14)
    assert row["capture"] == pytest.approx(0.5)


def test_capture_can_be_negative_and_empty_input_is_empty() -> None:
    decisions = _season(
        _week(1, bench_pts=(-1, 0, 0, 0), chip="bboost"),
        _week(2, bench_pts=(0, 0, 0, 4)),
        _week(3),
    )
    assert _capture(chip_capture(decisions, _rules()), "bboost", "first") == -0.25
    empty = chip_capture(_week(1).clear(), _rules())
    assert empty.is_empty()
    assert empty.columns == list(ChipCaptureSchema.to_schema().columns)


def test_capture_matches_grant_regret_identity() -> None:
    """Capture and grant regret share gains: regret = best * (1 - capture)."""
    decisions = _season(
        _week(1, captain_pts=10, bench_pts=(0, 0, 0, 3)),
        _week(2, captain_pts=4, chip="3xc"),
        _week(3, bench_pts=(0, 0, 0, 1), chip="bboost"),
    )
    capture = chip_capture(decisions, _rules())
    regret = chip_grant_regret(decisions, _rules())
    for row in regret.iter_rows(named=True):
        ratio = _capture(capture, row["chip"], row["window"])
        assert ratio is not None
        assert row["regret"] == pytest.approx(row["best_gain"] * (1 - ratio))
