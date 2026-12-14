"""Shadow-line comparison: chips / ex-chips, paired CI, blank GW (#392)."""

from __future__ import annotations

import polars as pl
import pytest

from fplt.analysis.line_comparison import (
    compare_lines,
    decision_line_points_clause,
    empty_line_comparison,
    pre_freehit_squad,
    score_ex_chips,
    score_line_weeks,
)
from fplt.optimise.lineup import select_lineup_expected
from fplt.optimise.realised import score_gameweek
from tests.unit.test_decision_scoring import _decision_gw, _row


def test_empty_line_comparison_schema() -> None:
    frame = empty_line_comparison()
    assert frame.is_empty()
    assert "chip_adjusted" in frame.columns


def test_ex_chips_bench_boost_drops_bench() -> None:
    picks = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8],
        captain_index=10,
        bench_mins=[90, 90, 90, 90],
    ).with_columns(
        pl.lit("bboost").alias("chip"),
        pl.when(~pl.col("in_xi"))
        .then(pl.lit(3))
        .otherwise(pl.col("actual_pts"))
        .alias("actual_pts"),
    )
    with_pts = score_gameweek(picks, hit=0, chip="bboost")
    ex = score_ex_chips(picks)
    assert with_pts > ex
    assert ex == score_gameweek(picks, hit=0, chip="")


def test_ex_chips_triple_captain_is_double() -> None:
    picks = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 10],
        captain_index=10,
    ).with_columns(pl.lit("3xc").alias("chip"))
    with_pts = score_gameweek(picks, hit=0, chip="3xc")
    ex = score_ex_chips(picks)
    assert with_pts == ex + 10  # one extra captain copy
    assert ex == score_gameweek(picks, hit=0, chip="")


def test_ex_chips_wildcard_unchanged_and_flagged() -> None:
    picks = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8],
        captain_index=10,
    ).with_columns(pl.lit("wildcard").alias("chip"))
    with_pts = score_gameweek(picks, hit=0, chip="wildcard")
    ex = score_ex_chips(picks)
    assert ex == with_pts
    weeks = score_line_weeks(picks, line="primary")
    assert bool(weeks["wildcard_active"][0]) is True
    assert weeks["points_with_chips"][0] == weeks["points_ex_chips"][0]


def test_ex_chips_freehit_reverts_and_relines() -> None:
    """FH temporary buys are dropped; pre-FH XV is re-lined by xPts."""
    base = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8],
        xi_xpts=[2.0, 3.0, 4.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 8.0],
        captain_index=10,
        bench_mins=[90, 0, 0, 0],
    )
    # Sell FWD (key 11, 8 pts) for a temporary FH FWD (key 99, 2 pts, high xpts
    # so the FH plan captained them); pre-FH keeps key 11.
    fh_rows = []
    for row in base.iter_rows(named=True):
        item = dict(row)
        item["chip"] = "freehit"
        if int(item["player_key"]) == 11:
            item["sold"] = True
            item["in_xi"] = False
            item["captain"] = False
            item["vice"] = False
            item["actual_pts"] = 8
            item["actual_minutes"] = 90
            item["xpts"] = 8.0
        fh_rows.append(item)
    fh_rows.append(
        _row(
            key=99,
            position="FWD",
            in_xi=True,
            captain=True,
            vice=False,
            pts=2,
            mins=90,
            xpts=20.0,
            hit=0,
            team_key=11,
        )
        | {"bought": True, "sold": False, "chip": "freehit", "free_transfers": 1}
    )
    # Move vice off key 11's old vice slot onto key 10.
    for item in fh_rows:
        if int(item["player_key"]) == 10:
            item["vice"] = True
            item["in_xi"] = True
    picks = pl.DataFrame(fh_rows)
    pre = pre_freehit_squad(picks)
    assert pre.height == 15
    assert 99 not in pre["player_key"].to_list()
    assert 11 in pre["player_key"].to_list()
    ex = score_ex_chips(picks)
    lined = select_lineup_expected(pre).players
    expected = score_gameweek(
        lined.join(
            picks.select("player_key", "actual_pts", "actual_minutes", "hit", "sold"),
            on="player_key",
            how="left",
        ).with_columns(
            pl.col("actual_pts").fill_null(0),
            pl.col("actual_minutes").fill_null(0),
            pl.col("hit").fill_null(0.0),
            pl.col("sold").fill_null(False),
        ),
        hit=0,
        chip="",
    )
    assert ex == expected
    # FH with-chips scores the temporary squad (captain 99 ×2 = +2).
    with_pts = score_gameweek(picks, hit=0, chip="freehit")
    assert with_pts != ex


def test_ex_chips_bench_boost_in_dgw() -> None:
    """DGW actuals are pre-aggregated; BB still adds full bench."""
    picks = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 14],  # haul across two fixtures
        xi_mins=[90] * 10 + [180],
        captain_index=10,
        n_fixtures=12,
        bench_mins=[90, 90, 90, 90],
    ).with_columns(
        pl.lit("bboost").alias("chip"),
        pl.when(~pl.col("in_xi"))
        .then(pl.lit(6))  # 3+3 across two fixtures
        .otherwise(pl.col("actual_pts"))
        .alias("actual_pts"),
        pl.when(~pl.col("in_xi"))
        .then(pl.lit(180))
        .otherwise(pl.col("actual_minutes"))
        .alias("actual_minutes"),
    )
    with_pts = score_gameweek(picks, hit=0, chip="bboost")
    ex = score_ex_chips(picks)
    assert with_pts - ex == 24  # four bench players × 6
    weeks = score_line_weeks(picks, line="v4_h3", n_fixtures_by_gw={1: 12})
    assert weeks["gw_kind"][0] == "double"
    assert int(weeks["points_with_chips"][0]) == with_pts
    assert int(weeks["points_ex_chips"][0]) == ex


def test_blank_gameweek_zero_diff() -> None:
    blank = _decision_gw(
        xi_pts=[0] * 11,
        xi_mins=[0] * 11,
        captain_index=0,
        bench_mins=[0, 0, 0, 0],
    )
    primary = score_line_weeks(blank, line="primary", n_fixtures_by_gw={1: 0})
    shadow = score_line_weeks(
        blank.with_columns(pl.lit("shadow").alias("model_id")),
        line="shadow",
        n_fixtures_by_gw={1: 0},
    )
    cmp = compare_lines(
        pl.concat([primary, shadow], how="diagonal_relaxed"),
        primary_line="primary",
    )
    assert cmp.filter(pl.col("gw_kind") == "blank").height == 4  # 2 lines × 2 modes
    assert set(cmp["weekly_diff"].to_list()) == {0}
    assert set(cmp["cumulative_diff"].to_list()) == {0}


def test_paired_ci_on_synthetic_known_difference() -> None:
    """Shadow beats primary by a known positive series; cumulative CI > 0.

    Captain haul deltas alternate 8 vs 6 (+4 net) and 10 vs 6 (+8 net) so the
    bootstrap interval has width while staying strictly positive.
    """
    rows: list[pl.DataFrame] = []
    expected_weekly: list[int] = []
    for gw in range(1, 9):
        shadow_haul = 8 if gw % 2 else 10
        expected_weekly.append((shadow_haul - 6) * 2)  # XI + armband
        primary = _decision_gw(
            xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 6],
            captain_index=10,
        ).with_columns(
            pl.lit(gw).cast(pl.Int64).alias("gw"),
            pl.lit("primary_model").alias("model_id"),
        )
        shadow = _decision_gw(
            xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, shadow_haul],
            captain_index=10,
        ).with_columns(
            pl.lit(gw).cast(pl.Int64).alias("gw"),
            pl.lit("shadow_model").alias("model_id"),
        )
        rows.append(score_line_weeks(primary, line="primary"))
        rows.append(score_line_weeks(shadow, line="shadow"))
    weeks = pl.concat(rows, how="diagonal_relaxed")
    cmp = compare_lines(
        weeks,
        primary_line="primary",
        bootstrap_reps=500,
        bootstrap_seed=0,
    )
    shadow_chips = cmp.filter(
        (pl.col("line") == "shadow") & (~pl.col("chip_adjusted"))
    ).sort("gw")
    assert shadow_chips["weekly_diff"].to_list() == expected_weekly
    last = shadow_chips.row(-1, named=True)
    assert int(last["cumulative_diff"]) == sum(expected_weekly)
    assert last["ci_lo"] is not None
    assert last["ci_hi"] is not None
    assert float(last["ci_lo"]) > 0
    assert float(last["ci_hi"]) > float(last["ci_lo"])
    # Ex-chips series matches (no chips played).
    shadow_ex = cmp.filter((pl.col("line") == "shadow") & pl.col("chip_adjusted")).sort(
        "gw"
    )
    assert (
        shadow_ex["cumulative_diff"].to_list()
        == shadow_chips["cumulative_diff"].to_list()
    )


def test_compare_requires_primary() -> None:
    weeks = score_line_weeks(_decision_gw(xi_pts=[2] * 11, captain_index=0), line="a")
    with pytest.raises(ValueError, match="primary_line"):
        compare_lines(weeks, primary_line="missing")


def test_freehit_pre_squad_rejects_wrong_count() -> None:
    picks = _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
        pl.lit("freehit").alias("chip"),
        pl.lit(True).alias("bought"),
    )
    with pytest.raises(ValueError, match="15 non-bought"):
        pre_freehit_squad(picks)


def test_ex_chips_unknown_chip_falls_back_to_no_chip() -> None:
    picks = _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
        pl.lit("mystery").alias("chip")
    )
    assert score_ex_chips(picks) == score_gameweek(picks, hit=0, chip="")


def test_freehit_missing_bought_column() -> None:
    picks = _decision_gw(xi_pts=[2] * 11, captain_index=0).drop("bought")
    with pytest.raises(ValueError, match="bought column"):
        pre_freehit_squad(picks)


def test_score_line_weeks_empty_xi_and_incomplete_fh() -> None:
    empty_xi = _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
        pl.lit(False).alias("in_xi"),
        pl.lit(4.0).alias("hit"),
    )
    weeks = score_line_weeks(empty_xi, line="primary")
    assert int(weeks["points_with_chips"][0]) == -4
    assert int(weeks["points_ex_chips"][0]) == -4
    assert weeks["gw_kind"][0] == "blank"

    broken_fh = _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
        pl.lit("freehit").alias("chip"),
        pl.lit(True).alias("bought"),
    )
    fh_weeks = score_line_weeks(broken_fh, line="primary")
    assert int(fh_weeks["points_ex_chips"][0]) == int(fh_weeks["points_with_chips"][0])


def test_compare_lines_empty_and_through_gw_and_unpaired() -> None:
    assert compare_lines(empty_line_comparison(), primary_line="p").is_empty()
    primary = score_line_weeks(
        _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
            pl.lit(1).cast(pl.Int64).alias("gw")
        ),
        line="primary",
    )
    shadow = score_line_weeks(
        _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
            pl.lit(2).cast(pl.Int64).alias("gw"),
            pl.lit("shadow_model").alias("model_id"),
        ),
        line="shadow",
    )
    # through_gw drops everything past GW1 → shadow unpaired GW removed first.
    cmp = compare_lines(
        pl.concat([primary, shadow], how="diagonal_relaxed"),
        primary_line="primary",
        through_gw=1,
    )
    assert set(cmp["line"].to_list()) == {"primary"}
    assert compare_lines(primary, primary_line="primary", through_gw=0).is_empty()
    # Without through_gw, shadow GW2 has no primary pair → skipped in the loop.
    cmp2 = compare_lines(
        pl.concat([primary, shadow], how="diagonal_relaxed"),
        primary_line="primary",
    )
    assert cmp2.filter(pl.col("line") == "shadow").is_empty()
    assert not cmp2.filter(pl.col("line") == "primary").is_empty()


def test_chip_null_and_empty_string() -> None:
    picks = _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
        pl.lit(None).cast(pl.Utf8).alias("chip")
    )
    assert score_ex_chips(picks) == score_gameweek(picks, hit=0, chip="")
    empty_chip = picks.with_columns(pl.lit("").alias("chip"))
    assert score_ex_chips(empty_chip) == score_gameweek(empty_chip, hit=0, chip="")
    no_chip_col = picks.drop("chip")
    assert score_ex_chips(no_chip_col) == score_gameweek(no_chip_col, hit=0, chip="")


def test_score_line_weeks_model_id_guards() -> None:
    empty = _decision_gw(xi_pts=[2] * 11, captain_index=0).clear()
    with pytest.raises(ValueError, match="empty"):
        score_line_weeks(empty, line="x")
    multi = pl.concat(
        [
            _decision_gw(xi_pts=[2] * 11, captain_index=0),
            _decision_gw(xi_pts=[2] * 11, captain_index=0).with_columns(
                pl.lit("other").alias("model_id")
            ),
        ]
    )
    with pytest.raises(ValueError, match="multiple models"):
        score_line_weeks(multi, line="x")
    with pytest.raises(ValueError, match="no decisions for model_id"):
        score_line_weeks(multi, line="x", model_id="missing")
    ok = score_line_weeks(multi, line="x", model_id="policy")
    assert ok.height == 1


def test_points_clause_lists_every_line_including_one_behind() -> None:
    """A squad behind the primary is still named (regression: best-line-only)."""
    frame = pl.DataFrame(
        {
            "gw": [3, 3, 3, 3, 3],
            "line": ["v4_h3", "challenger_h3", "ep_next_h3", "actual", "challenger_h3"],
            "model_id": ["prod", "crowd", "ep", "actual", "crowd"],
            "chip_adjusted": [False, False, False, False, True],
            "realised_points": [61, 65, 50, 48, 99],
            "weekly_diff": [0, 4, -11, -13, 40],
            "chip": [None, "bboost", None, None, "bboost"],
        }
    )
    assert decision_line_points_clause(frame, gw=3) == (
        "lines: challenger_h3 (crowd) bboost 65 (+4), "
        "v4_h3 (prod) 61, ep_next_h3 (ep) 50 (-11)"
    )
    assert decision_line_points_clause(None, gw=3) is None
    assert decision_line_points_clause(frame.clear(), gw=3) is None
    assert decision_line_points_clause(frame, gw=4) is None
    primary = frame.filter(pl.col("line") == "v4_h3")
    assert decision_line_points_clause(primary, gw=3) is None
    with pytest.raises(ValueError, match="missing columns"):
        decision_line_points_clause(frame.select("gw", "line"), gw=3)
