"""Golden tests: ledger metrics checked against values worked out by hand.

Every expected number below is derived in the comments from the tiny input, not
from the code under test (fail-loud plan, C1). The same four-player gameweek
feeds ``per_gw_losses`` and ``metrics.summarise`` so both definitions of each
metric are pinned to one hand calculation.

The four players (one gameweek, all MID)::

    key  xpts  actual_pts  minutes  goals  assists  cs
     1    5.0      4         90       1      0      1
     2    0.0      0          0       0      1      0
     3    2.0     12         30       0      0      0
     4    1.0      1         60       2      1      1

    error = xpts - actual = [1, 0, -10, 0]
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from fplt.backtest import minutes_measurement, other_points_measurement
from fplt.backtest.archive_compare import outcome_group_metrics
from fplt.backtest.exp_compare import arm_metrics_from_ledger
from fplt.backtest.intervals import per_gw_losses
from fplt.backtest.metrics import (
    calibration_tables,
    event_score_rows,
    overall_summary,
    summarise,
)

# Natural logs used in the hand calculations below.
LN_0_9 = math.log(0.9)  # -0.1053605
LN_0_8 = math.log(0.8)  # -0.2231436
LN_0_7 = math.log(0.7)  # -0.3566749
LN_0_6 = math.log(0.6)  # -0.5108256
LN_0_5 = math.log(0.5)  # -0.6931472
LN_0_4 = math.log(0.4)  # -0.9162907
LN_0_2 = math.log(0.2)  # -1.6094379
LN_0_1 = math.log(0.1)  # -2.3025851
LN_0_75 = math.log(0.75)  # -0.2876821
LN_0_95 = math.log(0.95)  # -0.0512933

# Hand-worked per-event scores for the four players. Outcome rules:
# played = minutes > 0, 60 = minutes >= 60, goal / assist / cs = count >= 1,
# haul = points >= 10.
EXPECTED_EVENTS: dict[str, float] = {
    # played: p = [.9, .2, .8, .5], y = [1, 0, 1, 1]
    #   Brier = (.01 + .04 + .04 + .25) / 4 = .34 / 4
    #   log   = -(ln .9 + ln .8 + ln .8 + ln .5) / 4
    "brier_played": 0.34 / 4,
    "log_played": -(LN_0_9 + LN_0_8 + LN_0_8 + LN_0_5) / 4,  # 0.3111987
    # 60: p = [.7, .1, .6, .5], y = [1, 0, 0, 1]
    #   Brier = (.09 + .01 + .36 + .25) / 4 = .71 / 4
    #   log   = -(ln .7 + ln .9 + ln .4 + ln .5) / 4
    "brier_60": 0.71 / 4,
    "log_60": -(LN_0_7 + LN_0_9 + LN_0_4 + LN_0_5) / 4,  # 0.5178683
    # goal: p = [.5, .1, .25, .2], y = [1, 0, 0, 1]
    #   Brier = (.25 + .01 + .0625 + .64) / 4 = .9625 / 4
    #   log   = -(ln .5 + ln .9 + ln .75 + ln .2) / 4
    "brier_goal": 0.9625 / 4,
    "log_goal": -(LN_0_5 + LN_0_9 + LN_0_75 + LN_0_2) / 4,  # 0.6739069
    # assist: p = [.5] * 4, y = [0, 1, 0, 1] -> every row (.5)^2, -ln .5
    "brier_assist": 0.25,
    "log_assist": -LN_0_5,
    # cs: p = [.6, null, .3, .1] -> the null row is skipped; y = [1, 0, 1]
    #   Brier = (.16 + .09 + .81) / 3 = 1.06 / 3
    #   log   = -(ln .6 + ln .7 + ln .1) / 3
    "brier_cs": 1.06 / 3,
    "log_cs": -(LN_0_6 + LN_0_7 + LN_0_1) / 3,  # 1.0566952
    # haul: p = [.1, 0, .2, .05], y = [0, 0, 1, 0]
    #   Brier = (.01 + 0 + .64 + .0025) / 4 = .6525 / 4
    #   log   = -(ln .9 + ln(1 - 1e-15) + ln .2 + ln .95) / 4 (p = 0 is
    #   clipped to 1e-15, contributing ~1e-15)
    "brier_haul": 0.6525 / 4,
    "log_haul": -(LN_0_9 + LN_0_2 + LN_0_95) / 4,  # 0.4415229
}

# MAE = (|1| + 0 + |-10| + 0) / 4 = 11 / 4
EXPECTED_MAE = 2.75
# RMSE = sqrt((1 + 0 + 100 + 0) / 4) = sqrt(25.25)
EXPECTED_RMSE = math.sqrt(25.25)  # 5.0249378
# Spearman: xpts [5, 0, 2, 1] -> ranks [4, 1, 3, 2]; actual [4, 0, 12, 1] ->
# ranks [3, 1, 4, 2]; d = [1, 0, -1, 0], sum d^2 = 2;
# rho = 1 - 6 * 2 / (4 * (16 - 1)) = 1 - 12 / 60 = 0.8.
EXPECTED_SPEARMAN = 0.8


def _ledger(model_id: str = "m") -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": [model_id] * 4,
            "run_kind": ["backtest"] * 4,
            "as_of_season": ["2024-25"] * 4,
            "as_of_gw": [1] * 4,
            "target_season": ["2024-25"] * 4,
            "target_gw": [1] * 4,
            "horizon": [1] * 4,
            "player_key": [1, 2, 3, 4],
            "position": ["MID"] * 4,
            "fixture_id": [10, 10, 11, 11],
            "xpts": [5.0, 0.0, 2.0, 1.0],
            "p_played": [0.9, 0.2, 0.8, 0.5],
            "p_60": [0.7, 0.1, 0.6, 0.5],
            "p_goal": [0.5, 0.1, 0.25, 0.2],
            "p_assist": [0.5, 0.5, 0.5, 0.5],
            "p_cs": [0.6, None, 0.3, 0.1],
            "p_haul": [0.1, 0.0, 0.2, 0.05],
            "actual_pts": [4, 0, 12, 1],
            "actual_minutes": [90, 0, 30, 60],
            "actual_goals": [1, 0, 0, 2],
            "actual_assists": [0, 1, 0, 1],
            "actual_cs": [1, 0, 0, 1],
        }
    )


# --- intervals.per_gw_losses ------------------------------------------------


@pytest.mark.parametrize(
    ("metric", "expected"),
    [
        ("mae", EXPECTED_MAE),
        ("rmse", EXPECTED_RMSE),
        # Higher-is-better metrics are negated so smaller loss is better.
        ("spearman", -EXPECTED_SPEARMAN),
        # Only 4 players, so k = min(10, 4) = 4: both top-k sets are everyone.
        ("top10_precision", -1.0),
        # Max-xPts pick is player 1 (5.0 xPts, 4 pts); best realised is 12.
        # regret = 12 - 4 = 8.
        ("captain_regret", 8.0),
        *EXPECTED_EVENTS.items(),
    ],
)
def test_per_gw_losses_golden(metric: str, expected: float) -> None:
    """Each per-GW loss equals the hand-worked value for the four players."""
    losses = per_gw_losses(_ledger(), model_id="m", metric=metric)  # type: ignore[arg-type]
    assert losses["target_gw"].to_list() == [1]
    assert losses["loss"][0] == pytest.approx(expected, rel=1e-9, abs=1e-12)


def test_per_gw_losses_top10_partial_overlap() -> None:
    """Top-10 precision with 11 players and one swap is 9/10.

    xPts = 11 - i orders players 0..10 descending, so the predicted top 10 is
    0..9. Actual points are [0, 10, 9, ..., 1]: player 0 is the worst, so the
    realised top 10 is 1..10. Overlap = {1..9} = 9 players -> precision 0.9 ->
    loss -0.9.
    """
    n = 11
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * n,
            "target_season": ["2024-25"] * n,
            "target_gw": [1] * n,
            "horizon": [1] * n,
            "player_key": list(range(n)),
            "xpts": [float(n - i) for i in range(n)],
            "actual_pts": [0] + [n - i for i in range(1, n)],
        }
    )
    losses = per_gw_losses(ledger, model_id="m", metric="top10_precision")
    assert losses["loss"].to_list() == pytest.approx([-0.9])


def test_per_gw_losses_one_loss_per_gameweek_and_filters() -> None:
    """Losses are per target GW; other models, horizons and nulls are skipped.

    GW1 (model m, horizon 1): errors [1, 0, -10, 0] -> MAE 2.75 (above).
    GW2 (model m, horizon 1): one player, xpts 3, actual 1 -> MAE 2.
    A null-actual row, a horizon-2 row and another model's row add nothing.
    """
    gw2 = pl.DataFrame(
        {
            "model_id": ["m", "m", "m", "other"],
            "target_season": ["2024-25"] * 4,
            "target_gw": [2, 2, 2, 2],
            "horizon": [1, 1, 2, 1],
            "player_key": [5, 6, 5, 5],
            "xpts": [3.0, 9.0, 50.0, 50.0],
            "actual_pts": [1, None, 0, 0],
        }
    )
    ledger = pl.concat([_ledger(), gw2], how="diagonal_relaxed")
    losses = per_gw_losses(ledger, model_id="m", metric="mae")
    assert losses["target_gw"].to_list() == [1, 2]
    assert losses["loss"].to_list() == pytest.approx([2.75, 2.0])


def _two_gw_ledger() -> pl.DataFrame:
    """The four GW1 players plus one GW2 player (xpts 3, actual 1, 90 min)."""
    gw2 = pl.DataFrame(
        {
            "model_id": ["m"],
            "target_season": ["2024-25"],
            "target_gw": [2],
            "horizon": [1],
            "player_key": [5],
            "position": ["MID"],
            "xpts": [3.0],
            "actual_pts": [1],
            "actual_minutes": [90],
        }
    )
    return pl.concat([_ledger(), gw2], how="diagonal_relaxed")


def test_arm_metrics_from_ledger_golden() -> None:
    """Per-GW and pooled stage-1 losses over five rows, two GWs.

    Errors: GW1 [1, 0, -10, 0], GW2 [2].
    * per-GW RMSE: sqrt(101 / 4) = sqrt(25.25), sqrt(4 / 1) = 2.
    * pooled RMSE: sqrt((1 + 0 + 100 + 0 + 4) / 5) = sqrt(21); mse_mean = 21.
    * pooled MAE: (1 + 0 + 10 + 0 + 2) / 5 = 2.6.
    * brier_played: GW2 has no p_played, so per-GW = pooled = GW1's .085.
    """
    metrics, by_gw = arm_metrics_from_ledger(
        _two_gw_ledger(), model_ids={"control": "m"}, window="w"
    )
    pooled = {str(r["metric"]): r for r in metrics.iter_rows(named=True)}
    assert pooled["rmse"]["value"] == pytest.approx(math.sqrt(21.0))
    assert pooled["mse_mean"]["value"] == pytest.approx(21.0)
    assert pooled["mae"]["value"] == pytest.approx(2.6)
    assert pooled["brier_played"]["value"] == pytest.approx(0.085)
    assert pooled["rmse"]["n"] == 5
    rmse = by_gw.filter(pl.col("metric") == "rmse").sort("gw")
    assert rmse["value"].to_list() == pytest.approx([EXPECTED_RMSE, 2.0])
    assert rmse["n"].to_list() == [4, 1]


def test_outcome_group_metrics_golden() -> None:
    """RMSE / MAE per OpenFPL outcome group.

    Groups (zeros: minutes <= 0, or null minutes and pts <= 0; blanks: pts
    <= 2; tickers: pts <= 4; haulers: otherwise):

    * player 1: 90 min, 4 pts -> tickers, error 1 -> RMSE = MAE = 1.
    * player 2: 0 min -> zeros, error 0; player 6: null min, 0 pts, xpts 2
      -> zeros, error 2. RMSE = sqrt((0 + 4) / 2) = sqrt 2; MAE = 1.
    * player 3: 12 pts -> haulers, error -10 -> RMSE = MAE = 10.
    * player 4: 60 min, 1 pt -> blanks, error 0.
    """
    extra = pl.DataFrame(
        {
            "model_id": ["m"],
            "target_season": ["2024-25"],
            "target_gw": [1],
            "horizon": [1],
            "player_key": [6],
            "xpts": [2.0],
            "actual_pts": [0],
            "actual_minutes": [None],
        },
        schema_overrides={"actual_minutes": pl.Int64},
    )
    groups = outcome_group_metrics(
        pl.concat([_ledger(), extra], how="diagonal_relaxed")
    )
    got = {
        str(r["outcome_group"]): (r["n"], r["rmse"], r["mae"])
        for r in groups.iter_rows(named=True)
    }
    assert got["tickers"] == pytest.approx((1, 1.0, 1.0))
    assert got["zeros"] == pytest.approx((2, math.sqrt(2.0), 1.0))
    assert got["haulers"] == pytest.approx((1, 10.0, 10.0))
    assert got["blanks"] == pytest.approx((1, 0.0, 0.0))


# --- metrics.summarise / overall_summary / event_score_rows -----------------


def test_summarise_golden() -> None:
    """``summarise`` reproduces the same hand-worked values as ``per_gw_losses``."""
    row = summarise(_ledger()).to_dicts()
    assert len(row) == 1
    got = row[0]
    assert got["position"] == "MID"
    assert got["mae"] == pytest.approx(EXPECTED_MAE)
    assert got["rmse"] == pytest.approx(EXPECTED_RMSE)
    assert got["spearman"] == pytest.approx(EXPECTED_SPEARMAN)
    assert got["top10_precision"] == pytest.approx(1.0)
    for name, expected in EXPECTED_EVENTS.items():
        assert got[name] == pytest.approx(expected, rel=1e-9, abs=1e-12), name


def _spearman_ledger(
    gws: list[int], xpts: list[float], actual: list[int], positions: list[str]
) -> pl.DataFrame:
    n = len(gws)
    return pl.DataFrame(
        {
            "model_id": ["m"] * n,
            "target_season": ["2024-25"] * n,
            "target_gw": gws,
            "horizon": [1] * n,
            "player_key": list(range(1, n + 1)),
            "position": positions,
            "xpts": xpts,
            "actual_pts": actual,
        }
    )


def test_summarise_spearman_is_mean_of_per_gw_rhos_golden() -> None:
    """``spearman`` averages per-GW rhos; the old pooled value is different.

    GW1: xpts [1, 2, 3], actual [1, 2, 3] -> rho 1.
    GW2: xpts [1, 2, 3], actual [3, 2, 1] -> rho -1.
    GW3: xpts [1, 2],    actual [1, 2]    -> rho 1.
    Per-GW mean = (1 - 1 + 1) / 3 = 1/3.
    The pooled definition used before 2026-12-07 correlates the within-GW
    ranks over all 8 rows: pred [1, 2, 3, 1, 2, 3, 1, 2], actual
    [1, 2, 3, 3, 2, 1, 1, 2], both mean 15/8; sum(p*a) = 29 and
    sum(p^2) = sum(a^2) = 33, so rho = (29 - 8 * 225/64) / (33 - 8 * 225/64)
    = 0.875 / 4.875 = 7/39, which this test rejects.
    """
    ledger = _spearman_ledger(
        [1, 1, 1, 2, 2, 2, 3, 3],
        [1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0],
        [1, 2, 3, 3, 2, 1, 1, 2],
        ["MID"] * 8,
    )
    by_pos = summarise(ledger)["spearman"].item()
    overall = overall_summary(ledger)["spearman"].item()
    assert by_pos == pytest.approx(1 / 3)
    assert overall == pytest.approx(1 / 3)
    assert by_pos != pytest.approx(7 / 39)
    losses = per_gw_losses(ledger, model_id="m", metric="spearman").sort("target_gw")
    assert losses["loss"].to_list() == pytest.approx([-1.0, 1.0, -1.0])


def test_summarise_spearman_two_gw_opposite_rhos_average_to_zero() -> None:
    """GW rhos 1 and -1 average to 0 (pooled within-GW ranks would give 9/14).

    GW1: xpts [1, 2, 3], actual [1, 2, 3]; GW2: xpts [1, 2], actual [2, 1].
    Expected value changed from 9/14 (pooled) to 0 on 2026-12-07.
    """
    ledger = _spearman_ledger(
        [1, 1, 1, 2, 2], [1.0, 2.0, 3.0, 1.0, 2.0], [1, 2, 3, 2, 1], ["MID"] * 5
    )
    assert summarise(ledger)["spearman"].item() == pytest.approx(0.0, abs=1e-12)
    assert overall_summary(ledger)["spearman"].item() == pytest.approx(0.0, abs=1e-12)


def test_summarise_spearman_skips_degenerate_gws() -> None:
    """One-row and constant-prediction / constant-actual GWs are skipped.

    GW1: xpts [1, 2, 3], actual [1, 3, 2] -> d^2 = [0, 1, 1], rho = 1 - 6*2/24
    = 0.5. GW2 has one row; GW3 has constant xpts; GW4 has constant actuals:
    rho is undefined (NaN) in each, so the mean is GW1 alone, 0.5.
    """
    ledger = _spearman_ledger(
        [1, 1, 1, 2, 3, 3, 4, 4],
        [1.0, 2.0, 3.0, 5.0, 2.0, 2.0, 1.0, 2.0],
        [1, 3, 2, 4, 1, 6, 3, 3],
        ["MID"] * 8,
    )
    assert summarise(ledger)["spearman"].item() == pytest.approx(0.5)
    assert overall_summary(ledger)["spearman"].item() == pytest.approx(0.5)


def test_summarise_spearman_null_when_every_gw_degenerate() -> None:
    """Spearman is null when no GW has a defined rho; other metrics remain."""
    ledger = _spearman_ledger([1, 2, 2], [1.0, 2.0, 2.0], [3, 0, 5], ["MID"] * 3)
    summary = summarise(ledger)
    assert summary.schema["spearman"] == pl.Float64
    row = summary.to_dicts()[0]
    assert row["spearman"] is None
    assert row["mae"] == pytest.approx((2 + 2 + 3) / 3)
    overall = overall_summary(ledger)
    assert overall.schema["spearman"] == pl.Float64
    assert overall.to_dicts()[0]["spearman"] is None


def test_summarise_spearman_empty_ledger() -> None:
    """No scored rows -> empty frames that still carry a Float64 ``spearman``."""
    ledger = _spearman_ledger([1, 1], [1.0, 2.0], [1, 2], ["MID"] * 2).with_columns(
        pl.lit(None, dtype=pl.Int64).alias("actual_pts")
    )
    for frame in (summarise(ledger), overall_summary(ledger)):
        assert frame.is_empty()
        assert frame.schema["spearman"] == pl.Float64


def test_summarise_spearman_by_position_vs_overall() -> None:
    """By-position ranks within (position, GW); overall ranks the whole GW.

    GW1 MID: xpts [1, 2], actual [1, 2] -> rho 1.
    GW1 DEF: xpts [3, 4], actual [4, 3] -> rho -1.
    Overall GW1 (4 rows): xpts ranks [1, 2, 3, 4], actual ranks [1, 2, 4, 3]
    -> d^2 = [0, 0, 1, 1], rho = 1 - 6*2/(4*15) = 0.8.
    """
    ledger = _spearman_ledger(
        [1, 1, 1, 1], [1.0, 2.0, 3.0, 4.0], [1, 2, 4, 3], ["MID", "MID", "DEF", "DEF"]
    )
    by_pos = {r["position"]: r["spearman"] for r in summarise(ledger).to_dicts()}
    assert by_pos == pytest.approx({"MID": 1.0, "DEF": -1.0})
    assert overall_summary(ledger)["spearman"].item() == pytest.approx(0.8)


def test_summarise_spearman_matches_per_gw_losses_mean() -> None:
    """``summarise`` spearman == -mean(``per_gw_losses`` spearman) per slice."""
    rng = np.random.default_rng(758)
    n_gw, n_players = 6, 8
    gws = [gw for gw in range(1, n_gw + 1) for _ in range(n_players)]
    positions = ["MID", "DEF"] * (n_gw * n_players // 2)
    xpts = rng.normal(3.0, 2.0, size=len(gws)).round(1).tolist()
    actual = rng.integers(0, 12, size=len(gws)).tolist()
    ledger = _spearman_ledger(gws, xpts, actual, positions)
    by_pos = {r["position"]: r["spearman"] for r in summarise(ledger).to_dicts()}
    for pos in ("MID", "DEF"):
        losses = per_gw_losses(ledger, model_id="m", metric="spearman", position=pos)
        assert losses.height == n_gw
        assert by_pos[pos] == pytest.approx(-float(losses["loss"].mean()))
    overall_losses = per_gw_losses(ledger, model_id="m", metric="spearman")
    assert overall_summary(ledger)["spearman"].item() == pytest.approx(
        -float(overall_losses["loss"].mean())
    )


def test_overall_summary_golden_counts_rows() -> None:
    """``overall_summary`` adds ``n`` = 4 scored rows; values match by hand."""
    got = overall_summary(_ledger()).to_dicts()[0]
    assert got["n"] == 4
    assert got["rmse"] == pytest.approx(EXPECTED_RMSE)
    assert got["log_goal"] == pytest.approx(EXPECTED_EVENTS["log_goal"])


def test_event_score_rows_golden() -> None:
    """Brier then log for each event, ``n`` = usable rows (cs drops the null)."""
    rows = event_score_rows(_ledger())
    by_metric = {str(r["metric"]): r for r in rows}
    assert list(by_metric) == list(EXPECTED_EVENTS)
    for name, expected in EXPECTED_EVENTS.items():
        assert by_metric[name]["value"] == pytest.approx(
            expected, rel=1e-9, abs=1e-12
        ), name
    assert by_metric["brier_cs"]["n"] == 3
    assert by_metric["brier_played"]["n"] == 4


def test_calibration_tables_golden_haul() -> None:
    """Haul reliability rows by position and by xPts "decile" (2 bins).

    With ``n_deciles=2``: xPts [5, 0, 2, 1] -> ranks [4, 1, 3, 2];
    bin = floor((rank - 1) * 2 / 4) + 1 -> [2, 1, 2, 1].

    * bin 1 (players 2, 4): p = [0, .05], y = [0, 0] -> mean_p .025,
      mean_y 0, Brier (0 + .0025) / 2 = .00125.
    * bin 2 (players 1, 3): p = [.1, .2], y = [0, 1] -> mean_p .15,
      mean_y .5, Brier (.01 + .64) / 2 = .325.
    * position MID (all four): mean_p .35 / 4 = .0875, mean_y .25,
      Brier .6525 / 4 = .163125.
    """
    cal = calibration_tables(_ledger(), n_deciles=2).filter(pl.col("event") == "haul")
    got = {
        (r["slice_kind"], r["slice_value"]): (
            r["n"],
            r["mean_p"],
            r["mean_y"],
            r["brier"],
        )
        for r in cal.iter_rows(named=True)
    }
    assert set(got) == {("position", "MID"), ("xpts_decile", "1"), ("xpts_decile", "2")}
    assert got[("xpts_decile", "1")] == pytest.approx((2, 0.025, 0.0, 0.00125))
    assert got[("xpts_decile", "2")] == pytest.approx((2, 0.15, 0.5, 0.325))
    assert got[("position", "MID")] == pytest.approx((4, 0.0875, 0.25, 0.163125))


# --- measurement Brier / log helpers ---------------------------------------


@pytest.mark.parametrize(
    ("brier_score", "log_score"),
    [
        (minutes_measurement.brier_score, minutes_measurement.log_score),
        (other_points_measurement.brier_score, other_points_measurement.log_score),
    ],
    ids=["minutes", "other"],
)
def test_measurement_brier_and_log_golden(
    brier_score: Callable[[np.ndarray, np.ndarray], float | None],
    log_score: Callable[[np.ndarray, np.ndarray], float | None],
) -> None:
    """p = [.9, .2, .8, .5], y = [1, 0, 1, 1] (the "played" event above).

    Brier = .34 / 4 = .085; log = -(ln .9 + ln .8 + ln .8 + ln .5) / 4.
    """
    probs = np.array([0.9, 0.2, 0.8, 0.5])
    outcomes = np.array([1.0, 0.0, 1.0, 1.0])
    assert brier_score(probs, outcomes) == pytest.approx(0.085)
    assert log_score(probs, outcomes) == pytest.approx(EXPECTED_EVENTS["log_played"])


def test_weighted_brier_golden() -> None:
    """Weights [3, 1, nan, 0] keep the first two rows only.

    p = [.9, .1], y = [0, 0] -> squared errors [.81, .01];
    weighted mean = (3 * .81 + 1 * .01) / (3 + 1) = 2.44 / 4 = .61.
    """
    got = minutes_measurement.weighted_brier(
        np.array([0.9, 0.1, 0.5, 0.5]),
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([3.0, 1.0, np.nan, 0.0]),
    )
    assert got == pytest.approx(0.61)
