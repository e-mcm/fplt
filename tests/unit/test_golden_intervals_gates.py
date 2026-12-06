"""Golden tests: paired intervals, gate verdicts and power, worked by hand.

Fail-loud plan, C1. The HAC interval is the Newey–West mean SE with the
library's lag rule ``max(1, floor(n ** (1/3)))`` (= 1 for n = 4) and Bartlett
weight ``w1 = 1 - 1/(L + 1) = 1/2``, no small-sample correction, normal
quantiles::

    Var(mean) = (sum e_t^2 + 2 * w1 * sum e_t e_{t-1}) / n^2

Worked series used below (n = 4, L = 1):

* ``[1, 3, 1, 3]``: mean 2, e = [-1, 1, -1, 1], sum e^2 = 4,
  sum e_t e_{t-1} = -3 -> Var = (4 - 3) / 16 -> SE = .25;
  95% CI = 2 -/+ 1.959964 * .25 = [1.510009, 2.489991].
* ``[-1, 2, -1, 2]``: mean .5, e = [-1.5, 1.5, -1.5, 1.5], sum e^2 = 9,
  sum e_t e_{t-1} = -6.75 -> Var = 2.25 / 16 -> SE = .375;
  z = .5 / .375 = 4/3; two-sided p = 2 * (1 - Phi(4/3)) = .1824224;
  95% CI = .5 -/+ .735 = [-.2349865, 1.2349865].

The percentile bootstrap CI of a mean always lies inside ``[min, max]`` of the
series, so its side of a threshold follows from the data alone.
"""

from __future__ import annotations

import math

import polars as pl
import pytest

from fplt.backtest.eval_gate import (
    EvalGateSpec,
    GateGuardrail,
    decide_gate,
    gate_series,
    guardrail_outcome,
)
from fplt.backtest.intervals import paired_interval
from fplt.backtest.power import detectable_effect, detectable_effect_control_only
from fplt.backtest.two_stage_screening import (
    one_sided_margin_pvalue,
    scores_from_paired_series,
)

Z_975 = 1.9599639845400536  # Phi^-1(.975)
Z_80 = 0.8416212335729144  # Phi^-1(.80)
Z_95 = 1.6448536269514715  # Phi^-1(.95)
Z_90 = 1.2815515655446008  # Phi^-1(.90)
P_TWO_SIDED_4_3 = 0.18242243945173575  # 2 * (1 - Phi(4/3))

ALTERNATING = [1.0, 3.0, 1.0, 3.0]  # mean 2, HAC SE .25
NOISY = [-1.0, 2.0, -1.0, 2.0]  # mean .5, HAC SE .375


# --- intervals.paired_interval ----------------------------------------------


def test_paired_interval_hac_golden() -> None:
    """HAC SE / CI / p for the two worked series (module docstring)."""
    alt = paired_interval(ALTERNATING, metric="rmse", bootstrap_reps=200)
    assert alt.n_gw == 4
    assert alt.mean == pytest.approx(2.0)
    assert alt.hac_se == pytest.approx(0.25)
    assert alt.hac_ci_low == pytest.approx(2.0 - Z_975 * 0.25)
    assert alt.hac_ci_high == pytest.approx(2.0 + Z_975 * 0.25)
    assert alt.bootstrap_ci_low is not None
    assert alt.bootstrap_ci_high is not None
    assert 1.0 <= alt.bootstrap_ci_low <= alt.bootstrap_ci_high <= 3.0

    noisy = paired_interval(NOISY, metric="rmse", bootstrap_reps=200)
    assert noisy.mean == pytest.approx(0.5)
    assert noisy.hac_se == pytest.approx(0.375)
    assert noisy.hac_pvalue == pytest.approx(P_TWO_SIDED_4_3)
    assert noisy.hac_ci_low == pytest.approx(0.5 - Z_975 * 0.375)  # -0.2349865
    assert noisy.hac_ci_high == pytest.approx(0.5 + Z_975 * 0.375)  # 1.2349865


def test_paired_interval_alpha_and_constant_series() -> None:
    """alpha = .10 uses z = 1.644854; a constant series has a zero-width CI.

    [1, 3, 1, 3] at 90%: 2 -/+ 1.644854 * .25 = [1.588787, 2.411213].
    [.3] * 5: residuals are 0 -> SE 0, HAC CI [.3, .3]; every bootstrap
    resample has mean .3 -> bootstrap CI [.3, .3].
    """
    alt = paired_interval(ALTERNATING, metric="rmse", alpha=0.10, bootstrap_reps=200)
    assert alt.hac_ci_low == pytest.approx(2.0 - Z_95 * 0.25)
    assert alt.hac_ci_high == pytest.approx(2.0 + Z_95 * 0.25)
    flat = paired_interval([0.3] * 5, metric="rmse", bootstrap_reps=200)
    assert flat.hac_se == pytest.approx(0.0)
    bounds = (
        flat.hac_ci_low,
        flat.hac_ci_high,
        flat.bootstrap_ci_low,
        flat.bootstrap_ci_high,
    )
    assert bounds == pytest.approx((0.3, 0.3, 0.3, 0.3))


# --- two_stage_screening (stage-1 p-values, #587) ---------------------------


def test_one_sided_margin_pvalue_golden() -> None:
    """One-sided p from the HAC two-sided p of the margin-shifted series.

    margin 0: shifted = [-1, 2, -1, 2], mean .5 > 0 -> p = .1824224 / 2.
    margin 1: shifted = [-2, 1, -2, 1], mean -.5, same residuals (SE .375,
    |z| = 4/3) -> p = 1 - .1824224 / 2 = .9087888. The effect is always the
    unshifted mean .5.
    """
    effect, p = one_sided_margin_pvalue(NOISY, margin=0.0)
    assert effect == pytest.approx(0.5)
    assert p == pytest.approx(P_TWO_SIDED_4_3 / 2)
    effect, p = one_sided_margin_pvalue(NOISY, margin=1.0)
    assert effect == pytest.approx(0.5)
    assert p == pytest.approx(1.0 - P_TWO_SIDED_4_3 / 2)


def test_scores_from_paired_series_golden() -> None:
    """Arms sorted by name; p as above; short series flagged, not tested."""
    scores = scores_from_paired_series(
        {"b_noisy": NOISY, "a_short": [0.4, 0.6]}, margin=0.0, min_gws=3
    )
    assert [s.arm for s in scores] == ["a_short", "b_noisy"]
    short, noisy = scores
    assert short.insufficient
    assert short.effect == pytest.approx(0.5)  # (.4 + .6) / 2
    assert math.isnan(short.p_value)
    assert not noisy.insufficient
    assert noisy.effect == pytest.approx(0.5)
    assert noisy.p_value == pytest.approx(P_TWO_SIDED_4_3 / 2)


# --- eval_gate.decide_gate --------------------------------------------------


def test_decide_gate_keep_golden() -> None:
    """[1, 3, 1, 3], min_effect .5 -> keep.

    HAC CI [1.51, 2.49] > 0 and bootstrap CI inside [1, 3] > 0 -> superior;
    upper bounds 2.49 and >= 1 are not below .5 -> not futile; mean 2 >= .5.
    """
    gate = EvalGateSpec(metric="rmse", min_effect=0.5)
    out = decide_gate(gate, ALTERNATING, {}, min_gws=4)
    assert out.verdict == "keep"
    assert out.mean == pytest.approx(2.0)
    assert out.n_gw == 4
    assert out.primary["hac_ci"] == pytest.approx(
        [2.0 - Z_975 * 0.25, 2.0 + Z_975 * 0.25]
    )


def test_decide_gate_drop_futile_golden() -> None:
    """[.01, .03, .01, .03], min_effect .5 -> drop (effect confidently small).

    Scaled copy of [1, 3, 1, 3]: HAC CI .02 -/+ .0049 -> upper .0249 < .5;
    bootstrap upper <= .03 < .5 -> every upper bound is below min_effect.
    """
    gate = EvalGateSpec(metric="rmse", min_effect=0.5)
    out = decide_gate(gate, [0.01, 0.03, 0.01, 0.03], {}, min_gws=4)
    assert out.verdict == "drop"
    assert out.mean == pytest.approx(0.02)
    assert "below min_effect" in out.reason


def test_decide_gate_inconclusive_golden() -> None:
    """Three inconclusive routes, each decided by the worked bounds.

    * [1, 3, 1, 3], min_effect 2.2: superior (lows > 0), HAC upper 2.49 >= 2.2
      so not futile, but mean 2 < 2.2.
    * [-1, 2, -1, 2], min_effect 0: HAC low -.235 < 0 -> not superior; HAC
      upper 1.235 > 0 -> not futile.
    * 3 values with ``min_gws=4`` -> too short to test.
    """
    small = decide_gate(
        EvalGateSpec(metric="rmse", min_effect=2.2), ALTERNATING, {}, min_gws=4
    )
    assert small.verdict == "inconclusive"
    assert small.reason == "mean +2 < min_effect 2.2"
    noisy = decide_gate(EvalGateSpec(metric="rmse"), NOISY, {}, min_gws=4)
    assert noisy.verdict == "inconclusive"
    assert noisy.reason == "rmse interval includes 0"
    short = decide_gate(EvalGateSpec(metric="rmse"), [1.0, 3.0, 1.0], {}, min_gws=4)
    assert (short.verdict, short.n_gw, short.mean) == ("inconclusive", 3, None)
    assert short.reason == "3 paired GW(s) < 4 required by the gate"


# --- eval_gate.guardrail_outcome --------------------------------------------


def test_guardrail_outcome_golden() -> None:
    """Non-inferiority against -max_worsening on worked series.

    * fail: [-3, -1, -3, -1] (mean -2, SE .25): HAC CI [-2.49, -1.51];
      bootstrap inside [-3, -1]; every upper < -.5 -> clear failure.
    * pass: [0, .2, 0, .2] (mean .1, SE .025): HAC low .051 > -.5; bootstrap
      low >= 0 > -.5.
    * inconclusive: [-1, 2, -1, 2] with max_worsening .1: HAC low -.235 < -.1
      (no pass), HAC upper 1.235 > -.1 (no fail).
    * one value: inconclusive with n_gw 1.
    """
    fail = guardrail_outcome("rmse", 0.5, [-3.0, -1.0, -3.0, -1.0])
    assert fail.status == "fail"
    assert fail.detail["hac_ci"] == pytest.approx(
        [-2.0 - Z_975 * 0.25, -2.0 + Z_975 * 0.25]
    )
    passed = guardrail_outcome("rmse", 0.5, [0.0, 0.2, 0.0, 0.2])
    assert passed.status == "pass"
    assert passed.detail["hac_ci"] == pytest.approx(
        [0.1 - Z_975 * 0.025, 0.1 + Z_975 * 0.025]
    )
    assert guardrail_outcome("rmse", 0.1, NOISY).status == "inconclusive"
    single = guardrail_outcome("rmse", 0.1, [0.3])
    assert (single.status, single.detail["n_gw"]) == ("inconclusive", 1)


def test_decide_gate_guardrail_fail_overrides_keep() -> None:
    """A primary that would keep is dropped when its guardrail clearly fails."""
    gate = EvalGateSpec(
        metric="log_goal",
        min_effect=0.5,
        guardrails=[GateGuardrail(metric="rmse", max_worsening=0.5)],
    )
    out = decide_gate(gate, ALTERNATING, {"rmse": [-3.0, -1.0, -3.0, -1.0]}, min_gws=4)
    assert out.verdict == "drop"
    assert out.reason == "guardrail(s) ['rmse'] worsened beyond max_worsening"
    ok = decide_gate(gate, ALTERNATING, {"rmse": [0.0, 0.2, 0.0, 0.2]}, min_gws=4)
    assert ok.verdict == "keep"


# --- eval_gate.gate_series --------------------------------------------------


def test_gate_series_golden() -> None:
    """d_t = control loss - treatment loss per GW (positive = treatment better).

    GW1, two players, actual [0, 0]: control xpts [2, 0], treatment [1, 0].
      RMSE: sqrt(4/2) - sqrt(1/2) = 1.414214 - .707107 = .707107.
      MAE:  (2 + 0)/2 - (1 + 0)/2 = 1 - .5 = .5.
    GW2, one player, actual 1: control xpts 3, treatment 1.
      RMSE = MAE: |3 - 1| - |1 - 1| = 2.
    """
    rows = []
    for model, gw, key, xpts, actual in (
        ("c", 1, 1, 2.0, 0),
        ("c", 1, 2, 0.0, 0),
        ("c", 2, 1, 3.0, 1),
        ("t", 1, 1, 1.0, 0),
        ("t", 1, 2, 0.0, 0),
        ("t", 2, 1, 1.0, 1),
    ):
        rows.append(
            {
                "model_id": model,
                "target_season": "2024-25",
                "target_gw": gw,
                "horizon": 1,
                "player_key": key,
                "xpts": xpts,
                "actual_pts": actual,
            }
        )
    series = gate_series(
        pl.DataFrame(rows), control_id="c", treatment_id="t", metrics=("rmse", "mae")
    )
    assert series["rmse"] == pytest.approx([math.sqrt(2.0) - math.sqrt(0.5), 2.0])
    assert series["mae"] == pytest.approx([0.5, 2.0])


# --- power.detectable_effect ------------------------------------------------


def test_detectable_effect_golden() -> None:
    """diffs [1, 3]: sd = sqrt(((1-2)^2 + (3-2)^2) / 1) = sqrt 2.

    n = 2: se = sqrt 2 / sqrt 2 = 1 -> effect = (1.959964 + .841621) * 1
    = 2.801585. n_gw = 8: se = sqrt 2 / sqrt 8 = .5 -> 1.400793.
    alpha .1, power .9: (1.644854 + 1.281552) * 1 = 2.926405.
    """
    est = detectable_effect([1.0, 3.0])
    assert est.sd_diff == pytest.approx(math.sqrt(2.0))
    assert est.se == pytest.approx(1.0)
    assert est.detectable_effect == pytest.approx(Z_975 + Z_80)  # 2.801585
    planned = detectable_effect([1.0, 3.0], n_gw=8)
    assert planned.se == pytest.approx(0.5)
    assert planned.detectable_effect == pytest.approx((Z_975 + Z_80) / 2)
    loose = detectable_effect([1.0, 3.0], alpha=0.1, power=0.9)
    assert loose.detectable_effect == pytest.approx(Z_95 + Z_90)  # 2.926405


def test_detectable_effect_control_only_golden() -> None:
    """losses [1, 3]: sd(d) bound = sqrt 2 * sqrt 2 = 2; se = 2 / sqrt 2.

    effect = 2.801585 * 1.414214 = 3.962036.
    """
    est = detectable_effect_control_only([1.0, 3.0])
    assert est.source == "control_only"
    assert est.sd_diff == pytest.approx(2.0)
    assert est.se == pytest.approx(math.sqrt(2.0))
    assert est.detectable_effect == pytest.approx((Z_975 + Z_80) * math.sqrt(2.0))
