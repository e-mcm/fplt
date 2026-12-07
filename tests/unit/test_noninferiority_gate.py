"""Correctness-track non-inferiority gate and its power preflight (G1 / E1).

Golden tests build the paired intervals directly (``paired_interval`` is
patched), so "just above / at / below -margin" are exact. Never asserts model
quality.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest

from fplt.backtest.eval_gate import (
    EvalGateSpec,
    decide_gate,
    decide_non_inferiority,
)
from fplt.backtest.eval_spec import EvalSpec
from fplt.backtest.intervals import PairedInterval
from fplt.backtest.power import PowerEstimate, non_inferiority_margin_warning
from fplt.backtest.power_gate import (
    NoPowerEstimateError,
    UnderpoweredExperimentError,
    gate_power_failures,
    require_gate_power,
)
from tests.unit.eval_fixtures import load_fixture_eval

MARGINS = {"log_goal": 0.001, "rmse": 0.005, "log_60": 0.001, "log_haul": 0.002}
EPS = 1e-9


def _interval(
    metric: str,
    low: float,
    high: float,
    *,
    boot: tuple[float, float] | None = None,
) -> PairedInterval:
    b_low, b_high = boot if boot is not None else (low, high)
    return PairedInterval(
        metric=metric,
        n_gw=30,
        mean=(low + high) / 2,
        hac_se=None,
        hac_pvalue=None,
        hac_ci_low=low,
        hac_ci_high=high,
        bootstrap_ci_low=b_low,
        bootstrap_ci_high=b_high,
        bootstrap_reps=500,
        bootstrap_seed=0,
    )


@pytest.fixture
def intervals() -> Iterator[dict[str, PairedInterval]]:
    """Metric -> constructed interval returned in place of the real one."""
    table: dict[str, PairedInterval] = {}

    def fake(_series: Any, *, metric: str, **_: Any) -> PairedInterval:
        return table[metric]

    with (
        patch("fplt.backtest.decision_engine.paired_interval", side_effect=fake),
        patch("fplt.backtest.eval_gate.paired_interval", side_effect=fake),
    ):
        yield table


def _gate(*guardrails: str, **extra: Any) -> EvalGateSpec:
    return EvalGateSpec.model_validate(
        {
            "metric": "log_goal",
            "guardrails": [{"metric": g, "max_worsening": 0.05} for g in guardrails],
            **extra,
        }
    )


def _decide(
    gate: EvalGateSpec, guardrails: Mapping[str, list[float]] | None = None
) -> Any:
    series = {g.metric: [0.0] * 30 for g in gate.guardrails}
    if guardrails is not None:
        series = dict(guardrails)
    return decide_non_inferiority(gate, [0.0] * 30, series, margins=MARGINS, min_gws=8)


# --- primary metric ------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "verdict"),
    [
        (-0.001 + EPS, 0.004, "keep"),  # just above -margin
        (-0.001, 0.004, "inconclusive"),  # at -margin: must clear it strictly
        (-0.003, 0.004, "inconclusive"),  # straddles -margin
        (-0.004, -0.001, "inconclusive"),  # upper bound at -margin
        (-0.004, -0.001 - EPS, "drop"),  # entirely below -margin
    ],
)
def test_primary_against_its_margin(
    intervals: dict[str, PairedInterval], low: float, high: float, verdict: str
) -> None:
    intervals["log_goal"] = _interval("log_goal", low, high)
    out = _decide(_gate())
    assert out.verdict == verdict
    assert (out.track, out.margin, out.min_effect) == ("correctness", 0.001, 0.0)
    assert out.primary["threshold"] == -0.001


def test_both_intervals_must_clear_the_margin(
    intervals: dict[str, PairedInterval],
) -> None:
    intervals["log_goal"] = _interval("log_goal", -0.0005, 0.002, boot=(-0.002, 0.002))
    assert _decide(_gate()).verdict == "inconclusive"
    intervals["log_goal"] = _interval("log_goal", -0.003, -0.002, boot=(-0.003, 0.0))
    assert _decide(_gate()).verdict == "inconclusive"


def test_superiority_is_not_required(intervals: dict[str, PairedInterval]) -> None:
    """A fix whose interval includes 0 keeps; the improvement gate would not."""
    intervals["log_goal"] = _interval("log_goal", -0.0005, 0.0003)
    gate = _gate()
    assert _decide(gate).verdict == "keep"
    superiority = decide_gate(gate, [0.0] * 30, {}, min_gws=8)
    assert superiority.verdict == "inconclusive"
    assert "includes 0" in superiority.reason


# --- guardrails ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("low", "high", "verdict", "status"),
    [
        (-0.005 + EPS, 0.01, "keep", "pass"),
        (-0.005, 0.01, "inconclusive", "inconclusive"),
        (-0.02, -0.005 - EPS, "drop", "fail"),
    ],
)
def test_guardrail_against_its_margin(
    intervals: dict[str, PairedInterval],
    low: float,
    high: float,
    verdict: str,
    status: str,
) -> None:
    intervals["log_goal"] = _interval("log_goal", 0.0, 0.002)
    intervals["rmse"] = _interval("rmse", low, high)
    out = _decide(_gate("rmse"))
    assert out.verdict == verdict
    (guardrail,) = out.guardrails
    assert (guardrail.metric, guardrail.status) == ("rmse", status)


def test_margin_replaces_the_guardrail_max_worsening(
    intervals: dict[str, PairedInterval],
) -> None:
    # Clears the spec's max_worsening 0.05 but not the loop.yaml margin 0.005.
    intervals["log_goal"] = _interval("log_goal", 0.0, 0.002)
    intervals["rmse"] = _interval("rmse", -0.01, 0.01)
    out = _decide(_gate("rmse"))
    assert out.verdict == "inconclusive"
    assert out.guardrails[0].max_worsening == 0.005
    assert "['rmse']" in out.reason


def test_any_clear_failure_drops_even_with_unresolved_metrics(
    intervals: dict[str, PairedInterval],
) -> None:
    intervals["log_goal"] = _interval("log_goal", -0.003, 0.004)  # unresolved
    intervals["rmse"] = _interval("rmse", -0.03, -0.01)  # clear failure
    intervals["log_60"] = _interval("log_60", 0.0, 0.001)  # pass
    out = _decide(_gate("rmse", "log_60"))
    assert out.verdict == "drop"
    assert "['rmse']" in out.reason
    intervals["log_goal"] = _interval("log_goal", -0.004, -0.002)
    assert "['log_goal', 'rmse']" in _decide(_gate("rmse", "log_60")).reason


def test_missing_guardrail_series_is_inconclusive(
    intervals: dict[str, PairedInterval],
) -> None:
    intervals["log_goal"] = _interval("log_goal", 0.0, 0.002)
    out = _decide(_gate("rmse"), guardrails={})
    assert out.verdict == "inconclusive"
    assert out.guardrails[0].detail["reason"] == "no paired series"


# --- shape, short windows, missing margins -------------------------------------


def test_too_few_gws_is_inconclusive_and_reported() -> None:
    gate = _gate("rmse")
    out = decide_non_inferiority(gate, [0.1] * 5, {}, margins=MARGINS, min_gws=8)
    assert (out.verdict, out.mean, out.n_gw) == ("inconclusive", None, 5)
    assert "< 8 required" in out.reason
    payload = out.to_dict()
    assert (payload["track"], payload["margin"]) == ("correctness", 0.001)
    own = _gate(min_gws=4)  # gate.min_gws wins over the loop default
    tested = decide_non_inferiority(own, [0.0] * 5, {}, margins=MARGINS, min_gws=8)
    assert tested.n_gw == 5
    assert "required" not in tested.reason


def test_missing_margin_raises() -> None:
    with pytest.raises(ValueError, match=r"\['brier_goal'\]"):
        decide_non_inferiority(
            _gate("brier_goal"), [0.0] * 30, {}, margins=MARGINS, min_gws=8
        )


def test_improvement_readout_keeps_its_shape() -> None:
    out = decide_gate(_gate(), [0.1, 0.2], {}, min_gws=8)
    assert "track" not in out.to_dict()
    assert "margin" not in out.to_dict()


def test_real_intervals_decide_non_inferiority() -> None:
    """End to end on real HAC / bootstrap intervals (no patching)."""
    rng = np.random.default_rng(0)
    gate = _gate("rmse")

    def series(mean: float, sd: float) -> list[float]:
        return (mean + rng.normal(0.0, sd, 30)).tolist()

    kept = decide_non_inferiority(
        gate,
        series(-0.0002, 1e-5),
        {"rmse": series(0.0, 1e-4)},
        margins=MARGINS,
        min_gws=8,
        bootstrap_reps=100,
    )
    assert kept.verdict == "keep"
    assert kept.mean is not None
    assert kept.mean < 0  # worse, yet non-inferior
    dropped = decide_non_inferiority(
        gate,
        series(-0.01, 1e-4),
        {"rmse": series(0.0, 1e-4)},
        margins=MARGINS,
        min_gws=8,
        bootstrap_reps=100,
    )
    assert dropped.verdict == "drop"


# --- power preflight on the margin (E1) ----------------------------------------


def _estimate(metric: str, detectable: float) -> PowerEstimate:
    return PowerEstimate(
        metric=metric,
        source="paired",
        n_gw=38,
        sd_diff=0.01,
        se=0.002,
        detectable_effect=detectable,
        alpha=0.05,
        power=0.8,
    )


def _estimator(**detectable: float):  # noqa: ANN202 - test helper
    def estimate_for(metric: str) -> PowerEstimate | None:
        value = detectable.get(metric)
        return None if value is None else _estimate(metric, value)

    return estimate_for


def test_margin_warning_rule() -> None:
    assert non_inferiority_margin_warning(_estimate("log_goal", 0.001), 0.001) is None
    assert non_inferiority_margin_warning(_estimate("log_goal", 0.0005), 0.001) is None
    text = non_inferiority_margin_warning(_estimate("log_goal", 0.0056), 0.001)
    assert text is not None
    assert "non-inferiority margin 0.001 on log_goal" in text
    assert "0.0056" in text


def test_gate_power_failures_checks_every_metric_at_its_margin() -> None:
    gate = _gate("rmse", "log_60")
    resolved = {"log_goal": 0.001, "rmse": 0.005, "log_60": 0.001}
    check = gate_power_failures(
        gate,
        _estimator(log_goal=0.0056, rmse=0.004, log_60=0.027),
        margins=resolved,
    )
    assert len(check.underpowered) == 2
    assert "on log_goal" in check.underpowered[0]
    assert "on log_60" in check.underpowered[1]
    assert check.unestimated == ()
    # max_worsening 0.05 would have resolved log_60; the margin decides.
    improvement = gate_power_failures(gate, _estimator(rmse=0.004, log_60=0.027))
    assert improvement.underpowered == ()
    missing = gate_power_failures(gate, _estimator(rmse=0.001), margins=resolved)
    assert missing.unestimated == ("log_goal", "log_60")


def _correctness_spec(**gate_extra: Any) -> EvalSpec:
    data = load_fixture_eval("penalty_bonus_0_ab").model_dump(mode="json")
    data.update(
        track="correctness",
        fixes="#612",
        gate={
            "metric": "log_goal",
            "guardrails": [{"metric": "rmse", "max_worsening": 0.005}],
            **gate_extra,
        },
    )
    return EvalSpec.model_validate(data)


def test_require_gate_power_refuses_an_unresolvable_margin() -> None:
    spec = _correctness_spec()
    with pytest.raises(UnderpoweredExperimentError, match="margins are fixed") as exc:
        require_gate_power(spec, _estimator(log_goal=0.0056, rmse=0.001))
    assert not isinstance(exc.value, NoPowerEstimateError)
    assert "non-inferiority margin 0.001 on log_goal" in str(exc.value)
    assert "widen the margin" not in str(exc.value)


def test_require_gate_power_passes_a_resolvable_margin() -> None:
    spec = _correctness_spec()
    assert require_gate_power(spec, _estimator(log_goal=0.0008, rmse=0.004)) == []
    # Override margins (default: configs/loop.yaml).
    tight = {"log_goal": 0.0001, "rmse": 0.005}
    with pytest.raises(UnderpoweredExperimentError):
        require_gate_power(spec, _estimator(log_goal=0.0008, rmse=0.004), margins=tight)


def test_require_gate_power_refuses_an_unestimated_margin() -> None:
    with pytest.raises(NoPowerEstimateError, match="no log_goal power estimate"):
        require_gate_power(_correctness_spec(), _estimator(rmse=0.001))


def test_allow_underpowered_accepts_a_correctness_gate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    spec = _correctness_spec(allow_underpowered="single season available")
    with caplog.at_level(logging.WARNING):
        failures = require_gate_power(spec, _estimator(log_goal=0.0056, rmse=0.001))
    assert len(failures) == 1
    assert "capped at inconclusive" in caplog.text


def test_require_gate_power_raises_on_a_missing_margin() -> None:
    spec = _correctness_spec()
    with pytest.raises(ValueError, match="no non_inferiority_margin"):
        require_gate_power(spec, _estimator(), margins={"rmse": 0.005})
