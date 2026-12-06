"""Refuse experiments whose pre-registered gate the window cannot pass (E1).

``promote-eval`` and ``fplt exp run`` used to print the power warnings of
``fplt.backtest.power`` and run anyway, so underpowered gates spent their
compute and ended ``inconclusive`` (``lgbm_minutes_ab``, ``anchored_shape_ab``:
0.001 / 0.002 guardrail margins against intervals about ±0.004 wide). This
module turns those warnings into a preflight error. ``gate.allow_underpowered``
(a reason) is the only way past it, and it caps the verdict at
``inconclusive`` (``exp_decide``). See ``docs/proposals/fail-loud-correctness.md``
§E1 / §E4.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import cast

from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.eval_spec import EvalSpec
from fplt.backtest.power import (
    MetricName,
    PowerEstimate,
    guardrail_margin_warning,
    min_effect_warning,
    window_power_estimate,
)
from fplt.loop.config import load_loop_config

logger = logging.getLogger(__name__)

EstimateFor = Callable[[str], PowerEstimate | None]
"""Detectable-effect estimate for a gate metric on the planned window."""


class UnderpoweredExperimentError(ValueError):
    """The window cannot resolve the gate's ``min_effect`` or a guardrail margin."""


def gate_power_failures(gate: EvalGateSpec, estimate_for: EstimateFor) -> list[str]:
    """List the gate thresholds the window cannot resolve at the target power.

    The primary metric is checked only when ``min_effect`` is positive (a zero
    minimum effect states no size to detect). Every guardrail is checked: a
    margin below the detectable effect mostly stays unresolved, which ends the
    run ``inconclusive`` even when the treatment improves the metric. A metric
    without an estimate (no earlier runs on the window) is not checked here.

    Args:
        gate: The EvalSpec's pre-registered ``gate:`` block.
        estimate_for: Window power estimate for a metric name.

    Returns:
        One message per unresolvable threshold; empty when all resolve.
    """
    failures: list[str] = []
    if gate.min_effect > 0:
        primary = estimate_for(gate.metric)
        if primary is not None:
            message = min_effect_warning(primary, gate.min_effect)
            if message is not None:
                failures.append(message)
    for guardrail in gate.guardrails:
        estimate = estimate_for(guardrail.metric)
        if estimate is None:
            continue
        message = guardrail_margin_warning(estimate, guardrail.max_worsening)
        if message is not None:
            failures.append(message)
    return failures


def eval_window_estimator(spec: EvalSpec, data_dir: Path) -> EstimateFor:
    """Return a per-metric estimator over ``spec``'s window from earlier runs.

    Uses the gate's ``alpha`` and ``loop.power_target``. An unreadable catalog
    or ledger logs a WARNING and gives no estimate for that metric.
    """
    loop = load_loop_config()
    alpha = spec.gate.alpha if spec.gate is not None else loop.power_alpha

    def estimate_for(metric: str) -> PowerEstimate | None:
        try:
            return window_power_estimate(
                data_dir,
                control=spec.control,
                treatment=spec.treatment,
                seasons=spec.window.seasons,
                from_gw=spec.window.from_gw,
                to_gw=spec.window.to_gw,
                alpha=alpha,
                power=loop.power_target,
                metric=cast(MetricName, metric),
            )
        except (OSError, ValueError) as exc:
            logger.warning(
                "%s: power estimate for %s unavailable: %s", spec.name, metric, exc
            )
            return None

    return estimate_for


def require_gate_power(spec: EvalSpec, estimate_for: EstimateFor) -> list[str]:
    """Raise unless ``spec``'s gate is resolvable or knowingly underpowered.

    Args:
        spec: EvalSpec about to run.
        estimate_for: Per-metric window estimator (``eval_window_estimator``).

    Returns:
        The unresolvable thresholds accepted through ``allow_underpowered``
        (empty when every threshold resolves or the spec has no gate).

    Raises:
        UnderpoweredExperimentError: A threshold is unresolvable and the gate
            has no ``allow_underpowered`` reason.
    """
    if spec.gate is None:
        return []
    failures = gate_power_failures(spec.gate, estimate_for)
    if not failures:
        return []
    if spec.gate.allow_underpowered is None:
        raise UnderpoweredExperimentError(
            f"EvalSpec {spec.name!r} cannot pass its gate on this window: "
            + "; ".join(failures)
            + ". Lengthen the window, gate on a higher-power metric, widen the "
            "margin, or set gate.allow_underpowered: <reason> (verdict capped "
            "at inconclusive)."
        )
    logger.warning(
        "%s: underpowered gate accepted (allow_underpowered: %s); verdict "
        "capped at inconclusive: %s",
        spec.name,
        spec.gate.allow_underpowered,
        "; ".join(failures),
    )
    return failures


__all__ = [
    "EstimateFor",
    "UnderpoweredExperimentError",
    "eval_window_estimator",
    "gate_power_failures",
    "require_gate_power",
]
