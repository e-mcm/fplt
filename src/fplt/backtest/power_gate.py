"""Refuse experiments whose pre-registered gate the window cannot pass (E1).

``promote-eval`` and ``fplt exp run`` used to print the power warnings of
``fplt.backtest.power`` and run anyway, so underpowered gates spent their
compute and ended ``inconclusive`` (``lgbm_minutes_ab``, ``anchored_shape_ab``:
0.001 / 0.002 guardrail margins against intervals about ±0.004 wide). This
module turns those warnings into a preflight error. ``gate.allow_underpowered``
(a reason) is the only way past it, and it caps the verdict at
``inconclusive`` (``exp_decide``). See ``docs/proposals/fail-loud-correctness.md``
§E1 / §E4.

A checked metric with no estimate is refused too (E2,
``NoPowerEstimateError``). Preflight does not compute a control-only estimate
itself: per-GW losses come only from a backtest run's ledger, and producing one
for the control on the window is a full walk-forward backtest of that arm. The
error names the ``fplt backtest`` command that produces it.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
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


class NoPowerEstimateError(UnderpoweredExperimentError):
    """No earlier control backtest run on the window gives a power estimate (E2)."""


@dataclass(frozen=True)
class GatePowerCheck:
    """Outcome of ``gate_power_failures``.

    Attributes:
        underpowered: One message per threshold below its detectable effect.
        unestimated: Checked metrics with no estimate on the window.
    """

    underpowered: tuple[str, ...] = ()
    unestimated: tuple[str, ...] = ()

    def messages(self) -> list[str]:
        """Return every failure as text (unresolvable, then unestimated)."""
        return [
            *self.underpowered,
            *(
                f"no {metric} power estimate on this window (no earlier backtest "
                "run of the control)"
                for metric in self.unestimated
            ),
        ]


def gate_power_failures(
    gate: EvalGateSpec, estimate_for: EstimateFor
) -> GatePowerCheck:
    """List the gate thresholds the window cannot resolve or cannot estimate.

    The primary metric is checked only when ``min_effect`` is positive (a zero
    minimum effect states no size to detect). Every guardrail is checked: a
    margin below the detectable effect mostly stays unresolved, which ends the
    run ``inconclusive`` even when the treatment improves the metric. A checked
    metric without an estimate (no earlier runs on the window) is listed in
    ``unestimated``: its threshold cannot be shown resolvable (E2).

    Args:
        gate: The EvalSpec's pre-registered ``gate:`` block.
        estimate_for: Window power estimate for a metric name.

    Returns:
        ``GatePowerCheck``; empty when every threshold resolves.
    """
    checks: list[tuple[str, float, Callable[[PowerEstimate, float], str | None]]] = []
    if gate.min_effect > 0:
        checks.append((gate.metric, gate.min_effect, min_effect_warning))
    checks.extend(
        (guardrail.metric, guardrail.max_worsening, guardrail_margin_warning)
        for guardrail in gate.guardrails
    )
    underpowered: list[str] = []
    unestimated: list[str] = []
    for metric, threshold, warn in checks:
        estimate = estimate_for(metric)
        if estimate is None:
            unestimated.append(metric)
            continue
        message = warn(estimate, threshold)
        if message is not None:
            underpowered.append(message)
    return GatePowerCheck(tuple(underpowered), tuple(unestimated))


def _estimate_hint(spec: EvalSpec) -> str:
    """How to give the window a power estimate: backtest the control on it."""
    window = spec.window
    commands = "; ".join(
        f"`fplt backtest --season {season} --from-gw {window.from_gw} "
        f"--to-gw {window.to_gw} --models {spec.control}`"
        for season in window.seasons
    )
    return (
        f"Backtest the control on the window first ({commands}; a "
        "treatment run on the same GWs gives the tighter paired estimate; "
        "with FPLT_LAB_BUCKET set the run is pushed to fplt-lab, where "
        "experiment.yml pulls it)"
    )


def eval_window_estimator(spec: EvalSpec, data_dir: Path) -> EstimateFor:
    """Return a per-metric estimator over ``spec``'s window from earlier runs.

    Uses the gate's ``alpha`` and ``loop.power_target``. An unreadable catalog
    or ledger logs a WARNING and gives no estimate for that metric, which
    ``require_gate_power`` then refuses (``NoPowerEstimateError``).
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
        NoPowerEstimateError: A checked metric has no estimate on the window
            (no earlier control backtest run) and the gate has no
            ``allow_underpowered`` reason.
        UnderpoweredExperimentError: A threshold is unresolvable and the gate
            has no ``allow_underpowered`` reason.
    """
    if spec.gate is None:
        return []
    check = gate_power_failures(spec.gate, estimate_for)
    failures = check.messages()
    if not failures:
        return []
    if spec.gate.allow_underpowered is None:
        override = (
            "or set gate.allow_underpowered: <reason> (verdict capped at inconclusive)."
        )
        if check.unestimated:
            raise NoPowerEstimateError(
                f"EvalSpec {spec.name!r} has no power estimate on its window: "
                + "; ".join(failures)
                + f". {_estimate_hint(spec)}, "
                + override
            )
        raise UnderpoweredExperimentError(
            f"EvalSpec {spec.name!r} cannot pass its gate on this window: "
            + "; ".join(failures)
            + ". Lengthen the window, gate on a higher-power metric, widen the "
            "margin, " + override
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
    "GatePowerCheck",
    "NoPowerEstimateError",
    "UnderpoweredExperimentError",
    "eval_window_estimator",
    "gate_power_failures",
    "require_gate_power",
]
