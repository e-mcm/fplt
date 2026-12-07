"""Pre-registered numeric gates for EvalSpecs (FDB-73 / model review B5).

Until now promote-eval's auto-verdict for improvement levers was always
``inconclusive``: ``gates.keep_if`` only names metrics, so every lever needed a
hand-written call. An optional ``gate:`` block on the EvalSpec pre-registers the
rule instead, and the runner applies it to the paired per-GW series:

* **Primary.** One metric (``rmse`` by default) with a minimum effect of
  interest ``min_effect`` (metric units, positive = treatment better) and a
  two-sided ``alpha``. ``d_t = control_loss_t - treatment_loss_t`` per target
  GW (higher-is-better metrics are negated by ``per_gw_losses`` first), so a
  positive mean always favours the treatment.
* **Guardrails.** Other metrics that must not worsen by more than
  ``max_worsening`` (non-inferiority on the same paired series).

Decision (same HAC + stationary-bootstrap interval as the descriptive table;
both intervals must agree, as in ``fplt.backtest.decision_engine``):

* ``keep``: the interval lies entirely above 0, the mean is at least
  ``min_effect``, and every guardrail passes non-inferiority.
* ``drop``: the interval lies entirely below ``min_effect`` (the effect is
  confidently smaller than pre-registered as worth having), or a guardrail
  fails clearly (its interval lies entirely below ``-max_worsening``).
* ``inconclusive``: anything else, including fewer than ``min_gws`` paired GWs.

That is the improvement track. A ``track: correctness`` EvalSpec (a bug fix,
G1) is decided by ``decide_non_inferiority`` instead: the gate metric and every
guardrail must each clear ``-loop.non_inferiority_margin[metric]``; a fix does
not have to win, only not get clearly worse (eval-protocol §2.8).

Specs without ``gate:`` keep the old behaviour (auto ``inconclusive``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast

import polars as pl
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from fplt.backtest.decision_engine import evaluate_paired_series
from fplt.backtest.intervals import (
    MetricName,
    interval_below_threshold,
    interval_clears_threshold,
    interval_to_dict,
    loss_differential,
    paired_interval,
    per_gw_losses,
)

GateVerdict = Literal["keep", "drop", "inconclusive"]
Track = Literal["correctness", "improvement"]
GateSuite = Literal["prediction"]
Direction = Literal["lower", "higher"]

# Metrics with a per-target-GW series in ``intervals.per_gw_losses`` and the
# direction that is better. Event scores read the ledger's ``p_*`` columns
# against realised outcomes, so component levers can gate on the target they
# move (played / 60+ / goal / assist / CS / haul) with far more power than
# player RMSE (model review B5).
GATE_METRICS: dict[str, Direction] = {
    "rmse": "lower",
    "mae": "lower",
    "spearman": "higher",
    "top10_precision": "higher",
    "brier_played": "lower",
    "brier_60": "lower",
    "brier_goal": "lower",
    "brier_assist": "lower",
    "brier_cs": "lower",
    "brier_haul": "lower",
    "log_played": "lower",
    "log_60": "lower",
    "log_goal": "lower",
    "log_assist": "lower",
    "log_cs": "lower",
    "log_haul": "lower",
}


def _check_metric(metric: str, direction: Direction | None) -> None:
    known = GATE_METRICS.get(metric)
    if known is None:
        raise ValueError(
            f"gate metric {metric!r} has no per-GW series; choose one of "
            f"{sorted(GATE_METRICS)}"
        )
    if direction is not None and direction != known:
        raise ValueError(
            f"gate metric {metric!r} is {known}-is-better; direction "
            f"{direction!r} contradicts it"
        )


class GateGuardrail(BaseModel):
    """A metric that must not worsen by more than ``max_worsening``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    max_worsening: float = Field(gt=0.0)
    direction: Direction | None = None

    @model_validator(mode="after")
    def _known(self) -> GateGuardrail:
        _check_metric(self.metric, self.direction)
        return self


class EvalGateSpec(BaseModel):
    """Pre-registered numeric decision rule on an EvalSpec (``gate:``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str = "rmse"
    suite: GateSuite = "prediction"
    direction: Direction | None = Field(
        default=None,
        description="Optional; must match the metric's known direction.",
    )
    min_effect: float = Field(
        default=0.0,
        ge=0.0,
        description="Minimum effect of interest in metric units (positive = better).",
    )
    alpha: float = Field(default=0.05, gt=0.0, lt=0.5)
    min_gws: int | None = Field(
        default=None,
        ge=2,
        description="Paired GWs required to decide; default loop.stage1_min_gws.",
    )
    guardrails: list[GateGuardrail] = Field(default_factory=list[GateGuardrail])
    allow_underpowered: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Reason to run although the window cannot resolve min_effect or a "
            "guardrail margin (fplt.backtest.power_gate); the verdict is then "
            "capped at inconclusive."
        ),
    )

    @model_validator(mode="after")
    def _known(self) -> EvalGateSpec:
        _check_metric(self.metric, self.direction)
        names = [g.metric for g in self.guardrails]
        if self.metric in names:
            raise ValueError(f"gate metric {self.metric!r} cannot also be a guardrail")
        if len(set(names)) != len(names):
            raise ValueError("gate guardrail metrics must be unique")
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_override(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # Keeps eval_spec_hash of every gated spec written before the field.
        data = handler(self)
        if self.allow_underpowered is None:
            data.pop("allow_underpowered", None)
        return data

    def metrics(self) -> tuple[str, ...]:
        """Return the primary metric followed by guardrail metrics."""
        return (self.metric, *(g.metric for g in self.guardrails))


def non_inferiority_margins(
    gate: EvalGateSpec, margins: Mapping[str, float]
) -> dict[str, float]:
    """Return the correctness-track margin for each gate metric (G1).

    On the correctness track the gate metric and every guardrail are tested for
    non-inferiority against ``loop.non_inferiority_margin[metric]``.

    Args:
        gate: The EvalSpec's ``gate:`` block.
        margins: ``LoopConfig.non_inferiority_margin``.

    Returns:
        Metric -> margin, primary metric first, then guardrails.

    Raises:
        ValueError: A gate metric has no configured margin.
    """
    missing = [metric for metric in gate.metrics() if metric not in margins]
    if missing:
        raise ValueError(
            f"track: correctness gate metric(s) {missing} have no "
            f"non_inferiority_margin in configs/loop.yaml (have {sorted(margins)})"
        )
    return {metric: float(margins[metric]) for metric in gate.metrics()}


@dataclass(frozen=True)
class GuardrailOutcome:
    """Non-inferiority readout for one guardrail."""

    metric: str
    max_worsening: float
    status: Literal["pass", "fail", "inconclusive"]
    detail: dict[str, Any]


@dataclass(frozen=True)
class GateDecision:
    """Auto-verdict from a pre-registered gate."""

    verdict: GateVerdict
    reason: str
    metric: str
    min_effect: float
    alpha: float
    n_gw: int
    mean: float | None
    primary: dict[str, Any] = field(default_factory=dict[str, Any])
    guardrails: tuple[GuardrailOutcome, ...] = ()
    track: Track = "improvement"
    margin: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable form for ``summary.json``.

        ``track`` / ``margin`` appear only on the correctness track, so the
        improvement-track readout keeps its shape.
        """
        extra: dict[str, Any] = {}
        if self.track == "correctness":
            extra = {"track": self.track, "margin": self.margin}
        return {
            **extra,
            "verdict": self.verdict,
            "reason": self.reason,
            "metric": self.metric,
            "min_effect": self.min_effect,
            "alpha": self.alpha,
            "n_gw": self.n_gw,
            "mean": self.mean,
            "primary": self.primary,
            "guardrails": [
                {
                    "metric": g.metric,
                    "max_worsening": g.max_worsening,
                    "status": g.status,
                    "detail": g.detail,
                }
                for g in self.guardrails
            ],
        }


def gate_series(
    scored: pl.DataFrame,
    *,
    control_id: str,
    treatment_id: str,
    metrics: Sequence[str],
) -> dict[str, list[float]]:
    """Return oriented paired per-GW ``d_t`` (positive = treatment better).

    ``per_gw_losses`` negates higher-is-better metrics, so ``control -
    treatment`` favours the treatment for every metric.

    Args:
        scored: Scored ledger rows of both arms (``LedgerSchema`` columns).
        control_id: Control ``model_id``.
        treatment_id: Treatment ``model_id``.
        metrics: Gate metric names (``GATE_METRICS`` keys).

    Returns:
        Metric -> paired series on the GWs both arms scored.
    """
    out: dict[str, list[float]] = {}
    for metric in metrics:
        name = cast(MetricName, metric)
        control = per_gw_losses(scored, model_id=control_id, metric=name)
        treatment = per_gw_losses(scored, model_id=treatment_id, metric=name)
        out[metric] = loss_differential(control, treatment).tolist()
    return out


def decide_gate(
    gate: EvalGateSpec,
    primary: Sequence[float],
    guardrails: Mapping[str, Sequence[float]],
    *,
    min_gws: int,
    bootstrap_reps: int = 500,
    bootstrap_seed: int = 0,
) -> GateDecision:
    """Apply ``gate`` to oriented paired per-GW series.

    Args:
        gate: Pre-registered gate.
        primary: ``d_t`` for ``gate.metric`` (positive = treatment better).
        guardrails: Guardrail metric → oriented ``d_t``.
        min_gws: Paired GWs needed (``gate.min_gws`` wins when set).
        bootstrap_reps: Stationary-bootstrap replications.
        bootstrap_seed: Bootstrap seed.

    Returns:
        ``GateDecision`` with the verdict and the numbers behind it.
    """
    need = gate.min_gws if gate.min_gws is not None else min_gws
    series = [float(x) for x in primary]
    if len(series) < need:
        return GateDecision(
            verdict="inconclusive",
            reason=f"{len(series)} paired GW(s) < {need} required by the gate",
            metric=gate.metric,
            min_effect=gate.min_effect,
            alpha=gate.alpha,
            n_gw=len(series),
            mean=None,
        )
    interval = paired_interval(
        series,
        metric=gate.metric,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        alpha=gate.alpha,
    )
    bounds = (
        interval.hac_ci_low,
        interval.hac_ci_high,
        interval.bootstrap_ci_low,
        interval.bootstrap_ci_high,
    )
    outcomes = tuple(
        guardrail_outcome(
            g.metric, g.max_worsening, guardrails.get(g.metric, ()), alpha=gate.alpha
        )
        for g in gate.guardrails
    )
    superior = interval_clears_threshold(*bounds, threshold=0.0)
    futile = interval_below_threshold(*bounds, threshold=gate.min_effect)
    mean = interval.mean
    failed = [g.metric for g in outcomes if g.status == "fail"]
    unsure = [g.metric for g in outcomes if g.status == "inconclusive"]
    if failed:
        verdict: GateVerdict = "drop"
        reason = f"guardrail(s) {failed} worsened beyond max_worsening"
    elif futile:
        verdict = "drop"
        reason = (
            f"{gate.metric} interval lies below min_effect {gate.min_effect:g} "
            f"(mean {mean:+.5g})"
        )
    elif superior and mean >= gate.min_effect and not unsure:
        verdict = "keep"
        reason = (
            f"{gate.metric} interval clears 0 and mean {mean:+.5g} >= min_effect "
            f"{gate.min_effect:g}; guardrails pass"
        )
    else:
        verdict = "inconclusive"
        bits: list[str] = []
        if not superior:
            bits.append(f"{gate.metric} interval includes 0")
        elif mean < gate.min_effect:
            bits.append(f"mean {mean:+.5g} < min_effect {gate.min_effect:g}")
        if unsure:
            bits.append(f"guardrail(s) {unsure} unresolved")
        reason = "; ".join(bits)
    return GateDecision(
        verdict=verdict,
        reason=reason,
        metric=gate.metric,
        min_effect=gate.min_effect,
        alpha=gate.alpha,
        n_gw=interval.n_gw,
        mean=mean,
        primary=interval_to_dict(interval),
        guardrails=outcomes,
    )


def decide_non_inferiority(
    gate: EvalGateSpec,
    primary: Sequence[float],
    guardrails: Mapping[str, Sequence[float]],
    *,
    margins: Mapping[str, float],
    min_gws: int,
    bootstrap_reps: int = 500,
    bootstrap_seed: int = 0,
) -> GateDecision:
    """Apply the correctness-track (non-inferiority) rule to ``gate`` (G1).

    The gate metric and every guardrail are tested on the same oriented paired
    series and intervals as ``decide_gate``, each against
    ``-margins[metric]`` (``loop.non_inferiority_margin``; it replaces a
    guardrail's ``max_worsening``). ``keep``: every interval lies strictly
    above its ``-margin``. ``drop``: any interval lies entirely below it.
    ``inconclusive``: anything else, including fewer than ``min_gws`` paired
    GWs. Superiority is not required: a buggy model is wrong whatever its
    metrics say.

    Args:
        gate: Pre-registered gate of a ``track: correctness`` EvalSpec.
        primary: ``d_t`` for ``gate.metric`` (positive = treatment better).
        guardrails: Guardrail metric -> oriented ``d_t``.
        margins: ``LoopConfig.non_inferiority_margin``.
        min_gws: Paired GWs needed (``gate.min_gws`` wins when set).
        bootstrap_reps: Stationary-bootstrap replications (primary).
        bootstrap_seed: Bootstrap seed (primary).

    Returns:
        ``GateDecision`` with ``track="correctness"`` and the primary margin.

    Raises:
        ValueError: A gate metric has no margin (``non_inferiority_margins``).
    """
    resolved = non_inferiority_margins(gate, margins)
    margin = resolved[gate.metric]
    need = gate.min_gws if gate.min_gws is not None else min_gws
    series = [float(x) for x in primary]
    common: dict[str, Any] = {
        "metric": gate.metric,
        "min_effect": 0.0,
        "alpha": gate.alpha,
        "track": "correctness",
        "margin": margin,
    }
    if len(series) < need:
        reason = f"{len(series)} paired GW(s) < {need} required by the gate"
        return GateDecision(
            "inconclusive", reason, n_gw=len(series), mean=None, **common
        )
    test = evaluate_paired_series(
        series,
        decision_type="non_inferiority",
        metric=gate.metric,
        alpha=gate.alpha,
        margin=margin,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
    )
    outcomes = tuple(
        guardrail_outcome(
            g.metric, resolved[g.metric], guardrails.get(g.metric, ()), alpha=gate.alpha
        )
        for g in gate.guardrails
    )
    status = {gate.metric: test.verdict, **{g.metric: g.status for g in outcomes}}
    failed = [metric for metric, s in status.items() if s == "fail"]
    unsure = [metric for metric, s in status.items() if s == "inconclusive"]
    if failed:
        verdict: GateVerdict = "drop"
        reason = f"{failed} interval(s) lie below -non_inferiority_margin"
    elif not unsure:
        verdict = "keep"
        reason = (
            f"non-inferior: {gate.metric} and guardrails clear "
            f"-non_inferiority_margin (mean {test.interval.mean:+.5g})"
        )
    else:
        verdict = "inconclusive"
        reason = f"{unsure} interval(s) include -non_inferiority_margin"
    return GateDecision(
        verdict,
        reason,
        n_gw=test.interval.n_gw,
        mean=test.interval.mean,
        primary=test.detail,
        guardrails=outcomes,
        **common,
    )


def guardrail_outcome(
    metric: str,
    max_worsening: float,
    series: Sequence[float],
    *,
    alpha: float = 0.05,
) -> GuardrailOutcome:
    """Test that ``metric`` did not worsen by more than ``max_worsening``.

    Non-inferiority on the oriented paired series (positive = treatment
    better): ``pass`` when the interval clears ``-max_worsening``, ``fail``
    when it lies entirely below it, else ``inconclusive`` (also with fewer
    than 2 paired GWs). Also used by the ``fplt exp run`` stage-1 screen
    guardrails.

    Args:
        metric: Guardrail metric name (for the report and the HAC lag rule).
        max_worsening: Tolerated worsening in metric units (> 0).
        series: Oriented paired per-GW ``d_t``.
        alpha: Two-sided interval level.

    Returns:
        ``GuardrailOutcome``.
    """
    values = [float(x) for x in series]
    if len(values) < 2:
        return GuardrailOutcome(
            metric=metric,
            max_worsening=max_worsening,
            status="inconclusive",
            detail={"n_gw": len(values), "reason": "no paired series"},
        )
    test = evaluate_paired_series(
        values,
        decision_type="non_inferiority",
        metric=metric,
        alpha=alpha,
        margin=max_worsening,
    )
    status: Literal["pass", "fail", "inconclusive"] = "inconclusive"
    if test.verdict == "pass":
        status = "pass"
    elif test.clear_failure:
        status = "fail"
    return GuardrailOutcome(metric, max_worsening, status, test.detail)


__all__ = [
    "GATE_METRICS",
    "EvalGateSpec",
    "GateDecision",
    "GateGuardrail",
    "GateVerdict",
    "GuardrailOutcome",
    "Track",
    "decide_gate",
    "decide_non_inferiority",
    "gate_series",
    "guardrail_outcome",
    "non_inferiority_margins",
]
