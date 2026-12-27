"""``fplt exp run``: submit + stage-1 component/forecast screen (#445).

Freezes gates via ``submit_batch`` (catalog arm reuse), then scores stage 1
through the component-cache / ``fplt exp component`` machinery with optional
reduced ``n_sims`` (recorded on the manifest). An EvalSpec with any arm that
is not a layered ``CompositePredictor`` is screened through promote-eval's
compare engine instead (``exp_compare``, B2a). Writes ``arm_metrics`` and
``screen`` under ``experiments/exp=<id>/results/``. Re-runs skip completed
arms (per-arm stage-1 markers + existing result tables).
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import polars as pl

from fplt.backtest.component_experiment import (
    CONTROL_ARM,
    CacheStats,
    FitCacheAddress,
    measure_to_arm_metrics,
    parse_component_window,
    resolve_arm_models,
    resolve_arm_pipelines,
    run_component_experiment,
)
from fplt.backtest.decision_scorer import (
    DecisionSeriesProducer,
    windows_from_manifest,
)
from fplt.backtest.decision_series import DECISION_STAGE, decision_chip_policies
from fplt.backtest.equivalence import is_equivalence_kind
from fplt.backtest.eval_gate import EvalGateSpec, guardrail_outcome
from fplt.backtest.eval_spec import (
    EvalSpec,
    eval_spec_models,
    measure_eval_coverage,
    parse_screen_metric,
)
from fplt.backtest.exp_compare import (
    COMPARE_ENGINE,
    COMPARE_STAGE,
    compare_arm_labels,
    run_compare_stage1,
    uses_compare_engine,
)
from fplt.backtest.exp_decide import (
    DecisionScorer,
    ExpDecision,
    PerUnitDecisionScorer,
    decide_experiment,
)
from fplt.backtest.exp_summary import render_summary
from fplt.backtest.experiment_speed import production_n_sims_from_params
from fplt.backtest.inert import (
    InertCheck,
    inert_from_coverage,
    resolve_inert_settings,
    run_inert_precheck,
    sample_gws,
)
from fplt.backtest.inert_spec import require_distinct_arms
from fplt.backtest.power_gate import eval_window_estimator, require_gate_power
from fplt.backtest.two_stage_screening import (
    ArmStageScore,
    ScreeningConfig,
    run_two_stage_screen,
    scores_from_paired_series,
    skipped_stage1_screen,
)
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.models.component_cache import LAYERED_COMPONENT_SLOTS
from fplt.models.pipeline_spec import PipelineSpec, PolicyChips
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.manifests import ExperimentVerdict
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiment_submit import load_eval_ref, submit_batch
from fplt.store.experiments import (
    experiment_dir,
    find_experiment_by_eval_hash,
    hash_eval_spec_payload,
    is_stage1_arm_complete,
    load_experiment_manifest,
    load_stage1_arm_metrics,
    load_stage1_arm_metrics_by_gw,
    mark_stage1_arm_complete,
    write_experiment_results,
)
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

# Prefer loss metrics where lower is better (control − treatment = benefit).
STAGE1_METRIC_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("components", "brier_60"),
    ("components", "brier_played"),
    ("components", "rps"),
    ("prediction", "mean_rps"),
    ("prediction", "mean_log_score"),
)

ScreenMetric = tuple[str, str]
"""``(arm_metrics stage, metric)`` a proposal's stage-1 gate declares (#601)."""


class _GateLike(Protocol):
    """Minimal gate shape shared by ``GateEntry`` and ``GateSpec``."""

    stage: str
    metric: str


def screen_metric_from_gates(gates: Iterable[_GateLike]) -> ScreenMetric | None:
    """Return the ``(arm_metrics stage, metric)`` the first stage-1 gate declares.

    The first gate whose ``stage`` is ``component:<slot>`` (arm_metrics stage
    ``components``) or ``prediction`` wins. ``None`` (no stage-1 gate) keeps
    the slot / ``STAGE1_METRIC_CANDIDATES`` fallback.
    """
    for gate in gates:
        stage = gate.stage.strip()
        if stage.startswith("component:"):
            return "components", gate.metric
        if stage == "prediction":
            return "prediction", gate.metric
    return None


def stage1_metric_key(
    arm_metrics: pl.DataFrame,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
) -> str | None:
    """``stage/metric`` for reporting: declared gate first, else first with values.

    A declared ``screen_metric`` is always returned (even when arm_metrics has
    no values for it), so the phone report header names what stage 1 screened
    on. With no declaration, falls through ``_pick_stage1_metric_frame`` and
    returns ``None`` when no candidate has values (never raises).
    """
    if screen_metric is not None:
        stage, metric = screen_metric
        return f"{stage}/{metric}"
    if arm_metrics.is_empty():
        return None
    try:
        stage, metric, _ = _pick_stage1_metric_frame(arm_metrics, None, candidates)
    except ValueError:
        return None
    return f"{stage}/{metric}"


TOP_LEVEL = "top-level"
"""``changed_slots`` label for a change outside every component slot."""

PLAYER_RMSE_SCREEN: tuple[ScreenMetric, ...] = (("prediction", "mse_mean"),)
"""Player-fixture squared error of xPts (monotone in player RMSE)."""

# Default stage-1 screen per changed slot: the first metric with values wins.
# Every entry is a loss (lower is better). A slot's own target comes first, so
# an involvement lever is not screened on the points PMF RPS, which it barely
# moves (#612 penalty evals: "no stage-1 survivors" on prediction/mean_rps).
SLOT_SCREEN_CANDIDATES: Mapping[str, tuple[ScreenMetric, ...]] = {
    "score": (("components", "rps"), ("prediction", "mean_rps"), *PLAYER_RMSE_SCREEN),
    "minutes": (
        ("components", "brier_60"),
        ("components", "brier_played"),
        ("prediction", "log_60"),
        *PLAYER_RMSE_SCREEN,
    ),
    "involvement": (
        ("prediction", "log_goal"),
        ("prediction", "log_assist"),
        *PLAYER_RMSE_SCREEN,
    ),
    "other": (("prediction", "log_haul"), *PLAYER_RMSE_SCREEN),
}

SLOT_SCREEN_GUARDRAILS: Mapping[str, tuple[ScreenMetric, ...]] = {
    "minutes": (("components", "log_60"),),
}
"""Metrics a slot's default screen must not clearly worsen (B2b).

``minutes_isotonic_ab`` passed on ``components/brier_60`` while ``log_60`` got
clearly worse (sharper but miscalibrated tails), so the minutes screen also
guards ``components/log_60``. A declared ``screen_metric`` carries none.
"""

SCREEN_TIE_ABS = 1e-12
"""Largest |control − treatment| on the screen metric still read as a tie."""


@dataclass(frozen=True)
class ExpRunResult:
    """Outcome of ``run_experiment`` (submit + stage 1)."""

    batch_id: str
    experiment_id: str
    arm_metrics: pl.DataFrame
    screen: pl.DataFrame
    skipped_arms: tuple[str, ...]
    cache: CacheStats
    stage1_n_sims: int | None
    production_n_sims: int | None
    resumed: bool = False
    phases: Mapping[str, float] = field(default_factory=dict[str, float])
    arm_models: Mapping[str, ModelSpec] = field(
        default_factory=dict[str, ModelSpec], repr=False
    )
    """Arm label (``control`` included) to the ``ModelSpec`` stage 2 simulates."""
    arm_chips: Mapping[str, PolicyChips] | None = None
    """Arm label to the chip policy stage 2 plays (``decision_chip_policies``).

    ``None``: every arm shares one chip policy, so stage 2 plays chips off.
    """
    screen_metric: str | None = None
    """``stage/metric`` stage 1 screened on (``None`` when nothing was scored)."""
    stage2_skip_reason: str | None = None
    """Why stage 2 is skipped (no stage-2 measure declared); ``None`` runs it."""
    inert: InertCheck | None = None
    """Set when the inert-lever abort stopped the run before stage 1 (B1)."""
    screen_stop_reason: str | None = None
    """Why stage 1 cannot judge the lever (tied or untouched screen metric).

    Set: the verdict is ``inconclusive`` at stage 1, never ``revert``.
    """
    stage1_skip_reason: str | None = None
    """Why stage 1 was not run (decision-only proposal, ``skip_stage1``).

    Set: every arm went to stage 2 unscreened; the verdict records the skip.
    """


def changed_slots(control: ModelSpec, treatment: ModelSpec) -> frozenset[str]:
    """Return the layered slots ``treatment`` changes relative to ``control``.

    A slot is changed when its component spec differs (``name`` ignored, so a
    renamed but identical component is unchanged) or exists in one spec only.
    Any other difference (params, features, train window, ...) adds
    ``TOP_LEVEL``.

    Args:
        control: Control ``ModelSpec``.
        treatment: Treatment ``ModelSpec``.

    Returns:
        Changed slot names, plus ``TOP_LEVEL`` when the top-level spec differs.
    """
    changed: set[str] = set()
    for slot in set(control.components) | set(treatment.components):
        ctrl = control.components.get(slot)
        trt = treatment.components.get(slot)
        if ctrl is None or trt is None or _spec_payload(ctrl) != _spec_payload(trt):
            changed.add(slot)
    if _spec_payload(control, "components") != _spec_payload(treatment, "components"):
        changed.add(TOP_LEVEL)
    return frozenset(changed)


def _spec_payload(spec: ModelSpec, *exclude: str) -> dict[str, Any]:
    return spec.model_dump(mode="json", exclude={"name", *exclude})


def screen_candidates_for(slots: Collection[str]) -> tuple[ScreenMetric, ...]:
    """Return the default stage-1 screen candidates for the changed ``slots``.

    One changed layered slot screens on its own target (``SLOT_SCREEN_CANDIDATES``);
    a top-level change, several slots, no change or an unknown slot screens on
    player-fixture squared error (``PLAYER_RMSE_SCREEN``).
    """
    if len(slots) == 1:
        (slot,) = tuple(slots)
        return SLOT_SCREEN_CANDIDATES.get(slot, PLAYER_RMSE_SCREEN)
    return PLAYER_RMSE_SCREEN


# Gate metric (``eval_gate.GATE_METRICS``) to the stage-1 ``prediction``
# loss that measures the same thing. Higher-is-better gates (spearman,
# top10_precision) have no stage-1 loss and keep the slot default screen.
# ``mae`` exists only on the compare engine; elsewhere the candidates after it
# take over, as for any candidate without values.
GATE_SCREEN_METRICS: Mapping[str, str] = {
    "rmse": "mse_mean",
    "brier_60": "brier_ge60",
    **{
        name: name
        for name in (
            "mae",
            "brier_played",
            "brier_goal",
            "brier_assist",
            "brier_cs",
            "brier_haul",
            "log_played",
            "log_60",
            "log_goal",
            "log_assist",
            "log_cs",
            "log_haul",
        )
    },
}


def gate_screen_metric(gate: EvalGateSpec | None) -> ScreenMetric | None:
    """Return the stage-1 screen a pre-registered ``gate:`` implies.

    ``defcon_rate_ab`` gated on RMSE but declared no ``screen_metric``, so
    stage 1 screened on the ``other`` slot default (``log_haul``) and reverted
    before the RMSE gate was ever applied. A gate states the question, so the
    screen should measure the same thing.

    Args:
        gate: The EvalSpec's ``gate:`` block, or ``None``.

    Returns:
        ``("prediction", <loss>)`` for a gate metric with a stage-1 loss
        (``GATE_SCREEN_METRICS``); ``None`` without a gate or for a metric
        with none.
    """
    if gate is None:
        return None
    metric = GATE_SCREEN_METRICS.get(gate.metric)
    return None if metric is None else (COMPARE_STAGE, metric)


def screen_candidates_with_gate(
    candidates: Sequence[ScreenMetric], gate: EvalGateSpec | None
) -> tuple[ScreenMetric, ...]:
    """Put the gate's implied screen (``gate_screen_metric``) first.

    Args:
        candidates: Slot default candidates (``screen_candidates_for``).
        gate: The EvalSpec's ``gate:`` block, or ``None``.

    Returns:
        ``candidates`` unchanged without a usable gate; otherwise the gate's
        screen followed by the remaining candidates, so the slot guardrails
        (``screen_guardrails_for``) still apply.
    """
    first = gate_screen_metric(gate)
    if first is None:
        return tuple(candidates)
    return (first, *(c for c in candidates if c != first))


def screen_guardrails_for(
    candidates: Sequence[ScreenMetric] | None,
) -> tuple[ScreenMetric, ...]:
    """Return the guardrails of the slot default screen within ``candidates``.

    Args:
        candidates: Default screen candidates (``screen_candidates_for``,
            possibly led by a gate's screen), or ``None``.

    Returns:
        ``SLOT_SCREEN_GUARDRAILS`` of the slot whose ``SLOT_SCREEN_CANDIDATES``
        are all in ``candidates``; empty otherwise.
    """
    if candidates is None:
        return ()
    present = set(candidates)
    for slot, guards in SLOT_SCREEN_GUARDRAILS.items():
        if set(SLOT_SCREEN_CANDIDATES[slot]) <= present:
            return guards
    return ()


def apply_screen_guardrails(
    screen: pl.DataFrame,
    by_gw: pl.DataFrame | None,
    guardrails: Sequence[ScreenMetric],
    *,
    max_worsening: float,
    control_arm: str = CONTROL_ARM,
) -> pl.DataFrame:
    """Stop stage-1 survivors that clearly worsen a guardrail metric.

    For each survivor and guardrail loss, ``d_t = control - treatment`` per GW
    (as for the screen metric) goes through ``eval_gate.guardrail_outcome``.
    A ``fail`` (non-inferiority interval entirely below ``-max_worsening``)
    stops the arm at stage 1 with ``stop_reason`` ``stage1_guardrail``; an
    unresolved guardrail (or no per-GW rows) lets it through to stage 2.

    Args:
        screen: ``TwoStageScreenSchema`` rows.
        by_gw: ``ArmMetricsByGwSchema`` rows, or ``None``.
        guardrails: ``(stage, metric)`` losses (``screen_guardrails_for``).
        max_worsening: Tolerated worsening (``loop.stage1_guardrail_max_worsening``).
        control_arm: Control arm label.

    Returns:
        ``screen`` with failing survivors deselected (``TwoStageScreenSchema``).
    """
    survivors = screen.filter(pl.col("stage2_selected"))["arm"].to_list()
    failed: set[str] = set()
    for stage, metric in guardrails if survivors else ():
        series = _paired_series_by_arm(
            by_gw, stage=stage, metric=metric, arms=survivors, control=control_arm
        )
        for arm in survivors:
            outcome = guardrail_outcome(metric, max_worsening, series[arm])
            if outcome.status == "fail":
                logger.warning(
                    "stage 1: %s worsens guardrail %s/%s beyond %g; stopped",
                    arm,
                    stage,
                    metric,
                    max_worsening,
                )
                failed.add(arm)
    if not failed:
        return screen
    hit = pl.col("arm").is_in(sorted(failed))
    guarded = screen.with_columns(
        pl.when(hit).then(pl.lit("stage1")).otherwise("stop_stage").alias("stop_stage"),
        pl.when(hit)
        .then(pl.lit("stage1_guardrail"))
        .otherwise("stop_reason")
        .alias("stop_reason"),
        (pl.col("stage1_pass") & ~hit).alias("stage1_pass"),
        (pl.col("stage2_selected") & ~hit).alias("stage2_selected"),
    )
    return require_dataframe(TwoStageScreenSchema.validate(guarded))


def screen_stop_reason(
    arm_metrics: pl.DataFrame,
    by_gw: pl.DataFrame | None,
    *,
    component: str,
    changed: Collection[str] | None,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
    control_arm: str = CONTROL_ARM,
) -> str | None:
    """Return why the stage-1 screen cannot judge the lever, or ``None``.

    Two cases make a stage-1 "no survivors" meaningless, so the verdict must be
    ``inconclusive`` rather than ``revert``:

    1. The screen metric is a ``components`` metric (it scores ``component``)
       and ``changed`` is known but does not include ``component``.
    2. The screen metric is identical (within ``SCREEN_TIE_ABS``) for the
       control and every treatment arm, per GW and in aggregate.

    Args:
        arm_metrics: ``ArmMetricsSchema`` aggregate rows.
        by_gw: ``ArmMetricsByGwSchema`` rows, or ``None``.
        component: Slot the stage-1 ``components`` rows score.
        changed: Slots the treatment changes (``changed_slots``), or ``None``.
        screen_metric: Declared screen metric (as for stage 1).
        candidates: Default candidates (as for stage 1).
        control_arm: Control arm label.

    Returns:
        A one-line reason, or ``None`` when the screen can decide.
    """
    if arm_metrics.is_empty():
        return None
    stage, metric, frame = _pick_stage1_metric_frame(
        arm_metrics, screen_metric, candidates
    )
    label = f"{stage}/{metric}"
    if stage == "components" and changed is not None and component not in changed:
        return (
            f"stage-1 screen metric {label} scores the {component} slot, which the "
            f"treatment does not change (changed: {', '.join(sorted(changed))}); "
            "declare a screen_metric for the changed slot"
        )
    values = dict(zip(frame["arm"].to_list(), frame["value"].to_list(), strict=True))
    control = values.get(control_arm)
    arms = [arm for arm in values if arm != control_arm]
    if control is None or not arms:
        return None
    series = _paired_series_by_arm(
        by_gw, stage=stage, metric=metric, arms=arms, control=control_arm
    )
    for arm in arms:
        value = values[arm]
        if abs(value - control) > SCREEN_TIE_ABS:
            return None
        if any(abs(d) > SCREEN_TIE_ABS for d in series[arm]):
            return None
    return (
        f"stage-1 screen metric {label} is identical for control and every "
        f"treatment arm (|Δ| <= {SCREEN_TIE_ABS:g}): the lever does not move it, "
        "so stage 1 cannot reject it"
    )


def eval_window_label(spec: EvalSpec) -> str:
    """Map an EvalSpec window to a ``season`` / ``season:gw-gw`` string."""
    if not spec.window.seasons:
        raise ValueError(f"EvalSpec {spec.name!r} has empty window.seasons")
    return window_label(spec.window.seasons, spec.window.from_gw, spec.window.to_gw)


def window_label(seasons: Sequence[str], from_gw: int, to_gw: int) -> str:
    """Return the stage-1 window string for ``seasons`` / ``from_gw``–``to_gw``.

    Stage 1 screens the first season only; ``seasons`` must be non-empty.
    """
    season = seasons[0]
    if int(from_gw) == 1 and int(to_gw) == 38 and len(seasons) == 1:
        return season
    return f"{season}:{int(from_gw)}-{int(to_gw)}"


def stage1_component_slot(spec: EvalSpec) -> str:
    """Resolve the layered slot scored at stage 1.

    Prefers ``change.slot``; otherwise ``minutes`` when the control is layered.

    Raises:
        ValueError: No usable component slot.
    """
    slot = spec.change.slot
    if slot is not None:
        if slot not in LAYERED_COMPONENT_SLOTS:
            raise ValueError(
                f"change.slot {slot!r} is not a layered component "
                f"({LAYERED_COMPONENT_SLOTS})"
            )
        return slot
    models = load_model_specs()
    control = models.get(spec.control)
    if control is not None and "minutes" in control.components:
        return "minutes"
    raise ValueError(
        f"EvalSpec {spec.name!r} needs change.slot for stage-1 component screen"
    )


def treatment_patches_from_eval(
    spec: EvalSpec,
    models: Mapping[str, ModelSpec] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build PipelineSpec patches + labels matching ``submit_batch`` arm names.

    A registered arm is substituted by name; a patched arm (B3c) by its
    materialised ``ModelSpec`` (inline), since it has no registry entry.

    Args:
        spec: EvalSpec under test.
        models: ``eval_spec_models(spec)`` (built when omitted and needed).

    Returns:
        ``(patches, labels)`` for treatment, dose and baseline arms (not
        control).
    """
    labels = ["treatment", *spec.extra_arms]
    names = [spec.treatment, *spec.extra_arms]
    if spec.patched_arms and models is None:
        models = eval_spec_models(spec)
    patches: list[dict[str, Any]] = []
    for name in names:
        if name in spec.patched_arms and models is not None:
            patches.append({"model": models[name]})
        else:
            patches.append({"model": name})
    return patches, labels


def validate_eval_spec(spec: EvalSpec, *, models_dir: Path | None = None) -> str:
    """Check an EvalSpec can drive ``fplt exp run`` without reading any data.

    Runs the same config-only steps ``run_experiment`` runs before it
    touches ``FPLT_DATA_DIR``: structural preflight (window bounds, holdout
    overlap, minimum paired GWs), the stage-1 slot, and arm resolution (every
    arm ModelSpec exists and patches onto the control). ``experiment.yml``
    calls this before ``fplt data pull`` so a broken spec fails in seconds.

    Args:
        spec: Loaded EvalSpec.
        models_dir: Registry override.

    Returns:
        The stage-1 component slot, or ``COMPARE_ENGINE`` when an arm is not
        layered (stage 1 then runs through the compare engine).

    Raises:
        ValueError: Structural failure, no usable slot, an arm that does
            not resolve, a lever arm identical to the control
            (``InertSpecDiffError``), a patched arm that cannot be materialised
            (``SpecPatchError``), or a compare-engine spec with a
            non-``prediction`` screen metric or a patched arm.
        KeyError: An arm names an unknown ModelSpec or kind.
    """
    from fplt.backtest.eval_structure import structural_eval_failures

    failures = structural_eval_failures(spec)
    if failures:
        raise ValueError(
            f"EvalSpec {spec.name!r} fails structural preflight (no fit run): "
            + "; ".join(failures)
        )
    # Patched arms (B3c) are materialised in memory; a bad patch raises here.
    models = eval_spec_models(spec, models_dir=models_dir)
    names = (spec.control, spec.treatment, *spec.extra_arms)
    for name in names:
        if name not in models:
            raise KeyError(f"EvalSpec {spec.name!r}: unknown ModelSpec {name!r}")
    require_distinct_arms(spec, models)
    if uses_compare_engine(names, models):
        eval_window_label(spec)
        compare_arm_labels(spec.control, spec.treatment, spec.extra_arms)
        _require_compare_ready(spec)
        return COMPARE_ENGINE
    component = stage1_component_slot(spec)
    eval_window_label(spec)
    patches, labels = treatment_patches_from_eval(spec, models)
    resolve_arm_models(
        spec.control, component=component, arms=patches, arm_labels=labels
    )
    return component


def _require_compare_ready(spec: EvalSpec) -> None:
    """Reject what the compare engine cannot run: patched arms, non-prediction screens.

    ``compare_models`` loads arms by registered ModelSpec name, so a patched
    arm (B3c, in-memory only) has nothing to load.
    """
    if spec.patched_arms:
        raise ValueError(
            f"EvalSpec {spec.name!r}: patched arms "
            f"{sorted(spec.patched_arms)} need layered arms; compare-engine "
            "stage 1 (a non-layered arm) runs registered ModelSpecs only "
            "(mint them with `fplt spec mint`)"
        )
    if spec.screen_metric is None:
        return
    stage, _ = parse_screen_metric(spec.screen_metric)
    if stage != COMPARE_STAGE:
        raise ValueError(
            f"EvalSpec {spec.name!r}: screen_metric {spec.screen_metric!r} needs "
            "layered arms; compare-engine stage 1 (a non-layered arm) scores "
            f"stage {COMPARE_STAGE!r} only"
        )


def stage1_scores_from_arm_metrics(
    arm_metrics: pl.DataFrame,
    arm_metrics_by_gw: pl.DataFrame | None = None,
    *,
    control_arm: str = CONTROL_ARM,
    margin: float = 0.0,
    min_gws: int = 8,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
) -> list[ArmStageScore]:
    """Derive stage-1 ``ArmStageScore`` rows from paired per-GW series.

    The aggregate ``arm_metrics`` only picks the screening metric: the declared
    ``screen_metric`` when given, else the first of ``candidates`` (default
    ``STAGE1_METRIC_CANDIDATES``) with values. The test itself runs on
    ``arm_metrics_by_gw``: per deadline ``d_t = control − treatment`` (every
    candidate is a loss, lower is better, so positive means treatment better),
    inner-joined on ``(season, gw)``, then HAC via ``scores_from_paired_series``.
    An arm with fewer than ``min_gws`` paired GWs (or no per-GW rows, e.g. a
    legacy experiment) is flagged ``insufficient`` rather than given a
    meaningless p-value.

    Args:
        arm_metrics: ``ArmMetricsSchema`` aggregate rows (metric selection).
        arm_metrics_by_gw: ``ArmMetricsByGwSchema`` rows, or ``None``.
        control_arm: Control arm label.
        margin: Pre-declared superiority margin.
        min_gws: Minimum paired GWs required to test an arm.
        screen_metric: Declared ``(stage, metric)`` to screen on; never
            replaced by a fallback.
        candidates: Ordered fallback candidates when nothing is declared
            (``screen_candidates_for``); ``None`` uses
            ``STAGE1_METRIC_CANDIDATES``.

    Returns:
        One score per treatment arm that has an aggregate value.

    Raises:
        ValueError: No stage-1 metric, the declared ``screen_metric`` has no
            values, or the control arm is missing.
    """
    if arm_metrics.is_empty():
        return []
    stage, metric, frame = _pick_stage1_metric_frame(
        arm_metrics, screen_metric, candidates
    )
    control_rows = frame.filter(pl.col("arm") == control_arm)
    if control_rows.is_empty():
        raise ValueError(
            f"arm_metrics missing control arm {control_arm!r} for {stage}/{metric}"
        )
    arms = [
        arm
        for arm in sorted(set(frame["arm"].to_list()) - {control_arm})
        if frame.filter(pl.col("arm") == arm)["value"][0] is not None
    ]
    series = _paired_series_by_arm(
        arm_metrics_by_gw, stage=stage, metric=metric, arms=arms, control=control_arm
    )
    return list(scores_from_paired_series(series, margin=margin, min_gws=min_gws))


def _paired_series_by_arm(
    by_gw: pl.DataFrame | None,
    *,
    stage: str,
    metric: str,
    arms: Sequence[str],
    control: str,
) -> dict[str, list[float]]:
    """Per-arm ``control − treatment`` series over shared ``(season, gw)``."""
    series: dict[str, list[float]] = {arm: [] for arm in arms}
    if by_gw is None or by_gw.is_empty():
        return series
    rows = by_gw.filter((pl.col("stage") == stage) & (pl.col("metric") == metric))
    ctrl = rows.filter(pl.col("arm") == control).select(
        "season", "gw", pl.col("value").alias("control_value")
    )
    for arm in arms:
        paired = (
            rows.filter(pl.col("arm") == arm)
            .join(ctrl, on=["season", "gw"], how="inner", validate="1:1")
            .sort("season", "gw")
        )
        series[arm] = (paired["control_value"] - paired["value"]).to_list()
    return series


def run_eval_spec(
    data_dir: Path,
    spec: str | Path | EvalSpec,
    *,
    output_dir: Path | None = None,
    evals_dir: Path | None = None,
    models_dir: Path | None = None,
    allow_dirty: bool = False,
    argv: list[str] | None = None,
    batch_label: str = "exp-run",
    **experiment_kwargs: Any,
) -> ExpRunResult | Any:
    """Run an EvalSpec through ``exp run`` (or equivalence for env/refactor).

    Improvement / component EvalSpecs use :func:`run_experiment`. Environment
    and refactor equivalence boards (``deps-equivalence``) still use the
    worktree harness via :func:`fplt.backtest.promote_eval.execute_promote_eval`
    until that path is folded into experiment storage (#463 follow-up).

    Args:
        data_dir: Local data root.
        spec: EvalSpec, stem, or YAML path.
        output_dir: Equivalence artifact directory (ignored for ``exp run``).
        evals_dir / models_dir: Registry overrides.
        allow_dirty / argv: Passed to the equivalence harness.
        batch_label: Batch label for ``run_experiment``.
        **experiment_kwargs: Forwarded to :func:`run_experiment`.

    Returns:
        :class:`ExpRunResult` for improvement specs, or ``PromoteEvalResult``
        for equivalence kinds.
    """
    loaded = (
        spec
        if isinstance(spec, EvalSpec)
        else load_eval_ref(str(spec), evals_dir=evals_dir)
    )
    if is_equivalence_kind(loaded.kind):
        from fplt.backtest.promote_eval import execute_promote_eval

        return execute_promote_eval(
            loaded,
            data_dir=data_dir,
            dry_run=False,
            allow_dirty=allow_dirty,
            models_dir=models_dir,
            output_dir=output_dir,
            argv=argv,
        )
    return run_experiment(
        data_dir,
        loaded,
        batch_label=batch_label,
        evals_dir=evals_dir,
        models_dir=models_dir,
        **experiment_kwargs,
    )


def run_experiment(
    data_dir: Path,
    spec: str | Path | EvalSpec,
    *,
    batch_label: str = "exp-run",
    stage1_n_sims: int | None = None,
    build_id: str | None = None,
    n_sims_override: int | None = None,
    batch_id: str | None = None,
    code_sha: str | None = None,
    lockfile_hash: str | None = None,
    submitted_by: str = "exp-run",
    host: str | None = None,
    evals_dir: Path | None = None,
    models_dir: Path | None = None,
) -> ExpRunResult:
    """Submit an EvalSpec batch and execute the stage-1 screen.

    Args:
        data_dir: Local data root (``fplt-lab`` mirror).
        spec: EvalSpec, stem, or YAML path.
        batch_label: Batch label for ``submit_batch``.
        stage1_n_sims: Reduced stage-1 sims; default from ``configs/loop.yaml``.
        build_id: Pin curated build recorded on the manifest (cache keys use
            per-deadline input digests, not the build).
        n_sims_override: Absolute sim count (tests); wins over screening rules.
        batch_id: Optional explicit batch id (tests).
        code_sha / lockfile_hash: Fingerprint overrides (tests).
        submitted_by / host: Manifest labels.
        evals_dir / models_dir: Registry overrides.

    Returns:
        Batch / experiment ids, measure tables, skipped arms, cache stats.

    Raises:
        ValueError: Spec cannot drive a stage-1 screen.
        InertSpecDiffError: Treatment or a dose arm resolves to the control's
            ModelSpec (E3).
        UnderpoweredExperimentError: The window cannot resolve the gate's
            ``min_effect`` or a guardrail margin, or on the correctness track
            a non-inferiority margin (and no ``allow_underpowered``).
        CoveragePreflightError: A new experiment's declared source is below
            its floor at some arm × deadline (``submit_batch`` preflight, F4);
            nothing is submitted or fitted. A resumed experiment passed it at
            submit, and every fit still runs its own check.
        FileNotFoundError: Spec path missing.
    """
    loaded = (
        spec
        if isinstance(spec, EvalSpec)
        else load_eval_ref(str(spec), evals_dir=evals_dir)
    )
    models = eval_spec_models(loaded, models_dir=models_dir)
    require_distinct_arms(loaded, models)
    require_gate_power(loaded, eval_window_estimator(loaded, data_dir))
    loop = load_loop_config()
    compare_engine = uses_compare_engine(
        (loaded.control, loaded.treatment, *loaded.extra_arms), models
    )
    if compare_engine:
        # Each arm runs at its own n_sims; no reduced stage-1 count applies.
        cheap_sims = None
        component = COMPARE_ENGINE
        _require_compare_ready(loaded)
    else:
        cheap_sims = stage1_n_sims if stage1_n_sims is not None else loop.stage1_n_sims
        component = stage1_component_slot(loaded)
    window = eval_window_label(loaded)
    patches, labels = treatment_patches_from_eval(loaded, models)
    control_model = models[loaded.control]
    production_n_sims = production_n_sims_from_params(control_model.params)
    changed: set[str] = set()
    # Baselines are not the lever: their slots never steer the screen metric.
    for name in (loaded.treatment, *loaded.dose_arms):
        changed |= changed_slots(control_model, models[name])
    declared = (
        parse_screen_metric(loaded.screen_metric)
        if loaded.screen_metric is not None
        else None
    )
    eval_hash = hash_eval_spec_payload(loaded.model_dump(mode="json"))

    existing_id = find_experiment_by_eval_hash(data_dir, eval_hash)
    if existing_id is not None:
        exp_id = existing_id
        manifest = load_experiment_manifest(data_dir, exp_id)
        batch_id_resolved = manifest.batch_id or batch_id or "resumed"
        logger.info("exp run resume: reusing experiment %s for eval_spec_hash", exp_id)
        previous = _stored_inert(data_dir, exp_id)
        if previous is not None:
            return _inert_run_result(
                batch_id_resolved, exp_id, previous, cheap_sims, production_n_sims
            )
    else:
        batch = submit_batch(
            data_dir,
            [loaded],
            batch_label=batch_label,
            models_dir=models_dir,
            build_id=build_id,
            code_sha=code_sha,
            lockfile_hash=lockfile_hash,
            submitted_by=submitted_by,
            host=host,
            batch_id=batch_id,
            stage1_n_sims=cheap_sims,
            production_n_sims=production_n_sims,
        )
        exp_id = batch.experiment_ids[0]
        batch_id_resolved = batch.batch_id
        manifest = load_experiment_manifest(data_dir, exp_id)
        inert = stage1_inert_check(
            data_dir, loaded, models=models, loop=loop, models_dir=models_dir
        )
        if inert is not None and inert.inert:
            _write_inert_verdict(data_dir, exp_id, inert, eval_hash)
            return _inert_run_result(
                batch_id_resolved, exp_id, inert, cheap_sims, production_n_sims
            )

    if compare_engine:
        return execute_compare_stage1(
            data_dir,
            exp_id,
            loaded,
            models=models,
            batch_id=batch_id_resolved,
            production_n_sims=production_n_sims,
            screen_metric=declared,
            screen_candidates=screen_candidates_with_gate(
                screen_candidates_for(changed), loaded.gate
            ),
        )
    return execute_stage1(
        data_dir,
        exp_id,
        base=loaded.control,
        component=component,
        window=window,
        patches=patches,
        labels=labels,
        batch_id=batch_id_resolved,
        stage1_n_sims=cheap_sims,
        production_n_sims=production_n_sims,
        build_id=build_id,
        manifest_build_id=manifest.build_id,
        n_sims_override=n_sims_override,
        code_sha=code_sha,
        lockfile_hash=lockfile_hash,
        submitted_by=submitted_by,
        host=host,
        screen_metric=declared,
        screen_candidates=screen_candidates_with_gate(
            screen_candidates_for(changed), loaded.gate
        ),
        changed=frozenset(changed),
        readout_arms=frozenset(loaded.baselines),
    )


def stage1_inert_check(
    data_dir: Path,
    spec: EvalSpec,
    *,
    models: Mapping[str, ModelSpec],
    loop: LoopConfig,
    models_dir: Path | None = None,
) -> InertCheck | None:
    """Run the inert-lever abort for an EvalSpec before stage 1 (B1).

    Coverage 0 on ``gates.coverage`` (unless ``allow_low_coverage``) is inert
    without predicting anything. Otherwise the pre-check predicts
    ``inert_precheck_gws`` GWs of the stage-1 window for control, treatment
    and every dose arm under the CRN seed and compares the frames. Baselines
    are not the lever, so they are not predicted.

    Args:
        data_dir: Local data root.
        spec: EvalSpec under test.
        models: Loaded ModelSpecs (control / treatment / arms).
        loop: Loop config (default tolerances and pre-check size).
        models_dir: Optional models override for the coverage plan.

    Returns:
        The check, or ``None`` when it is disabled or nothing was checked.
    """
    settings = resolve_inert_settings(spec.gates.inert, loop)
    if not settings.enabled:
        return None
    treatment = models[spec.treatment]
    if spec.gates.coverage.metric is not None and not spec.gates.allow_low_coverage:
        try:
            coverage = measure_eval_coverage(
                spec, data_dir=data_dir, treatment=treatment, models_dir=models_dir
            )
        except ValueError:
            logger.warning("inert check: coverage unavailable", exc_info=True)
            coverage = None
        if coverage is not None:
            hit = inert_from_coverage(
                coverage.metric, coverage.numerator, coverage.denominator
            )
            if hit is not None:
                return hit
    if settings.precheck_gws <= 0:
        return None
    window = parse_component_window(eval_window_label(spec))
    control = models[spec.control]
    arms = {"treatment": treatment, **{n: models[n] for n in spec.dose_arms}}
    return run_inert_precheck(
        data_dir,
        control,
        arms,
        season=window.seasons[0],
        gws=sample_gws(window.from_gw, window.to_gw, settings.precheck_gws),
        seasons_back=spec.window.seasons_back,
        eval_seed=int(control.seed),
        tolerance=settings.tolerance,
    )


def _write_inert_verdict(
    data_dir: Path, exp_id: str, check: InertCheck, eval_hash: str
) -> None:
    """Write ``verdict.json`` (``overall: inert``) and a short ``summary.md``."""
    verdict = ExperimentVerdict(
        overall="inert",
        gates=[{"inert": check.to_dict()}],
        computed_at=datetime.now(UTC),
        eval_spec_hash=eval_hash,
        stopped_at="inert",
        reason=check.reason,
    )
    summary = (
        f"# Experiment {exp_id}: INERT\n\n"
        f"Stopped before stage 1 ({check.source}): {check.reason}.\n\n"
        "The arms cannot differ on this window, so no statistics were run. "
        "Fix the lever's input (coverage, flag wiring, window) and resubmit.\n"
    )
    write_experiment_results(data_dir, exp_id, verdict=verdict, summary_md=summary)


def _stored_inert(data_dir: Path, exp_id: str) -> InertCheck | None:
    """Return the stored inert check when ``verdict.json`` says ``inert``."""
    path = experiment_dir(data_dir, exp_id) / "results" / "verdict.json"
    if not path.is_file():
        return None
    verdict = ExperimentVerdict.model_validate_json(path.read_text(encoding="utf-8"))
    if verdict.overall != "inert":
        return None
    payload: dict[str, Any] = verdict.gates[0].get("inert", {}) if verdict.gates else {}
    source = payload.get("source", "precheck")
    return InertCheck(
        inert=True,
        source=source
        if source in ("coverage", "precheck", "full_window")
        else "precheck",
        reason=verdict.reason or str(payload.get("reason", "inert")),
        n_rows=int(payload.get("n_rows", 0)),
        max_abs_diff=payload.get("max_abs_diff"),
        gws=tuple(int(g) for g in payload.get("gws", [])),
    )


def _inert_run_result(
    batch_id: str,
    exp_id: str,
    check: InertCheck,
    stage1_n_sims: int | None,
    production_n_sims: int | None,
) -> ExpRunResult:
    """Stage-1 result for an inert stop: no metrics, stage 2 skipped."""
    return ExpRunResult(
        batch_id=batch_id,
        experiment_id=exp_id,
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(),
        skipped_arms=(),
        cache=CacheStats(),
        stage1_n_sims=stage1_n_sims,
        production_n_sims=production_n_sims,
        stage2_skip_reason=f"inert: {check.reason}",
        inert=check,
    )


def execute_stage1(
    data_dir: Path,
    exp_id: str,
    *,
    base: str | PipelineSpec,
    component: str,
    window: str,
    patches: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    batch_id: str,
    stage1_n_sims: int | None,
    production_n_sims: int | None,
    build_id: str | None = None,
    manifest_build_id: str | None = None,
    n_sims_override: int | None = None,
    code_sha: str | None = None,
    lockfile_hash: str | None = None,
    submitted_by: str = "exp-run",
    host: str | None = None,
    screen_metric: ScreenMetric | None = None,
    score_only: bool = False,
    screen_candidates: Sequence[ScreenMetric] | None = None,
    changed: Collection[str] | None = None,
    readout_arms: Collection[str] = (),
) -> ExpRunResult:
    """Run (or resume) the stage-1 screen for an already-submitted experiment.

    Shared by ``run_experiment`` (EvalSpec) and the proposal runner. Re-runs
    skip arms with a stage-1 marker and reuse results already on disk.

    Args:
        data_dir: Local data root.
        exp_id: Submitted experiment id.
        base: Control base (``production``, a ModelSpec name, or a pipeline).
        component: Layered slot under test.
        window: ``season`` / ``season:gw-gw`` label.
        patches: Treatment arm patches (control is added).
        labels: Treatment arm labels, one per patch.
        batch_id: Batch id recorded on the result.
        stage1_n_sims / production_n_sims: Frozen screening fidelity.
        build_id: Pinned build label when the manifest has none (no longer
            part of cache keys).
        manifest_build_id: ``build_id`` frozen on the manifest, if any.
        n_sims_override: Absolute sim count (tests); wins over screening rules.
        code_sha / lockfile_hash / submitted_by / host: Fingerprint and labels.
        screen_metric: Declared ``(stage, metric)`` to screen on (proposal
            stage-1 gate); ``None`` uses ``screen_candidates``. An
            ``screen.parquet`` already on disk is kept (write-once).
        score_only: Fit only the score slot (``run_component_experiment``).
        screen_candidates: Ordered default candidates (``screen_candidates_for``
            the changed slots); ``None`` uses ``STAGE1_METRIC_CANDIDATES``.
        changed: Slots the treatment changes (``changed_slots``), used to flag
            a screen metric that cannot see the lever; ``None`` skips that check.
        readout_arms: Comparison-only labels (EvalSpec ``baselines``): scored
            and reported, never selected for stage 2.

    Returns:
        Measure tables, skipped arms, cache stats, the screened metric and
        ``screen_stop_reason`` (``screen_stop_reason``), and ``arm_chips``,
        the chip policy each arm plays at stage 2.

    Raises:
        ValueError: The declared ``screen_metric`` has no values.
        UnhonouredPipelineFieldError: An arm sets a pipeline field stage 2
            cannot play (``decision_chip_policies``); raised before any fit.
    """
    arm_names = (CONTROL_ARM, *labels)
    arm_models = resolve_arm_models(
        base,
        component=component,
        arms=patches,
        n_sims_override=n_sims_override,
        arm_labels=labels,
    )
    # Before any compute: an arm stage 2 cannot play as declared fails here.
    arm_chips = decision_chip_policies(
        resolve_arm_pipelines(
            base, component=component, arms=patches, arm_labels=labels
        ),
        control=CONTROL_ARM,
    )

    def _stop(metrics: pl.DataFrame, gw_rows: pl.DataFrame | None) -> str | None:
        return screen_stop_reason(
            metrics,
            gw_rows,
            component=component,
            changed=changed,
            screen_metric=screen_metric,
            candidates=screen_candidates,
        )

    def _label(metrics: pl.DataFrame) -> str | None:
        return _screened_label(metrics, screen_metric, screen_candidates)

    results_root = experiment_dir(data_dir, exp_id) / "results"
    existing_metrics = results_root / "arm_metrics.parquet"
    existing_screen = results_root / "screen.parquet"
    if existing_metrics.is_file():
        arm_metrics = require_dataframe(
            ArmMetricsSchema.validate(pl.read_parquet(existing_metrics))
        )
        by_gw = _read_by_gw(results_root)
        if existing_screen.is_file():
            screen = require_dataframe(
                TwoStageScreenSchema.validate(pl.read_parquet(existing_screen))
            )
        else:
            screen = _screen_from_metrics(
                arm_metrics, by_gw, screen_metric, screen_candidates, readout_arms
            )
            write_experiment_results(data_dir, exp_id, screen=screen)
        logger.info("exp run %s resume: results already on disk", exp_id)
        return ExpRunResult(
            batch_id=batch_id,
            experiment_id=exp_id,
            arm_metrics=arm_metrics,
            screen=screen,
            skipped_arms=arm_names,
            cache=CacheStats(),
            stage1_n_sims=stage1_n_sims,
            production_n_sims=production_n_sims,
            resumed=True,
            arm_models=arm_models,
            arm_chips=arm_chips,
            screen_metric=_label(arm_metrics),
            screen_stop_reason=_stop(arm_metrics, by_gw),
        )

    completed = [a for a in arm_names if is_stage1_arm_complete(data_dir, exp_id, a)]
    if len(completed) == len(arm_names):
        arm_metrics = _assemble_stage1_metrics(data_dir, exp_id, arm_names)
        by_gw = _assemble_stage1_by_gw(data_dir, exp_id, arm_names)
        screen = _screen_from_metrics(
            arm_metrics, by_gw, screen_metric, screen_candidates, readout_arms
        )
        _write_stage1_results(data_dir, exp_id, arm_metrics, screen, by_gw)
        return ExpRunResult(
            batch_id=batch_id,
            experiment_id=exp_id,
            arm_metrics=arm_metrics,
            screen=screen,
            skipped_arms=tuple(completed),
            cache=CacheStats(),
            stage1_n_sims=stage1_n_sims,
            production_n_sims=production_n_sims,
            resumed=True,
            arm_models=arm_models,
            arm_chips=arm_chips,
            screen_metric=_label(arm_metrics),
            screen_stop_reason=_stop(arm_metrics, by_gw),
        )

    cache_build = build_id if build_id is not None else "local"
    if manifest_build_id:
        cache_build = manifest_build_id

    scored = run_component_experiment(
        data_dir,
        base=base,
        component=component,
        arms=patches,
        window=window,
        code_sha=code_sha,
        lockfile_hash=lockfile_hash,
        build_id=cache_build,
        experiment_id=exp_id,
        submitted_by=submitted_by,
        host=host,
        n_sims_override=n_sims_override,
        screening_stage="stage1",
        stage1_n_sims=stage1_n_sims,
        skip_submit=True,
        arm_labels=labels,
        score_only=score_only,
    )
    arm_metrics = scored.arm_metrics
    by_gw = scored.arm_metrics_by_gw
    for arm in arm_names:
        if is_stage1_arm_complete(data_dir, exp_id, arm):
            continue
        rows = arm_metrics.filter(pl.col("arm") == arm)
        gw_rows = by_gw.filter(pl.col("arm") == arm)
        mark_stage1_arm_complete(
            data_dir,
            exp_id,
            arm,
            arm_metrics=rows if not rows.is_empty() else None,
            arm_metrics_by_gw=gw_rows if not gw_rows.is_empty() else None,
        )
    screen = _screen_from_metrics(
        arm_metrics, by_gw, screen_metric, screen_candidates, readout_arms
    )
    # Component experiment already wrote arm_metrics; add screen only.
    write_experiment_results(data_dir, exp_id, screen=screen)
    return ExpRunResult(
        batch_id=batch_id,
        experiment_id=exp_id,
        arm_metrics=arm_metrics,
        screen=screen,
        skipped_arms=tuple(completed),
        cache=scored.cache,
        stage1_n_sims=stage1_n_sims,
        production_n_sims=production_n_sims,
        resumed=False,
        phases=dict(scored.phases),
        arm_models=arm_models,
        arm_chips=arm_chips,
        screen_metric=_label(arm_metrics),
        screen_stop_reason=_stop(arm_metrics, by_gw),
    )


def skip_stage1(
    data_dir: Path,
    exp_id: str,
    *,
    base: PipelineSpec,
    patches: Sequence[Mapping[str, Any]],
    labels: Sequence[str],
    batch_id: str,
    production_n_sims: int | None,
    reason: str,
    n_sims_override: int | None = None,
) -> ExpRunResult:
    """Send every arm of a decision-only experiment straight to stage 2.

    Stage 1 scores model / forecast metrics, which an arm that changes only
    decision-stage fields cannot move, so it is not run. The screen
    (``skipped_stage1_screen``) selects every treatment arm with
    ``stop_reason=stage1_skipped`` and is written write-once (reused on
    resume). Stage 2 then judges the arms under the unchanged decision rule.

    Args:
        data_dir: Local data root.
        exp_id: Submitted experiment id.
        base: Control pipeline.
        patches: Treatment arm patches.
        labels: Treatment arm labels, one per patch.
        batch_id: Batch id recorded on the result.
        production_n_sims: Frozen stage-2 fidelity.
        reason: Why stage 1 is skipped (recorded on the result and verdict).
        n_sims_override: Absolute sim count (tests).

    Returns:
        Result with an empty ``arm_metrics``, the skip screen, ``arm_models``,
        ``arm_chips`` and ``stage1_skip_reason``.
    """
    arm_models = resolve_arm_models(
        base,
        component=DECISION_STAGE,
        arms=patches,
        n_sims_override=n_sims_override,
        arm_labels=labels,
    )
    arm_chips = decision_chip_policies(
        resolve_arm_pipelines(
            base, component=DECISION_STAGE, arms=patches, arm_labels=labels
        ),
        control=CONTROL_ARM,
    )
    stored = experiment_dir(data_dir, exp_id) / "results" / "screen.parquet"
    resumed = stored.is_file()
    if resumed:
        screen = require_dataframe(
            TwoStageScreenSchema.validate(pl.read_parquet(stored))
        )
    else:
        screen = skipped_stage1_screen(labels, control_arm=CONTROL_ARM)
        write_experiment_results(data_dir, exp_id, screen=screen)
    logger.info("exp run %s: stage 1 skipped: %s", exp_id, reason)
    return ExpRunResult(
        batch_id=batch_id,
        experiment_id=exp_id,
        arm_metrics=measure_to_arm_metrics(pl.DataFrame()),
        screen=screen,
        skipped_arms=(),
        cache=CacheStats(),
        stage1_n_sims=None,
        production_n_sims=production_n_sims,
        resumed=resumed,
        arm_models=arm_models,
        arm_chips=arm_chips,
        stage1_skip_reason=reason,
    )


def execute_compare_stage1(
    data_dir: Path,
    exp_id: str,
    spec: EvalSpec,
    *,
    models: Mapping[str, ModelSpec],
    batch_id: str,
    production_n_sims: int | None,
    screen_metric: ScreenMetric | None = None,
    screen_candidates: Sequence[ScreenMetric] | None = None,
) -> ExpRunResult:
    """Run (or resume) stage 1 through the compare engine (B2a).

    For EvalSpecs with a non-layered arm. ``exp_compare.run_compare_stage1``
    backtests every arm on the stage-1 window (first season) under the
    promote-eval CRN seed (the control's ``seed``) and scores the decision
    pool into ``prediction``-stage arm metrics; the screen is then the same
    as on the layered path. A resume reuses ``results/arm_metrics.parquet``
    (and the stored screen) without refitting. ``arm_models`` holds each
    arm's registered ``ModelSpec``, so stage 2 plays exactly those models.

    Args:
        data_dir: Local data root.
        exp_id: Submitted experiment id.
        spec: The EvalSpec.
        models: Loaded ModelSpecs.
        batch_id: Batch id recorded on the result.
        production_n_sims: Frozen production fidelity (reported only).
        screen_metric: Declared ``prediction`` screen metric, if any.
        screen_candidates: Default candidates (``screen_candidates_for``).

    Returns:
        Measure tables, the screened metric and ``screen_stop_reason``.

    Raises:
        ValueError: An arm scored no rows, or the declared screen metric has
            no values.
    """
    labels = compare_arm_labels(spec.control, spec.treatment, spec.extra_arms)
    arm_models = {label: models[name] for label, name in labels.items()}
    results_root = experiment_dir(data_dir, exp_id) / "results"
    resumed = (results_root / "arm_metrics.parquet").is_file()
    if resumed:
        arm_metrics = require_dataframe(
            ArmMetricsSchema.validate(
                pl.read_parquet(results_root / "arm_metrics.parquet")
            )
        )
        by_gw = _read_by_gw(results_root)
        logger.info("exp run %s resume: compare stage 1 already on disk", exp_id)
    else:
        window = eval_window_label(spec)
        parsed = parse_component_window(window)
        staged = run_compare_stage1(
            data_dir,
            labels=labels,
            season=parsed.seasons[0],
            from_gw=parsed.from_gw,
            to_gw=parsed.to_gw,
            window=window,
            seasons_back=spec.window.seasons_back,
            eval_seed=int(models[spec.control].seed),
            output_dir=experiment_dir(data_dir, exp_id) / "stage1_compare",
        )
        arm_metrics = staged.arm_metrics
        by_gw = staged.arm_metrics_by_gw
    if (results_root / "screen.parquet").is_file():
        screen = require_dataframe(
            TwoStageScreenSchema.validate(
                pl.read_parquet(results_root / "screen.parquet")
            )
        )
    else:
        screen = _screen_from_metrics(
            arm_metrics, by_gw, screen_metric, screen_candidates, spec.baselines
        )
    _write_stage1_results(data_dir, exp_id, arm_metrics, screen, by_gw)
    return ExpRunResult(
        batch_id=batch_id,
        experiment_id=exp_id,
        arm_metrics=arm_metrics,
        screen=screen,
        skipped_arms=tuple(labels) if resumed else (),
        cache=CacheStats(),
        stage1_n_sims=None,
        production_n_sims=production_n_sims,
        resumed=resumed,
        arm_models=arm_models,
        screen_metric=_screened_label(arm_metrics, screen_metric, screen_candidates),
        screen_stop_reason=screen_stop_reason(
            arm_metrics,
            by_gw,
            component=COMPARE_ENGINE,
            changed=None,
            screen_metric=screen_metric,
            candidates=screen_candidates,
        ),
    )


def decide_and_summarise(
    data_dir: Path,
    result: ExpRunResult,
    *,
    scorer: DecisionScorer | None = None,
    loop: LoopConfig | None = None,
) -> ExpDecision | None:
    """Run stage 2 + holdout on a stage-1 result and write the verdict artefacts.

    By default stage 2 simulates the control and stage-1 survivors with a
    ``DecisionSeriesProducer`` (#494); the holdout season is played only for
    the selected arm. An EvalSpec ``gate:`` frozen at submit is decided by
    that gate on the producer's prediction-metric series instead (B2b).
    Writes ``paired.parquet`` (when arms were scored),
    ``verdict.json``, ``per_unit.parquet`` (every simulated decision row, once,
    after the decision) and ``summary.md``. Without arm models (or without
    decision rows) the verdict is ``inconclusive`` with the early-stop reason;
    this never raises for missing series. A previously decided experiment is
    returned as ``None`` without simulating anything.

    Args:
        data_dir: Local data root.
        result: Stage-1 outcome from ``run_experiment`` / the proposal runner.
        scorer: Decision-series source (tests); default is the simulating
            producer, or ``per_unit.parquet`` rows when ``result`` has no arms.
        loop: Loop config (tests).

    Returns:
        The decision, or ``None`` when a verdict already exists on disk or
        ``result.stage2_skip_reason`` is set (then only a stage-1
        ``summary.md`` is written, once).
    """
    exp_id = result.experiment_id
    results = experiment_dir(data_dir, exp_id) / "results"
    if (results / "verdict.json").is_file():
        logger.info("exp run %s: verdict already written, skipping stage 2", exp_id)
        return None
    manifest = load_experiment_manifest(data_dir, exp_id)
    if result.stage2_skip_reason is not None:
        reason = result.stage2_skip_reason
        logger.info("exp run %s: skipping stage 2: %s", exp_id, reason)
        if not (results / "summary.md").is_file():
            summary = render_summary(
                manifest,
                result.screen,
                None,
                screen_metric=result.screen_metric,
                stage2_skip_reason=reason,
            )
            write_experiment_results(data_dir, exp_id, summary_md=summary)
        return None
    producer: DecisionSeriesProducer | None = None
    chosen = scorer
    if chosen is None and result.arm_models:
        selection, holdout = windows_from_manifest(manifest)
        producer = DecisionSeriesProducer(
            data_dir=data_dir,
            experiment_id=exp_id,
            control=result.arm_models[CONTROL_ARM],
            arms={a: m for a, m in result.arm_models.items() if a != CONTROL_ARM},
            selection=selection,
            holdout=holdout,
            horizon=manifest.horizon,
            fit_cache=FitCacheAddress.from_manifest(manifest),
            chips=result.arm_chips,
        )
        chosen = producer
    if chosen is None:
        chosen = PerUnitDecisionScorer(data_dir, exp_id)
    outcome = decide_experiment(
        data_dir,
        exp_id,
        result.screen,
        chosen,
        loop=loop,
        stage1_stop_reason=result.screen_stop_reason,
        gate_scorer=producer,
        stage1_skip_reason=result.stage1_skip_reason,
        screen_metric=result.screen_metric,
    )
    if producer is not None:
        hits = sum(producer.cache_stats.hits.values())
        misses = sum(producer.cache_stats.misses.values())
        logger.info(
            "exp run %s stage 2: component cache hits=%d misses=%d "
            "(stage-1 fits reused)",
            exp_id,
            hits,
            misses,
        )
        rows = producer.per_unit_rows()
        if not rows.is_empty() and not (results / "per_unit.parquet").is_file():
            write_experiment_results(data_dir, exp_id, per_unit=rows)
    summary = render_summary(
        manifest,
        result.screen,
        outcome,
        screen_metric=result.screen_metric,
        stage1_skip_reason=result.stage1_skip_reason,
    )
    write_experiment_results(data_dir, exp_id, summary_md=summary)
    return outcome


def _metric_frame(arm_metrics: pl.DataFrame, stage: str, metric: str) -> pl.DataFrame:
    """Rows for ``stage/metric`` (empty when absent or every value is null)."""
    frame = arm_metrics.filter(
        (pl.col("stage") == stage) & (pl.col("metric") == metric)
    )
    if frame["value"].drop_nulls().len() == 0:
        return frame.clear()
    return frame


def _pick_stage1_metric_frame(
    arm_metrics: pl.DataFrame,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
) -> tuple[str, str, pl.DataFrame]:
    if screen_metric is not None:
        stage, metric = screen_metric
        frame = _metric_frame(arm_metrics, stage, metric)
        if frame.is_empty():
            raise ValueError(
                f"declared stage-1 screen metric {stage}/{metric} has no values "
                "in arm_metrics (no fallback for a declared gate metric)"
            )
        return stage, metric, frame
    ordered = STAGE1_METRIC_CANDIDATES if candidates is None else tuple(candidates)
    for stage, metric in ordered:
        frame = _metric_frame(arm_metrics, stage, metric)
        if not frame.is_empty():
            return stage, metric, frame
    raise ValueError(
        "arm_metrics has no stage-1 metric among "
        + ", ".join(f"{s}/{m}" for s, m in ordered)
    )


def _screened_label(
    arm_metrics: pl.DataFrame,
    screen_metric: ScreenMetric | None,
    candidates: Sequence[ScreenMetric] | None = None,
) -> str | None:
    """``stage/metric`` stage 1 screens on, or ``None`` with no metrics."""
    if arm_metrics.is_empty():
        return None
    stage, metric, _ = _pick_stage1_metric_frame(arm_metrics, screen_metric, candidates)
    return f"{stage}/{metric}"


def _screen_from_metrics(
    arm_metrics: pl.DataFrame,
    by_gw: pl.DataFrame | None = None,
    screen_metric: ScreenMetric | None = None,
    candidates: Sequence[ScreenMetric] | None = None,
    readout_arms: Collection[str] = (),
) -> pl.DataFrame:
    loop = load_loop_config()
    min_gws = loop.stage1_min_gws
    scores = stage1_scores_from_arm_metrics(
        arm_metrics,
        by_gw,
        min_gws=min_gws,
        screen_metric=screen_metric,
        candidates=candidates,
    )
    short = [s.arm for s in scores if s.insufficient]
    if short:
        logger.warning(
            "stage 1: insufficient paired GWs (min %d) for arms %s; not tested",
            min_gws,
            short,
        )
    screen = require_dataframe(
        run_two_stage_screen(
            scores,
            config=ScreeningConfig(),
            stage2_scores=None,
            readout_arms=readout_arms,
        )
    )
    guards = () if screen_metric is not None else screen_guardrails_for(candidates)
    return apply_screen_guardrails(
        screen, by_gw, guards, max_worsening=loop.stage1_guardrail_max_worsening
    )


def _assemble_stage1_metrics(
    data_dir: Path, experiment_id: str, arms: Sequence[str]
) -> pl.DataFrame:
    frames: list[pl.DataFrame] = []
    for arm in arms:
        loaded = load_stage1_arm_metrics(data_dir, experiment_id, arm)
        if loaded is not None and not loaded.is_empty():
            frames.append(loaded)
    if not frames:
        path = (
            experiment_dir(data_dir, experiment_id) / "results" / "arm_metrics.parquet"
        )
        if path.is_file():
            return require_dataframe(ArmMetricsSchema.validate(pl.read_parquet(path)))
        return require_dataframe(
            ArmMetricsSchema.validate(
                pl.DataFrame(
                    schema={
                        "arm": pl.Utf8(),
                        "window": pl.Utf8(),
                        "metric": pl.Utf8(),
                        "value": pl.Float64(),
                        "se": pl.Float64(),
                        "n": pl.Int64(),
                        "stage": pl.Utf8(),
                        "schema_version": pl.Int64(),
                    }
                )
            )
        )
    return require_dataframe(ArmMetricsSchema.validate(pl.concat(frames)))


def _read_by_gw(results_root: Path) -> pl.DataFrame | None:
    """Read ``results/arm_metrics_by_gw.parquet`` when present (legacy: ``None``)."""
    path = results_root / "arm_metrics_by_gw.parquet"
    if not path.is_file():
        return None
    return require_dataframe(ArmMetricsByGwSchema.validate(pl.read_parquet(path)))


def _assemble_stage1_by_gw(
    data_dir: Path, experiment_id: str, arms: Sequence[str]
) -> pl.DataFrame | None:
    """Concatenate per-arm stage-1 per-GW markers (else the results file)."""
    frames = [
        f
        for arm in arms
        if (f := load_stage1_arm_metrics_by_gw(data_dir, experiment_id, arm))
        is not None
    ]
    if frames:
        return require_dataframe(pl.concat(frames))
    return _read_by_gw(experiment_dir(data_dir, experiment_id) / "results")


def _write_stage1_results(
    data_dir: Path,
    experiment_id: str,
    arm_metrics: pl.DataFrame,
    screen: pl.DataFrame,
    by_gw: pl.DataFrame | None = None,
) -> None:
    root = experiment_dir(data_dir, experiment_id) / "results"
    kwargs: dict[str, Any] = {}
    if (
        by_gw is not None
        and not by_gw.is_empty()
        and not (root / "arm_metrics_by_gw.parquet").is_file()
    ):
        kwargs["arm_metrics_by_gw"] = by_gw
    if not (root / "arm_metrics.parquet").is_file():
        kwargs["arm_metrics"] = arm_metrics
    if not (root / "screen.parquet").is_file():
        kwargs["screen"] = screen
    if kwargs:
        write_experiment_results(data_dir, experiment_id, **kwargs)


__all__ = [
    "PLAYER_RMSE_SCREEN",
    "SCREEN_TIE_ABS",
    "SLOT_SCREEN_CANDIDATES",
    "SLOT_SCREEN_GUARDRAILS",
    "STAGE1_METRIC_CANDIDATES",
    "TOP_LEVEL",
    "ExpRunResult",
    "ScreenMetric",
    "apply_screen_guardrails",
    "changed_slots",
    "decide_and_summarise",
    "eval_window_label",
    "execute_compare_stage1",
    "run_eval_spec",
    "run_experiment",
    "GATE_SCREEN_METRICS",
    "gate_screen_metric",
    "screen_candidates_for",
    "screen_candidates_with_gate",
    "screen_guardrails_for",
    "screen_metric_from_gates",
    "screen_stop_reason",
    "skip_stage1",
    "stage1_component_slot",
    "stage1_inert_check",
    "stage1_metric_key",
    "stage1_scores_from_arm_metrics",
    "treatment_patches_from_eval",
    "validate_eval_spec",
    "window_label",
]
