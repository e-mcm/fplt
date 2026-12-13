"""``fplt exp run <proposal>``: submit a ProposalSpec and run the stage-1 screen.

Proposals are ``PipelineSpec`` patch experiments (#502), not ``EvalSpec``
control / treatment pairs. This module recognises a proposal reference, submits
it as a ``proposal``-flavour experiment (``submit_proposal``: frozen arms,
windows and ``DecisionSpec``) and runs the shared stage-1 component screen.

Stage 1 screens one layered component. A proposal whose every arm differs
from the control only in decision-stage fields (``DECISION_ONLY_PATHS``, the
chip policy) skips stage 1 and sends every arm to stage 2, which judges it
under the unchanged decision rule (``decision_only_reason``). Any other
planner, policy or data intervention is still rejected (``component_slot``).

Stages are inferred from the existing proposal fields (#601): the first
``component:<slot>`` / ``prediction`` gate picks the stage-1 screen metric; a
score-slot proposal whose measures are all ``component:score`` runs score-only;
a proposal with no ``decision`` / ``season`` measure skips stage 2.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Sequence
from pathlib import Path

import yaml

from fplt.backtest.component_experiment import model_for_pipeline
from fplt.backtest.decision_series import (
    DECISION_STAGE,
    HONOURED_CHIP_PATHS,
    decision_chip_policies,
)
from fplt.backtest.exp_run import (
    ExpRunResult,
    ScreenMetric,
    execute_stage1,
    screen_candidates_for,
    screen_metric_from_gates,
    skip_stage1,
)
from fplt.backtest.experiment_speed import production_n_sims_from_params
from fplt.backtest.power_gate import UnderpoweredExperimentError
from fplt.loop.config import load_loop_config
from fplt.loop.ideas import BaseLoader, load_proposal_spec
from fplt.loop.proposal_submit import resolve_proposal_arms, submit_proposal
from fplt.loop.validate import (
    ProposalValidationError,
    default_proposals_dir,
    intervention_stage,
    proposal_power_check,
)
from fplt.models.pipeline_patch import ResolvedArm, resolved_flat_diff
from fplt.models.pipeline_spec import behaviour_pipeline_hash
from fplt.models.spec import ModelSpec
from fplt.schemas.loop_ideas import ProposalSpec

logger = logging.getLogger(__name__)

_PROPOSAL_KEYS = frozenset({"hypothesis", "intervention"})
_STAGE2_STAGES = frozenset({"decision", "season"})
# Pipeline leaves only stage 2 reads: an arm that changes nothing else cannot
# move any stage-1 (model / forecast) metric.
DECISION_ONLY_PATHS = frozenset(HONOURED_CHIP_PATHS)


def resolve_proposal_path(ref: str, *, proposals_dir: Path | None = None) -> Path:
    """Resolve a proposal reference to its YAML path.

    Args:
        ref: Repo-relative or absolute path, or a stem under ``proposals_dir``.
        proposals_dir: Override ``configs/experiments/proposals``.

    Returns:
        The existing YAML file.

    Raises:
        FileNotFoundError: Neither the path nor ``<stem>.yaml`` exists.
    """
    direct = Path(ref)
    if direct.is_file():
        return direct
    root = proposals_dir if proposals_dir is not None else default_proposals_dir()
    stem = root / f"{ref}.yaml"
    if stem.is_file():
        return stem
    raise FileNotFoundError(f"proposal spec not found: {ref!r}")


def is_proposal_ref(ref: str, *, proposals_dir: Path | None = None) -> bool:
    """Return whether ``ref`` names a ProposalSpec (vs an EvalSpec).

    A proposal YAML is a mapping with ``hypothesis`` and ``intervention`` keys.
    Anything unreadable, missing or shaped otherwise is not a proposal, so the
    caller falls back to the EvalSpec path (which reports its own errors).
    """
    try:
        path = resolve_proposal_path(ref, proposals_dir=proposals_dir)
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, UnicodeError, yaml.YAMLError):
        return False
    return isinstance(loaded, dict) and _PROPOSAL_KEYS <= loaded.keys()


def component_slot(proposal: ProposalSpec) -> str:
    """Return the layered component slot a proposal intervenes on.

    Raises:
        ValueError: The intervention is not on a layered component, so stage 1
            cannot screen it; only a decision-only proposal
            (``decision_only_reason``) may skip stage 1 (#494).
    """
    stage = intervention_stage(proposal.intervention)
    if not stage.startswith("component:"):
        raise ValueError(
            f"proposal intervenes at stage {stage!r}; stage 1 screens a layered "
            "component only. Of the planner / policy / data fields, only "
            f"{', '.join(sorted(DECISION_ONLY_PATHS))} may skip stage 1 and "
            "be judged on the per-GW decision series (#494) alone."
        )
    return stage.split(":", 1)[1]


def decision_only_reason(
    control: ResolvedArm,
    treatments: Sequence[ResolvedArm],
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> str | None:
    """Return why stage 1 is skipped, or ``None`` for the two-stage flow.

    Stage 1 is skipped only when every treatment arm's resolved pipeline
    differs from the control at ``DECISION_ONLY_PATHS`` and nowhere else. An
    arm that also changes a model / forecast field (a mixed proposal) keeps
    the two-stage flow.

    Args:
        control: Unpatched base arm.
        treatments: Resolved treatment arms.
        specs: Optional ModelSpec registry.

    Returns:
        A one-line reason naming the changed paths, or ``None``.
    """
    changed: set[str] = set()
    for arm in treatments:
        paths = set(resolved_flat_diff(control.pipeline, arm.pipeline, specs=specs))
        if not paths or not paths <= DECISION_ONLY_PATHS:
            return None
        changed |= paths
    if not changed:
        return None
    return (
        "every arm differs from control only in decision-stage fields "
        f"({', '.join(sorted(changed))}), which no stage-1 model / forecast "
        "metric can see; all arms go to stage 2"
    )


def require_decision_only_shape(proposal: ProposalSpec, name: str) -> None:
    """Refuse a decision-only proposal that stage 2 alone cannot judge.

    Raises:
        ProposalValidationError: No ``decision`` / ``season`` measure, or a
            declared stage-1 gate (``component:<slot>`` / ``prediction``),
            which nothing would score.
    """
    if stage2_skip_reason(proposal) is not None:
        raise ProposalValidationError(
            f"decision-only proposal {name!r} skips stage 1, so it needs a "
            "decision / season measure for stage 2 to judge it"
        )
    if stage1_screen_metric(proposal) is not None:
        raise ProposalValidationError(
            f"decision-only proposal {name!r} declares a stage-1 gate, but "
            "stage 1 is skipped (no model / forecast field changes)"
        )


def stage1_screen_metric(proposal: ProposalSpec) -> ScreenMetric | None:
    """Return the ``(arm_metrics stage, metric)`` the stage-1 gate declares.

    The first gate entry whose ``stage`` is ``component:<slot>`` (arm_metrics
    stage ``components``) or ``prediction`` wins. ``None`` (no stage-1 gate)
    keeps the slot's default (``exp_run.screen_candidates_for``).
    """
    return screen_metric_from_gates(proposal.gates.gates)


def is_score_only(proposal: ProposalSpec, slot: str) -> bool:
    """Return whether stage 1 can fit the score slot alone.

    True when the slot is ``score`` and every measure is ``component:score``,
    so no other slot, prediction row or Monte Carlo is needed.
    """
    return slot == "score" and all(
        m.stage.strip() == "component:score" for m in proposal.measures
    )


def stage2_skip_reason(proposal: ProposalSpec) -> str | None:
    """Return why stage 2 is skipped, or ``None`` when a measure needs it.

    Stage 2 simulates season decisions; it only answers ``decision`` /
    ``season`` measures, so a proposal declaring neither stops after stage 1.
    """
    if any(m.stage.strip() in _STAGE2_STAGES for m in proposal.measures):
        return None
    return "proposal declares no stage-2 (decision / season) measure"


def validate_proposal_ref(
    ref: str,
    *,
    proposals_dir: Path | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> str:
    """Check a proposal can drive ``fplt exp run`` without reading any data.

    Same config-only steps ``run_proposal_experiment`` runs before submit:
    load the proposal, pick the stage-1 slot and resolve control + treatment
    arms through the patch engine.

    Args:
        ref: Proposal path or stem.
        proposals_dir / base_loader / specs: Registry overrides (tests).

    Returns:
        The stage-1 component slot.

    Raises:
        FileNotFoundError: Proposal missing.
        ValueError: Invalid proposal, unsupported slot, unresolvable arm,
            an arm identical to the base (``ProposalValidationError``) or one
            stage 2 cannot play (``UnhonouredPipelineFieldError``).
    """
    path = resolve_proposal_path(ref, proposals_dir=proposals_dir)
    proposal = load_proposal_spec(path)
    control, treatments = resolve_proposal_arms(
        proposal, base_loader=base_loader, specs=specs
    )
    slot = _stage1_slot(proposal, path.stem, control, treatments, specs)
    require_live_arms(path.stem, control, treatments, specs=specs)
    decision_chip_policies(
        {arm.label: arm.pipeline for arm in (control, *treatments)},
        control=control.label,
    )
    return DECISION_STAGE if slot is None else slot


def _stage1_slot(
    proposal: ProposalSpec,
    name: str,
    control: ResolvedArm,
    treatments: Sequence[ResolvedArm],
    specs: dict[str, ModelSpec] | None,
) -> str | None:
    """Stage-1 slot, or ``None`` for a decision-only proposal (checked)."""
    if decision_only_reason(control, treatments, specs=specs) is None:
        return component_slot(proposal)
    require_decision_only_shape(proposal, name)
    return None


def require_live_arms(
    name: str,
    control: ResolvedArm,
    treatments: Sequence[ResolvedArm],
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> None:
    """Refuse a proposal with an arm that resolves to the base (E3 / E5).

    Same rule as ``fplt exp validate``'s ``inert`` check, applied again before
    submit so a proposal run without validation cannot spend a stage 1 on an
    arm that cannot differ from control. An arm that changes only
    ``data_sources`` counts as the base (``behaviour_pipeline_hash``).

    Raises:
        ProposalValidationError: A treatment arm has the control's
            ``behaviour_pipeline_hash``.
    """
    base = behaviour_pipeline_hash(control.pipeline, specs=specs)
    inert = [
        arm.label
        for arm in treatments
        if behaviour_pipeline_hash(arm.pipeline, specs=specs) == base
    ]
    if inert:
        raise ProposalValidationError(
            f"proposal {name!r} is inert before compute: arm(s) {inert} resolve "
            f"to the base pipeline (behaviour_pipeline_hash {base[:12]}) "
            "and cannot differ from control"
        )


def require_proposal_power(
    proposal: ProposalSpec,
    name: str,
    data_dir: Path,
    *,
    base_loader: BaseLoader | None = None,
) -> None:
    """Refuse a proposal its primary window cannot resolve (E1 / E4).

    Runs ``proposal_power_check`` against earlier backtest runs under
    ``data_dir``. No estimate is refused too (E2): backtest the base model
    on the window first.

    Raises:
        UnderpoweredExperimentError: The expected effect (or the
            non-inferiority / equivalence margin) is below the window's
            detectable effect, or the window has no estimate, and
            ``gates.allow_underpowered`` is unset.
    """
    issues, _ = proposal_power_check(
        proposal,
        data_dir=data_dir,
        loop_config=load_loop_config(),
        base_loader=base_loader,
        require_estimate=True,
    )
    if not issues:
        return
    messages = "; ".join(issue.message for issue in issues)
    if proposal.gates.allow_underpowered is None:
        raise UnderpoweredExperimentError(
            f"proposal {name!r} cannot pass on its primary window: {messages}. "
            "Lengthen the window, use a higher-power metric, or set "
            "gates.allow_underpowered: <reason> (verdict capped at inconclusive)."
        )
    logger.warning(
        "proposal %s: underpowered run accepted (allow_underpowered: %s); "
        "verdict capped at inconclusive: %s",
        name,
        proposal.gates.allow_underpowered,
        messages,
    )


def run_proposal_experiment(
    data_dir: Path,
    ref: str,
    *,
    stage1_n_sims: int | None = None,
    build_id: str | None = None,
    n_sims_override: int | None = None,
    code_sha: str | None = None,
    lockfile_hash: str | None = None,
    submitted_by: str = "exp-run",
    host: str | None = None,
    proposals_dir: Path | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> ExpRunResult:
    """Submit (or resume) a proposal experiment and run its stage-1 screen.

    Re-running the same proposal resumes the same experiment: completed arms
    are skipped and results already on disk are reused. The screen metric,
    score-only mode and stage-2 skip are inferred from the proposal (#601). A
    decision-only proposal (``decision_only_reason``) skips stage 1: every arm
    goes to stage 2 (``skip_stage1``) and ``stage1_skip_reason`` is set.

    Args:
        data_dir: Local data root (``fplt-lab`` mirror).
        ref: Proposal path or stem.
        stage1_n_sims: Reduced stage-1 sims; default from ``configs/loop.yaml``.
        build_id: Curated build pinned on the manifest and cache keys.
        n_sims_override: Absolute sim count (tests); wins over screening rules.
        code_sha / lockfile_hash: Fingerprint overrides (tests).
        submitted_by / host: Manifest labels.
        proposals_dir / base_loader / specs: Registry overrides (tests).

    Returns:
        Experiment id, measure tables, skipped arms and cache stats, with
        ``stage2_skip_reason`` set when no stage-2 measure is declared.

    Raises:
        FileNotFoundError: Proposal missing.
        UnderpoweredExperimentError: The primary window cannot resolve the
            proposal (``require_proposal_power``).
        ProposalValidationError: An arm resolves to the base pipeline
            (``require_live_arms``), or a decision-only proposal has no
            stage-2 measure or declares a stage-1 gate
            (``require_decision_only_shape``).
        UnhonouredPipelineFieldError: An arm sets a pipeline field stage 2
            does not read (``decision_chip_policies``); nothing is submitted.
        CoveragePreflightError: A new experiment's declared source is below
            its floor at some arm × deadline (``submit_proposal`` preflight,
            F4); nothing is submitted or fitted.
        ValueError: The proposal cannot drive a component stage-1 screen, or
            its declared stage-1 gate metric has no values.
    """
    path = resolve_proposal_path(ref, proposals_dir=proposals_dir)
    proposal = load_proposal_spec(path)
    control, treatments = resolve_proposal_arms(
        proposal, base_loader=base_loader, specs=specs
    )
    slot = _stage1_slot(proposal, path.stem, control, treatments, specs)
    require_live_arms(path.stem, control, treatments, specs=specs)
    decision_chip_policies(
        {arm.label: arm.pipeline for arm in (control, *treatments)},
        control=control.label,
    )
    require_proposal_power(proposal, path.stem, data_dir, base_loader=base_loader)
    cheap_sims = (
        stage1_n_sims if stage1_n_sims is not None else load_loop_config().stage1_n_sims
    )
    production_n_sims = production_n_sims_from_params(
        model_for_pipeline(control.pipeline).params
    )
    manifest = submit_proposal(
        data_dir,
        proposal,
        spec_name=path.stem,
        base_loader=base_loader,
        specs=specs,
        build_id=build_id,
        code_sha=code_sha,
        lockfile_hash=lockfile_hash,
        submitted_by=submitted_by,
        host=host,
        stage1_n_sims=None if slot is None else cheap_sims,
        production_n_sims=production_n_sims,
    )
    if slot is None:
        reason = decision_only_reason(control, treatments, specs=specs)
        logger.info("proposal %s: stage 1 skipped: %s", path.stem, reason)
        return skip_stage1(
            data_dir,
            manifest.experiment_id,
            base=control.pipeline,
            patches=[arm.patch for arm in treatments],
            labels=[arm.label for arm in treatments],
            batch_id=manifest.batch_id or "proposal",
            production_n_sims=production_n_sims,
            reason=str(reason),
            n_sims_override=n_sims_override,
        )
    score_only = is_score_only(proposal, slot)
    if score_only:
        logger.info("proposal %s: score-only stage 1 (all measures score)", path.stem)
    result = execute_stage1(
        data_dir,
        manifest.experiment_id,
        base=control.pipeline,
        component=slot,
        window=proposal.windows.primary,
        patches=[arm.patch for arm in treatments],
        labels=[arm.label for arm in treatments],
        batch_id=manifest.batch_id or "proposal",
        stage1_n_sims=cheap_sims,
        production_n_sims=production_n_sims,
        build_id=build_id,
        manifest_build_id=manifest.build_id,
        n_sims_override=n_sims_override,
        code_sha=code_sha,
        lockfile_hash=lockfile_hash,
        submitted_by=submitted_by,
        host=host,
        screen_metric=stage1_screen_metric(proposal),
        score_only=score_only,
        screen_candidates=screen_candidates_for({slot}),
        changed=frozenset({slot}),
    )
    return dataclasses.replace(result, stage2_skip_reason=stage2_skip_reason(proposal))


__all__ = [
    "DECISION_ONLY_PATHS",
    "component_slot",
    "decision_only_reason",
    "is_proposal_ref",
    "is_score_only",
    "require_decision_only_shape",
    "require_live_arms",
    "require_proposal_power",
    "resolve_proposal_path",
    "run_proposal_experiment",
    "stage1_screen_metric",
    "stage2_skip_reason",
    "validate_proposal_ref",
]
