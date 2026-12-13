"""Submit a ``ProposalSpec`` as a ``proposal``-flavour experiment (#502 / #493).

A proposal is a base ``PipelineSpec`` plus an intervention (patch, component
swap or sweep grid), not an ``EvalSpec`` (control / treatment ModelSpec names).
Submitting freezes, in the manifest: the resolved treatment arms (control +
patched pipelines, identified by ``pipeline_hash``), the screening windows plus
the standing holdout, the proposal hash, and the pre-registered ``DecisionSpec``
converted from the proposal's gates (under ``gates["decision"]``), and the
stage-2 planning horizon (``stage2_horizon``, default 1) as ``horizon``.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from fplt.backtest.component_experiment import (
    CONTROL_ARM,
    model_for_pipeline,
    parse_component_window,
)
from fplt.backtest.coverage_preflight import preflight_windows, require_window_coverage
from fplt.backtest.decision_engine import (
    DecisionSpec,
    GateSpec,
    PrimaryMetric,
    standing_holdout_season,
)
from fplt.loop.ideas import BaseLoader, intervention_to_patches, load_proposal_spec
from fplt.models.pipeline_patch import ResolvedArm, apply_patch, expand_grid
from fplt.models.pipeline_spec import pipeline_hash
from fplt.models.spec import ModelSpec, git_sha
from fplt.schemas.loop_ideas import ProposalGates, ProposalSpec
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest, ExperimentWindow
from fplt.store.experiments import (
    find_experiment_by_proposal_hash,
    hash_eval_spec_payload,
    load_experiment_manifest,
    submit_experiment,
)
from fplt.store.runs import detect_host


def proposal_hash(proposal: ProposalSpec) -> str:
    """Return the SHA-256 of a proposal's canonical JSON payload."""
    return hash_eval_spec_payload(proposal.model_dump(mode="json"))


def decision_from_gates(gates: ProposalGates) -> DecisionSpec:
    """Convert a proposal's gates block into the frozen ``DecisionSpec``.

    Args:
        gates: Validated ``ProposalGates``.

    Returns:
        ``DecisionSpec`` with the same type, alpha, margin, primary metric and
        stage gates.

    Raises:
        ValueError: ``DecisionSpec`` rejects the combination (e.g. a
            non-inferiority type without a margin).
    """
    primary = None if gates.primary is None else PrimaryMetric(**gates.primary)
    return DecisionSpec(
        type=gates.type,
        primary=primary,
        gates=[GateSpec(**entry.model_dump()) for entry in gates.gates],
        alpha=gates.alpha,
        margin=gates.margin,
        allow_underpowered=gates.allow_underpowered,
    )


def stage2_horizon(proposal: ProposalSpec) -> int:
    """Return the planning horizon stage 2 plays (``stage2_horizon``, else 1).

    Frozen as the manifest ``horizon``, which ``DecisionSeriesProducer`` uses
    for both the forecast steps and the planner look-ahead.
    """
    return 1 if proposal.stage2_horizon is None else proposal.stage2_horizon


def resolve_proposal_arms(
    proposal: ProposalSpec,
    *,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> tuple[ResolvedArm, list[ResolvedArm]]:
    """Resolve a proposal into its control and treatment arms.

    Args:
        proposal: Validated proposal.
        base_loader: Resolves ``proposal.base`` to a ``PipelineSpec``.
        specs: Optional ModelSpec registry override.

    Returns:
        ``(control, treatments)``; the control is the unpatched base.

    Raises:
        PatchError: A patch does not resolve against the base.
    """
    if base_loader is None:
        from fplt.backtest.component_experiment import load_base_pipeline

        base = load_base_pipeline(proposal.base, specs=specs)
    else:
        base = base_loader(proposal.base)
    control = ResolvedArm(
        patch={},
        pipeline=base,
        pipeline_hash=pipeline_hash(base, specs=specs),
        label=CONTROL_ARM,
    )
    if proposal.intervention.sweep is not None:
        treatments = list(expand_grid(base, proposal.intervention.sweep, specs=specs))
    else:
        treatments = [
            apply_patch(base, patch, specs=specs)
            for patch in intervention_to_patches(proposal.intervention)
        ]
    return control, treatments


def submit_proposal(
    data_dir: Path,
    proposal: ProposalSpec | Path,
    *,
    spec_name: str | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
    build_id: str | None = None,
    code_sha: str | None = None,
    lockfile_hash: str | None = None,
    submitted_by: str = "exp-run",
    host: str | None = None,
    submitted_at: datetime | None = None,
    stage1_n_sims: int | None = None,
    production_n_sims: int | None = None,
    holdout_season: str | None = None,
) -> ExperimentManifest:
    """Mint (or resume) a ``proposal``-flavour experiment.

    Re-submitting an identical proposal returns the existing experiment, so a
    re-run resumes instead of duplicating. A new one first runs the F4
    coverage preflight (``fplt.backtest.coverage_preflight``) over every arm ×
    staged deadline of its windows, holdout included.

    Args:
        data_dir: Local data root (``fplt-lab`` mirror).
        proposal: Loaded ``ProposalSpec`` or the path of its YAML.
        spec_name: Stem recorded on the manifest; defaults to the file stem.
        base_loader / specs: Overrides for tests.
        build_id: Curated build pinned on the manifest.
        code_sha / lockfile_hash: Fingerprint overrides (tests).
        submitted_by / host / submitted_at: Manifest labels.
        stage1_n_sims / production_n_sims: Frozen screening fidelity.
        holdout_season: Holdout window season; default the standing holdout.

    Returns:
        The frozen ``ExperimentManifest``.

    Raises:
        ValueError: Missing ``spec_name`` for an in-memory proposal, or a
            window that is not ``season[:gw-gw]``.
        PatchError: A patch does not resolve.
        CoveragePreflightError: A declared source is below its floor at some
            arm × deadline (a ``MissingDataError``; nothing is written).
    """
    if isinstance(proposal, Path):
        name = spec_name or proposal.stem
        loaded = load_proposal_spec(proposal)
    else:
        if spec_name is None:
            raise ValueError("spec_name is required for an in-memory proposal")
        name, loaded = spec_name, proposal
    digest = proposal_hash(loaded)
    existing = find_experiment_by_proposal_hash(data_dir, digest)
    if existing is not None:
        return load_experiment_manifest(data_dir, existing)

    control, treatments = resolve_proposal_arms(
        loaded, base_loader=base_loader, specs=specs
    )
    windows = _windows(loaded, holdout_season or standing_holdout_season())
    horizon = stage2_horizon(loaded)
    require_window_coverage(  # F4 preflight, before anything is written
        data_dir,
        {arm.label: model_for_pipeline(arm.pipeline) for arm in (control, *treatments)},
        preflight_windows(windows),
        horizon=horizon,
    )
    arms = [
        ExperimentArm(
            arm=arm.label,
            role="control" if arm.label == CONTROL_ARM else "treatment",
            spec_hash=arm.pipeline_hash,
            spec_label=arm.label,
        )
        for arm in (control, *treatments)
    ]
    decision = decision_from_gates(loaded.gates)
    metrics = sorted({m for measure in loaded.measures for m in measure.metrics})
    when = (submitted_at or datetime.now(UTC)).astimezone(UTC)
    return submit_experiment(
        data_dir,
        flavour="proposal",
        question=loaded.hypothesis,
        arms=arms,
        windows=windows,
        horizon=horizon,
        code_sha=code_sha if code_sha is not None else git_sha(),
        lockfile_hash=lockfile_hash if lockfile_hash is not None else _lock_hash(),
        gates={"decision": decision.model_dump(mode="json")},
        metrics=metrics,
        build_id=build_id,
        proposal_spec=name,
        proposal_hash=digest,
        submitted_by=submitted_by,
        host=host if host is not None else detect_host(),
        submitted_at=when,
        stage1_n_sims=stage1_n_sims,
        production_n_sims=production_n_sims,
    )


def _windows(proposal: ProposalSpec, holdout: str) -> list[ExperimentWindow]:
    labelled: Sequence[tuple[str, str | None]] = (
        ("primary", proposal.windows.primary),
        ("confirm", proposal.windows.confirm),
    )
    out: list[ExperimentWindow] = []
    for role, raw in labelled:
        if raw is None:
            continue
        parsed = parse_component_window(raw)
        out.append(
            ExperimentWindow(
                role=role,
                seasons=list(parsed.seasons),
                from_gw=parsed.from_gw,
                to_gw=parsed.to_gw,
            )
        )
    out.append(ExperimentWindow(role="holdout", seasons=[holdout], from_gw=1, to_gw=38))
    return out


def _lock_hash() -> str:
    from fplt.backtest.produce_ledger import uv_lock_sha256

    return uv_lock_sha256()


__all__ = [
    "decision_from_gates",
    "proposal_hash",
    "resolve_proposal_arms",
    "stage2_horizon",
    "submit_proposal",
]
