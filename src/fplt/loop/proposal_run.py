"""``fplt exp run <proposal>``: submit a ProposalSpec and run the stage-1 screen.

Proposals are ``PipelineSpec`` patch experiments (#502), not ``EvalSpec``
control / treatment pairs. This module recognises a proposal reference, submits
it as a ``proposal``-flavour experiment (``submit_proposal``: frozen arms,
windows and ``DecisionSpec``) and runs the shared stage-1 component screen.

Stage 1 screens one layered component, so a proposal that intervenes at the
planner, policy or data level is rejected until per-GW decision series exist
(#494): it can only be judged at stage 2.
"""

from __future__ import annotations

from pathlib import Path

import yaml

from fplt.backtest.component_experiment import model_for_pipeline
from fplt.backtest.exp_run import ExpRunResult, execute_stage1
from fplt.backtest.experiment_speed import production_n_sims_from_params
from fplt.loop.config import load_loop_config
from fplt.loop.ideas import BaseLoader, load_proposal_spec
from fplt.loop.proposal_submit import resolve_proposal_arms, submit_proposal
from fplt.loop.validate import default_proposals_dir, intervention_stage
from fplt.models.spec import ModelSpec
from fplt.schemas.loop_ideas import ProposalSpec

_PROPOSAL_KEYS = frozenset({"hypothesis", "intervention"})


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
            cannot screen it (needs the stage-2 decision series, #494).
    """
    stage = intervention_stage(proposal.intervention)
    if not stage.startswith("component:"):
        raise ValueError(
            f"proposal intervenes at stage {stage!r}; stage 1 screens a layered "
            "component only. Planner / policy / data interventions need "
            "per-GW decision series (#494) before they can run."
        )
    return stage.split(":", 1)[1]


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
    are skipped and results already on disk are reused.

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
        Experiment id, measure tables, skipped arms and cache stats.

    Raises:
        FileNotFoundError: Proposal missing.
        ValueError: The proposal cannot drive a component stage-1 screen.
    """
    path = resolve_proposal_path(ref, proposals_dir=proposals_dir)
    proposal = load_proposal_spec(path)
    slot = component_slot(proposal)
    control, treatments = resolve_proposal_arms(
        proposal, base_loader=base_loader, specs=specs
    )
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
        stage1_n_sims=cheap_sims,
        production_n_sims=production_n_sims,
    )
    return execute_stage1(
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
    )


__all__ = [
    "component_slot",
    "is_proposal_ref",
    "resolve_proposal_path",
    "run_proposal_experiment",
]
