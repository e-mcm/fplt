"""Idea register + proposal duplicate check for the weekly experiment loop (#443)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import yaml

from fplt.backtest.experiment_register import (
    default_experiment_register_path,
    idea_register_view,
    load_experiment_register,
)
from fplt.models.pipeline_patch import apply_patch, expand_grid
from fplt.models.pipeline_spec import PipelineSpec
from fplt.models.spec import ModelSpec
from fplt.schemas.loop_ideas import (
    STATUS_TRANSITIONS,
    IdeaEntry,
    IdeaRegister,
    IdeaStatus,
    InterventionSpec,
    ProposalSpec,
)

BaseLoader = Callable[[str], PipelineSpec]


class DuplicateIdeaError(ValueError):
    """Proposal resolves to a ``pipeline_hash`` already in the register."""


class IllegalStatusTransitionError(ValueError):
    """Requested idea-register status change is not allowed."""


def default_register_path() -> Path:
    """Return the repo-default ``configs/experiments/register.yaml`` path."""
    return default_experiment_register_path()


def load_idea_register(path: Path | None = None) -> IdeaRegister:
    """Load the idea rows of the experiment register.

    The register (``ExperimentRegister``, B2c) also holds written promote
    calls; this returns only the records with a ``spec``.

    Args:
        path: Register file. Defaults to ``configs/experiments/register.yaml``.

    Returns:
        ``IdeaRegister`` view (``idea_register_view``).

    Raises:
        FileNotFoundError: The YAML path does not exist.
        ValueError: The file is empty, not a mapping, or fails validation.
    """
    return idea_register_view(load_experiment_register(path))


def load_proposal_spec(path: Path) -> ProposalSpec:
    """Load and validate a proposal YAML under ``configs/experiments/proposals/``.

    Args:
        path: Proposal spec file.

    Returns:
        Validated ``ProposalSpec``.

    Raises:
        FileNotFoundError: The path does not exist.
        ValueError: The file is empty, not a mapping, or fails validation.
    """
    if not path.is_file():
        raise FileNotFoundError(f"proposal spec not found: {path}")
    loaded = _load_mapping_yaml(path)
    return ProposalSpec.model_validate(loaded)


def list_ideas(
    register: IdeaRegister,
    *,
    status: IdeaStatus | None = None,
) -> list[IdeaEntry]:
    """Return register entries, optionally filtered by status.

    Args:
        register: Loaded idea register.
        status: When set, keep only entries with this status.

    Returns:
        Matching ``IdeaEntry`` rows in register order.
    """
    if status is None:
        return list(register.ideas)
    return [entry for entry in register.ideas if entry.status == status]


def transition_status(entry: IdeaEntry, new_status: IdeaStatus) -> IdeaEntry:
    """Return a copy of ``entry`` with a validated status transition.

    Allowed edges: ``proposed → queued|rejected``, ``queued → running|rejected``,
    ``running → keep|revert|inconclusive|inert|rejected``. Terminal statuses have no
    outgoing edges.

    Args:
        entry: Current register row.
        new_status: Requested next status.

    Returns:
        Updated ``IdeaEntry`` (same fields, new status).

    Raises:
        IllegalStatusTransitionError: The edge is not allowed.
    """
    allowed = STATUS_TRANSITIONS[entry.status]
    if new_status not in allowed:
        raise IllegalStatusTransitionError(
            f"cannot transition idea {entry.idea_id!r} from "
            f"{entry.status!r} to {new_status!r}; allowed={sorted(allowed)}"
        )
    return entry.model_copy(update={"status": new_status})


def intervention_to_patches(intervention: InterventionSpec) -> list[dict[str, Any]]:
    """Expand an intervention into one or more flat dotted-path patches.

    Args:
        intervention: Validated intervention block.

    Returns:
        Non-empty list of flat patches (one for patch/swap; many for sweep).
    """
    if intervention.patch is not None:
        return [dict(intervention.patch)]
    if intervention.component_swap is not None:
        swap = intervention.component_swap
        return [{f"model.components.{swap.slot}": swap.to}]
    sweep = intervention.sweep
    if sweep is None:  # pragma: no cover - validated by InterventionSpec
        raise ValueError("intervention has no patch, component_swap, or sweep")
    paths = sorted(sweep.keys())
    from itertools import product

    value_lists = [list(sweep[path]) for path in paths]
    return [
        {path: value for path, value in zip(paths, combo, strict=True)}
        for combo in product(*value_lists)
    ]


def resolve_proposal_hashes(
    proposal: ProposalSpec,
    *,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> list[str]:
    """Resolve treatment arm ``pipeline_hash`` values for a proposal.

    Args:
        proposal: Validated proposal spec.
        base_loader: Resolves ``proposal.base`` to a ``PipelineSpec``. Defaults
            to ``load_base_pipeline`` from the component-experiment harness.
        specs: Optional ModelSpec registry override for the patch engine.

    Returns:
        Deduplicated list of treatment arm hashes (sorted).

    Raises:
        PatchError / KeyError / ValidationError: Patch resolution fails.
    """
    loader = base_loader if base_loader is not None else _default_base_loader
    base = loader(proposal.base)
    intervention = proposal.intervention
    if intervention.sweep is not None:
        arms = expand_grid(base, intervention.sweep, specs=specs)
        hashes = {arm.pipeline_hash for arm in arms}
        # Drop the empty-control arm if the grid somehow yielded it; sweeps
        # always have values so every arm is a treatment.
        return sorted(hashes)
    patches = intervention_to_patches(intervention)
    hashes = {apply_patch(base, patch, specs=specs).pipeline_hash for patch in patches}
    return sorted(hashes)


def find_duplicate_entries(
    register: IdeaRegister,
    *,
    base: str,
    pipeline_hashes: Sequence[str],
) -> list[IdeaEntry]:
    """Return register entries that share ``base`` and any ``pipeline_hash``.

    Args:
        register: Loaded idea register.
        base: Base pipeline label (e.g. ``production``).
        pipeline_hashes: Treatment arm hashes from the candidate proposal.

    Returns:
        Matching register rows (any status).
    """
    wanted = set(pipeline_hashes)
    if not wanted:
        return []
    return [
        entry
        for entry in register.ideas
        if entry.base == base and wanted.intersection(entry.pipeline_hashes)
    ]


def check_proposal(
    proposal: ProposalSpec,
    register: IdeaRegister,
    *,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> list[str]:
    """Fail when an equivalent resolved patch already exists in the register.

    Equivalent means the same ``base`` and at least one overlapping treatment
    ``pipeline_hash``. A non-empty ``rerun_reason`` on the proposal opts out.

    Args:
        proposal: Candidate proposal.
        register: Current idea register.
        base_loader: Optional base pipeline loader override.
        specs: Optional ModelSpec registry override.

    Returns:
        The resolved treatment ``pipeline_hash`` list (for callers that store
        it on a new register entry).

    Raises:
        DuplicateIdeaError: A matching idea already exists and ``rerun_reason``
            is unset.
    """
    hashes = resolve_proposal_hashes(proposal, base_loader=base_loader, specs=specs)
    if proposal.rerun_reason:
        return hashes
    dupes = find_duplicate_entries(register, base=proposal.base, pipeline_hashes=hashes)
    if dupes:
        ids = ", ".join(entry.idea_id for entry in dupes)
        raise DuplicateIdeaError(
            f"equivalent pipeline_hash vs base={proposal.base!r} already in "
            f"register ({ids}); set rerun_reason to allow a deliberate re-run"
        )
    return hashes


def check_proposal_path(
    spec_path: Path,
    *,
    register_path: Path | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> list[str]:
    """Load ``spec_path`` + register and run ``check_proposal``.

    Args:
        spec_path: Proposal YAML path.
        register_path: Optional register override.
        base_loader: Optional base pipeline loader override.
        specs: Optional ModelSpec registry override.

    Returns:
        Resolved treatment ``pipeline_hash`` list.

    Raises:
        DuplicateIdeaError: Duplicate without ``rerun_reason``.
        FileNotFoundError / ValueError: Load or validation failure.
    """
    proposal = load_proposal_spec(spec_path)
    register = load_idea_register(register_path)
    return check_proposal(proposal, register, base_loader=base_loader, specs=specs)


def format_ideas_table(entries: Sequence[IdeaEntry]) -> str:
    """Format register rows as a stable plain-text table for the CLI.

    Args:
        entries: Rows to print.

    Returns:
        Multi-line table ending with a newline (empty string when no rows).
    """
    if not entries:
        return ""
    headers = ("idea_id", "status", "base", "spec", "gap_ids")
    rows = [
        (
            entry.idea_id,
            entry.status,
            entry.base,
            entry.spec,
            ",".join(entry.gap_ids),
        )
        for entry in entries
    ]
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    lines = [
        "  ".join(headers[i].ljust(widths[i]) for i in range(len(headers))),
        "  ".join("-" * widths[i] for i in range(len(headers))),
    ]
    for row in rows:
        lines.append("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))))
    return "\n".join(lines) + "\n"


def _default_base_loader(base: str) -> PipelineSpec:
    from fplt.backtest.component_experiment import load_base_pipeline

    return load_base_pipeline(base)


def _load_mapping_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file that must be a top-level mapping."""
    try:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path.name}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} must contain a mapping")
    return cast(dict[str, Any], loaded)


def dump_register(register: IdeaRegister) -> Mapping[str, Any]:
    """Serialize an ``IdeaRegister`` to a JSON-mode mapping (for tests / writers)."""
    return register.model_dump(mode="json")


__all__ = [
    "BaseLoader",
    "DuplicateIdeaError",
    "IllegalStatusTransitionError",
    "check_proposal",
    "check_proposal_path",
    "default_register_path",
    "dump_register",
    "find_duplicate_entries",
    "format_ideas_table",
    "intervention_to_patches",
    "list_ideas",
    "load_idea_register",
    "load_proposal_spec",
    "resolve_proposal_hashes",
    "transition_status",
]
