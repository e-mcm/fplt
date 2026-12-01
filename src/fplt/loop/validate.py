"""Validate config-only experiment proposals (`fplt exp validate`, #444)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from fplt.backtest.decision_engine import standing_holdout_season
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.loop.ideas import (
    BaseLoader,
    DuplicateIdeaError,
    check_proposal,
    load_idea_register,
    load_proposal_spec,
    resolve_proposal_hashes,
)
from fplt.models.pipeline_patch import PatchError
from fplt.models.spec import ModelSpec
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.loop_ideas import InterventionSpec, ProposalSpec

_PROPOSALS_DIR = (
    Path(__file__).resolve().parents[3] / "configs" / "experiments" / "proposals"
)
_FILENAME_RE = re.compile(
    r"^(?P<season>\d{4}-\d{2})-gw(?P<gw>\d+)-(?P<slug>[a-z0-9][a-z0-9-]*)\.ya?ml$",
    re.IGNORECASE,
)

_STAGE_RANK: dict[str, int] = {
    "components": 1,
    "prediction": 2,
    "decision": 3,
    "season": 4,
}


class ProposalValidationError(ValueError):
    """One or more proposal validation rules failed."""


@dataclass(frozen=True)
class ValidationIssue:
    """One failed validation rule."""

    rule: str
    message: str


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of ``validate_proposal``."""

    ok: bool
    issues: tuple[ValidationIssue, ...]
    pipeline_hashes: tuple[str, ...] = ()


def default_proposals_dir() -> Path:
    """Return ``configs/experiments/proposals``."""
    return _PROPOSALS_DIR


def parse_proposal_filename(path: Path) -> tuple[str, int] | None:
    """Parse ``<season>-gw<N>-<slug>.yaml`` into ``(season, gw)``.

    Args:
        path: Proposal file path (basename is matched).

    Returns:
        ``(season, gw)`` or ``None`` when the name is not a GW proposal
        (e.g. ``_template.yaml``).
    """
    match = _FILENAME_RE.match(path.name)
    if match is None:
        return None
    return match.group("season"), int(match.group("gw"))


def stage_rank(stage: str) -> int:
    """Return the pipeline rank for a measure / intervention stage label.

    Args:
        stage: ``components``, ``component:<slot>``, ``prediction``,
            ``decision``, or ``season``.

    Returns:
        Integer rank (lower = earlier).

    Raises:
        ProposalValidationError: Unknown stage label.
    """
    cleaned = stage.strip()
    if cleaned.startswith("component:"):
        return _STAGE_RANK["components"]
    if cleaned in _STAGE_RANK:
        return _STAGE_RANK[cleaned]
    raise ProposalValidationError(f"unknown measure stage {stage!r}")


def intervention_stage(intervention: InterventionSpec) -> str:
    """Infer the earliest intervention stage from patch / swap / sweep paths.

    Args:
        intervention: Validated intervention block.

    Returns:
        Stage label (``component:<slot>``, ``components``, ``prediction``,
        ``decision``, or ``season``).
    """
    if intervention.component_swap is not None:
        return f"component:{intervention.component_swap.slot}"
    if intervention.patch is not None:
        paths = list(intervention.patch)
    elif intervention.sweep is not None:
        paths = list(intervention.sweep)
    else:
        raise ProposalValidationError("intervention has no paths")
    ranks = [(_path_rank_label(path), _path_to_stage(path)) for path in paths]
    ranks.sort(key=lambda item: item[0])
    return ranks[0][1]


def _path_rank_label(path: str) -> int:
    return stage_rank(_path_to_stage(path))


def _path_to_stage(path: str) -> str:
    parts = path.split(".")
    if len(parts) >= 3 and parts[0] == "model" and parts[1] == "components":
        return f"component:{parts[2]}"
    if parts and parts[0] in {"data", "features"}:
        return "components"
    if parts and parts[0] == "planner":
        return "decision"
    if parts and parts[0] == "policy":
        return "season"
    if parts and parts[0] in {"model", "env"}:
        return "prediction"
    return "components"


def validate_proposal(
    proposal: ProposalSpec,
    *,
    brief: LoopBrief | None = None,
    register_path: Path | None = None,
    loop_config: LoopConfig | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
    holdout_season: str | None = None,
    require_brief: bool = True,
) -> ValidationResult:
    """Run all Loop-4 validation rules on a loaded proposal.

    Rules (issue #444):
    1. patch resolves (diff equals patch)
    2. each measure stage is at or after the intervention point
    3. every ``gap_id`` exists in the GW brief
    4. gates are present
    5. holdout season is not in the screening windows
    6. ``est_cost_minutes`` ≤ ``budget_gha_minutes_per_week``
    7. not a duplicate vs the idea register (unless ``rerun_reason``)
    8. gates convert to a frozen ``DecisionSpec`` (e.g. a superiority proposal
       needs a primary metric)
    9. a ``component:<slot>`` gate metric is one the slot emits (#601)

    Args:
        proposal: Validated proposal document.
        brief: GW brief for ``gap_ids`` checks.
        register_path: Idea register path (default repo register).
        loop_config: Loop caps (default ``configs/loop.yaml``).
        base_loader: Optional base pipeline loader.
        specs: Optional ModelSpec registry.
        holdout_season: Override standing holdout label.
        require_brief: When True, missing ``brief`` fails the gap rule.

    Returns:
        ``ValidationResult`` with zero or more issues.
    """
    issues: list[ValidationIssue] = []
    config = loop_config if loop_config is not None else load_loop_config()
    holdout = holdout_season or standing_holdout_season()
    hashes: list[str] = []

    try:
        hashes = resolve_proposal_hashes(proposal, base_loader=base_loader, specs=specs)
    except (PatchError, KeyError, ValidationError, ValueError) as exc:
        issues.append(ValidationIssue(rule="patch_resolves", message=str(exc)))

    try:
        point = intervention_stage(proposal.intervention)
        point_rank = stage_rank(point)
        for measure in proposal.measures:
            if stage_rank(measure.stage) < point_rank:
                issues.append(
                    ValidationIssue(
                        rule="measure_stage",
                        message=(
                            f"measure stage {measure.stage!r} is before "
                            f"intervention point {point!r}"
                        ),
                    )
                )
    except ProposalValidationError as exc:
        issues.append(ValidationIssue(rule="measure_stage", message=str(exc)))

    if brief is None:
        if require_brief:
            issues.append(
                ValidationIssue(
                    rule="gap_ids",
                    message=(
                        "brief required to check gap_ids (pass --brief or data-dir)"
                    ),
                )
            )
    else:
        known = {gap.gap_id for gap in brief.gaps}
        missing = [gid for gid in proposal.gap_ids if gid not in known]
        if missing:
            issues.append(
                ValidationIssue(
                    rule="gap_ids",
                    message=f"gap_ids not in brief: {', '.join(missing)}",
                )
            )

    if proposal.gates.type != "none":
        if proposal.gates.primary is None and not proposal.gates.gates:
            issues.append(
                ValidationIssue(
                    rule="gates",
                    message="gates must declare primary and/or stage gates",
                )
            )

    try:
        from fplt.loop.proposal_submit import decision_from_gates

        decision_from_gates(proposal.gates)
    except ValueError as exc:
        issues.append(ValidationIssue(rule="decision", message=str(exc)))

    issues.extend(stage1_gate_metric_issues(proposal))

    from fplt.backtest.component_experiment import parse_component_window

    screening = {proposal.windows.primary}
    if proposal.windows.confirm:
        screening.add(proposal.windows.confirm)
    # Compare parsed seasons, not raw strings: `2025-26:1-19` or a range
    # spanning the holdout must also be rejected (#600).
    screening_seasons: set[str] = set()
    for raw in screening:
        try:
            screening_seasons.update(parse_component_window(raw).seasons)
        except ValueError as exc:
            issues.append(ValidationIssue(rule="holdout_window", message=str(exc)))
    if holdout in screening_seasons:
        issues.append(
            ValidationIssue(
                rule="holdout_window",
                message=(
                    f"holdout season {holdout!r} must not appear in screening "
                    f"windows {sorted(screening)}"
                ),
            )
        )

    if proposal.est_cost_minutes > config.budget_gha_minutes_per_week:
        issues.append(
            ValidationIssue(
                rule="budget",
                message=(
                    f"est_cost_minutes={proposal.est_cost_minutes} exceeds "
                    f"budget_gha_minutes_per_week="
                    f"{config.budget_gha_minutes_per_week}"
                ),
            )
        )

    try:
        register = load_idea_register(register_path)
        check_proposal(proposal, register, base_loader=base_loader, specs=specs)
    except DuplicateIdeaError as exc:
        issues.append(ValidationIssue(rule="duplicate", message=str(exc)))
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        issues.append(ValidationIssue(rule="duplicate", message=str(exc)))

    return ValidationResult(
        ok=not issues,
        issues=tuple(issues),
        pipeline_hashes=tuple(hashes),
    )


def stage1_gate_metric_issues(proposal: ProposalSpec) -> list[ValidationIssue]:
    """Reject ``component:<slot>`` gate metrics the slot does not emit (#601).

    The stage-1 gate picks the screen metric, and a metric with no values
    fails the run, so catch typos at validate time. Only slots with a known
    metric list (``score``) are checked.

    Args:
        proposal: Validated proposal document.

    Returns:
        One ``stage1_gate_metric`` issue per unknown metric.
    """
    from fplt.backtest.component_experiment import SCORE_SLOT_METRICS

    emitted: dict[str, tuple[str, ...]] = {"score": SCORE_SLOT_METRICS}
    issues: list[ValidationIssue] = []
    for gate in proposal.gates.gates:
        stage = gate.stage.strip()
        slot = stage.split(":", 1)[1] if stage.startswith("component:") else None
        known = emitted.get(slot) if slot is not None else None
        if known is not None and gate.metric not in known:
            issues.append(
                ValidationIssue(
                    rule="stage1_gate_metric",
                    message=(
                        f"gate {stage!r} metric {gate.metric!r} is not emitted by "
                        f"the {slot} slot ({', '.join(known)})"
                    ),
                )
            )
    return issues


def validate_proposal_path(
    spec_path: Path,
    *,
    brief: LoopBrief | None = None,
    brief_path: Path | None = None,
    data_dir: Path | None = None,
    register_path: Path | None = None,
    loop_config: LoopConfig | None = None,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
    holdout_season: str | None = None,
    require_brief: bool = True,
) -> ValidationResult:
    """Load a proposal YAML (and optional brief) then validate.

    Args:
        spec_path: Proposal file.
        brief: Pre-loaded brief (wins over ``brief_path`` / ``data_dir``).
        brief_path: Explicit ``brief.json`` path.
        data_dir: Search ``runs/run=*/brief.json`` for the filename's season/GW.
        register_path: Idea register override.
        loop_config: Loop config override.
        base_loader: Base pipeline loader override.
        specs: ModelSpec registry override.
        holdout_season: Holdout label override.
        require_brief: Fail gap rule when no brief is available.

    Returns:
        ``ValidationResult``.

    Raises:
        FileNotFoundError / ValueError: Spec (or brief) load failure.
    """
    proposal = load_proposal_spec(spec_path)
    resolved_brief = brief
    if resolved_brief is None and brief_path is not None:
        resolved_brief = _load_brief_json(brief_path)
    if resolved_brief is None and data_dir is not None:
        parsed = parse_proposal_filename(spec_path)
        if parsed is not None:
            season, gw = parsed
            resolved_brief = _find_brief(data_dir, season=season, gw=gw)
    return validate_proposal(
        proposal,
        brief=resolved_brief,
        register_path=register_path,
        loop_config=loop_config,
        base_loader=base_loader,
        specs=specs,
        holdout_season=holdout_season,
        require_brief=require_brief,
    )


def iter_proposal_specs(proposals_dir: Path | None = None) -> list[Path]:
    """List non-template proposal YAML paths under ``proposals/``.

    Args:
        proposals_dir: Directory to scan (default repo proposals dir).

    Returns:
        Sorted paths whose names match ``<season>-gw<N>-<slug>.yaml``.
    """
    root = default_proposals_dir() if proposals_dir is None else proposals_dir
    if not root.is_dir():
        return []
    out: list[Path] = []
    for path in sorted(root.glob("*.yaml")) + sorted(root.glob("*.yml")):
        if path.name.startswith("_"):
            continue
        if parse_proposal_filename(path) is not None:
            out.append(path)
    # Deduplicate when both globs hit the same path (unlikely).
    return sorted(set(out), key=lambda p: p.as_posix())


def _load_brief_json(path: Path) -> LoopBrief:
    if not path.is_file():
        raise FileNotFoundError(f"brief not found: {path}")
    return LoopBrief.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _find_brief(data_dir: Path, *, season: str, gw: int) -> LoopBrief | None:
    runs = data_dir / "runs"
    if not runs.is_dir():
        return None
    best: LoopBrief | None = None
    for run_path in sorted(runs.glob("run=*")):
        brief_path = run_path / "brief.json"
        if not brief_path.is_file():
            continue
        try:
            brief = LoopBrief.model_validate(
                json.loads(brief_path.read_text(encoding="utf-8"))
            )
        except (OSError, ValueError, ValidationError, json.JSONDecodeError):
            continue
        if brief.season == season and brief.gw == gw:
            best = brief
    return best


__all__ = [
    "ProposalValidationError",
    "ValidationIssue",
    "ValidationResult",
    "default_proposals_dir",
    "intervention_stage",
    "iter_proposal_specs",
    "parse_proposal_filename",
    "stage1_gate_metric_issues",
    "stage_rank",
    "validate_proposal",
    "validate_proposal_path",
]
