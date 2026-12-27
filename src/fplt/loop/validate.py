"""Validate config-only experiment proposals (`fplt exp validate`, #444)."""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast, get_args

from pydantic import ValidationError

from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.intervals import MetricName
from fplt.backtest.power import (
    PowerEstimate,
    detectable_effect_control_only,
    guardrail_margin_warning,
    min_effect_warning,
    prior_window_losses,
)
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.loop.ideas import (
    BaseLoader,
    DuplicateIdeaError,
    check_proposal,
    intervention_to_patches,
    load_idea_register,
    load_proposal_spec,
    resolve_proposal_hashes,
)
from fplt.models.pipeline_patch import PatchError, apply_patch, expand_grid
from fplt.models.pipeline_spec import (
    PipelineSpec,
    behaviour_pipeline_hash,
    resolve_pipeline_model,
)
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import behaviour_hash
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.loop_ideas import IdeaRegister, InterventionSpec, ProposalSpec

_PROPOSALS_DIR = (
    Path(__file__).resolve().parents[3] / "configs" / "experiments" / "proposals"
)
_FILENAME_RE = re.compile(
    r"^(?P<season>\d{4}-\d{2})-gw(?P<gw>\d+)-(?P<slug>[a-z0-9][a-z0-9-]*)\.ya?ml$",
    re.IGNORECASE,
)

logger = logging.getLogger(__name__)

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
    notes: tuple[str, ...] = ()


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
    data_dir: Path | None = None,
    spec_name: str | None = None,
    open_proposals: Sequence[Path] = (),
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
    10. no arm resolves to the base pipeline, ``data_sources`` aside
        (``inert``, model review B1)
    11. the expected effect is detectable on the primary window (``power``,
        model review B5 / E1): with a runs catalog under ``data_dir``, no
        earlier backtest run of the base model on the window fails too (E2).
        ``gates.allow_underpowered`` turns the failure into a note (E4)
    12. no arm repeats the content (normalised lever or patched-arm
        ``behaviour_hash``) of a register idea or an open proposal PR
        (``duplicate_content``, B4; unless ``rerun_reason``)

    Args:
        proposal: Validated proposal document.
        brief: GW brief for ``gap_ids`` checks.
        register_path: Idea register path (default repo register).
        loop_config: Loop caps (default ``configs/loop.yaml``).
        base_loader: Optional base pipeline loader.
        specs: Optional ModelSpec registry.
        holdout_season: Override standing holdout label.
        require_brief: When True, missing ``brief`` fails the gap rule.
        data_dir: Local data root with earlier backtest runs for the power
            rule; ``None`` skips it (noted on the result).
        spec_name: The proposal's file stem, left out of rule 12.
        open_proposals: Proposal files from open proposal PR branches.

    Returns:
        ``ValidationResult`` with zero or more issues and informational notes.
    """
    issues: list[ValidationIssue] = []
    notes: list[str] = []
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
        known = {gap.gap_id for gap in brief.citable}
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
    issues.extend(inert_arm_issues(proposal, base_loader=base_loader, specs=specs))
    power_issues, power_note = proposal_power_check(
        proposal, data_dir=data_dir, loop_config=config, base_loader=base_loader
    )
    notes.append(power_note)
    accepted = proposal.gates.allow_underpowered
    if power_issues and accepted is not None:
        # E4: a knowingly underpowered proposal runs, capped at inconclusive.
        notes.append(
            f"power: accepted under gates.allow_underpowered ({accepted}); "
            "verdict capped at inconclusive: "
            + "; ".join(issue.message for issue in power_issues)
        )
    else:
        issues.extend(power_issues)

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

    register: IdeaRegister | None = None
    try:
        register = load_idea_register(register_path)
        check_proposal(proposal, register, base_loader=base_loader, specs=specs)
    except DuplicateIdeaError as exc:
        issues.append(ValidationIssue(rule="duplicate", message=str(exc)))
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        issues.append(ValidationIssue(rule="duplicate", message=str(exc)))
    if register is not None:
        issues.extend(
            duplicate_content_issues(
                proposal,
                register=register,
                spec_name=spec_name,
                open_proposals=open_proposals,
                base_loader=base_loader,
                specs=specs,
            )
        )

    return ValidationResult(
        ok=not issues,
        issues=tuple(issues),
        pipeline_hashes=tuple(hashes),
        notes=tuple(notes),
    )


def _load_base(base: str) -> PipelineSpec:
    from fplt.backtest.component_experiment import load_base_pipeline

    return load_base_pipeline(base)


def _lever_value(value: Any) -> Any:
    """Normalise a lever value so ``1``, ``1.0`` and key order compare equal."""
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, dict):
        mapping = cast(dict[Any, Any], value)
        return {str(k): _lever_value(v) for k, v in mapping.items()}
    if isinstance(value, list):
        return [_lever_value(v) for v in cast(list[Any], value)]
    return str(value)


def _levers(patch: Mapping[str, Any], *, model: bool | None = None) -> frozenset[Any]:
    """Return ``(path, canonical value)`` pairs, optionally model-only / non-model."""
    out: set[tuple[str, str]] = set()
    for raw, value in patch.items():
        path = raw.strip()
        is_model = path == "model" or path.startswith("model.")
        if model is None or model == is_model:
            canonical = json.dumps(_lever_value(value), sort_keys=True)
            out.add((path, canonical))
    return frozenset(out)


def proposal_content_keys(
    proposal: ProposalSpec,
    *,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> set[tuple[Any, ...]]:
    """Return the content identity of each treatment arm of ``proposal``.

    Two keys per arm: ``("lever", base, levers)`` from the YAML alone (each
    lever is ``(dotted path, canonical value)``, so slot, param path and value
    all count), and ``("behaviour_hash", <arm model behaviour_hash>, non-model
    levers)`` when the arm resolves. The second catches the same model change
    written another way (a component swap vs the same inline node, with or
    without ``data_sources``). A proposal that does not resolve keeps only its
    lever keys.
    """
    keys: set[tuple[Any, ...]] = {
        ("lever", proposal.base, _levers(patch))
        for patch in intervention_to_patches(proposal.intervention)
    }
    loader = base_loader if base_loader is not None else _load_base
    try:
        loaded = specs if specs is not None else load_model_specs()
        base = loader(proposal.base)
        intervention = proposal.intervention
        if intervention.sweep is not None:
            arms = expand_grid(base, intervention.sweep, specs=loaded)
        else:
            arms = [
                apply_patch(base, patch, specs=loaded)
                for patch in intervention_to_patches(intervention)
            ]
        for arm in arms:
            model = resolve_pipeline_model(arm.pipeline, specs=loaded)
            rest = _levers(arm.patch, model=False)
            keys.add(("behaviour_hash", behaviour_hash(model), rest))
    except (PatchError, KeyError, ValidationError, ValueError):
        pass
    return keys


def _register_proposal_path(spec: str) -> Path | None:
    """Return the proposal file a register row's ``spec`` names, if any."""
    direct = Path(spec)
    if direct.is_file():
        return direct
    stem = default_proposals_dir() / f"{spec}.yaml"
    return stem if stem.is_file() else None


def duplicate_content_issues(
    proposal: ProposalSpec,
    *,
    register: IdeaRegister,
    spec_name: str | None = None,
    open_proposals: Sequence[Path] = (),
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> list[ValidationIssue]:
    """Reject a proposal whose content matches an earlier idea (B4 de-dup).

    ``check_proposal`` only compares stored ``pipeline_hashes`` on the same
    base; seeded register rows store none, and a moved ``production`` base
    changes every hash. This rule compares ``proposal_content_keys`` with
    every register idea whose ``spec`` is a proposal file and with every
    proposal file from an open proposal PR branch. A same-named file (the
    proposal itself, or its own PR) is skipped; ``rerun_reason`` opts out.

    Args:
        proposal: Candidate proposal.
        register: Idea rows of the experiment register.
        spec_name: The candidate's file stem (excluded from the comparison).
        open_proposals: Proposal files from open proposal PR branches.
        base_loader / specs: Overrides for tests.

    Returns:
        One ``duplicate_content`` issue per matching idea.
    """
    if proposal.rerun_reason:
        return []
    loaded = specs if specs is not None else load_model_specs()
    mine = proposal_content_keys(proposal, base_loader=base_loader, specs=loaded)
    others: list[tuple[str, Path]] = []
    for entry in register.ideas:
        path = _register_proposal_path(entry.spec)
        if path is not None:
            others.append((f"register idea {entry.idea_id!r}", path))
    others.extend((f"open proposal {path}", path) for path in open_proposals)
    issues: list[ValidationIssue] = []
    for label, path in others:
        if path.stem == spec_name:
            continue
        try:
            other = load_proposal_spec(path)
        except (FileNotFoundError, ValueError):
            continue
        keys = proposal_content_keys(other, base_loader=base_loader, specs=loaded)
        shared = sorted({key[0] for key in mine & keys})
        if shared:
            issues.append(
                ValidationIssue(
                    rule="duplicate_content",
                    message=(
                        f"same {' and '.join(shared)} as {label}; set "
                        "rerun_reason to allow a deliberate re-run"
                    ),
                )
            )
    return issues


def inert_arm_issues(
    proposal: ProposalSpec,
    *,
    base_loader: BaseLoader | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> list[ValidationIssue]:
    """Flag arms whose resolved pipeline equals the base (B1, config only).

    A patch that sets a value the base already has, a sweep point at the
    current value, or a change to ``data_sources`` alone resolves to the
    control's ``behaviour_pipeline_hash``: that arm cannot differ from control
    and would only burn a run before the inert abort stops it. Resolution
    failures are left to ``patch_resolves``.

    Args:
        proposal: Validated proposal document.
        base_loader: Base pipeline loader override.
        specs: ModelSpec registry override.

    Returns:
        One ``inert`` issue per arm identical to the base.
    """
    loader = base_loader if base_loader is not None else _load_base
    try:
        base = loader(proposal.base)
        control = behaviour_pipeline_hash(base, specs=specs)
        intervention = proposal.intervention
        arms: list[tuple[str, str]]
        if intervention.sweep is not None:
            arms = [
                (arm.label, behaviour_pipeline_hash(arm.pipeline, specs=specs))
                for arm in expand_grid(base, intervention.sweep, specs=specs)
            ]
        else:
            arms = []
            for patch in intervention_to_patches(intervention):
                arm = apply_patch(base, patch, specs=specs)
                arms.append(
                    (arm.label, behaviour_pipeline_hash(arm.pipeline, specs=specs))
                )
    except (PatchError, KeyError, ValidationError, ValueError):
        return []
    return [
        ValidationIssue(
            rule="inert",
            message=(
                f"arm {label!r} resolves to the base pipeline "
                f"(behaviour_pipeline_hash {digest[:12]}); it cannot differ "
                "from control"
            ),
        )
        for label, digest in arms
        if digest == control
    ]


def proposal_power_metric(proposal: ProposalSpec) -> MetricName | None:
    """Return the proposal's primary metric when it has a per-GW series.

    ``expected_effect.rough_size`` is stated on the primary measure, so the
    power rule only compares like with like: a primary such as
    ``season_points`` has no per-GW prediction series and is not checked.
    """
    primary = proposal.gates.primary or {}
    metric = primary.get("metric")
    if isinstance(metric, str) and metric in get_args(MetricName):
        return metric  # pyright: ignore[reportReturnType]
    return None


@dataclass(frozen=True)
class _NoEstimate:
    """Why a proposal has no power estimate.

    ``blocking`` reasons fail validation even at proposal time: the runs
    catalog was there to read, or the window can never give an estimate.
    The others (no data dir or runs catalog, as in CI) fail only when an
    estimate is required (``require_estimate``, at run time).
    """

    reason: str
    blocking: bool


def proposal_power_check(
    proposal: ProposalSpec,
    *,
    data_dir: Path | None,
    loop_config: LoopConfig,
    base_loader: BaseLoader | None = None,
    require_estimate: bool = False,
) -> tuple[list[ValidationIssue], str]:
    """Check the expected effect is detectable on the primary window (B5).

    The detectable effect is the control-only upper bound
    (``detectable_effect_control_only``) from earlier backtest runs of the
    base model on the primary window: a patched treatment has no earlier
    runs to pair with. Nothing is fitted.

    No estimate is a ``power`` issue too (E2) when the runs catalog under
    ``data_dir`` was read and holds no run of the base model on the window,
    is unreadable, or the window has fewer than 2 GWs. Without a data dir or
    runs catalog (CI) the rule is only noted, unless ``require_estimate``.

    Args:
        proposal: Validated proposal document.
        data_dir: Local data root; ``None`` skips the rule.
        loop_config: ``power_target`` (alpha is the proposal's ``gates.alpha``).
        base_loader: Base pipeline loader override.
        require_estimate: Fail when no estimate can be made for any reason
            (``fplt exp run``); the primary metric must still have a per-GW
            series.

    Returns:
        ``(issues, note)``: a ``power`` issue when ``expected_effect`` is
        below the detectable effect or there is no estimate, and a one-line
        note for the report.
    """
    metric = proposal_power_metric(proposal)
    if metric is None:
        return [], "power: not checked (primary metric has no per-GW series)"
    found = (
        _NoEstimate("no data dir with earlier backtest runs", blocking=False)
        if data_dir is None
        else _proposal_power(
            proposal,
            data_dir=data_dir,
            metric=metric,
            loop_config=loop_config,
            base_loader=base_loader,
        )
    )
    if isinstance(found, _NoEstimate):
        if not (found.blocking or require_estimate):
            return [], f"power: not checked ({found.reason})"
        message = (
            f"no power estimate: {found.reason}. Set gates.allow_underpowered: "
            "<reason> to run anyway (verdict capped at inconclusive)"
        )
        return [ValidationIssue(rule="power", message=message)], (
            f"power: no estimate ({found.reason})"
        )
    estimate = found
    gates = proposal.gates
    if gates.type in ("non_inferiority", "equivalence") and gates.margin is not None:
        # The margin, not the expected improvement, is what these tests resolve.
        warning = guardrail_margin_warning(estimate, gates.margin)
        field = "gates.margin"
    else:
        warning = min_effect_warning(estimate, proposal.expected_effect.rough_size)
        field = "expected_effect.rough_size"
    issues = (
        []
        if warning is None
        else [ValidationIssue(rule="power", message=f"{field}: {warning}")]
    )
    return issues, estimate.describe()


def _proposal_power(
    proposal: ProposalSpec,
    *,
    data_dir: Path,
    metric: MetricName,
    loop_config: LoopConfig,
    base_loader: BaseLoader | None,
) -> PowerEstimate | _NoEstimate:
    from fplt.backtest.component_experiment import parse_component_window

    loader = base_loader if base_loader is not None else _load_base
    try:
        window = parse_component_window(proposal.windows.primary)
        base = loader(proposal.base)
    except (KeyError, ValidationError, ValueError):
        # patch_resolves / holdout_window report these.
        return _NoEstimate("primary window or base does not resolve", blocking=False)
    model = base.model if isinstance(base.model, str) else base.model.name
    n_planned = len(window.seasons) * (window.to_gw - window.from_gw + 1)
    if n_planned < 2:
        return _NoEstimate(
            f"primary window {window.label()} has {n_planned} GW; an estimate "
            "needs >= 2",
            blocking=True,
        )
    if not (data_dir / "runs").is_dir():
        return _NoEstimate(f"no runs catalog under {data_dir}", blocking=False)
    try:
        losses = prior_window_losses(
            data_dir,
            model,
            seasons=window.seasons,
            from_gw=window.from_gw,
            to_gw=window.to_gw,
            metric=metric,
        )
    except (OSError, ValueError) as exc:
        logger.warning("exp validate: power estimate unavailable: %s", exc)
        return _NoEstimate(f"runs catalog unreadable ({exc})", blocking=True)
    if losses.height < 2:
        commands = "; ".join(
            f"`fplt backtest --season {season} --from-gw {window.from_gw} "
            f"--to-gw {window.to_gw} --models {model}`"
            for season in window.seasons
        )
        return _NoEstimate(
            f"no earlier backtest run of base model {model!r} covers >= 2 GWs of "
            f"{window.label()}; backtest it first ({commands})",
            blocking=True,
        )
    return detectable_effect_control_only(
        losses["loss"].to_list(),
        n_gw=n_planned,
        metric=metric,
        # Same convention as promote-eval's gate power (#656): the proposal's
        # pre-registered alpha, the loop's target power.
        alpha=proposal.gates.alpha,
        power=loop_config.power_target,
    )


def proposal_cap_issues(
    paths: Sequence[Path], config: LoopConfig
) -> dict[Path, list[ValidationIssue]]:
    """Enforce ``loop.max_proposals`` per gameweek (B4).

    Counts ``<season>-gw<N>-*.yaml`` proposals per ``(season, gw)``. Every
    file of a gameweek over the cap fails, so the proposer (or a human)
    picks which to keep rather than the validator dropping one silently.

    Args:
        paths: Proposal files (non-GW names are ignored).
        config: Loop config (``max_proposals``).

    Returns:
        Path to its ``max_proposals`` issues (only over-cap files appear).
    """
    keys = {path: parse_proposal_filename(path) for path in paths}
    counts = Counter(key for key in keys.values() if key is not None)
    out: dict[Path, list[ValidationIssue]] = {}
    for path, key in keys.items():
        if key is None or counts[key] <= config.max_proposals:
            continue
        season, gw = key
        out[path] = [
            ValidationIssue(
                rule="max_proposals",
                message=(
                    f"{season} GW{gw} has {counts[key]} proposals; "
                    f"loop.max_proposals is {config.max_proposals}"
                ),
            )
        ]
    return out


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
    open_proposals: Sequence[Path] = (),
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
        open_proposals: Proposal files from open proposal PR branches.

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
        data_dir=data_dir,
        spec_name=spec_path.stem,
        open_proposals=open_proposals,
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
    "duplicate_content_issues",
    "intervention_stage",
    "iter_proposal_specs",
    "inert_arm_issues",
    "parse_proposal_filename",
    "proposal_cap_issues",
    "proposal_content_keys",
    "proposal_power_check",
    "proposal_power_metric",
    "stage1_gate_metric_issues",
    "stage_rank",
    "validate_proposal",
    "validate_proposal_path",
]
