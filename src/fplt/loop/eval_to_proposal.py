"""Mechanical EvalSpec → ProposalSpec conversion (#463).

Converts layered control/treatment EvalSpecs whose arms differ in exactly one
component slot into a ``ProposalSpec`` the proposal runner can screen
(``component:<slot>`` intervention). Equivalence boards, bakeoffs, multi-slot
levers, model forks, and windows that include the standing holdout stay on the
EvalSpec path (loader retained) until those shapes have ProposalSpec support.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml

from fplt.backtest.component_experiment import load_base_pipeline, model_for_pipeline
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.eval_spec import EvalSpec, load_eval_spec
from fplt.models.pipeline_patch import (
    UnknownPatchPathError,
    apply_patch,
    flat_diff,
)
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import behaviour_hash, resolved_spec_payload
from fplt.schemas.loop_ideas import (
    ComponentSwap,
    ExpectedEffect,
    GateEntry,
    InterventionSpec,
    MeasureSpec,
    ProposalGates,
    ProposalSpec,
    ProposalWindows,
)

_LAYERED_SLOTS: frozenset[str] = frozenset({"score", "minutes", "involvement", "other"})

_DEFAULT_COMPONENT_METRICS: dict[str, tuple[str, ...]] = {
    "score": ("rps", "logloss", "brier_cs_home", "brier_cs_away"),
    "minutes": ("brier_played", "brier_60"),
    "involvement": ("mae_goal_share",),
    "other": ("rmse",),
}

_DEFAULT_COST_MINUTES = 45
_DEFAULT_ROUGH_SIZE = 0.01


class EvalToProposalError(ValueError):
    """EvalSpec cannot be converted to a runnable ProposalSpec."""


def eval_window_to_label(spec: EvalSpec) -> str:
    """Format an EvalSpec development window as a proposal window string.

    Unlike ``eval_window_label`` (stage-1 first season only), this keeps every
    screening season so proposal submit freezes the same window the EvalSpec
    declared.

    Args:
        spec: Loaded EvalSpec.

    Returns:
        ``season[..season][:gw-gw]`` for ``ProposalWindows.primary``.

    Raises:
        EvalToProposalError: Empty ``window.seasons``.
    """
    seasons = list(spec.window.seasons)
    if not seasons:
        raise EvalToProposalError(f"EvalSpec {spec.name!r} has empty window.seasons")
    from_gw = int(spec.window.from_gw)
    to_gw = int(spec.window.to_gw)
    if len(seasons) == 1:
        season = seasons[0]
        if from_gw == 1 and to_gw == 38:
            return season
        return f"{season}:{from_gw}-{to_gw}"
    span = f"{seasons[0]}..{seasons[-1]}"
    if from_gw == 1 and to_gw == 38:
        return span
    return f"{span}:{from_gw}-{to_gw}"


def confirm_window_to_label(spec: EvalSpec) -> str | None:
    """Format ``protocol: confirm`` confirmation as a proposal confirm window.

    Args:
        spec: Loaded EvalSpec.

    Returns:
        ``season:gw-gw`` when ``protocol: confirm``, else ``None``.
    """
    confirm = spec.confirm_window
    if spec.protocol != "confirm" or confirm is None:
        return None
    return f"{confirm.season}:{confirm.from_gw}-{confirm.to_gw}"


def _slots_touched(
    control: ModelSpec, treatment: ModelSpec
) -> tuple[set[str], dict[str, Any]]:
    diff = flat_diff(resolved_spec_payload(control), resolved_spec_payload(treatment))
    touched: set[str] = set()
    for path in diff:
        if path.startswith("components."):
            touched.add(path.split(".", 2)[1])
        else:
            touched.add("__top__")
    return touched, diff


def _identity_matches(
    control_name: str,
    treatment_name: str,
    patch: Mapping[str, Any],
    *,
    specs: dict[str, ModelSpec],
) -> bool:
    base = load_base_pipeline(control_name, specs=specs)
    want = model_for_pipeline(load_base_pipeline(treatment_name, specs=specs))
    arm = apply_patch(base, patch, specs=specs)
    return behaviour_hash(model_for_pipeline(arm.pipeline)) == behaviour_hash(want)


def intervention_from_eval(
    spec: EvalSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> InterventionSpec:
    """Derive a component-stage intervention that reproduces the treatment arm.

    Prefers ``component_swap`` when a registered component name identity-matches,
    then a leaf patch under ``model.components.<slot>``, then an inline
    component mapping.

    Args:
        spec: Control/treatment EvalSpec.
        specs: Optional ModelSpec registry.

    Returns:
        Validated ``InterventionSpec`` at ``component:<slot>``.

    Raises:
        EvalToProposalError: Arms missing, multi-slot / top-level diffs, or no
            identity-preserving component intervention.
    """
    if not spec.treatment or spec.control == spec.treatment:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r} needs distinct control and treatment"
        )
    loaded = specs if specs is not None else load_model_specs()
    if spec.control not in loaded or spec.treatment not in loaded:
        missing = [
            name for name in (spec.control, spec.treatment) if name not in loaded
        ]
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r}: unknown ModelSpec(s) {missing}"
        )
    control = loaded[spec.control]
    treatment = loaded[spec.treatment]
    touched, leaf_diff = _slots_touched(control, treatment)
    component_slots = {slot for slot in touched if slot in _LAYERED_SLOTS}
    if "__top__" in touched or len(component_slots) != 1:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r} is not a single-slot layered lever "
            f"(touched={sorted(touched)})"
        )
    slot = next(iter(component_slots))
    if slot not in control.components or slot not in treatment.components:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r}: slot {slot!r} missing on an arm"
        )
    treat_comp = treatment.components[slot]

    if treat_comp.name in loaded:
        swap_patch = {f"model.components.{slot}": treat_comp.name}
        try:
            if _identity_matches(
                spec.control, spec.treatment, swap_patch, specs=loaded
            ):
                return InterventionSpec(
                    component_swap=ComponentSwap(slot=slot, to=treat_comp.name)
                )
        except (UnknownPatchPathError, KeyError, ValueError):
            pass

    leaf_patch = {
        f"model.{path}": value
        for path, value in leaf_diff.items()
        if path == f"components.{slot}" or path.startswith(f"components.{slot}.")
    }
    working = dict(leaf_patch)
    while working:
        try:
            if _identity_matches(spec.control, spec.treatment, working, specs=loaded):
                return InterventionSpec(patch=dict(sorted(working.items())))
            break
        except UnknownPatchPathError as exc:
            bad = str(exc)
            if bad in working:
                del working[bad]
            else:
                break
        except (KeyError, ValueError):
            break

    inline_patch = {
        f"model.components.{slot}": treat_comp.model_dump(mode="json"),
    }
    try:
        if _identity_matches(spec.control, spec.treatment, inline_patch, specs=loaded):
            return InterventionSpec(patch=inline_patch)
    except (UnknownPatchPathError, KeyError, ValueError) as exc:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r}: cannot build component intervention ({exc})"
        ) from exc
    raise EvalToProposalError(
        f"EvalSpec {spec.name!r}: no identity-preserving component intervention"
    )


def _screening_seasons(spec: EvalSpec) -> set[str]:
    seasons = set(spec.window.seasons)
    confirm = spec.confirm_window
    if spec.protocol == "confirm" and confirm is not None:
        seasons.add(confirm.season)
    return seasons


def _measures_for(spec: EvalSpec, slot: str) -> list[MeasureSpec]:
    keep = spec.gates.keep_if
    measures: list[MeasureSpec] = []
    if spec.suites.components:
        metrics = list(keep.components_any) if keep.components_any else []
        if not metrics:
            metrics = list(_DEFAULT_COMPONENT_METRICS.get(slot, ("rmse",)))
        measures.append(
            MeasureSpec(stage=f"component:{slot}", metrics=metrics, slices=[])
        )
    if spec.suites.prediction:
        metrics = list(keep.prediction_any) if keep.prediction_any else ["rmse"]
        measures.append(MeasureSpec(stage="prediction", metrics=metrics, slices=[]))
    if spec.suites.decisions:
        measures.append(
            MeasureSpec(stage="season", metrics=["season_points"], slices=[])
        )
    if not measures:
        measures.append(
            MeasureSpec(
                stage=f"component:{slot}",
                metrics=list(_DEFAULT_COMPONENT_METRICS.get(slot, ("rmse",))),
                slices=[],
            )
        )
    return measures


def _gates_for(spec: EvalSpec, slot: str, measures: list[MeasureSpec]) -> ProposalGates:
    stage1 = measures[0]
    stage1_metric = stage1.metrics[0]
    entries = [
        GateEntry(
            stage=stage1.stage,
            metric=stage1_metric,
            rule="diff <= 0",
            short_circuit=True,
            window="primary",
        )
    ]
    if spec.screen_metric:
        screen_stage, screen_metric = spec.screen_metric.split("/", 1)
        gate_stage = (
            f"component:{slot}" if screen_stage == "components" else screen_stage
        )
        if (gate_stage, screen_metric) != (stage1.stage, stage1_metric):
            entries.insert(
                0,
                GateEntry(
                    stage=gate_stage,
                    metric=screen_metric,
                    rule="diff <= 0",
                    short_circuit=True,
                    window="primary",
                ),
            )
    if spec.gate is not None:
        primary_metric = spec.gate.metric
        primary_stage = "prediction"
        for measure in measures:
            if primary_metric in measure.metrics:
                primary_stage = measure.stage
                break
        primary_window = "confirm" if spec.protocol == "confirm" else "holdout"
        return ProposalGates(
            type="superiority",
            primary={
                "stage": primary_stage,
                "metric": primary_metric,
                "window": primary_window,
            },
            gates=entries,
            alpha=spec.gate.alpha,
            margin=None,
        )
    if any(m.stage == "season" for m in measures):
        primary = {
            "stage": "season",
            "metric": "season_points",
            "window": "holdout",
        }
    else:
        primary_measure = measures[-1]
        primary = {
            "stage": primary_measure.stage,
            "metric": primary_measure.metrics[0],
            "window": "confirm" if spec.protocol == "confirm" else "holdout",
        }
    return ProposalGates(
        type="superiority",
        primary=primary,
        gates=entries,
        alpha=0.05,
        margin=None,
    )


def eval_spec_to_proposal(
    spec: EvalSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
    holdout_season: str | None = None,
    est_cost_minutes: int = _DEFAULT_COST_MINUTES,
    allow_baselines: bool = False,
) -> ProposalSpec:
    """Convert one EvalSpec into a ProposalSpec.

    Args:
        spec: Loaded EvalSpec.
        specs: Optional ModelSpec registry.
        holdout_season: Override standing holdout (tests).
        est_cost_minutes: Budget estimate written on the proposal.
        allow_baselines: When false (default), refuse EvalSpecs with
            ``dose_arms`` / ``baselines`` (readout semantics not in ProposalSpec).

    Returns:
        Validated ``ProposalSpec``.

    Raises:
        EvalToProposalError: Kind, arms, windows, or intervention cannot convert.
    """
    if spec.kind in {"environment", "refactor"}:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r} kind {spec.kind!r} stays on the EvalSpec path"
        )
    if not allow_baselines and (spec.dose_arms or spec.baselines):
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r} has dose_arms/baselines; convert later"
        )
    holdout = holdout_season or standing_holdout_season()
    screening = _screening_seasons(spec)
    if holdout in screening:
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r} screens the standing holdout {holdout!r}; "
            "keep on the EvalSpec path (protocol: confirm / holdout season)"
        )

    intervention = intervention_from_eval(spec, specs=specs)
    if intervention.component_swap is not None:
        slot = intervention.component_swap.slot
    elif intervention.patch is not None:
        slot = next(
            path.split(".")[2]
            for path in intervention.patch
            if path.startswith("model.components.")
        )
    else:  # pragma: no cover - InterventionSpec requires one form
        raise EvalToProposalError(
            f"EvalSpec {spec.name!r}: intervention has no component patch"
        )

    measures = _measures_for(spec, slot)
    gates = _gates_for(spec, slot, measures)
    rough = (
        float(spec.gate.min_effect)
        if spec.gate is not None and spec.gate.min_effect > 0
        else _DEFAULT_ROUGH_SIZE
    )
    hypothesis = " ".join(spec.question.split())
    return ProposalSpec(
        hypothesis=hypothesis,
        gap_ids=[f"migrated.eval.{spec.name}"],
        base=spec.control,
        intervention=intervention,
        measures=measures,
        expected_effect=ExpectedEffect(direction="improve", rough_size=rough),
        gates=gates,
        est_cost_minutes=est_cost_minutes,
        windows=ProposalWindows(
            primary=eval_window_to_label(spec),
            confirm=confirm_window_to_label(spec),
        ),
        rerun_reason=f"Migrated from EvalSpec {spec.name} (#463).",
    )


def proposal_to_yaml_dict(proposal: ProposalSpec) -> dict[str, Any]:
    """Dump a proposal as a YAML-friendly mapping (stable key order)."""
    data: dict[str, Any] = proposal.model_dump(mode="json")
    windows_raw = data.get("windows")
    if isinstance(windows_raw, dict):
        windows = cast(dict[str, Any], windows_raw)
        if windows.get("confirm") is None:
            windows.pop("confirm", None)
    if data.get("rerun_reason") is None:
        data.pop("rerun_reason", None)
    intervention_raw = data.get("intervention")
    if isinstance(intervention_raw, dict):
        intervention = cast(dict[str, Any], intervention_raw)
        # Emit exactly one of patch / component_swap / sweep.
        for key in ("patch", "component_swap", "sweep"):
            if intervention.get(key) is None:
                intervention.pop(key, None)
    gates_raw = data.get("gates")
    if isinstance(gates_raw, dict):
        gates = cast(dict[str, Any], gates_raw)
        if gates.get("margin") is None:
            gates.pop("margin", None)
    measures_raw = data.get("measures")
    if isinstance(measures_raw, list):
        for measure_raw in cast(list[Any], measures_raw):
            if isinstance(measure_raw, dict):
                measure = cast(dict[str, Any], measure_raw)
                if not measure.get("slices"):
                    measure.pop("slices", None)
    return data


def write_proposal_yaml(proposal: ProposalSpec, path: Path) -> None:
    """Write a ProposalSpec YAML file.

    Args:
        proposal: Validated proposal.
        path: Destination path (parent must exist).
    """
    payload = proposal_to_yaml_dict(proposal)
    text = yaml.safe_dump(
        payload,
        sort_keys=False,
        default_flow_style=False,
        allow_unicode=True,
    )
    path.write_text(
        "# Migrated from configs/evals (#463 PR2). Mechanical EvalSpec → "
        "ProposalSpec.\n"
        f"# Source EvalSpec: {path.stem}\n"
        f"{text}",
        encoding="utf-8",
    )


def convert_eval_file(
    name: str,
    *,
    evals_dir: Path | None = None,
    specs: dict[str, ModelSpec] | None = None,
    holdout_season: str | None = None,
) -> ProposalSpec:
    """Load an EvalSpec by name and convert it.

    Args:
        name: EvalSpec stem under ``configs/evals``.
        evals_dir: Override evals directory.
        specs / holdout_season: Passed to :func:`eval_spec_to_proposal`.

    Returns:
        Converted ``ProposalSpec``.
    """
    spec = load_eval_spec(name, directory=evals_dir)
    return eval_spec_to_proposal(spec, specs=specs, holdout_season=holdout_season)


__all__ = [
    "EvalToProposalError",
    "confirm_window_to_label",
    "convert_eval_file",
    "eval_spec_to_proposal",
    "eval_window_to_label",
    "intervention_from_eval",
    "proposal_to_yaml_dict",
    "write_proposal_yaml",
]
