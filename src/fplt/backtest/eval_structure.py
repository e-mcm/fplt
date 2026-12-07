"""Structural EvalSpec checks that fail in seconds, before any fit.

An EvalSpec whose window cannot produce an experiment verdict used to be
discovered only after a full ``fplt exp run`` (stage 1 fits, then stage 2
returning ``inconclusive``). These checks reuse the experiment path's own
rules so preflight, ``promote-eval --dry-run`` and ``fplt exp run`` reject the
same specs:

* GW bounds and order, via ``parse_component_window`` (the stage-1 parser).
* Holdout overlap, via ``eval_spec_windows`` (the manifest ``submit_batch``
  freezes) and ``holdout_overlap_reason`` / ``holdout_season_for`` (the rule
  ``decide_experiment`` applies at stage 2).
* Minimum paired GWs, via ``eval_window_label`` (the stage-1 window) and
  ``LoopConfig.stage1_min_gws`` (below it stage 1 does not test an arm).
* A pre-registered ``gate:`` whose window has fewer GWs than the gate needs
  (``gate.min_gws``, default ``stage1_min_gws``) to decide.
* A ``track: correctness`` gate metric or guardrail with no
  ``loop.non_inferiority_margin`` (G1): the non-inferiority test has no margin.
* Under ``protocol: confirm``, a development or confirmation season after the
  standing holdout (the latest complete season): those GWs are sealed
  (eval-protocol §1.1) and ``fplt exp run`` never plays them.

Equivalence kinds (``environment`` / ``refactor``) never reach the decision
engine, so only the GW bounds apply to them.

Holdout overlap only breaks ``fplt exp run`` (stage 2). promote-eval never
plays the holdout and ``docs/eval-protocol.md`` §1.1 still lists 2025-26
GW1–19 as a development row, so promote-eval passes ``check_holdout=False``
and reports the overlap as a warning (``holdout_warnings``).
"""

from __future__ import annotations

from collections.abc import Sequence

from fplt.backtest.component_experiment import parse_component_window
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.equivalence import is_equivalence_kind
from fplt.backtest.eval_gate import non_inferiority_margins
from fplt.backtest.eval_spec import EvalSpec, PromoteEvalPlan
from fplt.backtest.exp_decide import holdout_overlap_reason, holdout_season_for
from fplt.backtest.exp_run import eval_window_label, window_label
from fplt.loop.config import load_loop_config
from fplt.store.experiment_submit import eval_spec_windows


def structural_eval_failures(
    spec: EvalSpec,
    plan: PromoteEvalPlan | None = None,
    *,
    holdout_season: str | None = None,
    min_paired_gws: int | None = None,
    check_holdout: bool = True,
) -> list[str]:
    """Return why ``spec`` cannot produce an experiment verdict (empty = ok).

    The holdout and paired-GW checks read ``spec.window``, which is what
    ``fplt exp run`` freezes; CLI overrides on ``plan`` (``--tier``,
    ``--to-gw``, ``--seasons``) do not change the experiment. ``plan`` adds a
    GW-bounds check on the window promote-eval itself would run.

    Args:
        spec: Loaded EvalSpec.
        plan: Optional promote-eval plan (its window is bounds-checked).
        holdout_season: Holdout override; default the manifest rule
            (standing holdout, as EvalSpec manifests carry no holdout window).
        min_paired_gws: Stage-1 minimum override; default
            ``configs/loop.yaml`` ``stage1_min_gws``.
        check_holdout: Include the holdout-overlap failure (``fplt exp run``).
            promote-eval passes ``False`` and uses ``holdout_warnings``.

    Returns:
        Human-readable failure strings, in check order.
    """
    failures: list[str] = []
    if plan is not None:
        failures.extend(
            _bounds_failures("plan", plan.seasons, plan.from_gw, plan.to_gw)
        )
    window = spec.window
    spec_bounds = _bounds_failures(
        "window", window.seasons, window.from_gw, window.to_gw
    )
    failures.extend(spec_bounds)
    if spec_bounds or is_equivalence_kind(spec.kind):
        return failures

    if check_holdout:
        failures.extend(holdout_warnings(spec, holdout_season=holdout_season))
        failures.extend(_sealed_failures(spec))

    need = (
        min_paired_gws
        if min_paired_gws is not None
        else load_loop_config().stage1_min_gws
    )
    stage1 = parse_component_window(eval_window_label(spec))
    have = len(stage1.as_ofs())
    if have < need:
        failures.append(
            f"window: stage-1 window {stage1.label()} has {have} GW(s) but stage 1 "
            f"needs >= {need} paired GWs (loop.stage1_min_gws) to test an arm"
        )
    failures.extend(_gate_failures(spec, need))
    return failures


def _gate_failures(spec: EvalSpec, stage1_min_gws: int) -> list[str]:
    """A pre-registered gate the window can never decide.

    Too few GWs, or a correctness-track metric without a margin.
    """
    gate = spec.gate
    if gate is None:
        return []
    failures: list[str] = []
    if spec.track == "correctness":
        try:
            non_inferiority_margins(gate, load_loop_config().non_inferiority_margin)
        except ValueError as exc:
            failures.append(f"gate: {exc}")
    window = spec.window
    have = len(window.seasons) * (window.to_gw - window.from_gw + 1)
    need = gate.min_gws if gate.min_gws is not None else stage1_min_gws
    if have < need:
        failures.append(
            f"gate: window has {have} GW(s) but the gate needs >= {need} paired "
            "GWs to decide (gate.min_gws / loop.stage1_min_gws)"
        )
    return failures


def holdout_warnings(spec: EvalSpec, *, holdout_season: str | None = None) -> list[str]:
    """Return the holdout-overlap message for ``spec`` (empty when clear).

    A failure for ``fplt exp run`` (stage 2 would stop inconclusive); only a
    warning for promote-eval, which never plays the holdout.

    Args:
        spec: Loaded EvalSpec.
        holdout_season: Holdout override; default the manifest rule.

    Returns:
        Zero or one human-readable message.
    """
    if is_equivalence_kind(spec.kind):
        return []
    windows = eval_spec_windows(spec)
    holdout = holdout_season or holdout_season_for(windows)
    overlap = holdout_overlap_reason(windows, holdout)
    if overlap is None:
        return []
    return [
        f"window: {overlap} (window.seasons={list(spec.window.seasons)}); "
        f"fplt exp run stage 2 would stop inconclusive. Move development off "
        f"{holdout}."
    ]


def _sealed_failures(spec: EvalSpec) -> list[str]:
    """A ``protocol: confirm`` window in a season after the standing holdout."""
    confirm = spec.confirm_window
    if spec.protocol != "confirm" or confirm is None:
        return []
    latest = standing_holdout_season()
    late = sorted({s for s in [*spec.window.seasons, confirm.season] if s > latest})
    if not late:
        return []
    return [
        f"protocol: confirm windows use complete seasons only (<= {latest}); "
        f"{late} is sealed (eval-protocol §1.1)"
    ]


def _bounds_failures(
    label: str, seasons: Sequence[str], from_gw: int, to_gw: int
) -> list[str]:
    """Return a GW-bounds / season-label failure for one window, if any."""
    if not seasons:
        return [f"{label}: seasons must be non-empty"]
    try:
        for season in seasons:
            parse_component_window(window_label([season], from_gw, to_gw))
    except ValueError as exc:
        return [f"{label}: {exc}"]
    return []


__all__ = ["holdout_warnings", "structural_eval_failures"]
