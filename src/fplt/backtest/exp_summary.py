"""Templated ``summary.md`` for ``fplt exp run`` (loop #446).

Sections: hypothesis, evidence, arms, stage results, verdict, caveats.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from fplt.backtest.decision_engine import TestResult
from fplt.schemas.manifests import ExperimentManifest

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fplt.backtest.exp_decide import ExpDecision


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.4f}"


def _ci(test: TestResult) -> str:
    iv = test.interval
    ci = f"[{_fmt(iv.hac_ci_low)}, {_fmt(iv.hac_ci_high)}]"
    return f"mean {_fmt(iv.mean)}, 95% HAC CI {ci}, n={iv.n_gw}"


def render_summary(
    manifest: ExperimentManifest,
    screen: pl.DataFrame,
    outcome: ExpDecision | None,
    *,
    screen_metric: str | None = None,
    stage2_skip_reason: str | None = None,
    stage1_skip_reason: str | None = None,
) -> str:
    """Render ``summary.md`` from the manifest, stage-1 screen and verdict.

    Args:
        manifest: Frozen experiment manifest.
        screen: ``TwoStageScreenSchema`` rows (stage 1).
        outcome: Result of ``decide_experiment``; ``None`` when stage 2 was
            skipped (stage-1-only summary, no verdict).
        screen_metric: ``stage/metric`` stage 1 screened on, when known.
        stage2_skip_reason: Why stage 2 was skipped (with ``outcome=None``).
        stage1_skip_reason: Why stage 1 was not run (decision-only proposal);
            the evidence section then says so instead of a screen table.

    Returns:
        Markdown: hypothesis, evidence (stage-1 screen), arms, stage results
        (stage 2 and holdout), verdict and caveats. An early stop (no
        survivors, no decision series) is stated plainly in the verdict.
    """
    lines = [f"# Experiment {manifest.experiment_id}", "", "## Hypothesis", ""]
    lines.append(manifest.question)
    lines += ["", "## Evidence (stage 1)", ""]
    if screen_metric is not None:
        lines += [f"Screen metric: `{screen_metric}`.", ""]
    arms = screen.filter(pl.col("stop_stage") != "control")
    if stage1_skip_reason is not None:
        lines.append(
            f"Stage 1 skipped: {stage1_skip_reason}. No arm passed a stage-1 "
            "screen; the verdict rests on stage 2 alone, under the existing "
            "stage-2 rule."
        )
    elif arms.is_empty():
        lines.append("No treatment arms were screened.")
    else:
        lines += ["| arm | effect | q | pass |", "|---|---|---|---|"]
        lines += [
            f"| {r['arm']} | {_fmt(r['stage1_effect'])} | {_fmt(r['stage1_q'])}"
            f" | {r['stage1_pass']} |"
            for r in arms.iter_rows(named=True)
        ]
    lines += ["", "## Arms", ""]
    lines += [f"- `{a.arm}` ({a.role}): {a.spec_label}" for a in manifest.arms]
    lines += ["", "## Stage results (stage 2 and holdout)", ""]
    if outcome is None:
        lines.append(f"- Stage 2 not run: {stage2_skip_reason or 'stage 1 only'}.")
        lines += ["", "## Verdict", "", "**NO VERDICT** (stage-1 screen only)"]
        lines += ["", "## Caveats", ""]
        lines.append(f"- Stage-1 n_sims {manifest.stage1_n_sims}.")
        return "\n".join(lines) + "\n"
    if outcome.selection:
        lines += [f"- `{a}` selection: {_ci(t)}" for a, t in outcome.selection.items()]
    else:
        lines.append(f"- Stage 2 not run: {outcome.reason}.")
    if outcome.holdout is not None and outcome.holdout.interval.n_gw > 0:
        season = outcome.verdict.holdout_season
        lines.append(
            f"- holdout {season} (`{outcome.selected_arm}`): {_ci(outcome.holdout)}"
        )
    lines += ["", "## Verdict", "", f"**{outcome.label.upper()}** ({outcome.reason})"]
    lines += ["", "## Caveats", ""]
    lines += [
        f"- Stage-1 n_sims {manifest.stage1_n_sims}; "
        f"production n_sims {manifest.production_n_sims}.",
        f"- Decision rule: {outcome.decision_source}; stopped at {outcome.stopped_at}.",
        f"- Stage-2 planning horizon: {manifest.horizon} week(s) (manifest "
        "`horizon`; forecast steps and planner look-ahead).",
        f"- Holdout touches this season: {outcome.holdout_touches}.",
    ]
    return "\n".join(lines) + "\n"


__all__ = ["render_summary"]
