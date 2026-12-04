"""``fplt exp run`` stage 2 + holdout + verdict (loop #446).

Stage-1 survivors are scored on decision-level paired per-GW series, the
decision engine picks the best arm on selection windows, and only that arm is
re-tested on the holdout season (each touch is logged per season). Writes
``paired.parquet`` and ``verdict.json`` under
``experiments/exp=<id>/results/``.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import polars as pl

from fplt.backtest.decision_engine import (
    DecisionResult,
    DecisionSpec,
    PrimaryMetric,
    TestResult,
    evaluate_decision,
    evaluate_paired_series,
    experiment_verdict,
    load_frozen_decision,
    select_arm,
    standing_holdout_season,
)
from fplt.backtest.two_stage_screening import (
    STAGE2_MEASURE_STAGES,
    scores_from_paired_series,
)
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    CONFIRM_RETEST_ROLE,
    RETEST_ROLES,
    ExperimentManifest,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.store.experiments import (
    experiment_dir,
    frozen_gates,
    load_experiment_manifest,
    write_experiment_results,
)

logger = logging.getLogger(__name__)

# Used when the manifest froze EvalSpec gates (no DecisionSpec block).
DEFAULT_DECISION = DecisionSpec(
    type="superiority",
    primary=PrimaryMetric(stage="season", metric="season_points", window="holdout"),
)
_LABELS = {"pass": "keep", "fail": "revert"}


class DecisionScorer(Protocol):
    """Source of oriented paired per-GW series (positive ⇒ treatment better)."""

    def selection_series(self, arms: Sequence[str]) -> Mapping[str, list[float]]:
        """Return primary/confirm-window series for ``arms`` (missing omitted)."""
        ...

    def holdout_series(self, arm: str) -> list[float]:
        """Return the holdout-window series for one arm (empty when absent)."""
        ...


@dataclass(frozen=True)
class PerUnitDecisionScorer:
    """Scorer reading decision-stage rows of ``results/per_unit.parquet``."""

    data_dir: Path
    experiment_id: str
    metric: str = "season_points"

    def _series(self, arm: str, window: str) -> list[float]:
        path = experiment_dir(self.data_dir, self.experiment_id) / "results"
        path = path / "per_unit.parquet"
        if not path.is_file():
            return []
        frame = PerUnitDiffSchema.validate(pl.read_parquet(path)).filter(
            (pl.col("treatment_arm") == arm)
            & (pl.col("window") == window)
            & (pl.col("metric") == self.metric)
            & pl.col("stage").is_in(STAGE2_MEASURE_STAGES)
        )
        return frame.sort(["unit_season", "unit_gw"])["diff"].to_list()

    def selection_series(self, arms: Sequence[str]) -> Mapping[str, list[float]]:
        """Return ``window == "primary"`` series for ``arms`` (non-empty only)."""
        out = {a: self._series(a, "primary") for a in arms}
        return {a: s for a, s in out.items() if s}

    def holdout_series(self, arm: str) -> list[float]:
        """Return the ``window == "holdout"`` series for ``arm``."""
        return self._series(arm, "holdout")


@dataclass(frozen=True)
class ExpDecision:
    """Outcome of ``decide_experiment``."""

    verdict: ExperimentVerdict
    label: str
    selected_arm: str | None
    stopped_at: str
    reason: str
    holdout_touches: int
    decision_source: str
    selection: Mapping[str, TestResult]
    holdout: TestResult | None


def holdout_touch_count(data_dir: Path, season: str) -> int:
    """Count experiments that have touched ``season``'s holdout."""
    root = data_dir / "holdout_touches" / f"season={season}"
    return len(list(root.glob("exp=*.json"))) if root.is_dir() else 0


def record_holdout_touch(data_dir: Path, season: str, experiment_id: str) -> int:
    """Log one holdout touch (write-once per experiment) and return the count."""
    root = data_dir / "holdout_touches" / f"season={season}"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"exp={experiment_id}.json"
    if not path.exists():
        stamp = datetime.now(UTC).isoformat()
        path.write_text(json.dumps({"at": stamp}) + "\n", encoding="utf-8")
    return holdout_touch_count(data_dir, season)


def decide_experiment(
    data_dir: Path,
    experiment_id: str,
    screen: pl.DataFrame,
    scorer: DecisionScorer,
    *,
    loop: LoopConfig | None = None,
    computed_at: datetime | None = None,
    stage1_stop_reason: str | None = None,
) -> ExpDecision:
    """Run stage 2 + holdout for survivors and write the verdict artefacts.

    Short-circuits (no holdout touch) when no arm survived stage 1, no
    decision series exist, or the selection window is a clear failure. Only
    the selected arm is ever scored on the holdout.

    Args:
        data_dir: Local data root (``fplt-lab`` mirror).
        experiment_id: Submitted experiment (stage 1 already written).
        screen: ``TwoStageScreenSchema`` rows from stage 1.
        scorer: Decision-series source.
        loop: Loop config (default ``configs/loop.yaml``).
        computed_at: Verdict timestamp (tests).
        stage1_stop_reason: Stage 1 could not judge the lever (the screen
            metric tied or cannot see the changed slot): stop ``inconclusive``
            at stage 1 with this reason, never ``revert``.

    Returns:
        ``ExpDecision``; ``verdict.json`` and (when arms were scored)
        ``paired.parquet`` are written write-once.
    """
    cfg = loop if loop is not None else load_loop_config()
    manifest = load_experiment_manifest(data_dir, experiment_id)
    decision, source = _decision_for(manifest)
    season = holdout_season_for(manifest.windows)
    ctx = _Ctx(data_dir, experiment_id, manifest, source, season, computed_at, cfg)
    if stage1_stop_reason is not None:
        return _finish(ctx, "inconclusive", "stage1", stage1_stop_reason)
    survivors = screen.filter(pl.col("stage2_selected"))["arm"].to_list()
    if not survivors:
        return _finish(ctx, "revert", "stage1", "no stage-1 survivors")
    series = scorer.selection_series(survivors)
    if not series:
        reason = "no decision series for stage-1 survivors"
        return _finish(ctx, "inconclusive", "stage2", reason)
    scores = {s.arm: s.effect for s in scores_from_paired_series(series)}
    selected = select_arm(scores, exclude=decision.exclude_from_winner)
    selection = {arm: _test(vals) for arm, vals in series.items()}
    stage_series = (
        {decision.primary.stage: series[selected]} if decision.primary else {}
    )
    pre = evaluate_decision(
        decision,
        selection_scores=scores,
        stage_series=stage_series,
        holdout_season=season,
    )

    def fin(
        label: str,
        stopped: str,
        reason: str,
        holdout: TestResult | None = None,
        touches: int | None = None,
    ) -> ExpDecision:
        return _finish(
            ctx,
            label,
            stopped,
            reason,
            selected,
            selection,
            holdout=holdout,
            touches=touches,
        )

    if decision.short_circuit and any(o.status == "fail_clear" for o in pre.stages):
        return fin("revert", "stage2", "short-circuit: clear failure on selection")
    overlap = holdout_overlap_reason(manifest.windows, season)
    if overlap is not None:
        return fin("inconclusive", "stage2", overlap)
    if decision.primary is None or decision.primary.window != "holdout":
        label = _LABELS.get(pre.overall, "inconclusive")
        return fin(label, "stage2", "selection-window verdict")
    hs = scorer.holdout_series(selected)
    touches = record_holdout_touch(data_dir, season, experiment_id) if hs else None
    final = evaluate_decision(
        decision,
        selection_scores=scores,
        stage_series=stage_series,
        holdout_series={selected: hs},
        holdout_season=season,
    )
    label = _LABELS.get(final.overall, "inconclusive")
    reason = f"holdout {season} re-test of {selected}"
    return fin(label, "holdout", reason, holdout=final.primary, touches=touches)


@dataclass(frozen=True)
class _Ctx:
    data_dir: Path
    experiment_id: str
    manifest: ExperimentManifest
    source: str
    season: str
    computed_at: datetime | None
    loop: LoopConfig


def _finish(
    ctx: _Ctx,
    label: str,
    stopped: str,
    reason: str,
    selected: str | None = None,
    selection: Mapping[str, TestResult] | None = None,
    *,
    holdout: TestResult | None = None,
    touches: int | None = None,
) -> ExpDecision:
    """Write paired / verdict / summary artefacts and return the outcome."""
    selection = selection or {}
    count = holdout_touch_count(ctx.data_dir, ctx.season)
    if touches is not None and count > ctx.loop.max_holdout_touches:
        logger.warning(
            "holdout %s touched %d times (max %d)",
            ctx.season,
            count,
            ctx.loop.max_holdout_touches,
        )
    empty = DecisionResult(
        decision=DEFAULT_DECISION,
        overall="none",
        selected_arm=selected,
        holdout_season=ctx.season,
        holdout_arms=(),
        stages=(),
        primary=None,
        gates_frozen={},
    )
    verdict = experiment_verdict(
        empty,
        eval_spec_hash=ctx.manifest.eval_spec_hash,
        computed_at=ctx.computed_at,
        overall=label,
        extra={
            "selected_arm": selected,
            "holdout_season": ctx.season,
            "holdout_touches": count,
            "stopped_at": stopped,
            "reason": reason,
        },
    )
    outcome = ExpDecision(
        verdict, label, selected, stopped, reason, count, ctx.source, selection, holdout
    )
    paired = _paired_rows(selection, holdout, selected)
    if not paired.is_empty():
        write_experiment_results(ctx.data_dir, ctx.experiment_id, paired=paired)
    write_experiment_results(ctx.data_dir, ctx.experiment_id, verdict=verdict)
    return outcome


def _decision_for(manifest: ExperimentManifest) -> tuple[DecisionSpec, str]:
    try:
        return load_frozen_decision(frozen_gates(manifest)), "frozen"
    except ValueError:
        return DEFAULT_DECISION, "default"


def holdout_season_for(windows: Sequence[ExperimentWindow]) -> str:
    """Return the holdout season: the manifest's re-test window, else standing.

    The re-test window is a ``holdout`` window or an EvalSpec ``protocol:
    confirm`` window (``RETEST_ROLES``). Other EvalSpec manifests carry none,
    so they get ``standing_holdout_season()``.
    """
    for window in windows:
        if window.role in RETEST_ROLES:
            return window.seasons[-1]
    return standing_holdout_season()


def holdout_overlap_reason(
    windows: Sequence[ExperimentWindow], season: str
) -> str | None:
    """Return why ``season`` cannot serve as holdout, or ``None`` when it can.

    The holdout must not be a season any screening (non-holdout) window
    scores; otherwise stage 2 stops ``inconclusive`` with this reason. Under
    an EvalSpec ``protocol: confirm`` (a ``CONFIRM_RETEST_ROLE`` window) the
    season rule is waived: the confirmation window must only share no
    (season, GW) with the screening windows, so a development / confirmation
    split inside one season (eval-protocol §1.1) is allowed.
    """
    screening = [w for w in windows if w.role not in RETEST_ROLES]
    confirm = [w for w in windows if w.role == CONFIRM_RETEST_ROLE]
    if confirm:
        shared = _window_gws(confirm) & _window_gws(screening)
        if shared:
            return (
                f"confirm window overlaps the screening window on {len(shared)} GW(s)"
            )
        return None
    screened = {s for w in screening for s in w.seasons}
    if season in screened:
        return f"holdout {season} overlaps the screening window"
    return None


def _window_gws(windows: Sequence[ExperimentWindow]) -> set[tuple[str, int]]:
    """Every ``(season, gw)`` the windows cover."""
    return {
        (season, gw)
        for w in windows
        for season in w.seasons
        for gw in range(w.from_gw, w.to_gw + 1)
    }


def _test(series: Sequence[float]) -> TestResult:
    return evaluate_paired_series(
        series, decision_type="superiority", metric="season_points"
    )


def _paired_rows(
    selection: Mapping[str, TestResult],
    holdout: TestResult | None,
    selected: str | None,
) -> pl.DataFrame:
    rows = [(a, "primary", t) for a, t in selection.items()]
    if holdout is not None and holdout.interval.n_gw > 0 and selected is not None:
        rows.append((selected, "holdout", holdout))
    return pl.DataFrame(
        [
            {
                "treatment_arm": arm,
                "control_arm": "control",
                "window": window,
                "metric": "season_points",
                "diff": t.interval.mean,
                "ci_lo": t.interval.hac_ci_low,
                "ci_hi": t.interval.hac_ci_high,
                "p": t.interval.hac_pvalue,
                "method": "hac",
                "stage": "season",
                "schema_version": SCHEMA_VERSION,
            }
            for arm, window, t in rows
        ]
    )


__all__ = [
    "DEFAULT_DECISION",
    "DecisionScorer",
    "ExpDecision",
    "PerUnitDecisionScorer",
    "decide_experiment",
    "holdout_overlap_reason",
    "holdout_season_for",
    "holdout_touch_count",
    "record_holdout_touch",
]
