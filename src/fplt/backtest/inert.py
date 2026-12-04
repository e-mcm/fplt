"""Inert-lever abort: stop an A/B whose arms cannot differ (model review B1).

Two levers in 2026 ran a full A/B and came back ``inconclusive`` / ``drop``
although the arms could not differ: the W8 ``penalties_order`` arms produced
identical predictions, and the FDB-257 minutes package had input coverage 0.
Before any statistics, promote-eval and ``fplt exp run`` stage 1 now ask two
cheap questions and stop with verdict ``inert`` when either answer is yes:

1. Is the lever's declared input coverage 0 (``gates.coverage``)?
2. Are control and treatment predictions identical within a tiny absolute
   tolerance? First on a few sampled GWs (the pre-check, minutes), and in
   promote-eval again on the full window before the paired statistics.

Identity reuses the equivalence comparator (``compare_prediction_frames``) and
the promote-eval common-random-numbers seed, so Monte Carlo noise cannot make
two inert arms look different. Tolerances and the pre-check size default from
``configs/loop.yaml`` and may be overridden per EvalSpec under ``gates.inert``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

# Register every predictor kind ``produce_ledger`` may build (as ``compare`` does).
import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.direct  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.ensemble  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.external.openfpl  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.equivalence import EquivalenceTolerance, compare_prediction_frames
from fplt.backtest.produce_ledger import produce_ledger
from fplt.loop.config import LoopConfig
from fplt.models.spec import ModelSpec

logger = logging.getLogger(__name__)

InertSource = Literal["coverage", "precheck", "full_window"]


class InertSpec(BaseModel):
    """Per-EvalSpec override of the inert check (``gates.inert``).

    Unset fields fall back to ``configs/loop.yaml`` (``inert_xpts_abs``,
    ``inert_prob_abs``, ``inert_precheck_gws``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    enabled: bool = True
    xpts_abs: float | None = Field(default=None, ge=0.0)
    prob_abs: float | None = Field(default=None, ge=0.0)
    precheck_gws: int | None = Field(default=None, ge=0)


@dataclass(frozen=True)
class InertSettings:
    """Resolved inert-check settings for one run."""

    enabled: bool
    tolerance: EquivalenceTolerance
    precheck_gws: int


@dataclass(frozen=True)
class InertCheck:
    """Outcome of one inert check (``inert`` false means keep going)."""

    inert: bool
    source: InertSource
    reason: str
    n_rows: int = 0
    max_abs_diff: float | None = None
    gws: tuple[int, ...] = field(default_factory=tuple[int, ...])

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable form for ``summary.json`` / ``audit.json``."""
        return {
            "inert": self.inert,
            "source": self.source,
            "reason": self.reason,
            "n_rows": self.n_rows,
            "max_abs_diff": self.max_abs_diff,
            "gws": list(self.gws),
        }


def resolve_inert_settings(spec: InertSpec | None, loop: LoopConfig) -> InertSettings:
    """Merge an EvalSpec ``gates.inert`` override onto the loop defaults.

    Args:
        spec: Optional per-EvalSpec override.
        loop: Loaded ``configs/loop.yaml``.

    Returns:
        Settings with every field resolved.
    """
    override = spec if spec is not None else InertSpec()
    return InertSettings(
        enabled=override.enabled,
        tolerance=EquivalenceTolerance(
            xpts_abs=(
                override.xpts_abs
                if override.xpts_abs is not None
                else loop.inert_xpts_abs
            ),
            prob_abs=(
                override.prob_abs
                if override.prob_abs is not None
                else loop.inert_prob_abs
            ),
        ),
        precheck_gws=(
            override.precheck_gws
            if override.precheck_gws is not None
            else loop.inert_precheck_gws
        ),
    )


def sample_gws(from_gw: int, to_gw: int, n: int) -> list[int]:
    """Return up to ``n`` GWs spread evenly over ``from_gw..to_gw``.

    The first and last GW are always included when ``n >= 2`` (late GWs carry
    the most snapshot-backed inputs, early GWs the thinnest history), so a
    lever whose inputs only appear mid-season is still sampled. ``n == 1``
    picks the last GW.

    Args:
        from_gw: First GW of the window (inclusive).
        to_gw: Last GW of the window (inclusive).
        n: Number of GWs wanted; ``<= 0`` returns ``[]``.

    Returns:
        Sorted, unique GWs inside the window.

    Raises:
        ValueError: ``from_gw > to_gw``.
    """
    if from_gw > to_gw:
        raise ValueError(f"from_gw ({from_gw}) must be <= to_gw ({to_gw})")
    if n <= 0:
        return []
    if n == 1:
        return [to_gw]
    span = to_gw - from_gw
    if n > span:
        return list(range(from_gw, to_gw + 1))
    return sorted({from_gw + round(i * span / (n - 1)) for i in range(n)})


def inert_from_coverage(
    metric: str, numerator: int, denominator: int
) -> InertCheck | None:
    """Return an ``inert`` check when the lever's declared input coverage is 0.

    Args:
        metric: Coverage metric name (``gates.coverage.metric``).
        numerator: Target rows the lever's input reaches.
        denominator: Target rows in the window.

    Returns:
        ``InertCheck`` when ``numerator == 0``, else ``None`` (coverage above
        zero but below ``min_coverage`` stays the existing ``drop`` rule).
    """
    if numerator > 0:
        return None
    return InertCheck(
        inert=True,
        source="coverage",
        reason=(
            f"input coverage {metric} is 0 ({numerator}/{denominator} target rows): "
            "the lever cannot change any prediction on this window"
        ),
    )


def inert_from_frames(
    control: pl.DataFrame,
    arms: Mapping[str, pl.DataFrame],
    tolerance: EquivalenceTolerance,
    *,
    source: InertSource,
    gws: Sequence[int] = (),
) -> InertCheck:
    """Decide whether every treatment arm predicts exactly what control predicts.

    Args:
        control: Control prediction rows (ledger / ``PredictionSchema`` shape
            with ``as_of_*`` / ``target_*`` keys).
        arms: Treatment arm label → prediction rows.
        tolerance: Absolute xPts / probability tolerances.
        source: Which phase produced the frames.
        gws: Sampled GWs (pre-check) for the report.

    Returns:
        ``InertCheck``; ``inert`` only when control has rows and every arm is
        identical within ``tolerance``. Unjudgeable frames (empty, missing key
        columns) are never inert.
    """
    sampled = tuple(int(g) for g in gws)
    if control.is_empty() or not arms:
        return InertCheck(
            inert=False,
            source=source,
            reason="no control/treatment prediction rows to compare",
            gws=sampled,
        )
    n_rows = 0
    peak: float | None = None
    for label, frame in arms.items():
        try:
            diff = compare_prediction_frames(control, frame, tolerance, top_n=1)
        except ValueError as exc:
            return InertCheck(
                inert=False,
                source=source,
                reason=f"cannot compare {label} predictions: {exc}",
                gws=sampled,
            )
        if not diff.identical:
            return InertCheck(
                inert=False,
                source=source,
                reason=(
                    f"{label} differs from control on {diff.n_beyond_tolerance} "
                    f"row(s) (max |diff| {diff.max_abs_diff})"
                ),
                n_rows=diff.n_rows,
                max_abs_diff=diff.max_abs_diff,
                gws=sampled,
            )
        n_rows = diff.n_rows
        peak = max(peak or 0.0, diff.max_abs_diff or 0.0)
    where = f"sampled GWs {list(sampled)}" if sampled else "the full window"
    return InertCheck(
        inert=True,
        source=source,
        reason=(
            f"treatment predictions identical to control on {where} "
            f"({n_rows} rows, max |diff| {peak}; tolerance xpts "
            f"{tolerance.xpts_abs:g}, probs {tolerance.prob_abs:g})"
        ),
        n_rows=n_rows,
        max_abs_diff=peak,
        gws=sampled,
    )


def walk_forward_spec(spec: ModelSpec, seasons_back: int | None) -> ModelSpec:
    """Return ``spec`` configured as ``fplt compare`` walk-forward runs it."""
    updates: dict[str, object] = {"refit": "every_gw"}
    if seasons_back is not None:
        updates["train_window"] = spec.train_window.model_copy(
            update={"seasons_back": seasons_back}
        )
    return spec.model_copy(update=updates)


def run_inert_precheck(
    data_dir: Path,
    control: ModelSpec,
    arms: Mapping[str, ModelSpec],
    *,
    season: str,
    gws: Sequence[int],
    seasons_back: int | None,
    eval_seed: int,
    tolerance: EquivalenceTolerance,
) -> InertCheck:
    """Predict ``gws`` for control and each arm and check identity.

    Each GW is one walk-forward ``produce_ledger`` call (fit at that deadline,
    horizon 1) under the shared CRN ``eval_seed``. The frames are returned by
    the content-addressed cache and never appended to the shared ledger, so a
    pre-check cannot double-count GWs in the later full compare.

    Args:
        data_dir: Local data root (``$FPLT_DATA_DIR``).
        control: Control ModelSpec.
        arms: Treatment arm label → ModelSpec.
        season: Season the GWs belong to.
        gws: GWs to predict (``sample_gws``).
        seasons_back: Training-window override (EvalSpec ``window``).
        eval_seed: Promote-eval CRN seed shared by every arm.
        tolerance: Identity tolerances.

    Returns:
        ``InertCheck`` with ``source="precheck"``.
    """

    def _produce(spec: ModelSpec) -> pl.DataFrame:
        configured = walk_forward_spec(spec, seasons_back)
        frames = [
            produce_ledger(
                data_dir,
                configured,
                season,
                mode="walk_forward",
                test_from_gw=gw,
                test_to_gw=gw,
                seasons_back=seasons_back,
                eval_seed=eval_seed,
            ).frame
            for gw in gws
        ]
        non_empty = [f for f in frames if not f.is_empty()]
        if not non_empty:
            return pl.DataFrame()
        return pl.concat(non_empty, how="vertical_relaxed")

    logger.info("inert pre-check %s gws=%s arms=%s", season, list(gws), sorted(arms))
    control_frame = _produce(control)
    arm_frames = {label: _produce(spec) for label, spec in arms.items()}
    return inert_from_frames(
        control_frame, arm_frames, tolerance, source="precheck", gws=gws
    )


__all__ = [
    "InertCheck",
    "InertSettings",
    "InertSource",
    "InertSpec",
    "inert_from_coverage",
    "inert_from_frames",
    "resolve_inert_settings",
    "run_inert_precheck",
    "sample_gws",
    "walk_forward_spec",
]
