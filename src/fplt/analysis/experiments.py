"""Experiments page shaping: results catalog and detail panels (#450).

Pure helpers — callers load manifests / results through ``DashboardStore``
and pass them in. No Streamlit / network.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import polars as pl

from fplt.schemas.manifests import ExperimentManifest, ExperimentVerdict
from fplt.schemas.timing import TimingRecord
from fplt.schemas.ui_experiments import (
    EXPERIMENT_ARMS_COLUMNS,
    EXPERIMENT_CUMULATIVE_CI_COLUMNS,
    EXPERIMENT_STAGE1_COLUMNS,
    EXPERIMENTS_CATALOG_COLUMNS,
    ExperimentArmsSchema,
    ExperimentCumulativeCiSchema,
    ExperimentsCatalogSchema,
    ExperimentStage1Schema,
)
from fplt.store.experiments import FoldedStatus
from fplt.utils.frames import require_dataframe


@dataclass(frozen=True)
class ExperimentSnapshot:
    """One experiment's manifest plus optional on-disk results for the UI."""

    manifest: ExperimentManifest
    status: FoldedStatus
    arm_metrics: pl.DataFrame
    screen: pl.DataFrame
    paired: pl.DataFrame
    per_unit: pl.DataFrame
    verdict: ExperimentVerdict | None
    report_md: str | None
    timing: TimingRecord | None
    gap: str | None = None


def experiments_catalog_frame(
    snapshots: Sequence[ExperimentSnapshot],
) -> pl.DataFrame:
    """Build the filterable results-list table (``ExperimentsCatalogSchema``).

    Args:
        snapshots: Loaded experiments (any status).

    Returns:
        One row per experiment, newest ``submitted_at`` first.
    """
    if not snapshots:
        return pl.DataFrame(schema=EXPERIMENTS_CATALOG_COLUMNS)
    rows: list[dict[str, Any]] = []
    for snap in snapshots:
        effect, ci_lo, ci_hi = _headline_effect(snap)
        rows.append(
            {
                "experiment_id": snap.manifest.experiment_id,
                "hypothesis": snap.manifest.question,
                "gap": snap.gap,
                "verdict": None if snap.verdict is None else snap.verdict.overall,
                "effect": effect,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "stop_stage": _stop_stage(snap.screen),
                "cost_s": None if snap.timing is None else float(snap.timing.total_s),
                "submitted_at": snap.manifest.submitted_at,
                "component": _component_label(snap),
                "gw": _primary_gw(snap.manifest),
                "status": snap.status.status,
            }
        )
    frame = pl.DataFrame(rows, schema=EXPERIMENTS_CATALOG_COLUMNS)
    return require_dataframe(
        ExperimentsCatalogSchema.validate(frame.sort("submitted_at", descending=True))
    )


def filter_experiments_catalog(
    catalog: pl.DataFrame,
    *,
    verdict: str | None = None,
    component: str | None = None,
    gw: int | None = None,
) -> pl.DataFrame:
    """Apply optional list filters (verdict / component / GW).

    Args:
        catalog: ``ExperimentsCatalogSchema`` rows.
        verdict: Exact ``verdict`` match when set.
        component: Exact ``component`` match when set.
        gw: Exact ``gw`` match when set.

    Returns:
        Filtered catalog (same schema).
    """
    frame = catalog
    if verdict is not None:
        frame = frame.filter(pl.col("verdict") == verdict)
    if component is not None:
        frame = frame.filter(pl.col("component") == component)
    if gw is not None:
        frame = frame.filter(pl.col("gw") == gw)
    return require_dataframe(ExperimentsCatalogSchema.validate(frame))


def arms_diff_frame(manifest: ExperimentManifest) -> pl.DataFrame:
    """Resolved arm identity table for the detail panel.

    Args:
        manifest: Submitted experiment manifest.

    Returns:
        ``ExperimentArmsSchema`` rows.
    """
    rows = [
        {
            "arm": arm.arm,
            "role": arm.role,
            "spec_label": arm.spec_label,
            "spec_hash": arm.spec_hash,
        }
        for arm in manifest.arms
    ]
    frame = pl.DataFrame(rows, schema=EXPERIMENT_ARMS_COLUMNS)
    return require_dataframe(ExperimentArmsSchema.validate(frame))


def stage1_detail_frame(
    arm_metrics: pl.DataFrame, screen: pl.DataFrame
) -> pl.DataFrame:
    """Join stage-1 metrics with screen q-values / stop fields.

    Args:
        arm_metrics: ``ArmMetricsSchema`` rows (any stages).
        screen: ``TwoStageScreenSchema`` rows (possibly empty).

    Returns:
        ``ExperimentStage1Schema`` rows, empty when no stage-1 metrics.
    """
    if arm_metrics.is_empty():
        return pl.DataFrame(schema=EXPERIMENT_STAGE1_COLUMNS)
    stage1 = arm_metrics.filter(
        pl.col("stage").is_in(["components", "component", "forecast", "prediction"])
    )
    if stage1.is_empty():
        stage1 = arm_metrics
    cols = ["arm", "window", "metric", "value", "se", "n", "stage"]
    base = stage1.select(cols)
    if screen.is_empty():
        joined = base.with_columns(
            pl.lit(None).cast(pl.Float64).alias("stage1_q"),
            pl.lit(None).cast(pl.Boolean).alias("stage1_pass"),
            pl.lit(None).cast(pl.Utf8).alias("stop_stage"),
            pl.lit(None).cast(pl.Utf8).alias("stop_reason"),
        )
    else:
        joined = base.join(
            screen.select(
                "arm", "stage1_q", "stage1_pass", "stop_stage", "stop_reason"
            ),
            on="arm",
            how="left",
            validate="m:1",
        )
    return require_dataframe(
        ExperimentStage1Schema.validate(joined.select(list(EXPERIMENT_STAGE1_COLUMNS)))
    )


def holdout_paired_frame(paired: pl.DataFrame) -> pl.DataFrame:
    """Return paired rows whose window name mentions holdout (else empty).

    Args:
        paired: ``PairedMetricsSchema`` rows.

    Returns:
        Holdout subset, or empty with the same columns.
    """
    if paired.is_empty():
        return paired
    return paired.filter(pl.col("window").str.to_lowercase().str.contains("holdout"))


def cumulative_ci_frame(per_unit: pl.DataFrame) -> pl.DataFrame:
    """Cumulative per-GW paired diffs for the CI ribbon plot.

    Args:
        per_unit: ``PerUnitDiffSchema`` rows.

    Returns:
        ``ExperimentCumulativeCiSchema``: one series per treatment × metric ×
        season, cumulated over that season's gameweeks.

    Raises:
        pandera.errors.SchemaError: ``per_unit`` holds two rows for one
            treatment, metric, season and gameweek (for example per-player
            rows, or two control arms), which one series cannot plot.
    """
    if per_unit.is_empty():
        return pl.DataFrame(schema=EXPERIMENT_CUMULATIVE_CI_COLUMNS)
    ordered = per_unit.sort(["treatment_arm", "metric", "unit_season", "unit_gw"])
    with_cum = ordered.with_columns(
        pl.col("diff")
        .cum_sum()
        .over(["treatment_arm", "metric", "unit_season"])
        .alias("cum_diff")
    )
    # Per-unit tables do not carry CIs; ribbon columns stay null until paired
    # interval estimates are attached upstream.
    framed = with_cum.select(
        pl.col("unit_season"),
        pl.col("unit_gw"),
        pl.col("cum_diff"),
        pl.lit(None).cast(pl.Float64).alias("ci_lo"),
        pl.lit(None).cast(pl.Float64).alias("ci_hi"),
        pl.col("treatment_arm"),
        pl.col("metric"),
    )
    return require_dataframe(ExperimentCumulativeCiSchema.validate(framed))


def timing_phases_frame(timing: TimingRecord | None) -> pl.DataFrame:
    """Top-level timing phases for the stacked-bar renderer.

    Args:
        timing: Parsed ``logs/timing.json``, or ``None``.

    Returns:
        Columns ``phase``, ``seconds`` (empty when missing).
    """
    if timing is None or not timing.phases:
        return pl.DataFrame(schema={"phase": pl.Utf8(), "seconds": pl.Float64()})
    rows = [
        {"phase": name, "seconds": float(seconds)}
        for name, seconds in sorted(timing.phases.items())
        if "/" not in name
    ]
    if not rows:
        return pl.DataFrame(schema={"phase": pl.Utf8(), "seconds": pl.Float64()})
    return pl.DataFrame(rows)


def _headline_effect(
    snap: ExperimentSnapshot,
) -> tuple[float | None, float | None, float | None]:
    """Prefer stage-2 screen effect + paired CI; else stage-1 effect."""
    screen = snap.screen
    if not screen.is_empty():
        treatments = screen.filter(pl.col("arm") != "control")
        if treatments.is_empty():
            treatments = screen
        # Prefer an arm that reached stage 2.
        stage2 = treatments.filter(pl.col("stage2_selected"))
        pick = stage2 if not stage2.is_empty() else treatments
        row = pick.row(0, named=True)
        effect = row.get("stage2_effect")
        if effect is None:
            effect = row.get("stage1_effect")
        ci_lo: float | None = None
        ci_hi: float | None = None
        arm = str(row["arm"])
        if not snap.paired.is_empty():
            paired = snap.paired.filter(pl.col("treatment_arm") == arm)
            if not paired.is_empty():
                prow = paired.row(0, named=True)
                ci_lo = prow.get("ci_lo")
                ci_hi = prow.get("ci_hi")
                if effect is None:
                    effect = prow.get("diff")
        return (
            None if effect is None else float(effect),
            None if ci_lo is None else float(ci_lo),
            None if ci_hi is None else float(ci_hi),
        )
    if not snap.paired.is_empty():
        prow = snap.paired.row(0, named=True)
        return (
            float(prow["diff"]),
            None if prow.get("ci_lo") is None else float(prow["ci_lo"]),
            None if prow.get("ci_hi") is None else float(prow["ci_hi"]),
        )
    return None, None, None


def _stop_stage(screen: pl.DataFrame) -> str | None:
    if screen.is_empty():
        return None
    treatments = screen.filter(pl.col("stop_stage") != "control")
    pick = treatments if not treatments.is_empty() else screen
    return str(pick["stop_stage"][0])


def _component_label(snap: ExperimentSnapshot) -> str | None:
    if not snap.arm_metrics.is_empty():
        stages = [
            str(s)
            for s in snap.arm_metrics["stage"].unique().to_list()
            if s and str(s) != "decision"
        ]
        if stages:
            return sorted(stages)[0]
    if snap.manifest.eval_spec:
        return snap.manifest.eval_spec
    labels = [arm.spec_label for arm in snap.manifest.arms if arm.role != "control"]
    return labels[0] if labels else None


def _primary_gw(manifest: ExperimentManifest) -> int | None:
    if manifest.as_of:
        return int(manifest.as_of[0].gw)
    # Manifest always has ≥1 window; fall back when as_of was omitted.
    return int(manifest.windows[0].from_gw)


def headline_effect(
    snap: ExperimentSnapshot,
) -> tuple[float | None, float | None, float | None]:
    """Public wrapper for the catalog headline Δ ± CI triple."""
    return _headline_effect(snap)


def format_effect_ci(
    effect: float | None, ci_lo: float | None, ci_hi: float | None
) -> str:
    """Format headline effect ± CI for badges / captions."""
    if effect is None:
        return "—"
    if ci_lo is None or ci_hi is None:
        return f"{effect:+.3f}"
    return f"{effect:+.3f} [{ci_lo:+.3f}, {ci_hi:+.3f}]"


def format_submitted_date(when: datetime) -> str:
    """UTC calendar date for the results list."""
    return when.astimezone().strftime("%Y-%m-%d")


__all__ = [
    "ExperimentSnapshot",
    "arms_diff_frame",
    "cumulative_ci_frame",
    "experiments_catalog_frame",
    "filter_experiments_catalog",
    "format_effect_ci",
    "format_submitted_date",
    "headline_effect",
    "holdout_paired_frame",
    "stage1_detail_frame",
    "timing_phases_frame",
]
