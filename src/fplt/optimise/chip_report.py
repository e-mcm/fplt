"""Chip-arm report over the decision ledger (``fplt chip-report``).

After ``fplt decisions --chip-board`` the ledger holds one decision path per
chip arm of a model: the bare model id (chips off) and
``<model_id>::chip_<arm>``. This module turns those rows into three tables:

* arm summary: season points, difference vs a control arm, chips played;
* per-GW decomposition: each arm's net points, diff vs control and the
  cumulative diff, hit and chip, so a season gap can be traced to the weeks
  that made it (for example a Wildcard followed by a weaker squad);
* chip timing: ``chip_timing`` per arm;
* chip capture: ``chip_capture`` per arm (share of each grant's best week);
* Free Hit capture (opt-in): ``free_hit_capture`` per arm, which re-solves
  the Free Hit and so also reads forecasts, realised points and prices.

Points come from ``gw_net_points`` (the realised scorer with each week's
chip), never re-scored here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl

from fplt.backtest.decision_series import gw_net_points
from fplt.models.spec import load_model_specs
from fplt.optimise.chip_timing import chip_capture, chip_timing
from fplt.optimise.chip_windows import parse_chip_arm_model_id
from fplt.optimise.decisions import read_decisions
from fplt.optimise.free_hit_capture import free_hit_capture_from_data
from fplt.schemas.attainable import ChipCaptureSchema
from fplt.schemas.chip_report import (
    ChipArmGwSchema,
    ChipArmSummarySchema,
    ChipArmTimingSchema,
)
from fplt.scoring.chips import ChipRules
from fplt.utils.frames import require_dataframe

__all__ = [
    "ChipReport",
    "ChipReportError",
    "build_chip_report",
    "format_chip_report",
    "run_chip_report",
    "write_chip_report",
]


class ChipReportError(ValueError):
    """The decision ledger cannot support the requested chip report."""


@dataclass(frozen=True)
class ChipReport:
    """The chip-report tables (concatenated over base models)."""

    summary: pl.DataFrame
    per_gw: pl.DataFrame
    timing: pl.DataFrame
    capture: pl.DataFrame
    control: str
    free_hit: pl.DataFrame | None = None


def _arm_rows(decisions: pl.DataFrame, base_model_id: str) -> pl.DataFrame:
    """Return ``base_model_id``'s arm rows with an ``arm`` column."""
    ids = decisions["model_id"].unique().sort().to_list()
    parsed = {mid: parse_chip_arm_model_id(mid) for mid in ids}
    arms = {mid: arm or "off" for mid, (_, arm) in parsed.items()}
    mine = [mid for mid, (base, _) in parsed.items() if base == base_model_id]
    if not mine:
        raise ChipReportError(
            f"no decision rows for model {base_model_id!r} (ledger has {ids})"
        )
    labels = [arms[mid] for mid in mine]
    if len(set(labels)) != len(labels):
        raise ChipReportError(
            f"model {base_model_id!r} has two ledger ids for one arm: {mine}"
        )
    rows = decisions.filter(pl.col("model_id").is_in(mine))
    seasons = sorted(rows["season"].unique().to_list())
    if len(seasons) != 1:
        raise ChipReportError(
            f"chip report needs one season for {base_model_id!r}, got {seasons}"
        )
    return rows.with_columns(
        pl.col("model_id").replace_strict(arms, return_dtype=pl.Utf8).alias("arm")
    )


def _per_gw(rows: pl.DataFrame, base_model_id: str, control: str) -> pl.DataFrame:
    """Build ``ChipArmGwSchema`` rows from one model's arm rows."""
    weeks = rows.group_by("model_id", "arm", "season", "gw").agg(
        pl.col("hit").first(),
        pl.col("chip").filter(pl.col("chip") != "").drop_nulls().first(),
    )
    nets = pl.concat(
        [
            gw_net_points(part).with_columns(pl.lit(mid).alias("model_id"))
            for (mid,), part in rows.drop("arm").group_by("model_id")
        ]
    )
    weeks = weeks.join(nets, on=["model_id", "gw"], how="left", validate="1:1")
    if control not in weeks["arm"].to_list():
        raise ChipReportError(
            f"control arm {control!r} missing for model {base_model_id!r}; "
            f"arms present: {sorted(set(weeks['arm'].to_list()))}"
        )
    ctrl = weeks.filter(pl.col("arm") == control).select(
        "gw", pl.col("net_points").alias("control_points")
    )
    for arm in sorted(set(weeks["arm"].to_list())):
        gws = set(weeks.filter(pl.col("arm") == arm)["gw"].to_list())
        if gws != set(ctrl["gw"].to_list()):
            raise ChipReportError(
                f"arm {arm!r} of {base_model_id!r} covers gws {sorted(gws)}, "
                f"control {control!r} covers {sorted(ctrl['gw'].to_list())}"
            )
    out = (
        weeks.join(ctrl, on="gw", how="left", validate="m:1")
        .with_columns(
            pl.lit(base_model_id).alias("base_model_id"),
            (pl.col("net_points") - pl.col("control_points")).alias("diff_vs_control"),
        )
        .sort("arm", "gw")
        .with_columns(pl.col("diff_vs_control").cum_sum().over("arm").alias("cum_diff"))
    )
    return out.select(list(ChipArmGwSchema.to_schema().columns))


def _summary(per_gw: pl.DataFrame) -> pl.DataFrame:
    """Build ``ChipArmSummarySchema`` rows from ``ChipArmGwSchema`` rows."""
    label = pl.format("GW{} {}", pl.col("gw"), pl.col("chip"))
    return (
        per_gw.sort("gw")
        .group_by("model_id", "base_model_id", "season", "arm")
        .agg(
            pl.col("net_points").sum().alias("total_points"),
            pl.col("diff_vs_control").sum(),
            pl.len().alias("gameweeks"),
            label.filter(pl.col("chip").is_not_null()).str.join(", ").alias("chips"),
        )
        .sort(["total_points", "arm"], descending=[True, False])
        .select(list(ChipArmSummarySchema.to_schema().columns))
    )


def build_chip_report(
    decisions: pl.DataFrame,
    base_model_ids: list[str],
    rules: ChipRules,
    *,
    control: str = "off",
) -> ChipReport:
    """Build the chip-arm report for one season of decision-ledger rows.

    Args:
        decisions: ``DecisionSchema`` rows; each model's arms must share one
            season and the same gameweeks.
        base_model_ids: Base (chips-off) model ids to report.
        rules: ``ChipRules`` the chips were played under (for timing windows).
        control: Arm the others are compared with (default ``off``).

    Returns:
        A ``ChipReport`` whose frames match ``ChipArmSummarySchema``,
        ``ChipArmGwSchema`` and ``ChipArmTimingSchema``, plus ``capture``
        (``ChipCaptureSchema``; the ledger model id names the arm).

    Raises:
        ChipReportError: A model has no rows, mixes seasons, has two ledger
            ids for one arm, lacks the control arm, or its arms cover
            different gameweeks.
        ValueError: ``chip_timing`` rejects the chip plays.
    """
    if not base_model_ids:
        raise ChipReportError("base_model_ids must be non-empty")
    per_gw: list[pl.DataFrame] = []
    timing: list[pl.DataFrame] = []
    capture: list[pl.DataFrame] = []
    for base in base_model_ids:
        rows = _arm_rows(decisions, base)
        per_gw.append(_per_gw(rows, base, control))
        arms = rows.select("model_id", "arm").unique()
        timed = chip_timing(rows.drop("arm"), rules)
        timed = timed.join(arms, on="model_id", how="left", validate="m:1")
        timing.append(timed.select("model_id", "arm", pl.exclude("model_id", "arm")))
        capture.append(chip_capture(rows.drop("arm"), rules))
    gw_frame = require_dataframe(ChipArmGwSchema.validate(pl.concat(per_gw)))
    return ChipReport(
        summary=require_dataframe(ChipArmSummarySchema.validate(_summary(gw_frame))),
        per_gw=gw_frame,
        timing=require_dataframe(ChipArmTimingSchema.validate(pl.concat(timing))),
        capture=require_dataframe(ChipCaptureSchema.validate(pl.concat(capture))),
        control=control,
    )


def _table(header: list[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    for row in rows:
        cells = ["" if cell is None else str(cell) for cell in row]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def format_chip_report(report: ChipReport) -> str:
    """Render a ``ChipReport`` as markdown (summary, chips, per GW, timing, capture)."""
    ctrl = report.control
    lines = [f"## Arm summary (control: {ctrl})", ""]
    lines += _table(
        ["Model", "Season", "Arm", "Points", f"Diff vs {ctrl}", "GWs"],
        [
            [r["base_model_id"], r["season"], r["arm"], r["total_points"]]
            + [r["diff_vs_control"], r["gameweeks"]]
            for r in report.summary.iter_rows(named=True)
        ],
    )
    chips = report.per_gw.filter(pl.col("chip").is_not_null()).sort("arm", "gw")
    lines += ["", "## Chip weeks", ""]
    lines += _table(
        ["Model", "Season", "GW", "Arm", "Chip"],
        chips.select("base_model_id", "season", "gw", "arm", "chip").rows(),
    )
    lines += ["", f"## Per-GW decomposition vs {ctrl}", ""]
    lines += _table(
        ["Model", "GW", "Arm", "Net", ctrl, "Diff", "Cum diff", "Hit", "Chip"],
        report.per_gw.filter(pl.col("arm") != ctrl)
        .sort("base_model_id", "gw", "arm")
        .select(
            "base_model_id",
            "gw",
            "arm",
            "net_points",
            "control_points",
            "diff_vs_control",
            "cum_diff",
            "hit",
            "chip",
        )
        .rows(),
    )
    lines += ["", "## Chip timing", ""]
    lines += _table(
        ["Model id", "Arm", "Chip", "Window", "Played", "Gain", "Best GW", "Best gain"]
        + ["Median", "Regret"],
        report.timing.sort("model_id", "chip", "window")
        .select(
            "model_id",
            "arm",
            "chip",
            "window",
            "played_gw",
            "gain_at_played",
            "best_gw",
            "best_gain",
            "median_gain",
            "regret_vs_best",
        )
        .rows(),
    )
    lines += ["", "## Chip capture (gain when played / best gain in window)", ""]
    lines += _table(
        ["Model id", "Chip", "Window", "Held", "Played", "Gain", "Best GW"]
        + ["Best gain", "Capture"],
        [
            [*row[:-1], None if row[-1] is None else f"{row[-1]:.2f}"]
            for row in report.capture.sort("model_id", "chip", "window")
            .select(
                "model_id",
                "chip",
                "window",
                "held",
                "played_gw",
                "gain_at_played",
                "best_gw",
                "best_gain",
                "capture",
            )
            .rows()
        ],
    )
    if report.free_hit is not None:
        lines += ["", "## Free Hit capture (re-solved; gain when played / best)", ""]
        lines += _table(
            ["Model id", "Window", "Held", "Played", "Gain", "Best GW", "Best gain"]
            + ["Capture", "Actual gain"],
            [
                [*row[:7], None if row[7] is None else f"{row[7]:.2f}", row[8]]
                for row in report.free_hit.sort("model_id", "window")
                .select(
                    "model_id",
                    "window",
                    "held",
                    "played_gw",
                    "gain_at_played",
                    "best_gw",
                    "best_gain",
                    "capture",
                    "actual_gain_at_played",
                )
                .rows()
            ],
        )
    return "\n".join(lines)


def run_chip_report(
    data_dir: Path,
    models: list[str],
    season: str,
    *,
    chip_rules_season: str | None = None,
    control: str = "off",
    free_hit_capture: bool = False,
) -> ChipReport:
    """Read ``ledger/decisions`` under ``data_dir`` and build the chip report.

    Args:
        data_dir: Root with ``ledger/decisions/part.parquet``.
        models: YAML model names (resolved to ``ModelSpec.model_id``) or base
            ledger model ids.
        season: Season to report.
        chip_rules_season: ``ChipRules`` year (default ``season``).
        control: Control arm (default ``off``).
        free_hit_capture: Also build ``ChipReport.free_hit``
            (``free_hit_capture_from_data``; default off).

    Returns:
        The ``ChipReport`` from ``build_chip_report``.

    Raises:
        ChipReportError: No ledger rows for ``season``, or see
            ``build_chip_report``.
        FreeHitCaptureError: ``free_hit_capture`` and an eligible week lacks
            forecasts, realised points or prices.
    """
    rows = read_decisions(data_dir).filter(pl.col("season") == season)
    if rows.is_empty():
        raise ChipReportError(f"no decision rows for season {season} in {data_dir}")
    specs = load_model_specs()
    bases = [specs[m].model_id if m in specs else m for m in models]
    rules = ChipRules.for_season(chip_rules_season or season)
    report = build_chip_report(rows, bases, rules, control=control)
    if not free_hit_capture:
        return report
    arms = pl.concat([_arm_rows(rows, base).drop("arm") for base in bases])
    free_hit = free_hit_capture_from_data(data_dir, arms, rules, season=season)
    return replace(report, free_hit=free_hit)


def write_chip_report(report: ChipReport, out_dir: Path) -> Path:
    """Write the tables as parquet plus ``chip_report.md``; return the md.

    ``free_hit_capture.parquet`` is written only when the report has one.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    report.summary.write_parquet(out_dir / "chip_summary.parquet")
    report.per_gw.write_parquet(out_dir / "chip_per_gw.parquet")
    report.timing.write_parquet(out_dir / "chip_timing.parquet")
    report.capture.write_parquet(out_dir / "chip_capture.parquet")
    if report.free_hit is not None:
        report.free_hit.write_parquet(out_dir / "free_hit_capture.parquet")
    path = out_dir / "chip_report.md"
    path.write_text(format_chip_report(report) + "\n", encoding="utf-8")
    return path
