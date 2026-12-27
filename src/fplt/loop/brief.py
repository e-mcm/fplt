"""Deterministic weekly brief: ranked gaps with evidence (#441 / loop §2).

Reads season-to-date post-GW analysis tables, ranks gaps by approximate
expected value (oracle share × effect size), breaks ties by CI width
(narrower first), and writes ``brief.json`` + ``brief.md``.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from fplt.analysis.last_week import post_gw_catalog, selection_from_catalog
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.schemas.loop_brief import (
    BRIEF_SCHEMA_VERSION,
    BriefGap,
    GapEvidence,
    LoopBrief,
)
from fplt.schemas.manifests import RunManifest
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)

_PIT_TARGETS: dict[str, float] = {
    "pit_coverage_50": 0.5,
    "pit_coverage_80": 0.8,
    "pit_coverage_90": 0.9,
}
_MZ_TARGETS: dict[str, float] = {
    "mz_intercept": 0.0,
    "mz_slope": 1.0,
}
_CALIBRATION_METRICS: frozenset[str] = frozenset({*_PIT_TARGETS, *_MZ_TARGETS})
_ORACLE_COMPONENTS = ("minutes", "scoreline", "involvement", "other")
# Primary line's weekly decision scores (``WeeklyDecisionScoreSchema``).
WEEKLY_DECISIONS_FILE = "weekly_decisions.parquet"
# Miss reasons that point at the minutes component.
_MINUTES_REASONS = frozenset({"benched", "injury", "subbed_early", "minutes_undercall"})


def build_brief(
    *,
    season: str,
    gw: int,
    config: LoopConfig | None = None,
    run_id: str | None = None,
    error_attribution: pl.DataFrame | None = None,
    signal_screen: pl.DataFrame | None = None,
    forecast_score_agg: pl.DataFrame | None = None,
    biggest_misses: pl.DataFrame | None = None,
    line_comparison: pl.DataFrame | None = None,
    line_forecast_score_agg: pl.DataFrame | None = None,
    line_point_score_agg: pl.DataFrame | None = None,
    weekly_decisions: pl.DataFrame | None = None,
    prior_attempts: Mapping[str, Sequence[str]] | None = None,
) -> LoopBrief:
    """Rank season-to-date gaps into a validated ``LoopBrief``.

    Args:
        season: Season key (e.g. ``2025-26``).
        gw: Gameweek of the analysis run (context only; ranking is STD).
        config: Loop thresholds; defaults to ``configs/loop.yaml``.
        run_id: Optional analysis run id recorded on the brief.
        error_attribution: ``ErrorAttributionSchema`` (oracle-gain shares).
        signal_screen: ``SignalScreenSchema`` (q-filtered signals).
        forecast_score_agg: ``ForecastScoreAggSchema`` (calibration / bias).
        biggest_misses: ``PostGwBiggestMissSchema`` (predictable clusters).
        line_comparison: ``LineComparisonSchema`` (shadow-line gaps).
        line_forecast_score_agg: ``ForecastScoreAggSchema`` sibling table of
            candidates with their own predict run (#496); ranked as
            ``line_gap`` rows labelled by ``model_id``.
        line_point_score_agg: ``ForecastPointAggSchema`` (shadow / PMF-less
            lines, #496); per-GW ``mean_bias`` gives a CI across GWs.
        weekly_decisions: ``WeeklyDecisionScoreSchema`` rows of the primary
            line; hindsight regret per GW gives ``planner_losses``.
        prior_attempts: Optional ``gap_id → idea_id`` register hits.

    Returns:
        Ranked ``LoopBrief`` (empty ``gaps`` when every input is empty).
    """
    cfg = config if config is not None else load_loop_config()
    shares = _oracle_shares(error_attribution, metric=cfg.oracle_share_metric)
    attempts = prior_attempts or {}
    candidates: list[BriefGap] = []
    candidates.extend(
        _component_share_gaps(
            error_attribution, shares=shares, metric=cfg.oracle_share_metric
        )
    )
    candidates.extend(
        _signal_gaps(signal_screen, shares=shares, q_max=cfg.signal_q_max)
    )
    candidates.extend(_calibration_gaps(forecast_score_agg, shares=shares))
    candidates.extend(_selection_bias_gaps(forecast_score_agg, shares=shares))
    candidates.extend(_miss_cluster_gaps(biggest_misses, shares=shares))
    candidates.extend(_line_gap_rows(line_comparison, shares=shares, through_gw=gw))
    candidates.extend(
        _line_forecast_gaps(
            line_forecast_score_agg, shares=shares, season=season, through_gw=gw
        )
    )
    candidates.extend(
        _line_point_bias_gaps(
            line_point_score_agg, shares=shares, season=season, through_gw=gw
        )
    )

    losses = _planner_losses(weekly_decisions, season=season, through_gw=gw)
    for entries in (candidates, losses):
        for i, gap in enumerate(entries):
            prior = list(attempts.get(gap.gap_id, ()))
            if prior != gap.prior_attempts:
                entries[i] = gap.model_copy(update={"prior_attempts": prior})

    return LoopBrief(
        schema_version=BRIEF_SCHEMA_VERSION,
        season=season,
        gw=gw,
        run_id=run_id,
        gaps=_rank_gaps(candidates, top_n=cfg.top_n),
        planner_losses=_rank_gaps(losses, top_n=cfg.top_n),
    )


def format_brief_md(brief: LoopBrief) -> str:
    """Render ``brief.md`` from a ``LoopBrief`` (deterministic)."""
    lines = [
        f"# Weekly brief — {brief.season} GW{brief.gw}",
        "",
        "Season-to-date gaps ranked by approx EV "
        "(oracle share × effect size); ties by CI width.",
        "",
    ]
    if not brief.gaps:
        lines.append("_No gaps with evidence and a CI._")
    else:
        lines.extend(
            [
                (
                    "| rank | gap_id | kind | component | approx_ev | "
                    "effect | share | CI | n |"
                ),
                "|---:|---|---|---|---:|---:|---:|---|---:|",
            ]
        )
    for gap in brief.gaps:
        ev = gap.evidence
        ci = f"[{ev.ci_lo:.4g}, {ev.ci_hi:.4g}]"
        lines.append(
            f"| {gap.rank} | `{gap.gap_id}` | {gap.kind} | {gap.component} | "
            f"{gap.approx_ev:.4g} | {gap.effect_size:.4g} | "
            f"{gap.oracle_share:.4g} | {ci} | {ev.n} |"
        )
    lines.append("")
    if brief.planner_losses:
        lines.extend(_planner_losses_md(brief.planner_losses))
    return "\n".join(lines)


def _planner_losses_md(losses: Sequence[BriefGap]) -> list[str]:
    lines = [
        "## Planner losses (hindsight)",
        "",
        "Points per GW the primary line's own squad left behind, season to date. "
        "Hindsight includes luck, so these are an upper bound and are not ranked "
        "against the gaps above.",
        "",
        "| gap_id | points lost per GW | CI | GWs |",
        "|---|---:|---|---:|",
    ]
    for loss in losses:
        ev = loss.evidence
        lines.append(
            f"| `{loss.gap_id}` | {ev.statistic:.4g} | "
            f"[{ev.ci_lo:.4g}, {ev.ci_hi:.4g}] | {ev.n} |"
        )
    lines.append("")
    return lines


def write_brief(
    dest: Path,
    brief: LoopBrief,
    *,
    writer: Any | None = None,
) -> tuple[Path, Path]:
    """Write ``brief.json`` and ``brief.md`` once under ``dest`` or via ``writer``.

    Args:
        dest: Analysis run directory (used when ``writer`` is ``None``).
        brief: Validated brief document.
        writer: Optional ``RunWriter`` with ``write_json`` / ``write_text``.

    Returns:
        Paths of the JSON and markdown artifacts.

    Raises:
        FileExistsError: Either artifact already exists (write-once).
    """
    payload = brief.model_dump(mode="json")
    md = format_brief_md(brief)
    if writer is not None:
        json_path = writer.write_json("brief.json", payload)
        md_path = writer.write_text("brief.md", md)
        return json_path, md_path
    json_path = dest / "brief.json"
    md_path = dest / "brief.md"
    if json_path.exists() or md_path.exists():
        raise FileExistsError(
            f"brief already present under {dest} "
            f"(json={json_path.exists()}, md={md_path.exists()})"
        )
    json_path.write_text(
        json.dumps(payload, sort_keys=True, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    md_path.write_text(md, encoding="utf-8")
    return json_path, md_path


def run_loop_brief(
    data_dir: Path,
    *,
    season: str,
    gw: int,
    config: LoopConfig | None = None,
    manifests: Sequence[RunManifest] | None = None,
) -> LoopBrief:
    """Load a post_gw run's tables, build the brief, and write artifacts.

    Args:
        data_dir: Local ``$FPLT_DATA_DIR``.
        season: Season key.
        gw: Gameweek.
        config: Optional loop config override.
        manifests: Optional pre-loaded manifests (tests).

    Returns:
        The written ``LoopBrief``.

    Raises:
        FileNotFoundError: No succeeded ``purpose=post_gw`` run for the GW.
        FileExistsError: ``brief.json`` / ``brief.md`` already present.
    """
    cfg = config if config is not None else load_loop_config()
    if manifests is not None:
        scanned = list(manifests)
    else:
        scanned = _scan_post_gw_manifests(data_dir)
    catalog = post_gw_catalog(scanned)
    selection = selection_from_catalog(catalog, season=season, gw=gw)
    if selection is None:
        raise FileNotFoundError(
            f"no post_gw analysis run for {season} GW{gw} under {data_dir}"
        )
    root = run_dir(data_dir, selection.run_id)
    brief = build_brief(
        season=season,
        gw=gw,
        config=cfg,
        run_id=selection.run_id,
        error_attribution=_read_parquet(root / "error_attribution.parquet"),
        signal_screen=_read_parquet(root / "signal_screen.parquet"),
        forecast_score_agg=_read_parquet(root / "forecast_score_agg.parquet"),
        biggest_misses=_read_parquet(root / "biggest_misses.parquet"),
        line_comparison=_read_parquet(root / "line_comparison.parquet"),
        line_forecast_score_agg=_read_parquet(root / "line_forecast_score_agg.parquet"),
        line_point_score_agg=_read_parquet(root / "line_point_score_agg.parquet"),
        weekly_decisions=_read_parquet(root / WEEKLY_DECISIONS_FILE),
    )
    write_brief(root, brief)
    logger.info(
        "loop brief: %s GW%s run=%s gaps=%d",
        season,
        gw,
        selection.run_id,
        len(brief.gaps),
    )
    return brief


def _read_parquet(path: Path) -> pl.DataFrame | None:
    if not path.is_file():
        return None
    return pl.read_parquet(path)


def _scan_post_gw_manifests(data_dir: Path) -> list[RunManifest]:
    """Load succeeded run manifests under ``data_dir/runs/``."""
    from fplt.store.push import load_run_manifest

    root = data_dir / "runs"
    if not root.is_dir():
        return []
    out: list[RunManifest] = []
    for path in sorted(root.glob("run=*"), reverse=True):
        if not path.is_dir() or not (path / "_SUCCESS").is_file():
            continue
        run_id = path.name.removeprefix("run=")
        try:
            out.append(load_run_manifest(data_dir, run_id))
        except (FileNotFoundError, ValueError) as exc:
            logger.debug("skip run %s: %s", run_id, exc)
    return out


def _oracle_shares(
    attribution: pl.DataFrame | None, *, metric: str
) -> dict[str, float]:
    """Component shares from season-to-date oracle gains (sum to 1 when present)."""
    equal = {c: 1.0 / len(_ORACLE_COMPONENTS) for c in _ORACLE_COMPONENTS}
    if attribution is None or attribution.is_empty():
        return equal
    part = attribution.filter(
        (pl.col("metric") == metric)
        & pl.col("gw").is_null()
        & pl.col("component").is_in(list(_ORACLE_COMPONENTS))
    )
    if part.is_empty():
        return equal
    totals = (
        part.group_by("component")
        .agg(pl.col("gain").sum().alias("gain"))
        .with_columns(pl.col("gain").clip(lower_bound=0.0))
    )
    total = float(totals["gain"].sum())
    if not math.isfinite(total) or total <= 0.0:
        return equal
    out = dict(equal)
    for row in totals.iter_rows(named=True):
        out[str(row["component"])] = float(row["gain"]) / total
    return out


def _share_for(shares: Mapping[str, float], component: str) -> float:
    if component in shares:
        return float(shares[component])
    return 1.0


def _rank_gaps(gaps: Sequence[BriefGap], *, top_n: int) -> list[BriefGap]:
    ordered = sorted(
        gaps,
        key=lambda g: (-g.approx_ev, g.ci_width, g.gap_id),
    )
    ranked: list[BriefGap] = []
    for i, gap in enumerate(ordered[:top_n], start=1):
        ranked.append(gap.model_copy(update={"rank": i}))
    return ranked


def _make_gap(
    *,
    gap_id: str,
    kind: str,
    component: str,
    statistic: float,
    ci_lo: float,
    ci_hi: float,
    n: int,
    table: str,
    row_keys: dict[str, Any],
    oracle_share: float,
    effect_size: float,
    q_value: float | None = None,
) -> BriefGap | None:
    if not math.isfinite(ci_lo) or not math.isfinite(ci_hi):
        return None
    if not math.isfinite(effect_size) or effect_size < 0.0:
        return None
    share = max(0.0, float(oracle_share))
    effect = float(effect_size)
    return BriefGap(
        gap_id=gap_id,
        kind=kind,  # type: ignore[arg-type]
        component=component,  # type: ignore[arg-type]
        evidence=GapEvidence(
            statistic=float(statistic),
            ci_lo=float(ci_lo),
            ci_hi=float(ci_hi),
            n=int(n),
            q_value=q_value,
            table=table,
            row_keys=row_keys,
        ),
        season_to_date=True,
        prior_attempts=[],
        approx_ev=share * effect,
        oracle_share=share,
        effect_size=effect,
        ci_width=abs(float(ci_hi) - float(ci_lo)),
        rank=1,
    )


def _component_share_gaps(
    attribution: pl.DataFrame | None,
    *,
    shares: Mapping[str, float],
    metric: str,
) -> list[BriefGap]:
    if attribution is None or attribution.is_empty():
        return []
    part = attribution.filter((pl.col("metric") == metric) & pl.col("gw").is_null())
    out: list[BriefGap] = []
    for row in part.iter_rows(named=True):
        ci_lo, ci_hi = row["ci_lo"], row["ci_hi"]
        if ci_lo is None or ci_hi is None:
            continue
        component = str(row["component"])
        position = str(row["position"])
        band = str(row["price_band"])
        gain = float(row["gain"])
        if gain <= 0.0:
            # The oracle swap scored no better: nothing to win back here.
            continue
        gap = _make_gap(
            gap_id=f"{component}.component_share.{position}.{band}",
            kind="component_share",
            component=component,
            statistic=gain,
            ci_lo=float(ci_lo),
            ci_hi=float(ci_hi),
            n=int(row["n"]),
            table="error_attribution",
            row_keys={
                "component": component,
                "position": position,
                "price_band": band,
                "metric": metric,
            },
            oracle_share=_share_for(shares, component),
            effect_size=gain,
        )
        if gap is not None:
            out.append(gap)
    return out


def _signal_gaps(
    screen: pl.DataFrame | None,
    *,
    shares: Mapping[str, float],
    q_max: float,
) -> list[BriefGap]:
    if screen is None or screen.is_empty():
        return []
    part = screen.filter(
        (pl.col("q_value").is_not_null())
        & (pl.col("q_value") <= q_max)
        & pl.col("ci_low").is_not_null()
        & pl.col("ci_high").is_not_null()
        & pl.col("effect_size").is_not_null()
    )
    out: list[BriefGap] = []
    for row in part.iter_rows(named=True):
        component = str(row["component"])
        if component not in _ORACLE_COMPONENTS:
            component = "minutes"
        covariate = str(row["covariate"])
        effect = abs(float(row["effect_size"]))
        gap = _make_gap(
            gap_id=f"{component}.signal.{covariate}",
            kind="signal",
            component=component,
            statistic=float(row["effect_size"]),
            ci_lo=float(row["ci_low"]),
            ci_hi=float(row["ci_high"]),
            n=int(row["n"]),
            table="signal_screen",
            row_keys={"covariate": covariate, "component": str(row["component"])},
            oracle_share=_share_for(shares, component),
            effect_size=effect,
            q_value=float(row["q_value"]),
        )
        if gap is not None:
            out.append(gap)
    return out


def _ci_excludes(ci_lo: float, ci_hi: float, target: float) -> bool:
    return target < ci_lo or target > ci_hi


def _calibration_gaps(
    agg: pl.DataFrame | None, *, shares: Mapping[str, float]
) -> list[BriefGap]:
    if agg is None or agg.is_empty():
        return []
    part = agg.filter(
        pl.col("gw").is_null()
        & pl.col("metric").is_in(list(_CALIBRATION_METRICS))
        & pl.col("ci_lo").is_not_null()
        & pl.col("ci_hi").is_not_null()
    )
    out: list[BriefGap] = []
    targets = {**_PIT_TARGETS, **_MZ_TARGETS}
    for row in part.iter_rows(named=True):
        metric = str(row["metric"])
        target = targets[metric]
        ci_lo, ci_hi = float(row["ci_lo"]), float(row["ci_hi"])
        if not _ci_excludes(ci_lo, ci_hi, target):
            continue
        slice_name = str(row["slice"])
        value = float(row["value"])
        # Calibration is forecast-wide; use mean oracle share as weight.
        mean_share = float(np.mean(list(shares.values()))) if shares else 1.0
        gap = _make_gap(
            gap_id=f"forecast.calibration.{metric}.{slice_name}",
            kind="calibration",
            component="minutes",
            statistic=value,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(row["n"]),
            table="forecast_score_agg",
            row_keys={"metric": metric, "slice": slice_name, "target": target},
            oracle_share=mean_share,
            effect_size=abs(value - target),
        )
        if gap is not None:
            out.append(gap)
    return out


def _selection_bias_gaps(
    agg: pl.DataFrame | None, *, shares: Mapping[str, float]
) -> list[BriefGap]:
    del shares  # planner-side; share weight is 1.0
    if agg is None or agg.is_empty():
        return []
    part = agg.filter(
        pl.col("gw").is_null()
        & (pl.col("metric") == "selection_bias")
        & pl.col("ci_lo").is_not_null()
        & pl.col("ci_hi").is_not_null()
    )
    out: list[BriefGap] = []
    for row in part.iter_rows(named=True):
        ci_lo, ci_hi = float(row["ci_lo"]), float(row["ci_hi"])
        if not _ci_excludes(ci_lo, ci_hi, 0.0):
            continue
        slice_name = str(row["slice"])
        value = float(row["value"])
        gap = _make_gap(
            gap_id=f"planner.selection_bias.{slice_name}",
            kind="selection_bias",
            component="planner",
            statistic=value,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(row["n"]),
            table="forecast_score_agg",
            row_keys={"metric": "selection_bias", "slice": slice_name},
            oracle_share=1.0,
            effect_size=abs(value),
        )
        if gap is not None:
            out.append(gap)
    return out


def _miss_cluster_gaps(
    misses: pl.DataFrame | None, *, shares: Mapping[str, float]
) -> list[BriefGap]:
    if misses is None or misses.is_empty():
        return []
    part = misses.filter(pl.col("predictable_at_T90"))
    if part.is_empty():
        return []
    out: list[BriefGap] = []
    for keys, group in part.group_by("reason"):
        reason_s = str(keys[0])
        errors = group["abs_error"].to_numpy().astype(np.float64)
        if errors.size < 2:
            continue
        mean = float(np.mean(errors))
        # Normal approx CI so every cluster carries interval evidence.
        se = float(np.std(errors, ddof=1) / math.sqrt(errors.size))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        component = "minutes" if reason_s in _MINUTES_REASONS else "other"
        gap = _make_gap(
            gap_id=f"{component}.predictable_misses.{reason_s}",
            kind="predictable_misses",
            component=component,
            statistic=mean,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(errors.size),
            table="biggest_misses",
            row_keys={"reason": reason_s, "predictable_at_T90": True},
            oracle_share=_share_for(shares, component),
            effect_size=mean,
        )
        if gap is not None:
            out.append(gap)
    return out


def _line_gap_rows(
    comparison: pl.DataFrame | None,
    *,
    shares: Mapping[str, float],
    through_gw: int,
) -> list[BriefGap]:
    """Decision lines whose season-to-date lead over the primary is clear.

    ``cumulative_diff`` is line minus primary, so only an interval entirely
    above zero is a planner gap; below zero the primary is the better line.
    """
    del shares
    if comparison is None or comparison.is_empty():
        return []
    # Season-to-date = cumulative row at the analysis GW (latest available ≤ gw).
    part = comparison.filter(
        (pl.col("gw") <= through_gw)
        & pl.col("ci_lo").is_not_null()
        & pl.col("ci_hi").is_not_null()
    )
    if part.is_empty():
        return []
    latest = part.sort("gw").group_by(["line", "chip_adjusted"]).agg(pl.all().last())
    out: list[BriefGap] = []
    for row in latest.iter_rows(named=True):
        ci_lo, ci_hi = float(row["ci_lo"]), float(row["ci_hi"])
        value = float(row["cumulative_diff"])
        if ci_lo <= 0.0 or value <= 0.0:
            continue
        line = str(row["line"])
        chip = "ex_chips" if bool(row["chip_adjusted"]) else "chips"
        gap = _make_gap(
            gap_id=f"planner.line_gap.{line}.{chip}",
            kind="line_gap",
            component="planner",
            statistic=value,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(row["n_gw"]),
            table="line_comparison",
            row_keys={
                "line": line,
                "chip_adjusted": bool(row["chip_adjusted"]),
                "gw": int(row["gw"]),
            },
            oracle_share=1.0,
            effect_size=value,
        )
        if gap is not None:
            out.append(gap)
    return out


def _planner_losses(
    weekly: pl.DataFrame | None, *, season: str, through_gw: int
) -> list[BriefGap]:
    """Mean hindsight points lost per GW, split into captain and line-up.

    ``regret`` is captaincy plus XI/bench regret on the owned fifteen, so the
    line-up part is the remainder. Transfers are absent: the weekly score has
    no transfer market, and a zero would read as "no loss". The interval is a
    normal approximation over GWs (at least two), floored at zero because
    regret cannot be negative.
    """
    if weekly is None or weekly.is_empty():
        return []
    part = weekly.filter(
        (pl.col("season") == season) & (pl.col("gw") <= through_gw)
    ).sort("gw")
    if part.height < 2:
        return []
    captaincy = part["captaincy_regret"].to_numpy().astype(np.float64)
    lineup = part["regret"].to_numpy().astype(np.float64) - captaincy
    out: list[BriefGap] = []
    for name, lost in (("captaincy", captaincy), ("lineup", lineup)):
        mean = float(np.mean(lost))
        if mean <= 0.0:
            continue
        half = 1.96 * float(np.std(lost, ddof=1) / math.sqrt(lost.size))
        gap = _make_gap(
            gap_id=f"planner.decision_regret.{name}",
            kind="decision_regret",
            component="planner",
            statistic=mean,
            ci_lo=max(0.0, mean - half),
            ci_hi=mean + half,
            n=int(lost.size),
            table="weekly_decisions",
            row_keys={"decision": name, "gws": part["gw"].to_list()},
            oracle_share=1.0,
            effect_size=mean,
        )
        if gap is not None:
            out.append(gap)
    return out


def _mean_share(shares: Mapping[str, float]) -> float:
    return float(np.mean(list(shares.values()))) if shares else 1.0


def _line_forecast_gaps(
    agg: pl.DataFrame | None,
    *,
    shares: Mapping[str, float],
    season: str,
    through_gw: int,
) -> list[BriefGap]:
    """Calibration gaps of candidate models scored in the sibling table (#496).

    Kept separate from the primary tables so another model's calibration is
    never attributed to the primary: ids carry the ``model_id``.
    """
    if agg is None or agg.is_empty():
        return []
    part = agg.filter(
        (pl.col("season") == season)
        & pl.col("gw").is_null()
        & pl.col("metric").is_in(list(_CALIBRATION_METRICS))
        & pl.col("ci_lo").is_not_null()
        & pl.col("ci_hi").is_not_null()
    )
    targets = {**_PIT_TARGETS, **_MZ_TARGETS}
    out: list[BriefGap] = []
    for row in part.iter_rows(named=True):
        metric = str(row["metric"])
        ci_lo, ci_hi = float(row["ci_lo"]), float(row["ci_hi"])
        if not _ci_excludes(ci_lo, ci_hi, targets[metric]):
            continue
        model_id, slice_name = str(row["model_id"]), str(row["slice"])
        value = float(row["value"])
        gap = _make_gap(
            gap_id=f"other.line_gap.{model_id}.{metric}.{slice_name}",
            kind="line_gap",
            component="other",
            statistic=value,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(row["n"]),
            table="line_forecast_score_agg",
            row_keys={
                "model_id": model_id,
                "metric": metric,
                "slice": slice_name,
                "target": targets[metric],
                "through_gw": through_gw,
            },
            oracle_share=_mean_share(shares),
            effect_size=abs(value - targets[metric]),
        )
        if gap is not None:
            out.append(gap)
    return out


def _line_point_bias_gaps(
    agg: pl.DataFrame | None,
    *,
    shares: Mapping[str, float],
    season: str,
    through_gw: int,
) -> list[BriefGap]:
    """Mean-bias gaps of shadow / PMF-less lines from per-GW point aggregates.

    The table has no CIs, so the interval is a normal approximation over the
    per-GW ``mean_bias`` series (needs at least two GWs; GW is the cluster).
    """
    if agg is None or agg.is_empty():
        return []
    part = agg.filter(
        (pl.col("season") == season)
        & (pl.col("metric") == "mean_bias")
        & pl.col("gw").is_not_null()
        & (pl.col("gw") <= through_gw)
    )
    out: list[BriefGap] = []
    for keys, group in part.sort("gw").group_by(
        ["line", "model_id"], maintain_order=True
    ):
        line, model_id = str(keys[0]), str(keys[1])
        series = group["value"].to_numpy().astype(np.float64)
        if series.size < 2:
            continue
        mean = float(np.mean(series))
        se = float(np.std(series, ddof=1) / math.sqrt(series.size))
        ci_lo, ci_hi = mean - 1.96 * se, mean + 1.96 * se
        if not _ci_excludes(ci_lo, ci_hi, 0.0):
            continue
        gap = _make_gap(
            gap_id=f"other.line_gap.{model_id}.{line}.mean_bias",
            kind="line_gap",
            component="other",
            statistic=mean,
            ci_lo=ci_lo,
            ci_hi=ci_hi,
            n=int(group["n"].sum()),
            table="line_point_score_agg",
            row_keys={
                "line": line,
                "model_id": model_id,
                "metric": "mean_bias",
                "n_gw": int(series.size),
                "through_gw": through_gw,
            },
            oracle_share=_mean_share(shares),
            effect_size=abs(mean),
        )
        if gap is not None:
            out.append(gap)
    return out


__all__ = [
    "WEEKLY_DECISIONS_FILE",
    "build_brief",
    "format_brief_md",
    "run_loop_brief",
    "write_brief",
]
