"""Idea-generation context pack: ``context.json`` + ``context.md`` (#509).

Idea generation stays a manual step; the pack makes each run cheap, comparable
and well informed. It sits next to ``brief.json`` in the post-GW analysis run
and gathers: the resolved primary ``PipelineSpec`` plus its patchable dotted
paths, season-to-date scores / calibration / line comparison, this GW's
biggest-miss clusters, the brief, the idea register and recent verdicts, the
remaining weekly budget and the ``loop.yaml`` caps.

Deterministic (sorted, no wall-clock content except the budget week supplied
by the caller) and bounded (:data:`MAX_CONTEXT_BYTES`). Rows whose ``season``
is the standing holdout season are never included.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from fplt.analysis.last_week import post_gw_catalog, selection_from_catalog
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.loop.brief import format_brief_md
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.loop.ideas import load_idea_register
from fplt.models.pipeline_patch import patchable_paths
from fplt.models.pipeline_spec import PipelineSpec, pipeline_hash
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.loop_context import (
    CONTEXT_SCHEMA_VERSION,
    ContextBudget,
    ContextIdea,
    ContextLine,
    ContextMissCluster,
    ContextPipeline,
    ContextScore,
    LoopContext,
    PatchPath,
)
from fplt.schemas.manifests import RunManifest
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)

MAX_CONTEXT_BYTES = 48 * 1024
MAX_PATCH_PATHS = 250
MAX_SCORES = 30
MAX_CALIBRATION = 20
MAX_LINES = 20
MAX_CLUSTERS = 12
MAX_IDEAS = 10
MAX_ATTEMPT_GAPS = 40
_VALUE_CHARS = 100
_BUDGET_RELPATH = Path("status") / "experiments" / "budget.json"
_OPEN_STATUSES = ("proposed", "queued", "running")
_CALIBRATION_TARGETS: dict[str, float] = {
    "pit_coverage_50": 0.5,
    "pit_coverage_80": 0.8,
    "pit_coverage_90": 0.9,
    "mz_intercept": 0.0,
    "mz_slope": 1.0,
}


def build_context(
    *,
    season: str,
    gw: int,
    config: LoopConfig | None = None,
    run_id: str | None = None,
    pipeline: PipelineSpec | None = None,
    forecast_score_agg: pl.DataFrame | None = None,
    line_comparison: pl.DataFrame | None = None,
    biggest_misses: pl.DataFrame | None = None,
    brief: LoopBrief | None = None,
    register_path: Path | None = None,
    budget_path: Path | None = None,
    now: datetime | None = None,
    holdout_season: str | None = None,
) -> LoopContext:
    """Assemble a bounded ``LoopContext`` from already-loaded inputs.

    Args:
        season: Season key.
        gw: Gameweek of the post-GW run.
        config: Loop caps; defaults to ``configs/loop.yaml``.
        run_id: Analysis run id recorded on the pack.
        pipeline: Resolved primary pipeline; ``None`` omits that section.
        forecast_score_agg: ``ForecastScoreAggSchema`` frame.
        line_comparison: ``LineComparisonSchema`` frame.
        biggest_misses: ``PostGwBiggestMissSchema`` frame.
        brief: This GW's ``LoopBrief`` (dropped for the holdout season).
        register_path: Idea register override (missing file = no ideas).
        budget_path: ``budget.json`` path (missing file = nothing spent).
        now: Clock for the budget ISO week (UTC).
        holdout_season: Standing holdout season override.

    Returns:
        The context pack, never larger than ``MAX_CONTEXT_BYTES`` serialised.

    Raises:
        ValueError: The pack exceeds the size bound even without patch paths.
    """
    cfg = config if config is not None else load_loop_config()
    holdout = holdout_season or standing_holdout_season()
    excluded = season == holdout
    agg = _scrub(forecast_score_agg, holdout)
    ctx = LoopContext(
        season=season,
        gw=gw,
        run_id=run_id,
        holdout_season=holdout,
        holdout_excluded=excluded,
        pipeline=_pipeline_section(pipeline),
        scores=_scores(agg),
        calibration=_calibration(agg),
        lines=_lines(_scrub(line_comparison, holdout), through_gw=gw),
        miss_clusters=_miss_clusters(_scrub(biggest_misses, holdout)),
        brief=None if excluded else brief,
        caps=cfg.model_dump(mode="json"),
        budget=_budget(budget_path, cfg, now or datetime.now(UTC)),
    )
    attempts, recent, open_ideas = _register_sections(register_path)
    ctx = ctx.model_copy(
        update={
            "attempts_by_gap": attempts,
            "recent_verdicts": recent,
            "open_ideas": open_ideas,
        }
    )
    return _fit(ctx)


def format_context_md(ctx: LoopContext) -> str:
    """Render ``context.md`` from a ``LoopContext`` (deterministic)."""
    out = [f"# Idea-generation context — {ctx.season} GW{ctx.gw}", ""]
    if ctx.holdout_excluded:
        out += [
            f"_Season {ctx.season} is the standing holdout: outcome-derived "
            "sections are intentionally empty._",
            "",
        ]
    pipe = ctx.pipeline
    out.append("## Primary pipeline")
    if pipe is None:
        out.append("_Not resolved._")
    else:
        out.append(f"`{pipe.base}` hash `{pipe.pipeline_hash[:12]}`")
        slots = ", ".join(f"{k}={v}" for k, v in pipe.component_slots.items())
        out.append(f"Component slots: {slots or 'none'}")
        out.append(
            f"Patchable paths: {len(pipe.patchable_paths)} of {pipe.n_patchable_paths}"
        )
        out += [f"- `{p.path}` = {p.value!r}" for p in pipe.patchable_paths]
    out += ["", "## Season-to-date scores", *_score_lines(ctx.scores)]
    out += ["", "## Calibration (largest deviations)", *_score_lines(ctx.calibration)]
    out += ["", "## Line comparison vs primary"]
    out += [
        f"- {c.line} chips={'ex' if c.chip_adjusted else 'with'} GW<={c.through_gw}: "
        f"{c.cumulative_diff:+d} pts [{c.ci_lo}, {c.ci_hi}] (n_gw={c.n_gw})"
        for c in ctx.lines
    ] or ["_none_"]
    out += ["", "## Biggest-miss clusters (this GW)"]
    out += [
        f"- {m.reason} predictable_at_T90={m.predictable_at_T90}: n={m.n} "
        f"mean|err|={m.mean_abs_error:.3g} mean err={m.mean_signed_error:+.3g}"
        for m in ctx.miss_clusters
    ] or ["_none_"]
    out += ["", "## Brief"]
    out.append(format_brief_md(ctx.brief) if ctx.brief else "_No brief._")
    out += ["", "## Idea register"]
    out += [f"- gap `{g}`: {n} attempt(s)" for g, n in ctx.attempts_by_gap.items()]
    out += [_idea_line("recent", i) for i in ctx.recent_verdicts]
    out += [_idea_line("open", i) for i in ctx.open_ideas]
    out += ["", "## Budget and caps"]
    if ctx.budget is not None:
        b = ctx.budget
        out.append(
            f"{b.week}: {b.remaining_minutes:g} of {b.budget_minutes:g} "
            "GHA minutes left"
        )
    out.append(f"loop.yaml: `{json.dumps(ctx.caps, sort_keys=True)}`")
    return "\n".join(out) + "\n"


def write_context(dest: Path, ctx: LoopContext) -> tuple[Path, Path]:
    """Write ``context.json`` and ``context.md`` once under ``dest``.

    Args:
        dest: Post-GW analysis run directory.
        ctx: Validated context pack.

    Returns:
        Paths of the JSON and markdown artifacts.

    Raises:
        FileExistsError: Either artifact already exists (write-once).
    """
    json_path = dest / "context.json"
    md_path = dest / "context.md"
    if json_path.exists() or md_path.exists():
        raise FileExistsError(f"context pack already present under {dest}")
    json_path.write_text(_dumps(ctx) + "\n", encoding="utf-8")
    md_path.write_text(format_context_md(ctx), encoding="utf-8")
    return json_path, md_path


def write_post_gw_context(
    writer: Any,
    data_dir: Path,
    *,
    season: str,
    gw: int,
    pipeline: PipelineSpec | None,
    forecast_score_agg: pl.DataFrame | None,
    line_comparison: pl.DataFrame | None,
    biggest_misses: pl.DataFrame | None,
    brief: LoopBrief | None,
    config: LoopConfig | None = None,
    register_path: Path | None = None,
    now: datetime | None = None,
) -> LoopContext | None:
    """Build the context pack inside an open post-GW ``RunWriter`` (B4).

    Closes the first manual link of the research loop: every post-GW run now
    carries ``context.json`` / ``context.md`` beside ``brief.json``, so the
    proposer reads it from the pushed run instead of someone running
    ``fplt loop context`` by hand. Same content as that command.

    Non-fatal by design: the scorecard, brief and push matter more than the
    pack, so any failure is logged as a WARNING and ``None`` is returned.

    Args:
        writer: Open ``RunWriter`` of the post-GW analysis run.
        data_dir: Local data root (``status/experiments/budget.json``).
        season: Season key.
        gw: Gameweek.
        pipeline: Primary production pipeline (``None`` omits that section).
        forecast_score_agg: ``ForecastScoreAggSchema`` frame.
        line_comparison: ``LineComparisonSchema`` frame.
        biggest_misses: ``PostGwBiggestMissSchema`` frame.
        brief: This GW's ``LoopBrief``.
        config: Loop caps override.
        register_path: Idea register override.
        now: Clock override for the budget week.

    Returns:
        The written ``LoopContext``, or ``None`` when building or writing
        it failed.
    """
    try:
        ctx = build_context(
            season=season,
            gw=gw,
            config=config,
            run_id=writer.run_id,
            pipeline=pipeline,
            forecast_score_agg=forecast_score_agg,
            line_comparison=line_comparison,
            biggest_misses=biggest_misses,
            brief=brief,
            register_path=register_path,
            budget_path=data_dir / _BUDGET_RELPATH,
            now=now,
        )
        writer.write_text("context.json", _dumps(ctx) + "\n")
        writer.write_text("context.md", format_context_md(ctx))
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        # pydantic ValidationError is a ValueError.
        logger.warning("post_gw: context pack skipped for %s GW%s: %s", season, gw, exc)
        return None
    logger.info("post_gw: context pack written for %s GW%s", season, gw)
    return ctx


def run_loop_context(
    data_dir: Path,
    *,
    season: str,
    gw: int,
    config: LoopConfig | None = None,
    pipeline: PipelineSpec | None = None,
    register_path: Path | None = None,
    now: datetime | None = None,
    manifests: Sequence[RunManifest] | None = None,
) -> LoopContext:
    """Load a post_gw run, build the context pack and write it beside the brief.

    Args:
        data_dir: Local ``$FPLT_DATA_DIR``.
        season: Season key.
        gw: Gameweek.
        config: Optional loop config override.
        pipeline: Primary pipeline override (default: the production primary).
        register_path: Idea register override.
        now: Clock override for the budget week.
        manifests: Optional pre-loaded manifests (tests).

    Returns:
        The written ``LoopContext``.

    Raises:
        FileNotFoundError: No succeeded ``purpose=post_gw`` run for the GW.
        FileExistsError: ``context.json`` / ``context.md`` already present.
    """
    scanned = (
        list(manifests) if manifests is not None else _scan_post_gw_manifests(data_dir)
    )
    catalog = post_gw_catalog(scanned)
    selection = selection_from_catalog(catalog, season=season, gw=gw)
    if selection is None:
        raise FileNotFoundError(
            f"no post_gw analysis run for {season} GW{gw} under {data_dir}"
        )
    root = run_dir(data_dir, selection.run_id)
    if pipeline is None:
        from fplt.automation.production import load_production_pipeline

        pipeline = load_production_pipeline()
    ctx = build_context(
        season=season,
        gw=gw,
        config=config,
        run_id=selection.run_id,
        pipeline=pipeline,
        forecast_score_agg=_read_parquet(root / "forecast_score_agg.parquet"),
        line_comparison=_read_parquet(root / "line_comparison.parquet"),
        biggest_misses=_read_parquet(root / "biggest_misses.parquet"),
        brief=_read_brief(root / "brief.json"),
        register_path=register_path,
        budget_path=data_dir / _BUDGET_RELPATH,
        now=now,
    )
    write_context(root, ctx)
    logger.info("loop context: %s GW%s run=%s", season, gw, selection.run_id)
    return ctx


def _read_parquet(path: Path) -> pl.DataFrame | None:
    return pl.read_parquet(path) if path.is_file() else None


def _scan_post_gw_manifests(data_dir: Path) -> list[RunManifest]:
    """Load succeeded run manifests under ``data_dir/runs/`` (newest first)."""
    from fplt.store.push import load_run_manifest

    root = data_dir / "runs"
    out: list[RunManifest] = []
    for path in sorted(root.glob("run=*"), reverse=True):
        if not (path / "_SUCCESS").is_file():
            continue
        try:
            out.append(load_run_manifest(data_dir, path.name.removeprefix("run=")))
        except (FileNotFoundError, ValueError) as exc:
            logger.debug("skip run %s: %s", path.name, exc)
    return out


def _dumps(ctx: LoopContext) -> str:
    return json.dumps(ctx.model_dump(mode="json"), sort_keys=True, indent=2)


def _fit(ctx: LoopContext) -> LoopContext:
    """Halve the patch-path list until the serialised pack fits the bound."""
    while len(_dumps(ctx).encode("utf-8")) > MAX_CONTEXT_BYTES:
        pipe = ctx.pipeline
        if pipe is None or not pipe.patchable_paths:
            raise ValueError(f"context pack exceeds {MAX_CONTEXT_BYTES} bytes")
        keep = pipe.patchable_paths[: len(pipe.patchable_paths) // 2]
        ctx = ctx.model_copy(
            update={"pipeline": pipe.model_copy(update={"patchable_paths": keep})}
        )
    return ctx


def _read_brief(path: Path) -> LoopBrief | None:
    if not path.is_file():
        return None
    return LoopBrief.model_validate(json.loads(path.read_text(encoding="utf-8")))


def _scrub(frame: pl.DataFrame | None, holdout: str) -> pl.DataFrame:
    """Drop every row of the holdout season (the leak guard)."""
    if frame is None or frame.is_empty():
        return pl.DataFrame()
    return frame.filter(pl.col("season") != holdout)


def _clip(value: Any) -> Any:
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    return text if len(text) <= _VALUE_CHARS else text[: _VALUE_CHARS - 1] + "…"


def _pipeline_section(pipeline: PipelineSpec | None) -> ContextPipeline | None:
    if pipeline is None:
        return None
    paths = patchable_paths(pipeline)
    slots = {
        p[len("model.components.") :].split(".")[0]: str(v)
        for p, v in paths.items()
        if p.startswith("model.components.") and p.endswith(".name")
    }
    return ContextPipeline(
        base="production",
        pipeline_name=pipeline.name,
        pipeline_hash=pipeline_hash(pipeline),
        component_slots=dict(sorted(slots.items())),
        n_patchable_paths=len(paths),
        patchable_paths=[
            PatchPath(path=p, value=_clip(v))
            for p, v in list(paths.items())[:MAX_PATCH_PATHS]
        ],
    )


def _std_rows(agg: pl.DataFrame) -> pl.DataFrame:
    if agg.is_empty():
        return agg
    return agg.filter(pl.col("gw").is_null() & (pl.col("metric") != "pit_hist"))


def _to_scores(frame: pl.DataFrame) -> list[ContextScore]:
    return [
        ContextScore(
            slice=str(r["slice"]),
            metric=str(r["metric"]),
            value=float(r["value"]),
            ci_lo=r["ci_lo"],
            ci_hi=r["ci_hi"],
            n=int(r["n"]),
        )
        for r in frame.iter_rows(named=True)
    ]


def _scores(agg: pl.DataFrame) -> list[ContextScore]:
    std = _std_rows(agg)
    if std.is_empty():
        return []
    keep = std.filter(
        (pl.col("slice") == "all") & ~pl.col("metric").is_in(list(_CALIBRATION_TARGETS))
    ).sort(["metric", "model_id"])
    return _to_scores(keep)[:MAX_SCORES]


def _calibration(agg: pl.DataFrame) -> list[ContextScore]:
    std = _std_rows(agg)
    if std.is_empty():
        return []
    cal = std.filter(pl.col("metric").is_in(list(_CALIBRATION_TARGETS)))
    if cal.is_empty():
        return []
    gap = pl.col("metric").replace_strict(_CALIBRATION_TARGETS, return_dtype=pl.Float64)
    ranked = (
        cal.with_columns((pl.col("value") - gap).abs().alias("_dev"))
        .sort(
            ["_dev", "slice", "metric", "model_id"],
            descending=[True, False, False, False],
        )
        .head(MAX_CALIBRATION)
    )
    return _to_scores(ranked)


def _lines(cmp: pl.DataFrame, *, through_gw: int) -> list[ContextLine]:
    if cmp.is_empty():
        return []
    latest = (
        cmp.filter(pl.col("gw") <= through_gw)
        .sort("gw")
        .group_by(["line", "chip_adjusted"], maintain_order=True)
        .last()
        .sort(["line", "chip_adjusted"])
        .head(MAX_LINES)
    )
    return [
        ContextLine(
            line=str(r["line"]),
            chip_adjusted=bool(r["chip_adjusted"]),
            through_gw=int(r["gw"]),
            n_gw=int(r["n_gw"]),
            cumulative_diff=int(r["cumulative_diff"]),
            ci_lo=r["ci_lo"],
            ci_hi=r["ci_hi"],
        )
        for r in latest.iter_rows(named=True)
    ]


def _miss_clusters(misses: pl.DataFrame) -> list[ContextMissCluster]:
    if misses.is_empty():
        return []
    grouped = (
        misses.group_by(["reason", "predictable_at_T90"])
        .agg(
            pl.len().alias("n"),
            pl.col("abs_error").mean().alias("mae"),
            pl.col("signed_error").mean().alias("me"),
        )
        .with_columns((pl.col("n") * pl.col("mae")).alias("_w"))
        .sort(["_w", "reason"], descending=[True, False])
        .head(MAX_CLUSTERS)
    )
    return [
        ContextMissCluster(
            reason=str(r["reason"]),
            predictable_at_T90=bool(r["predictable_at_T90"]),
            n=int(r["n"]),
            mean_abs_error=float(r["mae"]),
            mean_signed_error=float(r["me"]),
        )
        for r in grouped.iter_rows(named=True)
    ]


def _idea(entry: Any) -> ContextIdea:
    return ContextIdea(
        idea_id=entry.idea_id,
        hypothesis=entry.hypothesis,
        gap_ids=list(entry.gap_ids),
        spec=entry.spec,
        status=entry.status,
        reason=entry.reason,
        decided_at=entry.decided_at.isoformat() if entry.decided_at else None,
    )


def _register_sections(
    path: Path | None,
) -> tuple[dict[str, int], list[ContextIdea], list[ContextIdea]]:
    try:
        ideas = load_idea_register(path).ideas
    except FileNotFoundError:
        return {}, [], []
    counts: dict[str, int] = {}
    for idea in ideas:
        for gap in idea.gap_ids:
            counts[gap] = counts.get(gap, 0) + 1
    top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:MAX_ATTEMPT_GAPS]
    decided = sorted(
        (i for i in ideas if i.decided_at is not None),
        key=lambda i: (i.decided_at, i.idea_id),  # type: ignore[arg-type,return-value]
        reverse=True,
    )[:MAX_IDEAS]
    open_ = sorted(
        (i for i in ideas if i.status in _OPEN_STATUSES), key=lambda i: i.idea_id
    )[:MAX_IDEAS]
    return dict(top), [_idea(i) for i in decided], [_idea(i) for i in open_]


def _budget(path: Path | None, cfg: LoopConfig, now: datetime) -> ContextBudget:
    from fplt.loop.runner import iso_week_key, load_budget, week_minutes

    ledger = load_budget(path) if path is not None else None
    used = week_minutes(ledger, now) if ledger is not None else 0.0
    total = float(cfg.budget_gha_minutes_per_week)
    return ContextBudget(
        week=iso_week_key(now),
        budget_minutes=total,
        used_minutes=used,
        remaining_minutes=max(0.0, total - used),
    )


def _score_lines(rows: Sequence[ContextScore]) -> list[str]:
    return [
        f"- {s.slice} {s.metric}: {s.value:.4g} [{s.ci_lo}, {s.ci_hi}] n={s.n}"
        for s in rows
    ] or ["_none_"]


def _idea_line(kind: str, idea: ContextIdea) -> str:
    gaps = ",".join(idea.gap_ids)
    why = f" — {idea.reason}" if idea.reason else ""
    return (
        f"- [{kind}] {idea.idea_id} ({idea.status}) gaps={gaps}: {idea.hypothesis}{why}"
    )


__all__ = [
    "CONTEXT_SCHEMA_VERSION",
    "MAX_CONTEXT_BYTES",
    "build_context",
    "format_context_md",
    "run_loop_context",
    "write_context",
]
