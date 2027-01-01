"""Post-GW analysis run for ops-tick (#393 / #394 / #395 / #392).

``data_checked`` → write-once ``run_type=eval`` / ``purpose=post_gw`` run,
fingerprinted on outcomes shas + official pointers; done = ``by_fp`` exists.
Line comparison (chips + ex-chips paired diffs / cumulative CI) is #392.
"""

from __future__ import annotations

import hashlib
import json
import logging
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.analysis.line_comparison import (
    compare_lines,
    decision_line_points_clause,
    empty_line_comparison,
    score_ex_chips,
    score_line_weeks,
)
from fplt.analysis.this_week import latest_rows
from fplt.automation.biggest_misses import (
    compute_biggest_misses,
    empty_biggest_misses,
)
from fplt.automation.cycle import current_season
from fplt.automation.notify import notify_recommendation
from fplt.automation.post_gw_actual import ACTUAL_LINE, actual_decisions
from fplt.automation.post_gw_inputs import (
    GwContext,
    fetch_gw_context,
    hydrate_official_history,
)
from fplt.automation.post_gw_lines import (
    ForecastGroup,
    PostGwInputError,
    candidate_line_decisions,
    gw_outcomes,
    line_decision_history,
    slate_failures,
    split_forecast_lines,
)
from fplt.automation.post_gw_points import (
    POINT_AGG_FILE,
    POINT_SCORES_FILE,
    haul_summary_lines,
    line_point_eval,
)
from fplt.automation.production import ProductionOps, load_production_ops
from fplt.backtest.error_attribution import price_band
from fplt.backtest.forecast_scores import (
    aggregate_forecast_scores,
    compute_forecast_scores,
    empty_forecast_score_agg,
    empty_forecast_scores,
    fit_climatology,
)
from fplt.backtest.other_points_measurement import minutes_bucket
from fplt.data.fpl_client import FPLClient
from fplt.data.overall_rank import OverallRankSnapshot, load_latest_overall_rank
from fplt.data.raw import iter_snapshots, read_json
from fplt.data.remote import Remote
from fplt.data.store import DataStore
from fplt.loop.brief import WEEKLY_DECISIONS_FILE, build_brief, write_brief
from fplt.loop.context import write_post_gw_context
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.optimise.attainable import component_regret
from fplt.optimise.decision_scoring import (
    score_gameweek_decisions,
    score_gameweeks,
)
from fplt.optimise.decisions import read_decisions
from fplt.optimise.weekly_report import rollup_season_to_date
from fplt.schemas.error_attribution import (
    ERROR_ATTRIBUTION_COLUMNS,
    ErrorAttributionSchema,
)
from fplt.schemas.manifests import AsOfDeadline, BuildManifest, SlateFailedMarker
from fplt.schemas.post_gw import PostGwAttributionSchema, PostGwScorecardSchema
from fplt.schemas.signal_screen import SIGNAL_SCREEN_COLUMNS, SignalScreenSchema
from fplt.schemas.staged import POLARS_SCHEMAS
from fplt.settings import Settings, get_settings
from fplt.store.fingerprint import fp_index_exists, run_fingerprint
from fplt.store.official import official_checkpoint_dir, pointer_path
from fplt.store.post_gw_runs import (
    ReplayCoverage,
    newest_run_rows,
    replay_coverage,
    succeeded_post_gw_run_ids,
)
from fplt.store.push import load_run_manifest, maybe_push_run
from fplt.store.runs import (
    DEGRADED_INPUTS_TAG,
    REPLAY_SOURCE,
    SOURCE_TAG,
    RunWriter,
    is_replay_run,
    run_dir,
)
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.rng import seed_for

logger = logging.getLogger(__name__)


class NoDecisionsError(ValueError):
    """No saved decisions for a model at a gameweek (post_gw skips it)."""

    def __init__(self, model_id: str, key: GWKey) -> None:
        """Record the model and gameweek that had no decisions."""
        super().__init__(
            f"no decisions for model_id={model_id} season={key.season} gw={key.gw}"
        )
        self.model_id = model_id
        self.key = key


class PostGwFailedError(RuntimeError):
    """post_gw finished with failed inputs, so the job exits non-zero (F7).

    Raised by the caller (ops-tick) after the rest of its work, so a post_gw
    failure never blocks a decision checkpoint.
    """

    def __init__(self, failures: Sequence[PostGwInputError]) -> None:
        """Join every failed input into one message."""
        super().__init__(
            f"post_gw failed ({len(failures)}): "
            + "; ".join(str(exc) for exc in failures)
        )
        self.failures = tuple(failures)


def format_gw_ranges(keys: Sequence[GWKey]) -> str:
    """Compress gameweeks into ``1..11,13``; prefix the season when mixed."""
    by_season: dict[str, list[int]] = {}
    for key in keys:
        by_season.setdefault(key.season, []).append(key.gw)
    parts: list[str] = []
    for season, gws in by_season.items():
        runs: list[str] = []
        ordered = sorted(set(gws))
        start = prev = ordered[0]
        for gw in [*ordered[1:], None]:
            if gw is not None and gw == prev + 1:
                prev = gw
                continue
            runs.append(str(start) if start == prev else f"{start}..{prev}")
            if gw is not None:
                start = prev = gw
        text = ",".join(runs)
        parts.append(f"{season}: {text}" if len(by_season) > 1 else text)
    return "; ".join(parts)


_PURPOSE = "post_gw"
# Bump when post_gw's scoring output changes for the same inputs, so checked
# GWs are re-scored as new write-once runs (the fp otherwise covers inputs
# only). 2: chip-aware plan EV, RPSS ratio of means, distinct fixtures, live
# FPL context, named misses. 3: the manager's actual team as line ``actual``.
# 4: predictable_at_T90 needs contradicting T-90m info; ``minutes_undercall``.
# 5: ``weekly_decisions`` table; the brief drops strengths and lists planner losses.
# 6: ``p_haul`` in ``line_point_scores``, with ``brier_haul`` / ``log_haul``.
POST_GW_ANALYSIS_VERSION = 6
_OUTCOMES = frozenset({"player_fixture_outcomes", "fixture_outcomes"})
_CP = "T-90m"
# #496: forecast scores for candidate models with their own predict run
# (siblings of the primary-only ``forecast_scores`` / ``forecast_score_agg``).
LINE_FORECAST_SCORES_FILE = "line_forecast_scores.parquet"
LINE_FORECAST_AGG_FILE = "line_forecast_score_agg.parquet"
_N = 2_000

# Season-to-date scored gameweeks needed before the attribution / screen
# drivers run (block bootstrap by GW needs at least two blocks).
MIN_ATTRIBUTION_GWS = 2

__all__ = [
    "MIN_ATTRIBUTION_GWS",
    "AnalysisContext",
    "AnalysisDriver",
    "PostGwFailedError",
    "PostGwResult",
    "bootstrap_event_scores",
    "bootstrap_payload_event_scores",
    "format_post_gw_ntfy",
    "format_post_gw_summary",
    "has_pending_post_gw",
    "pending_post_gw",
    "post_gw_fingerprint",
    "rank_change_from_history",
    "run_pending_post_gw",
    "run_post_gw",
]


@dataclass(frozen=True)
class AnalysisContext:
    """Inputs handed to an error-attribution / signal-screen driver.

    Attributes:
        data_dir: Local ``$FPLT_DATA_DIR`` mirror (drivers read via PIT/store
            helpers, never the network).
        key: Gameweek being analysed (season-to-date through ``key.gw``).
        model_id: Primary model id whose forecasts are analysed.
        line: Primary decision line name.
        n_scored_gws: Scored gameweeks in the season-to-date history.
        forecast_scores: This GW's ``ForecastScoresSchema`` rows (earlier
            GWs are read from prior post_gw runs by the drivers).
    """

    data_dir: Path
    key: GWKey
    model_id: str
    line: str
    n_scored_gws: int
    forecast_scores: pl.DataFrame | None = None


AnalysisDriver = Callable[[AnalysisContext], pl.DataFrame]
"""Driver returning an ``ErrorAttributionSchema`` / ``SignalScreenSchema`` table."""


def resolve_error_attribution_driver() -> AnalysisDriver | None:
    """Return the live oracle-gain attribution driver (#495)."""
    from fplt.loop.post_gw_drivers import error_attribution_driver  # noqa: PLC0415

    return error_attribution_driver


def resolve_signal_screen_driver() -> AnalysisDriver | None:
    """Return the live PIT signal-screen driver (#495)."""
    from fplt.loop.post_gw_drivers import signal_screen_driver  # noqa: PLC0415

    return signal_screen_driver


def _run_driver(
    name: str,
    driver: AnalysisDriver | None,
    ctx: AnalysisContext,
    *,
    columns: Mapping[str, pl.DataType],
    schema: Any,
) -> pl.DataFrame:
    """Run one optional driver; degrade to a schema-valid empty table.

    Args:
        name: Table label for logs (``error_attribution`` / ``signal_screen``).
        driver: Driver callable, or ``None`` when none is wired.
        ctx: Driver context.
        columns: Polars schema for the empty fallback frame.
        schema: Pandera model validating the output.

    Returns:
        Validated table; empty when no driver, thin history, or failure.
    """
    empty = pl.DataFrame(schema=dict(columns))
    if driver is None:
        logger.info("post_gw %s: no driver wired; writing empty table", name)
        return cast(pl.DataFrame, schema.validate(empty))
    if ctx.n_scored_gws < MIN_ATTRIBUTION_GWS:
        logger.warning(
            "post_gw %s: thin history (%d < %d scored GWs); writing empty table",
            name,
            ctx.n_scored_gws,
            MIN_ATTRIBUTION_GWS,
        )
        return cast(pl.DataFrame, schema.validate(empty))
    try:
        out = cast(pl.DataFrame, schema.validate(driver(ctx)))
    except Exception:  # noqa: BLE001 - analysis must never block post_gw
        logger.warning(
            "post_gw %s: driver failed; writing empty table", name, exc_info=True
        )
        return cast(pl.DataFrame, schema.validate(empty))
    logger.info("post_gw %s: driver produced %d rows", name, out.height)
    return out


@dataclass(frozen=True)
class PostGwResult:
    """One post_gw attempt result.

    ``failures`` lists lines whose inputs failed (F7). The run may still have
    been written for the other lines, but the caller must fail the job.
    ``no_decision`` lists season-to-date line / GWs skipped because their
    T-90m slate failed (``SlateFailedMarker``); they are not failures.
    """

    key: GWKey
    run_id: str | None
    fp: str
    skipped: bool
    notified: bool
    failures: tuple[PostGwInputError, ...] = ()
    no_decision: tuple[SlateFailedMarker, ...] = ()


def post_gw_fingerprint(
    *,
    spec: ModelSpec,
    build: BuildManifest,
    target_gw: GWKey,
    data_dir: Path,
    prod_tag: str | None = None,
    checkpoint: str = _CP,
) -> str:
    """Return fp of outcomes shas + official pointer digests for ``target_gw``.

    ``POST_GW_ANALYSIS_VERSION`` is part of the fp so a scoring change re-runs
    already-scored GWs instead of skipping them on the old ``by_fp`` entry.
    """
    base = official_checkpoint_dir(
        data_dir, season=target_gw.season, gw=target_gw.gw, checkpoint=checkpoint
    )
    pointers: dict[str, str] = {}
    if base.is_dir():
        for path in sorted(base.glob("line=*.json")):
            pointers[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        applied = base / "applied.json"
        if applied.is_file():
            pointers["applied.json"] = hashlib.sha256(applied.read_bytes()).hexdigest()
    return run_fingerprint(
        spec=spec,
        build=build,
        target_gw=target_gw,
        run_type="eval",
        prod_tag=prod_tag,
        kind="official",
        tables=set(_OUTCOMES),
        extra={
            "purpose": _PURPOSE,
            "outcomes": {
                n: (build.tables[n].sha if n in build.tables else "")
                for n in sorted(_OUTCOMES)
            },
            "pointers": pointers,
            "checkpoint": checkpoint,
            "analysis_version": POST_GW_ANALYSIS_VERSION,
        },
    )


def pending_post_gw(
    data_dir: Path,
    store: DataStore,
    build: BuildManifest,
    *,
    ops: ProductionOps | None = None,
    prod_tag: str | None = None,
    remote_by_fp: set[str] | frozenset[str] | None = None,
    specs: Mapping[str, ModelSpec] | None = None,
) -> list[tuple[GWKey, str]]:
    """Return checked GWs whose post_gw fp is missing from ``by_fp``."""
    cfg = load_production_ops() if ops is None else ops
    season = current_season(store)
    if season is None:
        return []
    spec = (load_model_specs() if specs is None else specs)[cfg.primary_line().spec]
    remote = set(remote_by_fp) if remote_by_fp is not None else None
    out: list[tuple[GWKey, str]] = []
    seen: set[GWKey] = set()
    frame = store.read("gameweeks").filter(
        pl.col("data_checked")
        & (pl.col("season") == season)
        & (pl.col("gw") >= cfg.catch_up_from_gw)
    )
    for s, g in frame.select("season", "gw").sort("gw").iter_rows():
        key = GWKey(str(s), int(g))
        if key in seen:
            continue
        seen.add(key)
        fp = post_gw_fingerprint(
            spec=spec, build=build, target_gw=key, data_dir=data_dir, prod_tag=prod_tag
        )
        if not fp_index_exists(data_dir, fp, remote_listing=remote):
            out.append((key, fp))
    return out


def has_pending_post_gw(
    data_dir: Path,
    store: DataStore,
    build: BuildManifest,
    *,
    ops: ProductionOps | None = None,
    prod_tag: str | None = None,
    remote_by_fp: set[str] | frozenset[str] | None = None,
    specs: Mapping[str, ModelSpec] | None = None,
) -> bool:
    """Return True when any checked GW still needs a post_gw run."""
    return bool(
        pending_post_gw(
            data_dir,
            store,
            build,
            ops=ops,
            prod_tag=prod_tag,
            remote_by_fp=remote_by_fp,
            specs=specs,
        )
    )


def run_post_gw(
    data_dir: Path,
    key: GWKey,
    *,
    build: BuildManifest,
    fp: str | None = None,
    ops: ProductionOps | None = None,
    prod_tag: str | None = None,
    settings: Settings | None = None,
    notify: bool = True,
    decisions: pl.DataFrame | None = None,
    line_decisions: Mapping[str, pl.DataFrame] | None = None,
    n_fixtures: int | None = None,
    rank_snapshot: OverallRankSnapshot | None = None,
    specs: Mapping[str, ModelSpec] | None = None,
    post: Any | None = None,
    push: bool = True,
    entry_history: Mapping[str, Any] | None = None,
    fpl_average: float | None = None,
    fpl_highest: float | None = None,
    rank_change: float | None = None,
    entry_picks: Mapping[int, Mapping[str, Any]] | None = None,
    entry_transfers: Sequence[Mapping[str, Any]] | None = None,
    error_attribution_driver: AnalysisDriver | None = None,
    signal_screen_driver: AnalysisDriver | None = None,
) -> PostGwResult:
    """Write one post_gw analysis run (skip when ``by_fp`` already has ``fp``).

    Args:
        line_decisions: Optional map of line name → decision rows (season
            history through ``key.gw``) for shadow comparison (#392). The
            primary line is always scored from ``decisions`` / ledger. When
            ``None``, candidate lines are loaded from their T-90m official
            pointers (``fplt.automation.post_gw_lines``, #496); pass ``{}``
            to score the primary only. A candidate whose inputs fail is left
            out of the run and returned in ``PostGwResult.failures`` (F7).
        error_attribution_driver: Optional hook producing an
            ``ErrorAttributionSchema`` table (#486); resolved lazily via
            ``resolve_error_attribution_driver`` when ``None``.
        signal_screen_driver: Optional hook producing a ``SignalScreenSchema``
            table (#487); resolved lazily when ``None``. With no driver, thin
            history, or a driver error, an empty schema-valid table is written.

    Raises:
        ValueError: Unchecked GW or missing decisions for the primary model.
        PostGwInputError: The primary line's own pointer history is broken.
    """
    cfg = get_settings() if settings is None else settings
    prod = load_production_ops() if ops is None else ops
    primary = prod.primary_line()
    spec_map = load_model_specs() if specs is None else specs
    spec = spec_map[primary.spec]
    digest = fp or post_gw_fingerprint(
        spec=spec, build=build, target_gw=key, data_dir=data_dir, prod_tag=prod_tag
    )
    if fp_index_exists(data_dir, digest):
        return PostGwResult(
            key=key, run_id=None, fp=digest, skipped=True, notified=False
        )
    store = DataStore(data_dir)
    deadline = _checked_deadline(store, key)
    frame = (decisions if decisions is not None else read_decisions(data_dir)).filter(
        pl.col("season") == key.season
    )
    try:
        model_id, model_frame = _model_frame(frame, spec.model_id, key)
    except NoDecisionsError:
        if decisions is not None:
            raise
        model_id, model_frame = _pointer_frame(data_dir, store, primary.line, key)
    fixtures_n = n_fixtures if n_fixtures is not None else _n_fixtures(store, key)
    snap = rank_snapshot or load_latest_overall_rank(data_dir / "raw", key.season)
    history = score_gameweeks(
        model_frame.filter(pl.col("gw") <= key.gw),
        n_fixtures_by_gw={key.gw: fixtures_n} if fixtures_n is not None else None,
        rank_snapshot=snap,
    )
    if history.filter(pl.col("gw") == key.gw).is_empty():
        raise ValueError(f"no scored week for {key}")
    std = rollup_season_to_date(history, through_gw=key.gw)
    picks = model_frame.filter(pl.col("gw") == key.gw)
    score = score_gameweek_decisions(
        model_frame,
        gw=key.gw,
        model_id=model_id,
        n_fixtures=fixtures_n,
        rank_snapshot=snap,
    )
    scorecard, attribution = _tables(
        data_dir,
        key,
        picks,
        score,
        primary.line,
        model_id,
        fpl_average=fpl_average,
        fpl_highest=fpl_highest,
        rank_change=rank_change,
        entry_history=entry_history,
    )
    failures: tuple[PostGwInputError, ...] = ()
    if line_decisions is None:
        # #496: candidate lines come from their official pointers / plan runs.
        loaded = candidate_line_decisions(data_dir, prod, key, store=store)
        line_decisions, failures = loaded.decisions, loaded.failures
    no_decision = slate_failures(data_dir, key)
    if entry_picks:
        # The team the manager actually played, scored beside every line.
        actual = _actual_line(
            data_dir, store, key, primary.line, entry_picks, entry_transfers
        )
        if actual is not None:
            line_decisions = {**line_decisions, ACTUAL_LINE: actual}
    line_cmp = _line_comparison(
        primary_line=primary.line,
        primary_decisions=model_frame.filter(pl.col("gw") <= key.gw),
        primary_model_id=model_id,
        line_decisions=line_decisions,
        through_gw=key.gw,
        n_fixtures_by_gw={key.gw: fixtures_n} if fixtures_n is not None else None,
    )
    forecast_model = _official_model_id(
        data_dir, key, line=primary.line, default=spec.model_id
    )
    misses = _biggest_misses(
        data_dir,
        key,
        model_id=forecast_model,
        line=primary.line,
        deadline=deadline,
    )
    shared, groups = split_forecast_lines(data_dir, prod, key, spec_map, line_decisions)
    forecast_scores, forecast_agg = _forecast_eval(
        data_dir,
        key,
        model_id=forecast_model,
        line=primary.line,
        decisions=model_frame,
        extra_selected=shared,
    )
    line_fscores, line_fagg = _line_forecast_evals(data_dir, key, groups)
    point_scores, point_agg = line_point_eval(data_dir, key, prod, spec_map)
    ctx = AnalysisContext(
        data_dir=data_dir,
        key=key,
        model_id=model_id,
        line=primary.line,
        n_scored_gws=history.select(pl.col("gw").n_unique()).item(),
        forecast_scores=forecast_scores,
    )
    err_attr = _run_driver(
        "error_attribution",
        error_attribution_driver or resolve_error_attribution_driver(),
        ctx,
        columns=ERROR_ATTRIBUTION_COLUMNS,
        schema=ErrorAttributionSchema,
    )
    sig_screen = _run_driver(
        "signal_screen",
        signal_screen_driver or resolve_signal_screen_driver(),
        ctx,
        columns=SIGNAL_SCREEN_COLUMNS,
        schema=SignalScreenSchema,
    )
    names = _player_names(store, key.season)
    summary = format_post_gw_summary(
        scorecard,
        std,
        attribution,
        misses,
        forecast_agg=forecast_agg,
        line_comparison=line_cmp,
        names=names,
        squad_roles=_squad_roles(picks),
        replay=replay_coverage(
            data_dir, season=key.season, before_gw=key.gw, model_id=forecast_model
        ),
        haul_lines=haul_summary_lines(point_agg, primary=primary.line, gw=key.gw),
    )
    with RunWriter(
        data_dir,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash=spec_hash(spec),
        spec_label=spec.name,
        model_id=spec.model_id,
        as_of=[AsOfDeadline(season=key.season, gw=key.gw, deadline_utc=deadline)],
        horizon=max(1, prod.plan_horizon),
        purpose=_PURPOSE,
        tags={
            "gw": f"{key.season}-{key.gw}",
            "purpose": _PURPOSE,
            **_no_decision_tag(no_decision),
        },
        build_id=build.build_id,
        fp=digest,
        prod_tag=prod_tag,
        line=primary.line,
        squad_mode=primary.squad_mode,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("scorecard.parquet", scorecard)
        writer.write_parquet("attribution.parquet", attribution)
        writer.write_parquet("season_to_date.parquet", std)
        writer.write_parquet(WEEKLY_DECISIONS_FILE, history)
        writer.write_parquet("biggest_misses.parquet", misses)
        writer.write_parquet("forecast_scores.parquet", forecast_scores)
        writer.write_parquet("forecast_score_agg.parquet", forecast_agg)
        writer.write_parquet(LINE_FORECAST_SCORES_FILE, line_fscores)
        writer.write_parquet(LINE_FORECAST_AGG_FILE, line_fagg)
        writer.write_parquet(POINT_SCORES_FILE, point_scores)
        writer.write_parquet(POINT_AGG_FILE, point_agg)
        writer.write_parquet("line_comparison.parquet", line_cmp)
        writer.write_parquet("error_attribution.parquet", err_attr)
        writer.write_parquet("signal_screen.parquet", sig_screen)
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".md", delete=False, encoding="utf-8"
        ) as handle:
            handle.write(summary)
            tmp = Path(handle.name)
        try:
            writer.copy_file("summary.md", tmp)
        finally:
            tmp.unlink(missing_ok=True)
        # #441 / loop §2: ranked weekly brief from season-to-date tables.
        brief = build_brief(
            season=key.season,
            gw=key.gw,
            run_id=writer.run_id,
            error_attribution=err_attr,
            signal_screen=sig_screen,
            forecast_score_agg=forecast_agg,
            biggest_misses=misses,
            line_comparison=line_cmp,
            weekly_decisions=history,
        )
        write_brief(writer.path, brief, writer=writer)
        # B4: the proposer's context pack, beside the brief. Non-fatal.
        write_post_gw_context(
            writer,
            data_dir,
            season=key.season,
            gw=key.gw,
            pipeline=prod.pipeline,
            forecast_score_agg=forecast_agg,
            line_comparison=line_cmp,
            biggest_misses=misses,
            brief=brief,
        )
        run_id = writer.run_id
    if push:
        maybe_push_run(data_dir, run_id, settings=cfg)
    notified = False
    if notify:
        notified = bool(
            notify_recommendation(
                cfg,
                f"fplt post_gw {key.season} GW{key.gw}",
                format_post_gw_ntfy(
                    scorecard,
                    std,
                    misses,
                    forecast_agg=forecast_agg,
                    line_comparison=line_cmp,
                    names=names,
                ),
                post=post,
            )
        )
    return PostGwResult(
        key=key,
        run_id=run_id,
        fp=digest,
        skipped=False,
        notified=notified,
        failures=failures,
        no_decision=no_decision,
    )


def _no_decision_tag(markers: Sequence[SlateFailedMarker]) -> dict[str, str]:
    """Manifest tag ``no_decision=<line>@<gw>,…``; empty when none (F7)."""
    if not markers:
        return {}
    return {"no_decision": ",".join(f"{m.line}@{m.gw}" for m in markers)}


# Line label for replay forecast scoring: no decisions, so no selection.
REPLAY_LINE = "replay"


def post_gw_replay_fingerprint(
    *, spec: ModelSpec, build: BuildManifest, key: GWKey, predict_run_id: str
) -> str:
    """Return the fp of one replay post_gw run (#40).

    ``mode="backtest"`` keeps it apart from every live post_gw fp; the replay
    predict run and ``POST_GW_ANALYSIS_VERSION`` are part of the identity.
    """
    return run_fingerprint(
        spec=spec,
        build=build,
        target_gw=key,
        run_type="eval",
        kind="official",
        mode="backtest",
        tables=set(_OUTCOMES),
        extra={
            "purpose": _PURPOSE,
            "predict_run_id": predict_run_id,
            "analysis_version": POST_GW_ANALYSIS_VERSION,
        },
    )


def _checked_deadline(store: DataStore, key: GWKey) -> datetime:
    """Return ``key``'s UTC deadline; refuse a GW that is not data-checked."""
    gw_row = store.read("gameweeks").filter(
        (pl.col("season") == key.season)
        & (pl.col("gw") == key.gw)
        & pl.col("data_checked")
    )
    if gw_row.is_empty():
        raise ValueError(f"post_gw refuses unchecked gameweek {key}")
    deadline = gw_row["deadline_time"][0]
    if not isinstance(deadline, datetime):
        return datetime.now(UTC)
    return deadline if deadline.tzinfo is not None else deadline.replace(tzinfo=UTC)


def run_post_gw_replay(
    data_dir: Path,
    key: GWKey,
    *,
    predict_run_id: str,
    build: BuildManifest,
    settings: Settings | None = None,
    push: bool = True,
) -> PostGwResult:
    """Score one replay predict run as a forecast-only post_gw run (#40).

    Writes ``forecast_scores``, ``forecast_score_agg`` (season-to-date over
    earlier post_gw runs, live winning over replay per GW), ``biggest_misses``
    and ``summary.md``. No scorecard / line comparison: no decision was made.
    The run is ``kind=official`` (data bucket, beside live post_gw history),
    ``mode=backtest`` and tagged ``source=replay``; a GW whose fp is already
    in ``by_fp`` is skipped.

    Args:
        data_dir: Local data root (staged outcomes + the predict run).
        key: Gameweek replayed.
        predict_run_id: Replay predict run from ``replay_forecasts``.
        build: Curated build for the fingerprint and manifest.
        settings: Optional settings for the push.
        push: Push the finished run when a bucket is configured.

    Returns:
        The written (or skipped) run.

    Raises:
        ValueError: The predict run is not a replay of ``key``, its spec is
            unknown, or ``key`` is not data-checked.
    """
    predict = load_run_manifest(data_dir, predict_run_id)
    if not is_replay_run(predict):
        raise ValueError(f"run {predict_run_id} is not a replay predict run")
    as_of = predict.as_of[0]
    if (as_of.season, as_of.gw) != (key.season, key.gw):
        raise ValueError(f"run {predict_run_id} predicts {as_of.season} gw{as_of.gw}")
    specs = load_model_specs()
    if predict.spec_label not in specs:
        raise ValueError(f"unknown model spec {predict.spec_label!r}")
    spec = specs[predict.spec_label]
    digest = post_gw_replay_fingerprint(
        spec=spec, build=build, key=key, predict_run_id=predict_run_id
    )
    if fp_index_exists(data_dir, digest):
        return PostGwResult(
            key=key, run_id=None, fp=digest, skipped=True, notified=False
        )
    deadline = _checked_deadline(DataStore(data_dir), key)
    no_picks = pl.DataFrame(schema={"gw": pl.Int64(), "player_key": pl.Int64()})
    scores, agg = _forecast_eval(
        data_dir,
        key,
        model_id=predict.model_id,
        line=REPLAY_LINE,
        decisions=no_picks,
        predict_run_id=predict_run_id,
    )
    misses = _biggest_misses(
        data_dir,
        key,
        model_id=predict.model_id,
        line=REPLAY_LINE,
        deadline=deadline,
        predict_run_id=predict_run_id,
    )
    degraded = predict.tags.get(DEGRADED_INPUTS_TAG)
    tags = {
        "gw": f"{key.season}-{key.gw}",
        "purpose": _PURPOSE,
        SOURCE_TAG: REPLAY_SOURCE,
        "predict_run_id": predict_run_id,
    }
    if degraded:
        tags[DEGRADED_INPUTS_TAG] = degraded
    summary = format_replay_summary(
        key, model_id=predict.model_id, spec_name=spec.name, degraded=degraded
    )
    summary += "\n".join(["", "## Forecast scores", "", *_forecast_summary_lines(agg)])
    with RunWriter(
        data_dir,
        kind="official",
        mode="backtest",
        run_type="eval",
        spec_hash=predict.spec_hash,
        spec_label=spec.name,
        model_id=predict.model_id,
        as_of=[AsOfDeadline(season=key.season, gw=key.gw, deadline_utc=deadline)],
        horizon=1,
        purpose=_PURPOSE,
        parent_run_id=predict_run_id,
        line=REPLAY_LINE,
        tags=tags,
        build_id=build.build_id,
        fp=digest,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("forecast_scores.parquet", scores)
        writer.write_parquet("forecast_score_agg.parquet", agg)
        writer.write_parquet("biggest_misses.parquet", misses)
        writer.write_text("summary.md", summary + "\n")
        run_id = writer.run_id
    if push:
        maybe_push_run(data_dir, run_id, settings=settings)
    return PostGwResult(
        key=key, run_id=run_id, fp=digest, skipped=False, notified=False
    )


def format_replay_summary(
    key: GWKey, *, model_id: str, spec_name: str, degraded: str | None
) -> str:
    """Return the ``summary.md`` header of a replay post_gw run (#40)."""
    lines = [
        f"# Post-GW replay — {key.season} GW{key.gw}",
        "",
        f"Forecasts replayed after the fact with **{spec_name}** (`{model_id}`) "
        "from the PIT view at T−90m. No decisions were made, so there is no "
        "scorecard or line comparison.",
    ]
    if degraded:
        lines.extend(
            [
                "",
                f"**Inputs degraded** (`{degraded}`): FPL news / chance flags were "
                "not captured live for this GW, so the availability gate was "
                "inert; minutes calibration understates live quality.",
            ]
        )
    return "\n".join(lines) + "\n"


def run_pending_post_gw(
    data_dir: Path,
    store: DataStore,
    build: BuildManifest,
    *,
    ops: ProductionOps | None = None,
    prod_tag: str | None = None,
    settings: Settings | None = None,
    notify: bool = True,
    remote_by_fp: set[str] | frozenset[str] | None = None,
    decisions: pl.DataFrame | None = None,
    line_decisions: Mapping[str, pl.DataFrame] | None = None,
    post: Any | None = None,
    push: bool = True,
    remote: Remote | None = None,
    fpl: FPLClient | None = None,
) -> list[PostGwResult]:
    """Write post_gw runs for every pending checked gameweek.

    Args:
        remote: Data remote to hydrate T-90m pointers and their runs from
            before the pending check (``hydrate_official_history``). The ops
            tick passes its data remote; ``None`` skips hydration.
        fpl: FPL client for the scorecard's live context (GW average /
            highest, entry rank history, overall-rank ladder), fetched once
            when any GW is pending (``fetch_gw_context``). ``None`` falls back
            to local raw captures.

    Returns:
        One result per pending GW that ran or failed. A GW whose primary
        inputs fail (``PostGwInputError``) gets ``run_id=None`` and the error
        in ``failures``; the caller raises ``PostGwFailedError`` (F7).
    """
    if remote is not None:
        _hydrate_checked(data_dir, store, remote)
    results: list[PostGwResult] = []
    skipped: list[NoDecisionsError] = []
    prod = load_production_ops() if ops is None else ops
    pending = pending_post_gw(
        data_dir, store, build, ops=prod, prod_tag=prod_tag, remote_by_fp=remote_by_fp
    )
    # A fingerprint change (spec flip, analysis version) re-scores every
    # checked GW. Only the latest one is news; earlier weeks stay quiet.
    latest = _latest_checked_gw(store, prod)
    context = GwContext()
    if fpl is not None and pending:
        cfg = settings if settings is not None else get_settings()
        context = fetch_gw_context(
            fpl, entry_id=cfg.entry_id, through_gw=max(key.gw for key, _ in pending)
        )
    for key, fp in pending:
        scores = bootstrap_payload_event_scores(context.bootstrap, key.gw)
        avg, highest = scores if scores is not None else (None, None)
        try:
            results.append(
                run_post_gw(
                    data_dir,
                    key,
                    build=build,
                    fp=fp,
                    ops=prod,
                    prod_tag=prod_tag,
                    settings=settings,
                    notify=notify and latest is not None and key.gw == latest,
                    decisions=decisions,
                    line_decisions=line_decisions,
                    post=post,
                    push=push,
                    rank_snapshot=context.rank_snapshot,
                    entry_history=context.entry_history,
                    fpl_average=avg,
                    fpl_highest=highest,
                    entry_picks={
                        gw: payload
                        for gw, payload in context.entry_picks.items()
                        if gw <= key.gw
                    },
                    entry_transfers=context.entry_transfers,
                )
            )
        except NoDecisionsError as exc:
            # Expected for old gameweeks; one summary WARNING instead of a
            # traceback per gameweek (#558). Details stay at DEBUG.
            skipped.append(exc)
            logger.debug("post_gw: skipped %s: %s", key, exc, exc_info=True)
        except PostGwInputError as exc:
            # F7: no run for this GW (retried next tick); later GWs still run.
            logger.exception("%s", exc)
            results.append(
                PostGwResult(
                    key=key,
                    run_id=None,
                    fp=fp,
                    skipped=False,
                    notified=False,
                    failures=(exc,),
                )
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.exception("post_gw: failed for %s: %s", key, exc)
    if skipped:
        models = sorted({exc.model_id for exc in skipped})
        logger.warning(
            "post_gw: skipped %d gameweeks (no saved decisions for model %s): %s",
            len(skipped),
            ", ".join(models),
            format_gw_ranges([exc.key for exc in skipped]),
        )
    return results


def _latest_checked_gw(store: DataStore, ops: ProductionOps) -> int | None:
    """Latest data-checked GW at or after ``catch_up_from_gw``, or ``None``."""
    season = current_season(store)
    if season is None:
        return None
    frame = store.read("gameweeks").filter(
        pl.col("data_checked")
        & (pl.col("season") == season)
        & (pl.col("gw") >= ops.catch_up_from_gw)
    )
    if frame.is_empty():
        return None
    raw = frame.get_column("gw").max()
    if isinstance(raw, bool) or not isinstance(raw, int):
        return None
    return raw


def _hydrate_checked(data_dir: Path, store: DataStore, remote: Remote) -> None:
    """Pull T-90m pointers / runs for all the current season's checked GWs.

    All of them, not only pending ones: the season history needs GW1 onwards.
    """
    season = current_season(store)
    if season is None:
        return
    gws = (
        store.read("gameweeks")
        .filter(pl.col("data_checked") & (pl.col("season") == season))["gw"]
        .unique()
        .sort()
        .to_list()
    )
    hydrate_official_history(data_dir, remote, season=season, gws=gws)


def format_post_gw_summary(
    scorecard: pl.DataFrame,
    season_to_date: pl.DataFrame,
    attribution: pl.DataFrame,
    biggest_misses: pl.DataFrame | None = None,
    forecast_agg: pl.DataFrame | None = None,
    line_comparison: pl.DataFrame | None = None,
    names: Mapping[int, str] | None = None,
    squad_roles: Mapping[int, str] | None = None,
    replay: ReplayCoverage | None = None,
    haul_lines: Sequence[str] = (),
) -> str:
    """Render ``summary.md`` with season-to-date first, then this GW.

    Args:
        scorecard: ``PostGwScorecardSchema`` rows for the GW.
        season_to_date: Season rollup rows (first row is shown).
        attribution: ``PostGwAttributionSchema`` rows.
        biggest_misses: ``PostGwBiggestMissSchema`` rows.
        forecast_agg: ``ForecastScoreAggSchema`` rows.
        line_comparison: ``LineComparisonSchema`` rows.
        names: ``player_key`` → web name for the misses (falls back to the key).
        squad_roles: ``player_key`` → ``XI`` / ``bench`` for the primary
            line's squad, so misses on players we held stand out.
        replay: Earlier GWs in the forecast aggregate that come only from
            post-GW replay runs (#40); named under the forecast scores.
        haul_lines: ``haul_summary_lines`` bullets; no section when empty.
    """
    if scorecard.is_empty():
        return "_No post_gw scorecard._\n"
    gw, season = int(scorecard["gw"][0]), str(scorecard["season"][0])
    lines = [f"# Post-GW analysis — {season} GW{gw}", "", "## Season to date", ""]
    if season_to_date.is_empty():
        lines.append("_No season-to-date rows._")
    else:
        r = season_to_date.row(0, named=True)
        lines.append(
            f"- **{r['model_id']}** through GW{int(r['through_gw'])}: "
            f"{int(r['season_points'])} pts "
            f"(plan EV Σ {float(r['plan_ev_sum']):.1f})"
        )
    cmp = line_comparison if line_comparison is not None else empty_line_comparison()
    if not cmp.is_empty():
        lines.extend(["", "## Lines (chips / ex-chips)", ""])
        lines.extend(_line_comparison_summary_lines(cmp, gw=gw))
    lines.extend(["", "## This gameweek", ""])
    for r in scorecard.iter_rows(named=True):
        pmf = r.get("pmf_percentile")
        ex = r.get("realised_ex_chips")
        delta = float(r["realised_minus_plan_ev"])
        lines.append(
            f"- **{r['model_id']}** ({r['gw_kind']}): "
            f"{int(r['realised_points'])} pts "
            f"(exp {float(r['plan_ev']):.1f}, Δ {delta:+.1f}; "
            f"PMF {'-' if pmf is None else f'{float(pmf):.0%}'}; "
            f"chip {r.get('chip') or '-'}; "
            f"ex-chips {'-' if ex is None else ex})"
        )
        avg, high, moved = (
            r.get("fpl_average"),
            r.get("fpl_highest"),
            r.get("rank_change"),
        )
        if avg is not None or high is not None or moved is not None:
            lines.append(
                f"- FPL average {'-' if avg is None else f'{float(avg):.0f}'}; "
                f"highest {'-' if high is None else f'{float(high):.0f}'}; "
                f"rank change {'-' if moved is None else f'{float(moved):+,.0f}'}"
            )
    if not attribution.is_empty():
        lines.extend(["", "## Decision attribution", ""])
        for r in attribution.iter_rows(named=True):
            cv = r.get("chip_value")
            lines.append(
                f"- luck {float(r['luck_vs_model']):+.1f}; "
                f"cap {int(r['captaincy_regret'])}; "
                f"XI/bench {int(r['xi_bench_regret'])}; "
                f"xfer {int(r['transfer_regret'])}; "
                f"chip {'-' if cv is None else f'{float(cv):+.1f}'}; "
                f"regret {int(r['regret'])}"
            )
    misses = biggest_misses if biggest_misses is not None else empty_biggest_misses()
    if not misses.is_empty():
        lines.extend(["", "## Biggest misses", ""])
        label, roles = names or {}, squad_roles or {}
        for r in misses.iter_rows(named=True):
            flag = " T90" if bool(r["predictable_at_T90"]) else ""
            player = int(r["player_key"])
            role = roles.get(player)
            held = f" **[our {role}]**" if role else ""
            lines.append(
                f"- #{int(r['rank'])} {label.get(player, f'player {player}')}{held} "
                f"({r['reason']}{flag}): "
                f"actual {int(r['actual_pts'])} vs xPts {float(r['xpts']):.1f} "
                f"(Δ {float(r['signed_error']):+.1f})"
            )
    agg = forecast_agg if forecast_agg is not None else empty_forecast_score_agg()
    if not agg.is_empty():
        lines.extend(["", "## Forecast scores (STD)", ""])
        note = replay_note(replay, season=season)
        if note:
            lines.extend([note, ""])
        lines.extend(_forecast_summary_lines(agg))
    if haul_lines:
        lines.extend(["", "## Big scores (chance of 10+ points)", ""])
        lines.append(
            "_Log loss this GW, lower is better. A gain above 0 means better "
            "than production. One big score given a 0% chance moves log loss a "
            "lot, so check that the Brier gain agrees._"
        )
        lines.extend(["", *haul_lines])
    lines.append("")
    return "\n".join(lines)


def replay_note(replay: ReplayCoverage | None, *, season: str) -> str | None:
    """Return the summary line naming replayed GWs in the aggregate, if any."""
    if replay is None or not replay.replayed:
        return None
    keys = [GWKey(season, gw) for gw in replay.replayed]
    note = f"_Includes GW{format_gw_ranges(keys)} replayed after the fact (no live run)"
    if replay.degraded:
        bad = [GWKey(season, gw) for gw in replay.degraded]
        note += f"; inputs degraded GW{format_gw_ranges(bad)}"
    return note + "._"


def format_post_gw_ntfy(
    scorecard: pl.DataFrame,
    season_to_date: pl.DataFrame,
    biggest_misses: pl.DataFrame | None = None,
    forecast_agg: pl.DataFrame | None = None,
    line_comparison: pl.DataFrame | None = None,
    names: Mapping[int, str] | None = None,
) -> str:
    """Return one ntfy line for a post_gw run (``names``: key → web name)."""
    if scorecard.is_empty():
        return "post_gw: no scorecard"
    r = scorecard.row(0, named=True)
    std = (
        int(season_to_date["season_points"][0]) if not season_to_date.is_empty() else 0
    )
    pmf = r.get("pmf_percentile")
    # ``realised_points`` scores the *recommended* plan, not the squad the
    # manager played; lead with the manager's own points when we have them.
    mine = _actual_ntfy(line_comparison, r)
    line = (
        f"GW{int(r['gw'])}: {mine + '; ' if mine else ''}"
        f"plan {int(r['realised_points'])} pts "
        f"(exp {float(r['plan_ev']):.0f}, "
        f"{'-' if pmf is None else f'{float(pmf):.0%}'} PMF); plan season {std}"
    )
    squads = decision_line_points_clause(line_comparison, gw=int(r["gw"]))
    if squads is not None:
        line += f"; {squads}"
    misses = biggest_misses if biggest_misses is not None else empty_biggest_misses()
    if not misses.is_empty():
        m = misses.row(0, named=True)
        player = int(m["player_key"])
        who = (names or {}).get(player, f"player {player}")
        # Largest |actual - xPts| for any player (held or not); spell it out.
        line += (
            f"; biggest miss: {who} scored {int(m['actual_pts'])} vs "
            f"{float(m['xpts']):.1f} expected "
            f"({float(m['signed_error']):+.0f}, {str(m['reason']).replace('_', ' ')})"
        )
    agg = forecast_agg if forecast_agg is not None else empty_forecast_score_agg()
    rps = agg.filter((pl.col("metric") == "mean_rps") & (pl.col("slice") == "all"))
    if not rps.is_empty():
        line += f"; RPS {float(rps['value'][0]):.3f}"
    return line


def _line_comparison(
    *,
    primary_line: str,
    primary_decisions: pl.DataFrame,
    primary_model_id: str,
    line_decisions: Mapping[str, pl.DataFrame] | None,
    through_gw: int,
    n_fixtures_by_gw: Mapping[int, int] | None,
) -> pl.DataFrame:
    """Score primary (+ optional shadow lines) into ``line_comparison``."""
    weeks = score_line_weeks(
        primary_decisions,
        line=primary_line,
        model_id=primary_model_id,
        n_fixtures_by_gw=n_fixtures_by_gw,
    )
    if line_decisions:
        frames = [weeks]
        for name, frame in sorted(line_decisions.items()):
            if name == primary_line or frame.is_empty():
                continue
            part = frame.filter(pl.col("gw") <= through_gw)
            if part.is_empty():
                continue
            # A refit stores a new model_id on later plan rows. The season is
            # one series, labelled with the model of the line's latest decision
            # (for a GW it decided, the same rule as ``_pointer_frame``). Two
            # models on that GW itself still raises.
            labelled = _label_line_series(part, through_gw)
            frames.append(
                score_line_weeks(
                    labelled,
                    line=name,
                    model_id=str(labelled["model_id"][0]),
                    n_fixtures_by_gw=n_fixtures_by_gw,
                )
            )
        weeks = pl.concat(frames, how="diagonal_relaxed")
    return compare_lines(weeks, primary_line=primary_line, through_gw=through_gw)


def _label_line_series(decisions: pl.DataFrame, through_gw: int) -> pl.DataFrame:
    """Relabel ``decisions`` with the single model of the line's latest decision.

    That is ``through_gw``, or the last GW before it that the line decided: a
    candidate has no row for a GW whose slate failed or never ran.

    Raises:
        ValueError: No row at or before ``through_gw``, or the latest decided
            GW contains more than one ``model_id``.
    """
    played = decisions.filter(pl.col("gw") <= through_gw)
    week = played.filter(pl.col("gw") == pl.col("gw").max())
    models = sorted(str(m) for m in week["model_id"].unique().to_list())
    if len(models) != 1:
        raise ValueError(
            f"line decisions through gw={through_gw} need one model_id on the "
            f"latest decided GW, got {models}"
        )
    return decisions.with_columns(pl.lit(str(models[0])).alias("model_id"))


def _line_season_points(
    cmp: pl.DataFrame, *, line: str, gw: int, adjusted: bool
) -> int:
    """Sum one line's realised points through ``gw`` for one chip definition."""
    part = cmp.filter(
        (pl.col("line") == line)
        & (pl.col("gw") <= gw)
        & (pl.col("chip_adjusted") == adjusted)
    )
    if part.is_empty():
        raise ValueError(
            f"no line_comparison rows for line={line} season gw<={gw} "
            f"chip_adjusted={adjusted}"
        )
    return int(part["realised_points"].sum())


def _line_comparison_summary_lines(cmp: pl.DataFrame, *, gw: int) -> list[str]:
    """Format each line's points, model, and season total for ``gw``."""
    week = cmp.filter(pl.col("gw") == gw)
    if week.is_empty():
        return ["_No line comparison rows._"]
    out: list[str] = []
    for adjusted, label in ((False, "chips"), (True, "ex-chips")):
        part = week.filter(pl.col("chip_adjusted") == adjusted).sort("weekly_diff")
        for r in part.iter_rows(named=True):
            lo, hi = r.get("ci_lo"), r.get("ci_hi")
            ci = (
                "-"
                if lo is None or hi is None
                else f"[{float(lo):+.1f}, {float(hi):+.1f}]"
            )
            flag = " WC" if bool(r["wildcard_active"]) else ""
            season_pts = _line_season_points(
                cmp, line=str(r["line"]), gw=gw, adjusted=adjusted
            )
            out.append(
                f"- **{r['line']}** ({r['model_id']}, {label}{flag}): "
                f"{int(r['realised_points'])} pts, "
                f"Δ {int(r['weekly_diff']):+d}; "
                f"season {season_pts} "
                f"(STD {int(r['cumulative_diff']):+d}) {ci}"
            )
    return out


def _actual_ntfy(
    line_comparison: pl.DataFrame | None, scorecard_row: Mapping[str, Any]
) -> str | None:
    """Return ``you N pts (avg A, rank ↑C)`` for the manager's real squad.

    ``None`` when ``line_comparison`` has no ``actual`` line for the GW (no
    entry picks captured). The average and rank change come from the scorecard
    and are omitted when unknown.
    """
    if line_comparison is None or line_comparison.is_empty():
        return None
    gw = int(scorecard_row["gw"])
    week = line_comparison.filter(
        (pl.col("gw") == gw)
        & (pl.col("line") == ACTUAL_LINE)
        & (~pl.col("chip_adjusted"))
    )
    if week.is_empty():
        return None
    extras: list[str] = []
    avg = scorecard_row.get("fpl_average")
    if avg is not None:
        extras.append(f"avg {float(avg):.0f}")
    moved = scorecard_row.get("rank_change")
    if moved is not None and float(moved) != 0:
        extras.append(
            f"rank {'↑' if float(moved) > 0 else '↓'}{abs(float(moved)):,.0f}"
        )
    tail = f" ({', '.join(extras)})" if extras else ""
    return f"you {int(week['realised_points'][0])} pts{tail}"


def _pointer_frame(
    data_dir: Path, store: DataStore, line: str, key: GWKey
) -> tuple[str, pl.DataFrame]:
    """Primary decisions from the line's own T-90m pointers (the real squads).

    The replay ledger has no rows for a model that was just promoted, so a
    production flip used to leave every past GW without a post_gw run. The
    pointers record what the primary line actually played each week. Rows are
    labelled with the model that made the ``key.gw`` decision so the season
    history scores as one series across flips.

    Raises:
        NoDecisionsError: No usable pointer for ``key.gw``.
    """
    history = line_decision_history(data_dir, key, line=line, store=store)
    week = None if history is None else history.filter(pl.col("gw") == key.gw)
    if history is None or week is None or week.is_empty():
        raise NoDecisionsError(f"line={line}", key)
    mid = str(week["model_id"][0])
    logger.info("post_gw: %s decisions for %s from official pointers", line, key)
    return mid, history.with_columns(pl.lit(mid).alias("model_id"))


def _model_frame(
    frame: pl.DataFrame, model_id: str, key: GWKey
) -> tuple[str, pl.DataFrame]:
    part = frame.filter(pl.col("model_id") == model_id)
    if not part.filter(pl.col("gw") == key.gw).is_empty():
        return model_id, part
    models = frame["model_id"].unique().to_list() if not frame.is_empty() else []
    if len(models) != 1:
        raise NoDecisionsError(model_id, key)
    mid = str(models[0])
    return mid, frame.filter(pl.col("model_id") == mid)


def _tables(
    data_dir: Path,
    key: GWKey,
    picks: pl.DataFrame,
    score: Any,
    line: str,
    model_id: str,
    *,
    fpl_average: float | None = None,
    fpl_highest: float | None = None,
    rank_change: float | None = None,
    entry_history: Mapping[str, Any] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    chip = _chip(picks)
    hit = float(picks["hit"][0])
    ex: int | None
    try:
        ex = (
            None
            if picks.filter(pl.col("in_xi")).is_empty()
            else score_ex_chips(picks, hit=hit)
        )
    except ValueError:
        # Free Hit without a recoverable pre-FH fifteen (incomplete ledger).
        ex = None
    regret = (
        None if picks.filter(pl.col("in_xi")).is_empty() else component_regret(picks)
    )
    chip_value = None
    if chip is not None and chip != "wildcard" and ex is not None:
        chip_value = float(score.realised_points) - float(ex)
    avg, highest = fpl_average, fpl_highest
    if avg is None or highest is None:
        boot_avg, boot_hi = bootstrap_event_scores(data_dir / "raw", key.season, key.gw)
        avg = boot_avg if avg is None else avg
        highest = boot_hi if highest is None else highest
    rank_delta = rank_change
    if rank_delta is None:
        rank_delta = rank_change_from_history(entry_history, key.gw)
    scorecard = require_dataframe(
        PostGwScorecardSchema.validate(
            pl.DataFrame(
                [
                    {
                        "model_id": score.model_id,
                        "season": score.season,
                        "gw": score.gw,
                        "gw_kind": score.gw_kind,
                        "plan_ev": score.plan_ev,
                        "realised_points": score.realised_points,
                        "realised_minus_plan_ev": score.realised_minus_plan_ev,
                        "pmf_percentile": _pmf_pct(
                            data_dir,
                            key,
                            picks,
                            realised=score.realised_points,
                            line=line,
                            model_id=model_id,
                        ),
                        "fpl_average": avg,
                        "fpl_highest": highest,
                        "rank_change": rank_delta,
                        "season_points_to_date": score.season_points_to_date,
                        "points_at_rank": score.points_at_rank,
                        "percentile": score.percentile,
                        "realised_ex_chips": ex,
                        "chip": chip,
                    }
                ]
            )
        )
    )
    attribution = require_dataframe(
        PostGwAttributionSchema.validate(
            pl.DataFrame(
                [
                    {
                        "model_id": score.model_id,
                        "season": score.season,
                        "gw": score.gw,
                        "gw_kind": score.gw_kind,
                        "plan_ev": score.plan_ev,
                        "realised_points": score.realised_points,
                        "luck_vs_model": float(score.realised_minus_plan_ev),
                        "captaincy_regret": score.captaincy_regret,
                        "xi_bench_regret": (
                            0 if regret is None else int(regret["xi_bench_regret"][0])
                        ),
                        "transfer_regret": (
                            0 if regret is None else int(regret["transfer_regret"][0])
                        ),
                        "chip_timing_regret": (
                            None
                            if regret is None or regret["chip_timing_regret"][0] is None
                            else int(regret["chip_timing_regret"][0])
                        ),
                        "hindsight_best": score.hindsight_best,
                        "regret": score.regret,
                        "hit": score.hit,
                        "hit_payback_to_date": score.hit_payback_to_date,
                        "chip_value": chip_value,
                        "intervention_delta": None,
                    }
                ]
            )
        )
    )
    return scorecard, attribution


def _n_fixtures(store: DataStore, key: GWKey) -> int | None:
    """Distinct fixtures in ``key``'s GW (staged rows are per snapshot)."""
    try:
        fixtures = store.read("fixtures")
    except (OSError, KeyError, ValueError):
        return None
    if fixtures.is_empty() or "gw" not in fixtures.columns:
        return None
    part = fixtures.filter((pl.col("season") == key.season) & (pl.col("gw") == key.gw))
    # Staged ``fixtures`` keeps one row per capture, so GW13 had ~6000 rows
    # for its 10 fixtures and every GW was labelled a double.
    return int(part["fixture_id"].n_unique()) if not part.is_empty() else 0


def _actual_line(
    data_dir: Path,
    store: DataStore,
    key: GWKey,
    line: str,
    entry_picks: Mapping[int, Mapping[str, Any]],
    entry_transfers: Sequence[Mapping[str, Any]] | None,
) -> pl.DataFrame | None:
    """``actual`` decision rows through ``key.gw`` (``None`` when unusable)."""
    players = latest_rows(
        _optional_table(store, "players"), "player_key", season=key.season
    )
    if players.is_empty():
        return None
    xpts_parts: list[pl.DataFrame] = []
    for gw in sorted(entry_picks):
        pred = _official_predictions(data_dir, GWKey(key.season, gw), line=line)
        if {"player_key", "xpts"} <= set(pred.columns):
            xpts_parts.append(
                pred.group_by("player_key")
                .agg(pl.col("xpts").sum())
                .with_columns(pl.lit(gw, dtype=pl.Int64).alias("gw"))
            )
    return actual_decisions(
        season=key.season,
        picks_by_gw=dict(entry_picks),
        transfers=entry_transfers,
        players=players,
        outcomes=gw_outcomes(store, key),
        xpts=pl.concat(xpts_parts) if xpts_parts else None,
    )


def _player_names(store: DataStore, season: str) -> dict[int, str]:
    """Latest ``web_name`` per ``player_key`` for ``season`` (empty on error)."""
    try:
        players = store.read("players")
    except (OSError, KeyError, ValueError):
        return {}
    latest = latest_rows(players, "player_key", season=season)
    if latest.is_empty() or "web_name" not in latest.columns:
        return {}
    return {
        int(k): str(v)
        for k, v in latest.select("player_key", "web_name").iter_rows()
        if v is not None
    }


def _squad_roles(picks: pl.DataFrame) -> dict[int, str]:
    """``player_key`` → ``XI`` / ``bench`` for the primary line's kept squad."""
    if picks.is_empty() or not {"player_key", "in_xi"} <= set(picks.columns):
        return {}
    kept = picks.filter(~pl.col("sold")) if "sold" in picks.columns else picks
    return {
        int(k): ("XI" if xi else "bench")
        for k, xi in kept.select("player_key", "in_xi").iter_rows()
    }


def _biggest_misses(
    data_dir: Path,
    key: GWKey,
    *,
    model_id: str,
    line: str,
    deadline: datetime,
    predict_run_id: str | None = None,
) -> pl.DataFrame:
    """Rank biggest misses from official (or ``predict_run_id``) predictions."""
    store = DataStore(data_dir)
    predictions = _official_predictions(data_dir, key, line=line, run_id=predict_run_id)
    if predictions.is_empty():
        return empty_biggest_misses()
    try:
        outcomes = store.read("player_fixture_outcomes")
    except (OSError, KeyError, ValueError):
        return empty_biggest_misses()
    return compute_biggest_misses(
        model_id=model_id,
        key=key,
        predictions=predictions,
        outcomes=outcomes,
        stats=_optional_table(store, "player_fixture_stats"),
        fixtures=_optional_table(store, "fixtures"),
        player_status=_optional_table(store, "player_status"),
        predicted_lineups=_optional_table(store, "predicted_lineups"),
        deadline=deadline,
        player_injuries=_optional_table(store, "player_injuries"),
    )


def _forecast_eval(
    data_dir: Path,
    key: GWKey,
    *,
    model_id: str,
    line: str,
    decisions: pl.DataFrame,
    extra_selected: Mapping[str, pl.DataFrame] | None = None,
    scores_file: str = "forecast_scores.parquet",
    predict_run_id: str | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build ``forecast_scores`` + STD aggregations for one post_gw run.

    ``extra_selected`` adds ``selected_lines`` flags (and ``line=`` selection
    slices) for other lines that share this predict run (#496).
    ``scores_file`` names the prior-run table read for season-to-date.
    ``predict_run_id`` reads that run instead of the line's T-90m pointer
    (post-GW replay, #40).
    """
    store = DataStore(data_dir)
    predictions = _official_predictions(data_dir, key, line=line, run_id=predict_run_id)
    pmf = _official_points_pmf(data_dir, key, line=line, run_id=predict_run_id)
    if predictions.is_empty() or pmf.is_empty():
        return empty_forecast_scores(), empty_forecast_score_agg()
    try:
        outcomes = store.read("player_fixture_outcomes")
    except (OSError, KeyError, ValueError):
        return empty_forecast_scores(), empty_forecast_score_agg()
    meta = _player_meta(store, key.season)
    clim = _climatology_from_store(store, key, meta=meta)
    picks = decisions.filter(pl.col("gw") == key.gw)
    if "sold" in picks.columns:
        picks = picks.filter(~pl.col("sold"))
    selected = {line: set(picks["player_key"].to_list())}
    for name, frame in sorted((extra_selected or {}).items()):
        part = frame.filter(pl.col("gw") == key.gw)
        if "sold" in part.columns:
            part = part.filter(~pl.col("sold"))
        selected[name] = set(part["player_key"].to_list())
    # Prefer season-to-date scores when prior post_gw rows exist; else this GW.
    scores = compute_forecast_scores(
        model_id=model_id,
        key=key,
        points_pmf=pmf,
        predictions=predictions,
        outcomes=outcomes,
        selected_by_line=selected,
        climatology=clim,
        meta=meta,
    )
    prior = _prior_forecast_scores(
        data_dir, key, model_id=model_id, filename=scores_file
    )
    combined = (
        scores
        if prior.is_empty()
        else pl.concat([prior, scores], how="diagonal_relaxed")
    )
    agg = aggregate_forecast_scores(
        combined,
        model_id=model_id,
        season=key.season,
        lines=(line, *sorted(selected.keys() - {line})),
    )
    return scores, agg


def _line_forecast_evals(
    data_dir: Path, key: GWKey, groups: Sequence[ForecastGroup]
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score candidate models with their own predict run (#496).

    One ``_forecast_eval`` per group, keyed by ``model_id`` (``selected_lines``
    carries every line of the group). A group with no PMF (e.g. ``ep_next``)
    or any failure is skipped with a log line; it never fails the run.
    """
    scores: list[pl.DataFrame] = []
    aggs: list[pl.DataFrame] = []
    for group in groups:
        try:
            s, a = _forecast_eval(
                data_dir,
                key,
                model_id=group.model_id,
                line=group.anchor,
                decisions=group.selected[group.anchor],
                extra_selected={
                    k: v for k, v in group.selected.items() if k != group.anchor
                },
                scores_file=LINE_FORECAST_SCORES_FILE,
            )
        except (OSError, KeyError, ValueError, PolarsError, SchemaError) as exc:
            logger.warning("post_gw: line forecasts skipped %s: %s", group.anchor, exc)
            continue
        if not s.is_empty():
            scores.append(s)
            aggs.append(a)
    if not scores:
        return empty_forecast_scores(), empty_forecast_score_agg()
    return pl.concat(scores), pl.concat(aggs)


def _forecast_summary_lines(agg: pl.DataFrame) -> list[str]:
    """Render a few STD forecast metrics for ``summary.md``."""
    lines: list[str] = []
    all_slice = agg.filter(pl.col("slice") == "all")
    for metric, label in (
        ("mean_rps", "RPS"),
        ("mean_log_score", "log score"),
        ("rps_skill_clim", "RPS skill vs clim"),
        ("pit_coverage_90", "PIT 90% cov"),
    ):
        part = all_slice.filter(pl.col("metric") == metric)
        if part.is_empty():
            continue
        value = float(part["value"][0])
        lo, hi = part["ci_lo"][0], part["ci_hi"][0]
        if lo is None or hi is None:
            lines.append(f"- {label}: {value:.3f}")
        else:
            lines.append(f"- {label}: {value:.3f} [{float(lo):.3f}, {float(hi):.3f}]")
    bias = agg.filter(pl.col("metric") == "selection_bias")
    if not bias.is_empty():
        lines.append(
            f"- selection bias ({bias['slice'][0]}): {float(bias['value'][0]):+.3f}"
        )
    return lines or ["_No forecast aggregations._"]


def _pointer_predict_run_id(data_dir: Path, key: GWKey, *, line: str) -> str | None:
    """Predict run id named by the line's T-90m pointer, or ``None``."""
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=_CP
    )
    if not path.is_file():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8"))["predict_run_id"])
    except (OSError, KeyError, TypeError, ValueError):
        return None


def _predict_table(
    data_dir: Path, key: GWKey, *, line: str, run_id: str | None, name: str
) -> pl.DataFrame:
    """Read ``predictions/<name>`` from ``run_id``, else the line's pointer run."""
    rid = (
        run_id
        if run_id is not None
        else _pointer_predict_run_id(data_dir, key, line=line)
    )
    if rid is None:
        return pl.DataFrame()
    path = run_dir(data_dir, rid) / "predictions" / name
    return pl.read_parquet(path) if path.is_file() else pl.DataFrame()


def _official_points_pmf(
    data_dir: Path, key: GWKey, *, line: str, run_id: str | None = None
) -> pl.DataFrame:
    return _predict_table(
        data_dir, key, line=line, run_id=run_id, name="points_pmf.parquet"
    )


def _player_meta(store: DataStore, season: str) -> pl.DataFrame:
    players = _optional_table(store, "players")
    status = _optional_table(store, "player_status")
    if players.is_empty():
        return pl.DataFrame(
            schema={
                "player_key": pl.Int64(),
                "position": pl.Utf8(),
                "price": pl.Int64(),
            }
        )
    part = players.filter(pl.col("season") == season)
    if "available_at" in part.columns:
        part = part.sort("available_at")
    pos = part.unique(subset=["player_key"], keep="last").select(
        "player_key", "position"
    )
    if status.is_empty() or "price" not in status.columns:
        return pos.with_columns(pl.lit(60).cast(pl.Int64).alias("price"))
    st = status.filter(pl.col("season") == season)
    if "available_at" in st.columns:
        st = st.sort("available_at")
    prices = st.unique(subset=["player_key"], keep="last").select("player_key", "price")
    return pos.join(prices, on="player_key", how="left", validate="1:1").with_columns(
        pl.col("price").fill_null(60)
    )


def _climatology_from_store(
    store: DataStore, key: GWKey, *, meta: pl.DataFrame
) -> pl.DataFrame:
    outcomes = _optional_table(store, "player_fixture_outcomes")
    if outcomes.is_empty():
        return pl.DataFrame()
    prior = outcomes.filter(pl.col("season") < key.season)
    if prior.is_empty():
        return pl.DataFrame()
    hist = prior.join(meta, on="player_key", how="left", validate="m:1").with_columns(
        pl.col("position").fill_null("MID"),
        pl.col("price")
        .fill_null(60)
        .map_elements(lambda p: price_band(int(p)), return_dtype=pl.Utf8)
        .alias("price_band"),
        pl.col("minutes")
        .fill_null(0)
        .map_elements(lambda m: minutes_bucket(int(m)), return_dtype=pl.Utf8)
        .alias("minutes_bucket"),
    )
    return fit_climatology(hist)


def _prior_forecast_scores(
    data_dir: Path,
    key: GWKey,
    *,
    model_id: str,
    filename: str = "forecast_scores.parquet",
) -> pl.DataFrame:
    """Load earlier post_gw ``forecast_scores`` for the same season (STD).

    Only the newest succeeded post_gw run per season / GW / model counts, so a
    GW re-scored after a ``POST_GW_ANALYSIS_VERSION`` bump is read once.
    """
    frames: list[tuple[str, pl.DataFrame]] = []
    for run_id in succeeded_post_gw_run_ids(data_dir):
        path = run_dir(data_dir, run_id) / filename
        if not path.is_file():
            continue
        try:
            frame = pl.read_parquet(path)
        except OSError:
            continue
        if frame.is_empty():
            continue
        part = frame.filter(
            (pl.col("model_id") == model_id)
            & (pl.col("season") == key.season)
            & (pl.col("gw") < key.gw)
        )
        frames.append((run_id, part))
    prior = newest_run_rows(frames)
    return empty_forecast_scores() if prior.is_empty() else prior


def _official_model_id(data_dir: Path, key: GWKey, *, line: str, default: str) -> str:
    """Model id of the line's official T-90m predictions, else ``default``.

    After a production flip the primary spec names a model that did not make
    the predictions for earlier GWs; filtering them by the current model id
    left biggest misses empty.
    """
    predictions = _official_predictions(data_dir, key, line=line)
    if "model_id" not in predictions.columns:
        return default
    ids = predictions["model_id"].unique().to_list()
    return str(ids[0]) if len(ids) == 1 else default


def _official_predictions(
    data_dir: Path, key: GWKey, *, line: str, run_id: str | None = None
) -> pl.DataFrame:
    return _predict_table(
        data_dir, key, line=line, run_id=run_id, name="player_fixture.parquet"
    )


def _optional_table(store: DataStore, name: str) -> pl.DataFrame:
    try:
        return store.read(name)
    except (OSError, KeyError, ValueError):
        return pl.DataFrame(schema=POLARS_SCHEMAS.get(name, {}))


def bootstrap_event_scores(
    raw_root: Path, season: str, gw: int
) -> tuple[float | None, float | None]:
    """Read ``average_entry_score`` / ``highest_score`` from local bootstrap.

    Prefers the newest snapshot for ``season``. Missing fields or files return
    ``(None, None)`` so scorecard context degrades gracefully.

    Args:
        raw_root: ``$FPLT_DATA_DIR/raw`` (or a test fixture root).
        season: Season key.
        gw: Gameweek id matching bootstrap ``events[].id``.

    Returns:
        ``(fpl_average, fpl_highest)``.
    """
    snaps = [snap for snap in iter_snapshots(raw_root) if snap.season == season]
    if not snaps:
        return None, None
    for snap in reversed(snaps):
        try:
            payload_raw = read_json(snap.bootstrap_path)
        except (OSError, ValueError, TypeError):
            continue
        scores = bootstrap_payload_event_scores(payload_raw, gw)
        if scores is not None:
            return scores
    return None, None


def bootstrap_payload_event_scores(
    payload: object, gw: int
) -> tuple[float | None, float | None] | None:
    """Read ``(average_entry_score, highest_score)`` for ``gw`` from a payload.

    Args:
        payload: Parsed ``bootstrap-static`` JSON (local snapshot or live).
        gw: Gameweek id matching ``events[].id``.

    Returns:
        The two scores (each ``None`` when blank), or ``None`` when the payload
        has no event ``gw``.
    """
    if not isinstance(payload, dict):
        return None
    events_raw = cast(dict[str, Any], payload).get("events")
    if not isinstance(events_raw, list):
        return None
    for event_raw in cast(list[object], events_raw):
        if not isinstance(event_raw, dict):
            continue
        event = cast(dict[str, Any], event_raw)
        try:
            if int(event.get("id", -1)) != gw:
                continue
        except (TypeError, ValueError):
            continue
        return _optional_float(event.get("average_entry_score")), _optional_float(
            event.get("highest_score")
        )
    return None


def rank_change_from_history(
    history: Mapping[str, Any] | None, gw: int
) -> float | None:
    """Compute overall-rank climb from public ``entry/.../history`` current[].

    Positive means the manager climbed (lower overall_rank than the prior GW).
    Returns ``None`` when history or the GW row is missing.

    Args:
        history: Parsed entry-history JSON (``current`` list of event rows).
        gw: Gameweek to score.

    Returns:
        Rank delta, or ``None``.
    """
    if history is None:
        return None
    current_raw = history.get("current")
    if not isinstance(current_raw, list):
        return None
    by_gw: dict[int, int] = {}
    for row_raw in cast(list[object], current_raw):
        if not isinstance(row_raw, dict):
            continue
        row = cast(dict[str, Any], row_raw)
        try:
            event = int(row["event"])
            overall = int(row["overall_rank"])
        except (KeyError, TypeError, ValueError):
            continue
        by_gw[event] = overall
    if gw not in by_gw:
        return None
    prev = by_gw.get(gw - 1)
    if prev is None:
        return None
    return float(prev - by_gw[gw])


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def _chip(picks: pl.DataFrame) -> str | None:
    if "chip" not in picks.columns or picks.is_empty():
        return None
    for value in picks["chip"].to_list():
        if value is not None and str(value).strip():
            return str(value)
    return None


def _pmf_pct(
    data_dir: Path,
    key: GWKey,
    picks: pl.DataFrame,
    *,
    realised: int,
    line: str,
    model_id: str,
) -> float | None:
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=_CP
    )
    if not path.is_file():
        return None
    try:
        rid = str(json.loads(path.read_text(encoding="utf-8"))["predict_run_id"])
    except (OSError, KeyError, TypeError, ValueError):
        return None
    pmf_path = run_dir(data_dir, rid) / "predictions" / "points_pmf_gw.parquet"
    if not pmf_path.is_file():
        return None
    pmf = pl.read_parquet(pmf_path).filter(
        (pl.col("target_season") == key.season) & (pl.col("target_gw") == key.gw)
    )
    if pmf.is_empty():
        return None
    kept = picks.filter(~pl.col("sold")) if "sold" in picks.columns else picks
    xi = kept.filter(pl.col("in_xi"))
    if xi.is_empty():
        return 0.0 if realised <= 0 else 1.0
    rng = seed_for(model_id, key, fixture_id=key.gw)
    totals = np.zeros(_N, dtype=np.float64)
    for row in xi.iter_rows(named=True):
        part = pmf.filter(pl.col("player_key") == int(row["player_key"]))
        if part.is_empty():
            continue
        bins = part["points_bin"].to_numpy().astype(np.float64)
        probs = part["probability"].to_numpy().astype(np.float64)
        probs = probs / probs.sum()
        w = 2.0 if bool(row["captain"]) else 1.0
        totals += w * rng.choice(bins, size=_N, p=probs)
    return float(np.mean(totals <= float(realised)))
