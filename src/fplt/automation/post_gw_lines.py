"""Decision rows for candidate (virtual) lines, for post_gw ``line_comparison`` (#496).

The primary line's season decisions come from the decision ledger, or from
its own pointers when the ledger has none for the primary model (a production
flip leaves the replay ledger without rows for the new model). Candidate
lines have no ledger rows in live ops: each GW's T-90m official pointer names a
succeeded plan run, and that run's step-0 rows (``target_gw == as_of_gw``) are
the squad the line "played". This module joins them with realised
``player_fixture_outcomes`` into ``DecisionSchema`` rows so
``fplt.analysis.line_comparison`` can score them (with chips and ex-chips).

Fail loud (F7): a line's history starts at its first official plan pointer of
the season (a line added mid-season, and the GWs before live pointers began,
have none). From there every data-checked GW must have a pointer, a readable
plan with step-0 rows, outcomes and ``DecisionSchema``-valid rows; anything
else raises ``PostGwInputError`` naming the line, season / GW and source. A
squad player with no outcome row scores 0 only when his club has no fixture
that GW (a blank); when it has one, the outcome is missing and
``MissingLineOutcomesError`` names the players. A GW with a
``SlateFailedMarker`` and no pointer is not a gap: the T-90m slate failed for
that line, so it made no decision that GW and the GW is skipped
(``slate_failures`` lists them for ``PostGwResult``). When the T-90m
checkpoint recorded nothing for any line (the slate job died before writing
a pointer or a marker, and after the deadline it is not retried), the line's
latest earlier plan checkpoint (``T-30m``, then ``T-6h``, then ``T-24h``) is
the decision that was published. Those files are plan-checkpoint markers:
they record that a plan existed and name no run, so the plan is the newest
succeeded one for that line that finished before the marker was written.
A candidate with none of those is skipped
for that GW (a virtual line must not fail the weekly report). The primary
still raises: its missing pointer, with no earlier plan, is a gap. A T-90m
pointer or marker for any line keeps the strict rule for every line.
``candidate_line_decisions`` keeps per-line isolation (one bad line never
hides another line's rows) and returns the failures, so post_gw still writes
the other lines and then fails the job.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.automation.production import ProductionOps, load_production_ops
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec
from fplt.schemas.manifests import PlanCheckpointMarker, SlateFailedMarker
from fplt.schemas.plan import DecisionSchema
from fplt.store.official import official_checkpoint_dir, pointer_path, slate_failed_path
from fplt.store.plan_runs import PLAN_TABLE
from fplt.store.runs import run_dir
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

__all__ = [
    "CandidateLines",
    "ForecastGroup",
    "MissingLineOutcomesError",
    "PostGwInputError",
    "candidate_line_decisions",
    "gw_outcomes",
    "line_decision_history",
    "line_gw_decisions",
    "PLAN_FALLBACK_CHECKPOINTS",
    "pointer_predict_id",
    "slate_failures",
    "split_forecast_lines",
]

_CHECKPOINT = "T-90m"
# Newest decision first. Used when the T-90m slate wrote nothing for the GW
# (the job died before a pointer or a marker, and the deadline has passed).
PLAN_FALLBACK_CHECKPOINTS = ("T-30m", "T-6h", "T-24h")
# Errors from reading a pointer / plan or validating rows; re-raised as
# ``PostGwInputError`` so the failing line, GW and source are named.
_READ_ERRORS = (OSError, KeyError, ValueError, TypeError, PolarsError, SchemaError)


class PostGwInputError(RuntimeError):
    """A post_gw input (pointer, plan, outcomes, schema) is missing or invalid.

    Not a ``ValueError`` on purpose: post_gw's broad ``ValueError`` handlers
    must not swallow it (F7: post_gw fails instead of degrading).
    """

    def __init__(self, *, line: str, key: GWKey, source: str, detail: str) -> None:
        """Record which line, gameweek and input source failed, and why."""
        super().__init__(
            f"post_gw input failed: line={line} season={key.season} gw={key.gw} "
            f"source={source}: {detail}"
        )
        self.line = line
        self.key = key
        self.source = source


class MissingLineOutcomesError(PostGwInputError):
    """Squad players of a line have no outcome although their club played.

    A ``PostGwInputError`` (source ``player_fixture_outcomes``), so per-line
    isolation and the failed-job path treat it like any other broken input.
    Before this error the players were scored 0 points / 0 minutes, which
    reads as "did not play" and understates the line (bug kind ``meaning``).
    """

    def __init__(self, *, line: str, key: GWKey, player_keys: list[int]) -> None:
        """Name the line, season / GW and the players without an outcome."""
        super().__init__(
            line=line,
            key=key,
            source="player_fixture_outcomes",
            detail=(
                f"{len(player_keys)} squad player(s) have no outcome row "
                "although their club has a fixture this GW (not a blank): "
                f"player_key {player_keys}"
            ),
        )
        self.player_keys = player_keys


@dataclass(frozen=True)
class CandidateLines:
    """Candidate decision rows plus the lines whose inputs failed.

    Attributes:
        decisions: ``{line: DecisionSchema frame}`` for lines that loaded.
        failures: One ``PostGwInputError`` per failed line.
    """

    decisions: dict[str, pl.DataFrame]
    failures: tuple[PostGwInputError, ...] = ()


def _error_detail(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def candidate_line_decisions(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    store: DataStore | None = None,
    checkpoint: str = _CHECKPOINT,
) -> CandidateLines:
    """Season-to-date decision rows per candidate line, through ``key.gw``.

    Args:
        data_dir: Local data root (``official/``, ``runs/``, ``staged/``).
        ops: Production config; only ``role=candidate`` lines are read
            (the primary comes from the ledger, ``shadow_predict`` has no plan).
        key: Gameweek being analysed (inclusive ceiling).
        store: Optional ``DataStore`` (tests); defaults to one on ``data_dir``.
        checkpoint: Official checkpoint whose pointers are read.

    Returns:
        ``CandidateLines``: rows per line (a line with no pointer yet is
        absent) and one ``PostGwInputError`` per line whose inputs failed.
    """
    store = store or DataStore(data_dir)
    outcomes = gw_outcomes(store, key)
    out: dict[str, pl.DataFrame] = {}
    failures: list[PostGwInputError] = []
    for entry in ops.lines:
        if entry.role != "candidate":
            continue
        try:
            history = line_decision_history(
                data_dir,
                key,
                line=entry.line,
                store=store,
                outcomes=outcomes,
                checkpoint=checkpoint,
                strict=False,
            )
        except PostGwInputError as exc:
            logger.exception("%s", exc)
            failures.append(exc)
            continue
        if history is not None:
            out[entry.line] = history
    return CandidateLines(out, tuple(failures))


def line_decision_history(
    data_dir: Path,
    key: GWKey,
    *,
    line: str,
    store: DataStore | None = None,
    outcomes: pl.DataFrame | None = None,
    checkpoint: str = _CHECKPOINT,
    strict: bool = True,
) -> pl.DataFrame | None:
    """Season-to-date ``DecisionSchema`` rows for one line, from its pointers.

    Args:
        data_dir: Local data root (``official/``, ``runs/``, ``staged/``).
        key: Gameweek being analysed (inclusive ceiling).
        line: Official line name.
        store: Optional ``DataStore`` (staged ``gameweeks``, and outcomes when
            ``outcomes`` is ``None``); defaults to one on ``data_dir``.
        outcomes: Optional pre-summed outcomes (see ``line_gw_decisions``).
        checkpoint: Official checkpoint whose pointers are read.
        strict: When True (the primary line), a started line whose T-90m
            slate wrote nothing and which has no earlier plan pointer raises.
            When False (a candidate), that GW is skipped: a virtual line must
            not fail the weekly report when the slate never ran.

    Returns:
        Rows for every data-checked GW from the line's first pointer through
        ``key.gw``, or ``None`` when the line has no pointer yet this season.
        Blank GWs have no ``gameweeks`` row, so they are never expected; a GW
        with a slate-failed marker and no pointer has no decision (skipped).
        A GW whose T-90m slate wrote nothing is read from
        ``PLAN_FALLBACK_CHECKPOINTS`` when one of those pointers exists.

    Raises:
        PostGwInputError: ``gameweeks`` is unreadable, or a checked GW from the
            first pointer on fails ``line_gw_decisions``.
    """
    store = store or DataStore(data_dir)
    if outcomes is None:
        outcomes = gw_outcomes(store, key)
    try:
        checked = (
            store.read("gameweeks")
            .filter(
                (pl.col("season") == key.season)
                & pl.col("data_checked")
                & (pl.col("gw") <= key.gw)
            )["gw"]
            .unique()
            .sort()
            .to_list()
        )
    except _READ_ERRORS as exc:
        raise PostGwInputError(
            line=line, key=key, source="gameweeks", detail=_error_detail(exc)
        ) from exc
    fixtures = _season_fixtures(store, key.season)
    started = False
    frames: list[pl.DataFrame] = []
    for gw in checked:
        chosen = _resolve_checkpoint(
            data_dir,
            key.season,
            gw,
            line,
            checkpoint=checkpoint,
            required=started,
            strict=strict,
        )
        if chosen is None:
            if started:
                _log_no_decision(data_dir, key.season, gw, line, checkpoint)
            continue
        if chosen != checkpoint:
            logger.info(
                "post_gw lines: line=%s season=%s gw=%s using checkpoint=%s "
                "(T-90m slate wrote nothing)",
                line,
                key.season,
                gw,
                chosen,
            )
        started = True
        frames.append(
            line_gw_decisions(
                data_dir,
                GWKey(key.season, gw),
                line=line,
                outcomes=outcomes,
                fixtures=fixtures,
                checkpoint=chosen,
            )
        )
    if not frames:
        logger.info("post_gw lines: no pointer yet line=%s gw<=%s", line, key.gw)
        return None
    return pl.concat(frames)


def _t90_recorded(data_dir: Path, season: str, gw: int) -> bool:
    """True when this GW's T-90m dir has any line pointer or slate-failed marker."""
    base = official_checkpoint_dir(
        data_dir, season=season, gw=gw, checkpoint=_CHECKPOINT
    )
    if not base.is_dir():
        return False
    return any(base.glob("line=*.json")) or any(base.glob("slate_failed=*.json"))


def _resolve_checkpoint(
    data_dir: Path,
    season: str,
    gw: int,
    line: str,
    *,
    checkpoint: str,
    required: bool,
    strict: bool,
) -> str | None:
    """Return the checkpoint whose pointer is this line's decision for ``gw``.

    ``None`` means the GW is not a decision: before the line's first pointer,
    a slate-failed marker, or a T-90m slate that wrote nothing and left this
    line with no earlier plan. Once the line has started, a GW whose T-90m
    checkpoint recorded some other line (a pointer or a marker) and has
    neither for this line raises ``PostGwInputError``.
    """
    path = pointer_path(
        data_dir, season=season, gw=gw, line=line, checkpoint=checkpoint
    )
    if path.is_file():
        return checkpoint
    if slate_failed_path(
        data_dir, season=season, gw=gw, line=line, checkpoint=checkpoint
    ).is_file():
        return None
    if checkpoint == _CHECKPOINT and not _t90_recorded(data_dir, season, gw):
        for earlier in PLAN_FALLBACK_CHECKPOINTS:
            if pointer_path(
                data_dir, season=season, gw=gw, line=line, checkpoint=earlier
            ).is_file():
                return earlier
        if required and strict:
            raise PostGwInputError(
                line=line,
                key=GWKey(season, gw),
                source="pointer",
                detail=f"no pointer at {path}",
            )
        return None
    if required:
        raise PostGwInputError(
            line=line,
            key=GWKey(season, gw),
            source="pointer",
            detail=f"no pointer at {path}",
        )
    return None


def _log_no_decision(
    data_dir: Path, season: str, gw: int, line: str, checkpoint: str
) -> None:
    marker = slate_failed_path(
        data_dir, season=season, gw=gw, line=line, checkpoint=checkpoint
    )
    if marker.is_file():
        logger.info(
            "post_gw lines: no decision line=%s season=%s gw=%s (T-90m slate failed)",
            line,
            season,
            gw,
        )
        return
    logger.info(
        "post_gw lines: no decision line=%s season=%s gw=%s "
        "(T-90m slate wrote nothing and no earlier plan)",
        line,
        season,
        gw,
    )


def _season_fixtures(store: DataStore, season: str) -> pl.DataFrame | None:
    """Latest staged row per fixture of ``season``; ``None`` when unreadable.

    Only consulted when a squad player has no outcome row, so a store without
    fixtures fails there (``line_gw_decisions``), not for complete outcomes.
    """
    try:
        return (
            store.read("fixtures")
            .filter(pl.col("season") == season)
            .sort("available_at")
            .unique(subset=["fixture_id"], keep="last")
        )
    except _READ_ERRORS:
        return None


def slate_failures(
    data_dir: Path, key: GWKey, *, checkpoint: str = _CHECKPOINT
) -> tuple[SlateFailedMarker, ...]:
    """Season-to-date lines with no decision because their slate failed.

    A marker counts only when the line has no pointer for that GW (a later
    successful retry's pointer wins).

    Args:
        data_dir: Local data root (``official/``).
        key: Gameweek being analysed (inclusive ceiling).
        checkpoint: Official checkpoint whose markers are read.

    Returns:
        Markers for GWs through ``key.gw``, ordered by GW then line.

    Raises:
        PostGwInputError: A marker is unreadable (source ``slate_failed``).
    """
    root = data_dir / "official" / f"season={key.season}"
    out: list[SlateFailedMarker] = []
    for path in root.glob(f"gw=*/checkpoint={checkpoint}/slate_failed=*.json"):
        gw = int(path.parent.parent.name.removeprefix("gw="))
        line = path.stem.removeprefix("slate_failed=")
        if gw > key.gw or path.with_name(f"line={line}.json").is_file():
            continue
        try:
            out.append(
                SlateFailedMarker.model_validate_json(path.read_text(encoding="utf-8"))
            )
        except _READ_ERRORS as exc:
            raise PostGwInputError(
                line=line,
                key=GWKey(key.season, gw),
                source="slate_failed",
                detail=_error_detail(exc),
            ) from exc
    return tuple(sorted(out, key=lambda m: (m.gw, m.line)))


def _plan_run_id(data_dir: Path, path: Path, key: GWKey, line: str) -> str:
    """Return the plan run a pointer or plan-checkpoint marker stands for.

    T−90m files are ``OfficialPointer``s (``plan_run_id`` set). T−24h / T−6h /
    T−30m files are ``PlanCheckpointMarker``s and name no run; the plan is
    resolved from the run catalog the same way ``fplt data pull --official``
    does, then pulled if it is not already local.

    Raises:
        ValueError: The file is neither a pointer nor a marker, the line is
            unknown, or no plan finished before the marker.
    """
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"pointer at {path} is not a JSON object")
    raw = cast(dict[str, object], loaded)
    plan_id = raw.get("plan_run_id")
    if isinstance(plan_id, str) and plan_id:
        return plan_id
    marker = PlanCheckpointMarker.model_validate(raw)
    if marker.line != line:
        raise ValueError(
            f"plan-checkpoint marker at {path} is for line={marker.line}, not {line}"
        )
    entry = next(
        (item for item in load_production_ops().lines if item.line == line), None
    )
    if entry is None:
        raise ValueError(f"line={line} is not in configs/ops/production.yaml")
    from fplt.store.pull_official import OfficialPullError, resolve_marker_pointer

    try:
        pointer = resolve_marker_pointer(
            _plan_catalog(data_dir),
            marker,
            season=key.season,
            gw=key.gw,
            spec=entry.spec,
            horizon=entry.horizon,
            role=entry.role,
            squad_mode=entry.squad_mode,
        )
    except OfficialPullError as exc:
        raise ValueError(str(exc)) from exc
    _ensure_plan_local(data_dir, pointer.plan_run_id)
    return pointer.plan_run_id


def _plan_catalog(data_dir: Path) -> pl.DataFrame:
    """Local runs catalog, plus the remote catalogs when a bucket is configured."""
    from fplt.automation.plan_index import fetch_remote_plan_catalog
    from fplt.store.catalog import read_runs_catalog

    local = read_runs_catalog(data_dir)
    remote = fetch_remote_plan_catalog()
    if local.is_empty():
        return remote
    if remote.is_empty():
        return local
    return pl.concat([remote, local], how="diagonal_relaxed")


def _ensure_plan_local(data_dir: Path, run_id: str) -> None:
    """Pull ``run_id`` from the lab then data bucket when its plan table is absent."""
    local = run_dir(data_dir, run_id)
    if (local / PLAN_TABLE).is_file():
        return
    from fplt.automation.plan_index import plan_index_remotes
    from fplt.data.remote import RemoteError, pull

    for remote in plan_index_remotes():
        try:
            pull(remote, f"runs/run={run_id}", local)
        except RemoteError as exc:
            logger.info(
                "post_gw lines: plan %s not pulled from %s (%s)",
                run_id,
                remote.target,
                exc,
            )
            continue
        if (local / PLAN_TABLE).is_file():
            return
    raise ValueError(
        f"plan run {run_id} is not local and was not found in the lab or data bucket"
    )


def line_gw_decisions(
    data_dir: Path,
    key: GWKey,
    *,
    line: str,
    outcomes: pl.DataFrame,
    fixtures: pl.DataFrame | None = None,
    checkpoint: str = _CHECKPOINT,
) -> pl.DataFrame:
    """Return one line's played squad for ``key`` as ``DecisionSchema`` rows.

    A squad player with no outcome row is scored 0 points / 0 minutes only
    when his club (the plan row's ``team_key``) has no fixture in ``key.gw``:
    a blank. When the club has a fixture the outcome is missing, and scoring
    it as 0 would present missing data as "did not play".

    Args:
        data_dir: Local data root.
        key: Gameweek whose official pointer / plan run is read.
        line: Official line name.
        outcomes: ``gw`` / ``player_key`` / ``actual_pts`` / ``actual_minutes``
            (one row per player-GW; DGW fixtures already summed).
        fixtures: Staged ``fixtures`` rows of the season, one per fixture
            (``FixturesSchema`` columns ``gw``, ``team_h_key``,
            ``team_a_key``); read only when a squad player has no outcome.
        checkpoint: Official checkpoint label.

    Returns:
        The rows (``DecisionSchema``).

    Raises:
        PostGwInputError: Source ``pointer`` (missing or unreadable),
            ``plan`` (unreadable or no step-0 rows), ``player_fixture_outcomes``
            (no rows for the GW), ``fixtures`` (a player has no outcome and
            the GW has no fixture rows to tell a blank from a missing
            outcome) or ``DecisionSchema`` (rows fail the schema).
        MissingLineOutcomesError: A squad player has no outcome row and his
            club has a fixture in the GW.
    """

    def fail(source: str, detail: str) -> PostGwInputError:
        return PostGwInputError(line=line, key=key, source=source, detail=detail)

    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=checkpoint
    )
    if not path.is_file():
        raise fail("pointer", f"no pointer at {path}")
    try:
        plan_id = _plan_run_id(data_dir, path, key, line)
    except _READ_ERRORS as exc:
        raise fail("pointer", _error_detail(exc)) from exc
    try:
        plan = pl.read_parquet(run_dir(data_dir, plan_id) / PLAN_TABLE)
        step0 = plan.filter(
            (pl.col("as_of_gw") == key.gw)
            & (pl.col("target_gw") == key.gw)
            & (pl.col("as_of_season") == key.season)
        )
    except _READ_ERRORS as exc:
        raise fail("plan", f"run {plan_id}: {_error_detail(exc)}") from exc
    if step0.is_empty():
        raise fail("plan", f"run {plan_id} has no step-0 rows")
    actual = outcomes.filter(pl.col("gw") == key.gw)
    if actual.is_empty():
        raise fail("player_fixture_outcomes", "no outcome rows for this GW")
    try:
        joined = step0.join(
            actual.drop("gw"), on="player_key", how="left", validate="m:1"
        )
        _require_blank(
            joined.filter(pl.col("actual_pts").is_null()), fixtures, key, line
        )
        frame = (
            # Every null left is a blank: the player's club had no fixture.
            joined.with_columns(
                pl.col("actual_pts").fill_null(0),
                pl.col("actual_minutes").fill_null(0),
                pl.col("as_of_season").alias("season"),
                pl.col("target_gw").alias("gw"),
                pl.lit(0).alias("free_transfers"),  # not stored on plans
            ).select(list(DecisionSchema.to_schema().columns))
        )
        return require_dataframe(DecisionSchema.validate(frame))
    except _READ_ERRORS as exc:
        raise fail("DecisionSchema", _error_detail(exc)) from exc


def _require_blank(
    unscored: pl.DataFrame, fixtures: pl.DataFrame | None, key: GWKey, line: str
) -> None:
    """Raise unless every squad player without an outcome had a blank.

    Args:
        unscored: Step-0 plan rows (``player_key``, ``team_key``) with no
            outcome row for ``key.gw``.
        fixtures: One row per fixture of the season, or ``None``.
        key: Gameweek scored.
        line: Official line name (for the error).

    Raises:
        PostGwInputError: Source ``fixtures``: no usable fixture rows for
            the GW.
        MissingLineOutcomesError: A player's club has a fixture in the GW.
    """
    if unscored.is_empty():
        return
    keys = sorted(int(k) for k in unscored["player_key"])
    try:
        in_gw = (pl.DataFrame() if fixtures is None else fixtures).filter(
            pl.col("gw") == key.gw
        )
        playing = {*in_gw["team_h_key"].to_list(), *in_gw["team_a_key"].to_list()}
    except _READ_ERRORS as exc:
        raise PostGwInputError(
            line=line,
            key=key,
            source="fixtures",
            detail=(
                "a blank cannot be told from a missing outcome for player_key "
                f"{keys}: {_error_detail(exc)}"
            ),
        ) from exc
    if not playing:
        raise PostGwInputError(
            line=line,
            key=key,
            source="fixtures",
            detail=(
                "no fixture rows for this GW, so a blank cannot be told from "
                f"a missing outcome for player_key {keys}"
            ),
        )
    lost = sorted(
        int(k)
        for k in unscored.filter(pl.col("team_key").is_in(list(playing)))["player_key"]
    )
    if lost:
        raise MissingLineOutcomesError(line=line, key=key, player_keys=lost)


def gw_outcomes(store: DataStore, key: GWKey) -> pl.DataFrame:
    """Sum realised points / minutes per player-GW for ``key.season``.

    Returns:
        ``gw`` / ``player_key`` / ``actual_pts`` / ``actual_minutes`` (DGW
        fixtures summed); empty typed frame when outcomes are missing.
    """
    try:
        raw = store.read("player_fixture_outcomes")
    except (OSError, KeyError, ValueError):
        raw = pl.DataFrame()
    if raw.is_empty():
        return pl.DataFrame(
            schema={
                "gw": pl.Int64(),
                "player_key": pl.Int64(),
                "actual_pts": pl.Int64(),
                "actual_minutes": pl.Int64(),
            }
        )
    return (
        raw.filter(pl.col("season") == key.season)
        .group_by("gw", "player_key")
        .agg(
            pl.col("pts").sum().cast(pl.Int64).alias("actual_pts"),
            pl.col("minutes").sum().cast(pl.Int64).alias("actual_minutes"),
        )
    )


@dataclass(frozen=True)
class ForecastGroup:
    """Candidate lines that share one predict run (one forecast scoring pass).

    Attributes:
        model_id: ``ModelSpec.model_id`` of the shared predict run.
        anchor: Line whose pointer is read for predictions / PMF.
        selected: Decision rows per line in the group (``selected_lines`` flags).
    """

    model_id: str
    anchor: str
    selected: dict[str, pl.DataFrame] = field(
        default_factory=lambda: dict[str, pl.DataFrame]()
    )


def pointer_predict_id(
    data_dir: Path, key: GWKey, line: str, *, checkpoint: str = _CHECKPOINT
) -> str | None:
    """Return the ``predict_run_id`` of a line's official pointer.

    Returns:
        The run id, or ``None`` when the line has no pointer file
        (``shadow_predict`` lines never write one).

    Raises:
        PostGwInputError: The pointer exists but is unreadable or lacks
            ``predict_run_id`` (source ``pointer``).
    """
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=checkpoint
    )
    if not path.is_file():
        return None
    try:
        return str(json.loads(path.read_text(encoding="utf-8"))["predict_run_id"])
    except _READ_ERRORS as exc:
        raise PostGwInputError(
            line=line, key=key, source="pointer", detail=_error_detail(exc)
        ) from exc


def split_forecast_lines(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    specs: Mapping[str, ModelSpec],
    line_decisions: Mapping[str, pl.DataFrame],
) -> tuple[dict[str, pl.DataFrame], list[ForecastGroup]]:
    """Split candidate lines into primary-shared lines and own-model groups.

    One predict run is shared by every decision line of a spec (data model
    §4.1), so a candidate that points at the primary's predict run has the
    primary's forecasts: it only adds a ``selected_lines`` flag. Candidates
    with a different predict run are scored once per run, keyed by the model.

    Args:
        data_dir: Local data root.
        ops: Production config (``role=candidate`` lines are considered).
        key: Gameweek being scored.
        specs: Spec name to ``ModelSpec`` (for ``model_id``).
        line_decisions: Candidate decision rows (``candidate_line_decisions``).

    Returns:
        ``(shared, groups)``: decision rows of lines sharing the primary's
        predict run, and one ``ForecastGroup`` per other predict run. Lines
        with no rows for ``key.gw`` or no pointer / spec are dropped.
    """
    primary_id = pointer_predict_id(data_dir, key, ops.primary_line().line)
    shared: dict[str, pl.DataFrame] = {}
    by_run: dict[str, ForecastGroup] = {}
    for entry in ops.lines:
        frame = line_decisions.get(entry.line)
        if entry.role != "candidate" or frame is None or entry.spec not in specs:
            continue
        if frame.filter(pl.col("gw") == key.gw).is_empty():
            continue
        run_id = pointer_predict_id(data_dir, key, entry.line)
        if run_id is None:
            continue
        if run_id == primary_id:
            shared[entry.line] = frame
            continue
        group = by_run.setdefault(
            run_id, ForecastGroup(specs[entry.spec].model_id, entry.line)
        )
        group.selected[entry.line] = frame
    return shared, list(by_run.values())
