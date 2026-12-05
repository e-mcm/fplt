"""Decision rows for candidate (virtual) lines, for post_gw ``line_comparison`` (#496).

The primary line's season decisions come from the decision ledger, or from
its own pointers when the ledger has none for the primary model (a production
flip leaves the replay ledger without rows for the new model). Candidate
lines have no ledger rows in live ops: each GW's T-90m official pointer names a
succeeded plan run, and that run's step-0 rows (``target_gw == as_of_gw``) are
the squad the line "played". This module joins them with realised
``player_fixture_outcomes`` into ``DecisionSchema`` rows so
``fplt.analysis.line_comparison`` can score them (with chips and ex-chips).

Degradation (like #389): a line / GW with no pointer, no plan table, no
outcomes, or rows that fail ``DecisionSchema`` is skipped with a log line. It
never raises, so a missing candidate can never fail the post_gw run.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.automation.production import ProductionOps
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec
from fplt.schemas.plan import DecisionSchema
from fplt.store.official import pointer_path
from fplt.store.plan_runs import PLAN_TABLE
from fplt.store.runs import run_dir
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

__all__ = [
    "ForecastGroup",
    "candidate_line_decisions",
    "gw_outcomes",
    "line_decision_history",
    "line_gw_decisions",
    "pointer_predict_id",
    "split_forecast_lines",
]

_CHECKPOINT = "T-90m"
# A bad candidate plan / schema never fails post_gw (degrade, like #389).
_DEGRADE = (OSError, KeyError, ValueError, TypeError, PolarsError, SchemaError)


def candidate_line_decisions(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    store: DataStore | None = None,
    checkpoint: str = _CHECKPOINT,
) -> dict[str, pl.DataFrame]:
    """Season-to-date decision rows per candidate line, through ``key.gw``.

    Args:
        data_dir: Local data root (``official/``, ``runs/``, ``staged/``).
        ops: Production config; only ``role=candidate`` lines are read
            (the primary comes from the ledger, ``shadow_predict`` has no plan).
        key: Gameweek being analysed (inclusive ceiling).
        store: Optional ``DataStore`` (tests); defaults to one on ``data_dir``.
        checkpoint: Official checkpoint whose pointers are read.

    Returns:
        ``{line: DecisionSchema frame}``. Lines with no usable GW are absent.
    """
    outcomes = gw_outcomes((store or DataStore(data_dir)), key)
    out: dict[str, pl.DataFrame] = {}
    for entry in ops.lines:
        if entry.role != "candidate":
            continue
        history = line_decision_history(
            data_dir, key, line=entry.line, outcomes=outcomes, checkpoint=checkpoint
        )
        if history is not None:
            out[entry.line] = history
    return out


def line_decision_history(
    data_dir: Path,
    key: GWKey,
    *,
    line: str,
    store: DataStore | None = None,
    outcomes: pl.DataFrame | None = None,
    checkpoint: str = _CHECKPOINT,
) -> pl.DataFrame | None:
    """Season-to-date ``DecisionSchema`` rows for one line, from its pointers.

    Args:
        data_dir: Local data root (``official/``, ``runs/``, ``staged/``).
        key: Gameweek being analysed (inclusive ceiling).
        line: Official line name.
        store: Optional ``DataStore``; used only when ``outcomes`` is ``None``.
        outcomes: Optional pre-summed outcomes (see ``line_gw_decisions``).
        checkpoint: Official checkpoint whose pointers are read.

    Returns:
        Rows for every GW with a usable pointer, or ``None`` when there are none.
    """
    if outcomes is None:
        outcomes = gw_outcomes((store or DataStore(data_dir)), key)
    parts = [
        part
        for gw in range(1, key.gw + 1)
        if (
            part := line_gw_decisions(
                data_dir,
                GWKey(key.season, gw),
                line=line,
                outcomes=outcomes,
                checkpoint=checkpoint,
            )
        )
        is not None
    ]
    return pl.concat(parts) if parts else None


def line_gw_decisions(
    data_dir: Path,
    key: GWKey,
    *,
    line: str,
    outcomes: pl.DataFrame,
    checkpoint: str = _CHECKPOINT,
) -> pl.DataFrame | None:
    """Return one line's played squad for ``key`` as ``DecisionSchema`` rows.

    Args:
        data_dir: Local data root.
        key: Gameweek whose official pointer / plan run is read.
        line: Official line name.
        outcomes: ``gw`` / ``player_key`` / ``actual_pts`` / ``actual_minutes``
            (one row per player-GW; DGW fixtures already summed).
        checkpoint: Official checkpoint label.

    Returns:
        The rows, or ``None`` when the pointer, plan table or outcomes for
        this GW are missing or invalid (logged at INFO / WARNING).
    """
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=checkpoint
    )
    if not path.is_file():
        logger.info("post_gw lines: no pointer line=%s gw=%s", line, key.gw)
        return None
    try:
        plan_id = str(json.loads(path.read_text(encoding="utf-8"))["plan_run_id"])
        plan = pl.read_parquet(run_dir(data_dir, plan_id) / PLAN_TABLE)
        step0 = plan.filter(
            (pl.col("as_of_gw") == key.gw)
            & (pl.col("target_gw") == key.gw)
            & (pl.col("as_of_season") == key.season)
        )
        actual = outcomes.filter(pl.col("gw") == key.gw)
        if step0.is_empty() or actual.is_empty():
            logger.info("post_gw lines: no plan/outcomes line=%s gw=%s", line, key.gw)
            return None
        frame = (
            step0.join(actual.drop("gw"), on="player_key", how="left")
            .with_columns(
                pl.col("actual_pts").fill_null(0),
                pl.col("actual_minutes").fill_null(0),
                pl.col("as_of_season").alias("season"),
                pl.col("target_gw").alias("gw"),
                pl.lit(0).alias("free_transfers"),  # not stored on plans
            )
            .select(list(DecisionSchema.to_schema().columns))
        )
        return require_dataframe(DecisionSchema.validate(frame))
    except _DEGRADE as exc:
        logger.warning(
            "post_gw lines: skipping line=%s gw=%s: %s: %s",
            line,
            key.gw,
            type(exc).__name__,
            exc,
        )
        return None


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
    """Return the ``predict_run_id`` of a line's official pointer, or ``None``."""
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=checkpoint
    )
    try:
        return str(json.loads(path.read_text(encoding="utf-8"))["predict_run_id"])
    except _DEGRADE:
        return None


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
