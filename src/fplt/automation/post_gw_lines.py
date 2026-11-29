"""Decision rows for candidate (virtual) lines, for post_gw ``line_comparison`` (#496).

The primary line's season decisions come from the decision ledger. Candidate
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
from pathlib import Path

import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.automation.production import ProductionOps
from fplt.data.store import DataStore
from fplt.schemas.plan import DecisionSchema
from fplt.store.official import pointer_path
from fplt.store.plan_runs import PLAN_TABLE
from fplt.store.runs import run_dir
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

__all__ = ["candidate_line_decisions", "line_gw_decisions"]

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
    outcomes = _gw_outcomes((store or DataStore(data_dir)), key)
    out: dict[str, pl.DataFrame] = {}
    for entry in ops.lines:
        if entry.role != "candidate":
            continue
        parts = [
            part
            for gw in range(1, key.gw + 1)
            if (
                part := line_gw_decisions(
                    data_dir,
                    GWKey(key.season, gw),
                    line=entry.line,
                    outcomes=outcomes,
                    checkpoint=checkpoint,
                )
            )
            is not None
        ]
        if parts:
            out[entry.line] = pl.concat(parts)
    return out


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


def _gw_outcomes(store: DataStore, key: GWKey) -> pl.DataFrame:
    """Sum realised points / minutes per player-GW for ``key.season``."""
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
