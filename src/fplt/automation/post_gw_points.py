"""Point-forecast scoring for lines without a PMF, for post_gw (#496).

``shadow_predict`` lines are predict-only: no plan, no ``points_pmf`` and no
official pointer (#389). PMF-less baselines (e.g. ``ep_next``) are in the same
position. Their mean forecasts are scored against realised points per
player-fixture (RMSE, bias, Brier of ``p_played``, Brier and log loss of
``p_haul``) and stored with a ``line`` / ``model_id`` key so every model can be
compared on the same fixtures, the primary included. Proper scores (RPS / PIT)
need a PMF and stay in ``forecast_scores`` (``fplt.backtest.forecast_scores``).

Predict runs are found via the official pointer (decision lines) or the run
catalog (``shadow_predict``: official ``run_type=predict`` for the spec and
GW at T-90m). A missing / unreadable run never fails post_gw (#389).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.automation.post_gw_lines import pointer_predict_id
from fplt.automation.production import ProductionOps
from fplt.backtest.other_points_measurement import brier_score, log_score
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec
from fplt.schemas.forecast_scores import (
    FORECAST_POINT_AGG_COLUMNS,
    FORECAST_POINT_SCORES_COLUMNS,
    ForecastPointAggSchema,
    ForecastPointScoresSchema,
)
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.store.catalog import scan_succeeded_runs
from fplt.store.post_gw_runs import newest_run_rows, succeeded_post_gw_run_ids
from fplt.store.runs import run_dir
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

POINT_SCORES_FILE = "line_point_scores.parquet"
POINT_AGG_FILE = "line_point_score_agg.parquet"
_CHECKPOINT = "T-90m"
# A haul is 10 or more points in one fixture, the event ``p_haul`` forecasts.
_HAUL_POINTS = 10
_DEGRADE = (OSError, KeyError, ValueError, TypeError, PolarsError, SchemaError)

__all__ = [
    "POINT_AGG_FILE",
    "POINT_SCORES_FILE",
    "PointTarget",
    "aggregate_point_scores",
    "empty_point_agg",
    "empty_point_scores",
    "haul_summary_lines",
    "line_point_eval",
    "point_targets",
]


@dataclass(frozen=True)
class PointTarget:
    """One predict run to score: its anchor line and model."""

    line: str
    model_id: str
    predict_run_id: str


def empty_point_scores() -> pl.DataFrame:
    """Return an empty validated ``ForecastPointScoresSchema`` frame."""
    return require_dataframe(
        ForecastPointScoresSchema.validate(
            pl.DataFrame(schema=FORECAST_POINT_SCORES_COLUMNS)
        )
    )


def empty_point_agg() -> pl.DataFrame:
    """Return an empty validated ``ForecastPointAggSchema`` frame."""
    return require_dataframe(
        ForecastPointAggSchema.validate(pl.DataFrame(schema=FORECAST_POINT_AGG_COLUMNS))
    )


def point_targets(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    specs: Mapping[str, ModelSpec],
    *,
    catalog: pl.DataFrame | None = None,
) -> list[PointTarget]:
    """List the distinct predict runs to point-score for ``key``.

    The primary and every candidate line come from their T-90m pointers; each
    ``shadow_predict`` spec comes from the newest official T-90m predict run in
    the catalog. Lines sharing a predict run are scored once, under the first
    line (primary, candidates, then shadows, in config order).

    Args:
        data_dir: Local data root.
        ops: Production config.
        key: Gameweek being scored.
        specs: Spec name to ``ModelSpec``.
        catalog: Optional preloaded ``CatalogRunSchema`` frame (tests).

    Returns:
        Targets in config order; lines with no readable run are omitted.
    """
    out: list[PointTarget] = []
    seen: set[str] = set()

    def add(line: str, spec: str, run_id: str | None) -> None:
        if run_id is None or run_id in seen or spec not in specs:
            return
        seen.add(run_id)
        out.append(PointTarget(line, specs[spec].model_id, run_id))

    for entry in ops.decision_lines():
        add(entry.line, entry.spec, pointer_predict_id(data_dir, key, entry.line))
    shadows = ops.shadow_predict_lines()
    if not shadows:
        return out
    runs = scan_succeeded_runs(data_dir) if catalog is None else catalog
    if runs.is_empty():
        return out
    runs = runs.filter(
        (pl.col("kind") == "official")
        & (pl.col("run_type") == "predict")
        & (pl.col("as_of_season") == key.season)
        & (pl.col("as_of_gw") == key.gw)
        & (pl.col("checkpoint") == _CHECKPOINT)
    ).sort("finished_at", "run_id")
    for entry in shadows:
        match = runs.filter(pl.col("spec_label") == entry.spec)
        add(entry.line, entry.spec, str(match["run_id"][-1]) if match.height else None)
    return out


def _with_null_columns(frame: pl.DataFrame, names: Sequence[str]) -> pl.DataFrame:
    """Add each probability column the frame lacks as a typed null."""
    return frame.with_columns(
        pl.lit(None, dtype=pl.Float64).alias(name)
        for name in names
        if name not in frame.columns
    )


def _score_target(
    data_dir: Path, key: GWKey, target: PointTarget, outcomes: pl.DataFrame
) -> pl.DataFrame:
    """Join one run's ``player_fixture`` predictions to realised outcomes."""
    path = run_dir(data_dir, target.predict_run_id) / "predictions"
    pred = pl.read_parquet(path / "player_fixture.parquet")
    season = "target_season" if "target_season" in pred.columns else "season"
    gw = "target_gw" if "target_gw" in pred.columns else "gw"
    if "model_id" in pred.columns:
        pred = pred.filter(pl.col("model_id") == target.model_id)
    pred = pred.filter((pl.col(season) == key.season) & (pl.col(gw) == key.gw))
    pred = _with_null_columns(pred, ("p_played", "p_haul"))
    pred = pred.unique(subset=["player_key", "fixture_id"], keep="last")
    joined = pred.join(
        outcomes.filter((pl.col("season") == key.season) & (pl.col("gw") == key.gw)),
        on=["player_key", "fixture_id"],
        how="inner",
        validate="1:1",
    )
    if joined.is_empty():
        return empty_point_scores()
    frame = joined.select(
        pl.lit(target.line).alias("line"),
        pl.lit(target.model_id).alias("model_id"),
        pl.lit(key.season).alias("season"),
        pl.lit(key.gw).alias("gw"),
        "player_key",
        "fixture_id",
        pl.col("pts").alias("y"),
        pl.col("xpts").alias("mu_hat"),
        ((pl.col("xpts") - pl.col("pts")) ** 2).alias("sq_err"),
        "p_played",
        (pl.col("minutes") > 0).cast(pl.Int64).alias("y_played"),
        "p_haul",
        pl.lit(SCHEMA_VERSION).alias("schema_version"),
    )
    return require_dataframe(ForecastPointScoresSchema.validate(frame))


def aggregate_point_scores(scores: pl.DataFrame, *, season: str) -> pl.DataFrame:
    """Aggregate point scores per line: season-to-date (``gw`` null) and per GW.

    Args:
        scores: ``ForecastPointScoresSchema`` rows (current + prior GWs).
        season: Season to keep.

    Returns:
        ``ForecastPointAggSchema``: ``rmse``, ``mean_bias`` (``mu_hat - y``),
        ``brier_played`` (rows with a ``p_played`` only), and ``brier_haul`` /
        ``log_haul`` (rows with a ``p_haul`` only; same definitions as the
        experiment gate). No confidence intervals: paired intervals vs the
        primary need the per-GW series, which is kept in ``scores``.
    """
    frame = scores.filter(pl.col("season") == season)
    if frame.is_empty():
        return empty_point_agg()
    rows: list[dict[str, object]] = []
    for gw in (None, *sorted(frame["gw"].unique().to_list())):
        part = frame if gw is None else frame.filter(pl.col("gw") == gw)
        for line, group in part.group_by("line", maintain_order=True):
            err = group["mu_hat"].to_numpy() - group["y"].to_numpy()
            base: dict[str, object] = {
                "line": str(line[0]),
                "model_id": str(group["model_id"][0]),
                "season": season,
                "gw": gw,
                "schema_version": SCHEMA_VERSION,
            }
            rows.append(
                {
                    **base,
                    "metric": "rmse",
                    "value": float(np.sqrt(np.mean(err**2))),
                    "n": group.height,
                }
            )
            rows.append(
                {
                    **base,
                    "metric": "mean_bias",
                    "value": float(err.mean()),
                    "n": len(err),
                }
            )
            played = group.filter(pl.col("p_played").is_not_null())
            if not played.is_empty():
                diff = played["p_played"].to_numpy() - played["y_played"].to_numpy()
                rows.append(
                    {
                        **base,
                        "metric": "brier_played",
                        "value": float(np.mean(diff**2)),
                        "n": played.height,
                    }
                )
            hauls = group.filter(pl.col("p_haul").is_not_null())
            if not hauls.is_empty():
                p = hauls["p_haul"].to_numpy()
                y = (hauls["y"] >= _HAUL_POINTS).to_numpy()
                for metric, score in (
                    ("brier_haul", brier_score),
                    ("log_haul", log_score),
                ):
                    rows.append(
                        {
                            **base,
                            "metric": metric,
                            "value": score(p, y),
                            "n": hauls.height,
                        }
                    )
    return require_dataframe(
        ForecastPointAggSchema.validate(
            pl.DataFrame(rows, schema=FORECAST_POINT_AGG_COLUMNS)
        )
    )


def haul_summary_lines(agg: pl.DataFrame, *, primary: str, gw: int) -> list[str]:
    """Render each line's haul chances against the primary's for ``summary.md``.

    A line is compared only on gameweeks scored with the model it runs now,
    and only where it and the primary have a ``p_haul`` for the same number of
    player-fixtures, so a changed model or a partial slate never counts.

    Args:
        agg: ``ForecastPointAggSchema`` rows (per GW and season-to-date).
        primary: Name of the primary (production) line.
        gw: Gameweek being summarised.

    Returns:
        One bullet per line with a ``p_haul`` this GW, in table order. Gains
        are primary minus line, so positive means better than production.
        Empty when no line has one.
    """
    weeks = agg.filter(pl.col("gw").is_not_null())
    log = weeks.filter(pl.col("metric") == "log_haul").join(
        weeks.filter(pl.col("metric") == "brier_haul").select(
            "line", "gw", pl.col("value").alias("brier")
        ),
        on=["line", "gw"],
        how="inner",
        maintain_order="left",
        validate="1:1",
    )
    base = log.filter(pl.col("line") == primary).select(
        "gw",
        "n",
        pl.col("value").alias("base_log"),
        pl.col("brier").alias("base_brier"),
    )
    out: list[str] = []
    for now in log.filter(pl.col("gw") == gw).iter_rows(named=True):
        text = f"- **{now['line']}**: {now['value']:.4f}"
        if now["line"] == primary:
            out.append(f"{text} (production)")
            continue
        both = log.filter(
            (pl.col("line") == now["line"]) & (pl.col("model_id") == now["model_id"])
        ).join(base, on=["gw", "n"], how="inner", validate="1:1")
        if both.is_empty():
            out.append(f"{text} (no matching production score)")
            continue
        gain = both["base_log"] - both["value"]
        out.append(
            f"{text}; gain over {both.height} GW: "
            f"log loss {gain.to_numpy().mean():+.4f}, "
            f"Brier {(both['base_brier'] - both['brier']).to_numpy().mean():+.5f}, "
            f"better in {int((gain > 0).sum())} of {both.height}"
        )
    return out


def _prior_point_scores(data_dir: Path, key: GWKey) -> pl.DataFrame:
    """Earlier post_gw point scores for the same season (season-to-date).

    Only the newest succeeded post_gw run per season / GW / model counts, so a
    re-scored GW is read once. Runs written before ``p_haul`` was stored get a
    null one: they still count for the other metrics, not for the haul ones.
    """
    frames: list[tuple[str, pl.DataFrame]] = []
    for run_id in succeeded_post_gw_run_ids(data_dir):
        path = run_dir(data_dir, run_id) / POINT_SCORES_FILE
        if not path.is_file():
            continue
        try:
            frame = pl.read_parquet(path)
        except _DEGRADE:
            continue
        part = frame.filter((pl.col("season") == key.season) & (pl.col("gw") < key.gw))
        frames.append((run_id, _with_null_columns(part, ("p_haul",))))
    prior = newest_run_rows(frames)
    return empty_point_scores() if prior.is_empty() else prior


def line_point_eval(
    data_dir: Path,
    key: GWKey,
    ops: ProductionOps,
    specs: Mapping[str, ModelSpec],
    *,
    targets: Sequence[PointTarget] | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score every line's predict run (primary, candidates, shadows).

    Args:
        data_dir: Local data root.
        key: Gameweek being scored.
        ops: Production config.
        specs: Spec name to ``ModelSpec``.
        targets: Optional precomputed targets (tests).

    Returns:
        ``(scores, agg)`` as ``ForecastPointScoresSchema`` /
        ``ForecastPointAggSchema``. A target whose run, predictions or
        outcomes are missing or invalid is skipped with a log line; with none
        usable both tables are empty.
    """
    try:
        outcomes = DataStore(data_dir).read("player_fixture_outcomes")
        found = (
            list(targets)
            if targets is not None
            else point_targets(data_dir, ops, key, specs)
        )
    except _DEGRADE as exc:
        logger.warning("post_gw: point scores skipped: %s", exc)
        return empty_point_scores(), empty_point_agg()
    parts: list[pl.DataFrame] = []
    for target in found:
        try:
            part = _score_target(data_dir, key, target, outcomes)
        except _DEGRADE as exc:
            logger.warning("post_gw: point scores skipped %s: %s", target.line, exc)
            continue
        if not part.is_empty():
            parts.append(part)
    if not parts:
        return empty_point_scores(), empty_point_agg()
    scores = pl.concat(parts)
    # Older runs carry ``p_haul`` last, so align the columns before stacking.
    prior = _prior_point_scores(data_dir, key).select(scores.columns)
    combined = pl.concat([prior, scores])
    return scores, aggregate_point_scores(combined, season=key.season)
