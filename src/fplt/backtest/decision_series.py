"""Per-GW decision series rows for ``fplt exp run`` stage 2 (issue #494).

``decide_experiment`` reads decision-stage rows of ``results/per_unit.parquet``
(``PerUnitDiffSchema``). This module turns simulated decision ledgers (one per
arm, from ``simulate_decisions``) into those rows: per-GW realised net points,
then treatment minus control diffs (positive means the treatment is better).
Points come from the scoring rules inside ``summarise_decisions``; nothing is
hardcoded here.
"""

from __future__ import annotations

import polars as pl

from fplt.optimise.realised import summarise_decisions
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION

DECISION_STAGE = "decision"
DECISION_METRIC = "season_points"


def gw_net_points(decisions: pl.DataFrame) -> pl.DataFrame:
    """Return realised net points per gameweek for one simulated model-season.

    Args:
        decisions: ``DecisionSchema``-shaped rows for exactly one
            ``model_id`` x ``season`` (as returned by ``simulate_decisions``).

    Returns:
        ``gw``, ``net_points`` sorted by ``gw`` (empty for empty input).

    Raises:
        ValueError: ``decisions`` mixes several models or seasons.
    """
    if decisions.is_empty():
        return pl.DataFrame(schema={"gw": pl.Int64(), "net_points": pl.Int64()})
    if decisions.select("model_id", "season").unique().height != 1:
        raise ValueError("decisions must hold exactly one model_id and season")
    weeks = sorted(int(g) for g in decisions["gw"].unique().to_list())
    nets = summarise_decisions(decisions)["per_gw"][0]
    return pl.DataFrame({"gw": weeks, "net_points": nets}).cast(pl.Int64)


def per_unit_decision_rows(
    *,
    treatment_arm: str,
    control_arm: str,
    window: str,
    season: str,
    treatment: pl.DataFrame,
    control: pl.DataFrame,
) -> pl.DataFrame:
    """Build ``PerUnitDiffSchema`` rows of treatment minus control per-GW points.

    Only gameweeks present in both frames are paired.

    Args:
        treatment_arm: Arm label written to ``treatment_arm``.
        control_arm: Arm label written to ``control_arm``.
        window: ``primary`` (selection) or ``holdout``.
        season: Season of the decisions (``unit_season``).
        treatment: ``gw_net_points`` output for the treatment arm.
        control: ``gw_net_points`` output for the control arm.

    Returns:
        Validated ``PerUnitDiffSchema`` frame, stage ``decision``, metric
        ``season_points``, sorted by gameweek.

    Raises:
        ValueError: ``window`` is not ``primary`` or ``holdout``.
    """
    if window not in ("primary", "holdout"):
        raise ValueError(f"window must be 'primary' or 'holdout', got {window!r}")
    paired = treatment.join(control, on="gw", suffix="_control").sort("gw")
    rows = paired.select(
        pl.lit(treatment_arm).alias("treatment_arm"),
        pl.lit(control_arm).alias("control_arm"),
        pl.lit(window).alias("window"),
        pl.lit(DECISION_METRIC).alias("metric"),
        pl.lit(season).alias("unit_season"),
        pl.col("gw").alias("unit_gw"),
        pl.lit(None, dtype=pl.Int64).alias("player_key"),
        (pl.col("net_points") - pl.col("net_points_control"))
        .cast(pl.Float64)
        .alias("diff"),
        pl.lit(DECISION_STAGE).alias("stage"),
        pl.lit(SCHEMA_VERSION).alias("schema_version"),
    )
    return PerUnitDiffSchema.validate(rows)


__all__ = [
    "DECISION_METRIC",
    "DECISION_STAGE",
    "gw_net_points",
    "per_unit_decision_rows",
]
