"""Per-GW decision series rows for ``fplt exp run`` stage 2 (issue #494).

``decide_experiment`` reads decision-stage rows of ``results/per_unit.parquet``
(``PerUnitDiffSchema``). This module turns simulated decision ledgers (one per
arm, from ``simulate_decisions``) into those rows: per-GW realised net points,
then treatment minus control diffs (positive means the treatment is better).
Points come from the scoring rules inside ``summarise_decisions``; nothing is
hardcoded here.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fplt.backtest.produce_ledger import produce_ledger
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.contracts import PointsPredictor
from fplt.models.spec import ModelSpec
from fplt.optimise.decisions import (
    actual_rows_from_ledger,
    candidates_as_of,
    prediction_rows_from_ledger,
    simulate_decisions,
)
from fplt.optimise.realised import summarise_decisions
from fplt.optimise.state import load_squad_state
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.types import GWKey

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


# ``player_fixture_outcomes`` column -> ledger actual it fills (same mapping
# as the ``Store.ledger`` join).
_OUTCOME_ACTUALS: tuple[tuple[str, str], ...] = (
    ("pts", "actual_pts"),
    ("minutes", "actual_minutes"),
    ("goals", "actual_goals"),
    ("assists", "actual_assists"),
    ("clean_sheets", "actual_cs"),
)


def attach_outcomes(predictions: pl.DataFrame, outcomes: pl.DataFrame) -> pl.DataFrame:
    """Fill ledger actuals from staged ``player_fixture_outcomes`` rows.

    Mirrors the ``Store.ledger`` join (``target_season``, ``target_gw``,
    ``player_key``, ``fixture_id``) for an in-memory prediction frame; the
    newest outcomes row per key wins. Outcomes score decisions only, they
    never feed a model.

    Args:
        predictions: ``LedgerSchema`` rows with null actuals.
        outcomes: Staged ``player_fixture_outcomes`` rows (may be empty).

    Returns:
        ``predictions`` with ``actual_pts`` / ``actual_minutes`` and, when both
        frames carry them, ``actual_goals`` / ``actual_assists`` / ``actual_cs``
        filled where an outcomes row exists; unchanged when ``outcomes`` is
        empty. Without the event actuals the per-GW goal / assist / CS gate
        metrics had no series, so those gates and guardrails were always
        inconclusive.
    """
    if outcomes.is_empty():
        return predictions
    latest = outcomes.sort("available_at").unique(
        subset=["season", "gw", "player_key", "fixture_id"], keep="last"
    )
    pairs = [
        (source, target)
        for source, target in _OUTCOME_ACTUALS
        if source in latest.columns and target in predictions.columns
    ]
    joined = predictions.drop([target for _, target in pairs]).join(
        latest.select(
            pl.col("season").alias("target_season"),
            pl.col("gw").alias("target_gw"),
            "player_key",
            "fixture_id",
            *(pl.col(source).alias(target) for source, target in pairs),
        ),
        on=["target_season", "target_gw", "player_key", "fixture_id"],
        how="left",
        validate="m:1",
    )
    return joined.select(predictions.columns)


def simulate_arm_gw_nets(
    data_dir: Path,
    spec: ModelSpec,
    season: str,
    from_gw: int,
    to_gw: int,
    horizon: int,
    *,
    eval_seed: int | None = None,
    model: PointsPredictor | None = None,
) -> pl.DataFrame:
    """Play one arm through ``from_gw..to_gw`` and return per-GW net points.

    Predictions come from ``produce_ledger`` (walk-forward, PIT via ``PITData``,
    content-addressed cache; ``eval_seed`` shares fixture noise across arms),
    candidates from ``candidates_as_of(PITView)``, and the season is played with
    ``simulate_decisions`` chips off from an empty 1000-bank draft, as
    ``run_decisions`` does. Scoring uses the season's rules via
    ``summarise_decisions``.

    Args:
        data_dir: Local data root with ``staged/``.
        spec: Resolved arm ``ModelSpec``.
        season: Season to play (``primary`` or ``holdout`` window).
        from_gw: First gameweek.
        to_gw: Last gameweek, inclusive.
        horizon: Planner look-ahead (also the prediction ``steps``).
        eval_seed: Paired-evaluation seed (``paired_eval_seed``); ``None`` keeps
            the production ``seed_for`` streams.
        model: Optional pre-built predictor (tests, or stage 2's
            ``CachedFitPredictor`` that reuses stage-1 component fits).

    Returns:
        ``gw``, ``net_points`` (see ``gw_net_points``); empty when the arm has
        no predictions or no scored outcomes.
    """
    produced = produce_ledger(
        data_dir,
        spec,
        season,
        mode="walk_forward",
        test_from_gw=from_gw,
        test_to_gw=to_gw,
        steps=horizon,
        eval_seed=eval_seed,
        model=model,
    )
    store = DataStore(data_dir)
    ledger = attach_outcomes(produced.frame, store.read("player_fixture_outcomes"))
    predictions = prediction_rows_from_ledger(ledger, spec.model_id, season)
    actuals = actual_rows_from_ledger(ledger, spec.model_id, season)
    if predictions.is_empty() or actuals.is_empty():
        return gw_net_points(pl.DataFrame())
    gameweeks = [key.gw for key in PITData(store).window(season, from_gw, to_gw)]
    pit = PITData(store)
    pools = [
        candidates_as_of(pit.view(GWKey(season, gw))).with_columns(
            pl.lit(gw).alias("gw")
        )
        for gw in gameweeks
    ]
    draft = load_squad_state().model_copy(
        update={"owned": [], "bank": 1000, "free_transfers": 1}
    )
    decisions = simulate_decisions(
        pl.concat(pools),
        predictions,
        actuals,
        draft,
        model_id=spec.model_id,
        season=season,
        gameweeks=gameweeks,
        horizon=horizon,
    )
    return gw_net_points(decisions)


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
    paired = treatment.join(control, on="gw", suffix="_control", validate="1:1").sort(
        "gw"
    )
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
    "attach_outcomes",
    "gw_net_points",
    "per_unit_decision_rows",
    "simulate_arm_gw_nets",
]
