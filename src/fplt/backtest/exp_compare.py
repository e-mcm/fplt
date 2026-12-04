"""Stage 1 of ``fplt exp run`` through promote-eval's compare engine (B2a).

The layered stage 1 (``component_experiment``) can only build
``CompositePredictor`` arms. An EvalSpec whose control, treatment or a dose arm
is any other registered kind (``stacked_gbm``, ``forecast_combine``,
``lgbm_direct``, baselines ...) is screened here instead: one
``compare.compare_models`` walk-forward run per arm on the stage-1 window,
under the promote-eval CRN seed, scored on the compare's decision pool with
the paired per-GW losses of ``intervals.per_gw_losses``. The output has the
same ``ArmMetricsSchema`` / ``ArmMetricsByGwSchema`` shape as the layered
path (stage ``prediction``), so the screen, the stop reasons and stage 2 run
unchanged.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import get_args

import polars as pl

from fplt.backtest.compare import CompareResult, compare_models
from fplt.backtest.component_experiment import CONTROL_ARM
from fplt.backtest.decision_pool import filter_decision_pool
from fplt.backtest.intervals import MetricName, per_gw_losses
from fplt.data.store import DataStore
from fplt.models.composite import CompositePredictor
from fplt.models.spec import ModelSpec, get_model
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.store import Store
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

COMPARE_ENGINE = "compare"
"""Stage-1 "slot" label for EvalSpecs screened through the compare engine."""

COMPARE_STAGE = "prediction"
"""``arm_metrics`` stage of every compare-engine stage-1 row."""

# Scores that per_gw_losses negates (higher is better) or that need columns
# beyond the ledger view are not screen losses.
_NOT_SCREEN_LOSSES = frozenset({"spearman", "top10_precision", "captain_regret"})

COMPARE_STAGE1_LOSSES: tuple[MetricName, ...] = tuple(
    metric for metric in get_args(MetricName) if metric not in _NOT_SCREEN_LOSSES
)
"""Per-GW losses scored at stage 1 (``mse_mean`` is added as ``rmse²``)."""

_ARM_METRICS_SCHEMA = {
    "arm": pl.Utf8(),
    "window": pl.Utf8(),
    "metric": pl.Utf8(),
    "value": pl.Float64(),
    "se": pl.Float64(),
    "n": pl.Int64(),
    "stage": pl.Utf8(),
    "schema_version": pl.Int64(),
}
_BY_GW_SCHEMA = {
    "arm": pl.Utf8(),
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "metric": pl.Utf8(),
    "value": pl.Float64(),
    "n": pl.Int64(),
    "stage": pl.Utf8(),
    "schema_version": pl.Int64(),
}


def is_layered_spec(spec: ModelSpec) -> bool:
    """Return whether ``spec`` builds a layered ``CompositePredictor``.

    Raises:
        KeyError: ``spec.kind`` is not registered.
    """
    cls = get_model(spec.kind)
    return issubclass(cls, CompositePredictor)


def uses_compare_engine(
    names: Collection[str], models: Mapping[str, ModelSpec]
) -> bool:
    """Return whether stage 1 must use the compare engine for these arms.

    The layered screen needs every arm to be a ``CompositePredictor``; any
    other registered kind is screened through ``compare_models``.

    Args:
        names: ModelSpec names of the control, treatment and dose arms.
        models: Loaded ModelSpecs.

    Raises:
        KeyError: A name or its kind is unknown.
    """
    return not all(is_layered_spec(models[name]) for name in names)


def compare_arm_labels(
    control: str, treatment: str, arms: Sequence[str]
) -> dict[str, str]:
    """Map stage-1 arm labels to ModelSpec names (``control`` first).

    Labels match ``treatment_patches_from_eval``: ``treatment`` and each dose
    arm under its own name.

    Raises:
        ValueError: Two arms name the same ModelSpec (the compare engine keys
            its runs by name, so they could not be told apart).
    """
    labels = {CONTROL_ARM: control, "treatment": treatment}
    labels.update({arm: arm for arm in arms})
    names = [control, treatment, *arms]
    if len(set(names)) != len(names):
        raise ValueError(
            "compare-engine stage 1 needs a distinct ModelSpec per arm; got "
            + ", ".join(names)
        )
    return labels


def arm_metrics_from_ledger(
    ledger: pl.DataFrame,
    *,
    model_ids: Mapping[str, str],
    window: str,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Score scored ledger rows into stage-1 arm metrics.

    Each metric in ``COMPARE_STAGE1_LOSSES`` (lower is better) is computed
    per target GW with ``intervals.per_gw_losses`` and, pooled over every
    player-fixture in the window, as the aggregate. ``mse_mean`` (``rmse²``)
    is added so the default player-RMSE screen (``PLAYER_RMSE_SCREEN``) has
    the same name as on the layered path. A metric with no value (e.g. no
    event probabilities) is left out.

    Args:
        ledger: Scored ledger rows (``LedgerSchema``), horizon 1 is used.
        model_ids: Arm label to ledger ``model_id``.
        window: Window label written on the aggregate rows.

    Returns:
        ``(arm_metrics, arm_metrics_by_gw)`` validated against
        ``ArmMetricsSchema`` / ``ArmMetricsByGwSchema``.
    """
    aggregate: list[dict[str, object]] = []
    per_gw: list[dict[str, object]] = []
    for label, model_id in model_ids.items():
        rows = ledger.filter(
            (pl.col("model_id") == model_id)
            & (pl.col("horizon") == 1)
            & pl.col("actual_pts").is_not_null()
        )
        if rows.is_empty():
            continue
        counts = {
            (str(season), int(gw)): int(n)
            for season, gw, n in rows.group_by("target_season", "target_gw")
            .len()
            .iter_rows()
        }
        # One pseudo-GW holding the whole window gives the pooled value under
        # exactly the per-GW definitions.
        pooled = rows.with_columns(
            pl.lit(window).alias("target_season"),
            pl.lit(1, dtype=pl.Int64).alias("target_gw"),
        )
        for metric in COMPARE_STAGE1_LOSSES:
            total = per_gw_losses(pooled, model_id=model_id, metric=metric)
            if total.is_empty():
                continue
            gws = per_gw_losses(rows, model_id=model_id, metric=metric)
            for name, square in _output_names(metric):
                value = float(total["loss"][0])
                aggregate.append(
                    {
                        "arm": label,
                        "window": window,
                        "metric": name,
                        "value": value**2 if square else value,
                        "se": None,
                        "n": rows.height,
                        "stage": COMPARE_STAGE,
                        "schema_version": SCHEMA_VERSION,
                    }
                )
                for season, gw, loss in gws.iter_rows():
                    per_gw.append(
                        {
                            "arm": label,
                            "season": str(season),
                            "gw": int(gw),
                            "metric": name,
                            "value": float(loss) ** 2 if square else float(loss),
                            "n": counts.get((str(season), int(gw)), 0),
                            "stage": COMPARE_STAGE,
                            "schema_version": SCHEMA_VERSION,
                        }
                    )
    arm_metrics = pl.DataFrame(aggregate, schema=_ARM_METRICS_SCHEMA)
    by_gw = pl.DataFrame(per_gw, schema=_BY_GW_SCHEMA)
    return (
        require_dataframe(ArmMetricsSchema.validate(arm_metrics)),
        require_dataframe(ArmMetricsByGwSchema.validate(by_gw)),
    )


def _output_names(metric: MetricName) -> tuple[tuple[str, bool], ...]:
    if metric == "rmse":
        return (("rmse", False), ("mse_mean", True))
    return ((metric, False),)


@dataclass(frozen=True)
class CompareStage1:
    """Stage-1 metrics from one compare-engine run."""

    arm_metrics: pl.DataFrame
    arm_metrics_by_gw: pl.DataFrame
    compare: CompareResult


def run_compare_stage1(
    data_dir: Path,
    *,
    labels: Mapping[str, str],
    season: str,
    from_gw: int,
    to_gw: int,
    window: str,
    seasons_back: int | None,
    eval_seed: int,
    output_dir: Path,
) -> CompareStage1:
    """Backtest every arm with ``compare_models`` and score stage 1.

    Walk-forward only, fit at ``from_gw`` (as promote-eval does for a
    walk-forward plan), every arm under one CRN ``eval_seed``. Rows are read
    back from the compare's own runs and restricted to the decision pool, the
    population promote-eval scores.

    Args:
        data_dir: Local data root.
        labels: Arm label to ModelSpec name (``compare_arm_labels``).
        season: Stage-1 season.
        from_gw: First target GW.
        to_gw: Last target GW.
        window: Window label for the aggregate rows.
        seasons_back: Training-window override (EvalSpec ``window``).
        eval_seed: Promote-eval CRN seed (the control's ``seed``).
        output_dir: Compare output directory.

    Returns:
        Arm metrics, per-GW metrics, and the compare result.

    Raises:
        ValueError: The compare scored no rows for some arm.
    """
    result = compare_models(
        data_dir,
        season,
        models=list(labels.values()),
        test_from_gw=from_gw,
        test_to_gw=to_gw,
        fit_gw=from_gw,
        seasons_back=seasons_back,
        modes=["walk_forward"],
        steps=1,
        output_dir=output_dir,
        eval_seed=eval_seed,
    )
    ids = {run.model_name: run.spec.model_id for run in result.runs}
    run_ids = [run.run_id for run in result.runs if run.run_id is not None]
    ledger = Store(data_dir).ledger(runs=run_ids) if run_ids else pl.DataFrame()
    if not ledger.is_empty():
        ledger = filter_decision_pool(
            ledger.filter(pl.col("model_id").is_in(sorted(ids.values()))),
            DataStore(data_dir),
        )
    model_ids = {label: ids[name] for label, name in labels.items() if name in ids}
    arm_metrics, by_gw = arm_metrics_from_ledger(
        ledger, model_ids=model_ids if not ledger.is_empty() else {}, window=window
    )
    scored = set(arm_metrics["arm"].to_list())
    missing = [label for label in labels if label not in scored]
    if missing:
        raise ValueError(
            f"compare-engine stage 1 scored no rows for arm(s) {missing} on "
            f"{window}; check the window has checked outcomes"
        )
    logger.info("stage 1 (compare engine): %d arm(s) scored on %s", len(scored), window)
    return CompareStage1(
        arm_metrics=arm_metrics, arm_metrics_by_gw=by_gw, compare=result
    )


__all__ = [
    "COMPARE_ENGINE",
    "COMPARE_STAGE",
    "COMPARE_STAGE1_LOSSES",
    "CompareStage1",
    "arm_metrics_from_ledger",
    "compare_arm_labels",
    "is_layered_spec",
    "run_compare_stage1",
    "uses_compare_engine",
]
