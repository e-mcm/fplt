"""Optimiser objective levers: EB shrinkage and mean − λ·sd (toolkit §3).

Applied only inside the transfer MILP objective. Forecast scores and
reported pick ``xpts`` stay on the raw μ̂. Both knobs live on
``PlannerSpec`` so arms can patch ``planner.shrinkage`` /
``planner.objective`` / ``planner.risk_lambda`` for sweeps.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from fplt.models.pipeline_spec import PlannerSpec

PlannerObjectiveName = Literal["mean", "mean_minus_sd"]


class ObjectiveLevers(BaseModel):
    """Planner knobs that rewrite MILP objective coefficients only."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    shrinkage: float = Field(default=0.0, ge=0.0)
    objective: PlannerObjectiveName = "mean"
    risk_lambda: float = Field(default=0.0, ge=0.0)

    def active(self) -> bool:
        """True when the levers change the mean objective."""
        if self.shrinkage > 0.0:
            return True
        return self.objective == "mean_minus_sd" and self.risk_lambda > 0.0


def shrink_weight(sigma: float, shrinkage: float) -> float:
    """Empirical-Bayes weight on the prior: ``κ σ² / (1 + κ σ²)``.

    Args:
        sigma: Forecast sd (``xpts_sd``); non-negative.
        shrinkage: Prior strength ``κ`` (``PlannerSpec.shrinkage``).

    Returns:
        Weight in ``[0, 1)``. Zero when ``shrinkage`` or ``sigma`` is 0.
    """
    if shrinkage <= 0.0 or sigma <= 0.0:
        return 0.0
    var = float(sigma) * float(sigma)
    return (shrinkage * var) / (1.0 + shrinkage * var)


def shrink_mean(mu: float, prior: float, sigma: float, shrinkage: float) -> float:
    """Shrink ``mu`` toward ``prior`` in proportion to forecast variance.

    ``μ_EB = (1 − B) μ̂ + B μ_prior`` with ``B = shrink_weight(σ̂, κ)``.

    Args:
        mu: Raw expected points.
        prior: Position × price-band prior.
        sigma: Forecast sd.
        shrinkage: Prior strength ``κ``.

    Returns:
        Shrunk mean. Equals ``mu`` when ``shrinkage`` or ``sigma`` is 0.
    """
    weight = shrink_weight(sigma, shrinkage)
    if weight == 0.0:
        return float(mu)
    return (1.0 - weight) * float(mu) + weight * float(prior)


def risk_adjust(
    mu: float,
    sigma: float,
    *,
    objective: PlannerObjectiveName,
    risk_lambda: float,
) -> float:
    """Apply mean − λ·sd when ``objective`` is ``mean_minus_sd``.

    Args:
        mu: Mean (already shrunk when shrinkage is on).
        sigma: Forecast sd.
        objective: ``mean`` leaves ``mu`` unchanged.
        risk_lambda: λ ≥ 0.

    Returns:
        Objective coefficient contribution for this player–step.
    """
    if objective != "mean_minus_sd" or risk_lambda <= 0.0:
        return float(mu)
    return float(mu) - float(risk_lambda) * max(float(sigma), 0.0)


def apply_objective_levers(
    points: pl.DataFrame,
    players: pl.DataFrame,
    *,
    shrinkage: float = 0.0,
    objective: PlannerObjectiveName = "mean",
    risk_lambda: float = 0.0,
) -> pl.DataFrame:
    """Rewrite horizon ``xpts`` for the MILP objective.

    Shrinks each μ̂ toward the cross-sectional mean of μ̂ in the same
    ``(position, price_band, step)`` cell, with weight
    ``κ σ̂² / (1 + κ σ̂²)``. Then optionally subtracts ``λ · σ̂``.

    Missing / null ``xpts_sd`` is treated as 0 (no shrink from uncertainty,
    no risk penalty). When ``shrinkage == 0`` and λ is unused, returns the
    input ``xpts`` unchanged (bit-identical identity).

    Args:
        points: ``player_key``, ``step``, ``xpts``; optional ``xpts_sd``.
        players: ``player_key``, ``position``, ``price`` (CandidateSchema).
        shrinkage: EB prior strength κ.
        objective: ``mean`` or ``mean_minus_sd``.
        risk_lambda: λ for the risk term.

    Returns:
        ``player_key``, ``step``, ``xpts`` (objective values).

    Raises:
        ValueError: Required columns are missing, or knobs are negative.
    """
    levers = ObjectiveLevers(
        shrinkage=shrinkage, objective=objective, risk_lambda=risk_lambda
    )
    required_points = {"player_key", "step", "xpts"}
    missing_pts = required_points - set(points.columns)
    if missing_pts:
        raise ValueError(f"points missing columns: {sorted(missing_pts)}")
    required_players = {"player_key", "position", "price"}
    missing_pl = required_players - set(players.columns)
    if missing_pl:
        raise ValueError(f"players missing columns: {sorted(missing_pl)}")

    base = points.select("player_key", "step", "xpts")
    if not levers.active():
        return base

    if "xpts_sd" in points.columns:
        scored = points.select("player_key", "step", "xpts", "xpts_sd")
    else:
        scored = base.with_columns(pl.lit(0.0).cast(pl.Float64).alias("xpts_sd"))

    meta = players.select("player_key", "position", "price").unique(
        subset=["player_key"]
    )
    joined = scored.join(meta, on="player_key", how="inner", validate="m:1")
    if joined.is_empty():
        return base

    # Lazy import: error_attribution → points_scores → store → optimise → here.
    from fplt.backtest.error_attribution import price_band

    bands = [price_band(int(price)) for price in joined["price"].to_list()]
    working = joined.with_columns(
        pl.Series("price_band", bands),
        pl.col("xpts_sd").fill_null(0.0).clip(lower_bound=0.0),
    )
    priors = working.group_by("position", "price_band", "step").agg(
        pl.col("xpts").mean().alias("prior")
    )
    with_prior = working.join(
        priors, on=["position", "price_band", "step"], how="left", validate="m:1"
    )

    rows: list[dict[str, object]] = []
    for row in with_prior.iter_rows(named=True):
        mu = float(row["xpts"])
        sigma = float(row["xpts_sd"])
        prior = float(row["prior"])
        shrunk = shrink_mean(mu, prior, sigma, levers.shrinkage)
        value = risk_adjust(
            shrunk,
            sigma,
            objective=levers.objective,
            risk_lambda=levers.risk_lambda,
        )
        rows.append(
            {
                "player_key": int(row["player_key"]),
                "step": int(row["step"]),
                "xpts": value,
            }
        )
    # Players present in ``points`` but absent from ``players`` keep raw μ̂
    # (plan_squad already drops non-candidates via ``_expected``).
    adjusted = pl.DataFrame(
        rows,
        schema={
            "player_key": pl.Int64(),
            "step": pl.Int64(),
            "xpts": pl.Float64(),
        },
    )
    kept_keys = set(adjusted["player_key"].to_list())
    orphans = base.filter(~pl.col("player_key").is_in(list(kept_keys)))
    if orphans.is_empty():
        return adjusted
    return pl.concat([adjusted, orphans], how="vertical_relaxed")


def levers_from_planner(planner: PlannerSpec) -> ObjectiveLevers:
    """Build ``ObjectiveLevers`` from a ``PlannerSpec``.

    Args:
        planner: Pipeline planner section.

    Returns:
        Frozen lever knobs for ``plan_squad`` / ``apply_objective_levers``.
    """
    return ObjectiveLevers(
        shrinkage=planner.shrinkage,
        objective=planner.objective,
        risk_lambda=planner.risk_lambda,
    )
