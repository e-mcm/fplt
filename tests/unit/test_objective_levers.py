"""Toolkit §3: optimiser shrinkage and mean − λ·sd objective levers."""

from __future__ import annotations

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.models.pipeline_patch import apply_patch
from fplt.models.pipeline_spec import PlannerSpec, live_pipeline_defaults
from fplt.optimise.objective_levers import (
    ObjectiveLevers,
    apply_objective_levers,
    levers_from_planner,
    risk_adjust,
    shrink_mean,
    shrink_weight,
)
from fplt.optimise.plan import plan_squad
from fplt.optimise.squad import select_squad
from fplt.optimise.squad_integrity import locked_fifteen_issue
from fplt.optimise.state import OwnedPlayer, SquadState


def _pool() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    player = 1
    for club in range(1, 7):
        for position in ("GK", "DEF", "DEF", "MID", "FWD"):
            rows.append(
                {
                    "player_key": player,
                    "position": position,
                    "team_key": club,
                    "price": 40 + club,
                    "xpts": float(club + (1 if position == "DEF" else 0)),
                }
            )
            player += 1
    return pl.DataFrame(rows)


def _state(**overrides: object) -> SquadState:
    values: dict[str, object] = {
        "bank": 1000,
        "free_transfers": 1,
        "ft_bank_cap": 2,
        "hit_cost": 4,
        "decay": 1.0,
        "bench_weight": 0.0,
        "owned": [],
    }
    values.update(overrides)
    return SquadState.model_validate(values)


def test_shrink_weight_zero_when_kappa_or_sigma_zero() -> None:
    assert shrink_weight(2.0, 0.0) == 0.0
    assert shrink_weight(0.0, 1.0) == 0.0
    assert 0.0 < shrink_weight(2.0, 0.5) < 1.0


def test_identity_when_shrink_and_lambda_zero() -> None:
    """shrink = 0 and λ = 0 reproduce the raw μ̂ objective exactly."""
    pool = _pool()
    points = pool.select(
        "player_key",
        pl.lit(0).alias("step"),
        "xpts",
        pl.lit(1.5).alias("xpts_sd"),
    )
    players = pool.select("player_key", "position", "team_key", "price")
    for objective in ("mean", "mean_minus_sd"):
        out = apply_objective_levers(
            points,
            players,
            shrinkage=0.0,
            objective=objective,  # type: ignore[arg-type]
            risk_lambda=0.0,
        )
        joined = points.select("player_key", "step", "xpts").join(
            out, on=["player_key", "step"]
        )
        assert joined["xpts"].to_list() == joined["xpts_right"].to_list()


def test_plan_squad_identity_at_zero_levers() -> None:
    pool = _pool()
    points = pool.select(
        "player_key",
        pl.lit(0).alias("step"),
        "xpts",
        (pl.col("xpts") * 0.2).alias("xpts_sd"),
    )
    control = plan_squad(
        pool.drop("xpts"), points, _state(), initial=True, horizon=1, prune=False
    )
    zeroed = plan_squad(
        pool.drop("xpts"),
        points,
        _state(),
        initial=True,
        horizon=1,
        prune=False,
        shrinkage=0.0,
        objective="mean_minus_sd",
        risk_lambda=0.0,
    )
    assert control.points == pytest.approx(zeroed.points)
    left = (
        control.picks.filter(~pl.col("sold"))
        .select("player_key", "in_xi", "captain", "vice")
        .sort("player_key")
    )
    right = (
        zeroed.picks.filter(~pl.col("sold"))
        .select("player_key", "in_xi", "captain", "vice")
        .sort("player_key")
    )
    assert left.equals(right)


def test_risk_term_subtracts_lambda_sd() -> None:
    assert risk_adjust(5.0, 2.0, objective="mean", risk_lambda=0.5) == 5.0
    assert risk_adjust(5.0, 2.0, objective="mean_minus_sd", risk_lambda=0.5) == 4.0
    assert risk_adjust(5.0, 2.0, objective="mean_minus_sd", risk_lambda=0.0) == 5.0
    # Negative sd is floored at 0 for the penalty.
    assert risk_adjust(5.0, -1.0, objective="mean_minus_sd", risk_lambda=0.5) == 5.0


def test_apply_objective_levers_missing_columns() -> None:
    with pytest.raises(ValueError, match="points missing"):
        apply_objective_levers(
            pl.DataFrame({"player_key": [1], "step": [0]}),
            pl.DataFrame({"player_key": [1], "position": ["MID"], "price": [70]}),
            shrinkage=1.0,
        )
    with pytest.raises(ValueError, match="players missing"):
        apply_objective_levers(
            pl.DataFrame({"player_key": [1], "step": [0], "xpts": [1.0]}),
            pl.DataFrame({"player_key": [1], "position": ["MID"]}),
            shrinkage=1.0,
        )


def test_apply_without_xpts_sd_and_orphans() -> None:
    players = pl.DataFrame(
        {
            "player_key": [1, 2],
            "position": ["MID", "MID"],
            "price": [70, 70],
        }
    )
    points = pl.DataFrame(
        {
            "player_key": [1, 2, 99],
            "step": [0, 0, 0],
            "xpts": [8.0, 4.0, 12.0],
        }
    )
    out = apply_objective_levers(
        points, players, shrinkage=1.0, objective="mean_minus_sd", risk_lambda=0.1
    )
    keys = set(out["player_key"].to_list())
    assert keys == {1, 2, 99}
    # Orphan keeps raw μ̂ (no meta → not rewritten).
    orphan = out.filter(pl.col("player_key") == 99)["xpts"][0]
    assert float(orphan) == pytest.approx(12.0)


def test_apply_empty_join_returns_base() -> None:
    players = pl.DataFrame({"player_key": [9], "position": ["MID"], "price": [70]})
    points = pl.DataFrame(
        {"player_key": [1], "step": [0], "xpts": [5.0], "xpts_sd": [1.0]}
    )
    out = apply_objective_levers(points, players, shrinkage=1.0)
    assert out["xpts"].to_list() == [5.0]


def test_shrink_pulls_toward_position_price_prior() -> None:
    players = pl.DataFrame(
        {
            "player_key": [1, 2, 3],
            "position": ["MID", "MID", "MID"],
            "price": [70, 70, 70],
        }
    )
    points = pl.DataFrame(
        {
            "player_key": [1, 2, 3],
            "step": [0, 0, 0],
            "xpts": [10.0, 4.0, 4.0],
            "xpts_sd": [3.0, 0.5, 0.5],
        }
    )
    out = apply_objective_levers(
        points, players, shrinkage=1.0, objective="mean", risk_lambda=0.0
    )
    by_key = {int(r["player_key"]): float(r["xpts"]) for r in out.iter_rows(named=True)}
    # Player 1 is an uncertain high outlier → pulled down toward ~6.
    assert by_key[1] < 10.0
    assert by_key[1] > 6.0
    # Low-σ players move less than the high-σ outlier toward the prior (~6).
    assert abs(by_key[2] - 4.0) < abs(by_key[1] - 10.0)
    assert by_key[2] < 6.0


def test_levers_from_planner_and_patch() -> None:
    base = live_pipeline_defaults(model="dc_layered_v4_native")
    assert levers_from_planner(base.planner) == ObjectiveLevers()
    arm = apply_patch(
        base,
        {
            "planner.shrinkage": 0.5,
            "planner.objective": "mean_minus_sd",
            "planner.risk_lambda": 0.25,
        },
    )
    levers = levers_from_planner(arm.pipeline.planner)
    assert levers.shrinkage == pytest.approx(0.5)
    assert levers.objective == "mean_minus_sd"
    assert levers.risk_lambda == pytest.approx(0.25)
    assert levers.active()


def test_planner_spec_rejects_negative_levers() -> None:
    with pytest.raises(ValidationError):
        PlannerSpec(shrinkage=-0.1)
    with pytest.raises(ValidationError):
        PlannerSpec(risk_lambda=-0.1)


def test_plan_squad_constraints_with_levers() -> None:
    """Active levers still yield a legal locked fifteen on a small pool."""
    pool = _pool()
    points = pool.select(
        "player_key",
        pl.lit(0).alias("step"),
        "xpts",
        (pl.col("xpts") * 0.3 + 0.5).alias("xpts_sd"),
    )
    plan = plan_squad(
        pool.drop("xpts"),
        points,
        _state(),
        initial=True,
        horizon=1,
        prune=False,
        shrinkage=2.0,
        objective="mean_minus_sd",
        risk_lambda=0.4,
        lineup_reopt=False,
    )
    kept = plan.picks.filter(~pl.col("sold"))
    assert locked_fifteen_issue(kept) is None
    assert kept.filter(pl.col("in_xi")).height == 11
    assert kept.filter(pl.col("captain")).height == 1
    assert kept.filter(pl.col("vice")).height == 1
    assert int(kept["price"].sum()) <= 1000
    # Reported pick xpts stay on the raw forecast (not risk-adjusted).
    raw = {int(r["player_key"]): float(r["xpts"]) for r in points.iter_rows(named=True)}
    for row in kept.iter_rows(named=True):
        assert float(row["xpts"]) == pytest.approx(raw[int(row["player_key"])])


def test_plan_squad_constraints_on_owned_with_levers() -> None:
    pool = _pool()
    selected = select_squad(pool).players
    owned = [
        OwnedPlayer(player_key=int(key), selling_price=int(price))
        for key, price in selected.select("player_key", "price").iter_rows()
    ]
    bank = 1000 - int(selected["price"].sum())
    points = pool.select(
        "player_key",
        pl.lit(0).alias("step"),
        "xpts",
        pl.lit(1.0).alias("xpts_sd"),
    )
    plan = plan_squad(
        pool.select("player_key", "position", "team_key", "price"),
        points,
        _state(bank=bank, owned=owned),
        initial=False,
        horizon=1,
        prune=False,
        shrinkage=1.0,
        objective="mean_minus_sd",
        risk_lambda=0.3,
        lineup_reopt=False,
    )
    kept = plan.picks.filter(~pl.col("sold"))
    assert locked_fifteen_issue(kept) is None
    assert kept.height == 15


@given(
    mu=st.floats(min_value=-5.0, max_value=20.0, allow_nan=False, allow_infinity=False),
    prior=st.floats(
        min_value=-5.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
    sigma=st.floats(
        min_value=0.0, max_value=10.0, allow_nan=False, allow_infinity=False
    ),
    k_lo=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
    k_hi=st.floats(min_value=0.0, max_value=5.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=80, deadline=None)
def test_monotone_shrink_toward_prior(
    mu: float, prior: float, sigma: float, k_lo: float, k_hi: float
) -> None:
    """Larger κ never increases distance from the prior (hypothesis)."""
    low, high = sorted((k_lo, k_hi))
    left = shrink_mean(mu, prior, sigma, low)
    right = shrink_mean(mu, prior, sigma, high)
    assert abs(right - prior) <= abs(left - prior) + 1e-9
