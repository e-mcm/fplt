"""Toolkit 9: sweeps grid arms, response curves, holdout re-test."""

from __future__ import annotations

import math

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.backtest.decision_engine import holdout_arms_to_test
from fplt.backtest.sweeps import (
    SweepGrid,
    arm_key,
    build_heatmap,
    build_response_curve,
    expand_sweep_arms,
    grid_paths_ordered,
    grid_resolution,
    holdout_series_for_selected,
    run_sweep,
    select_sweep_point,
)
from fplt.models.pipeline_patch import expand_grid
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.sweeps import HeatmapSchema, ResponseCurveSchema


def _base(**kwargs: object):
    return live_pipeline_defaults(
        model="dc_layered_v4",
        mc_backend="python",
        name="production",
        **kwargs,  # type: ignore[arg-type]
    )


def test_grid_resolution_and_ordering() -> None:
    """Resolution is the cartesian product; path order does not change hashes."""
    base = _base()
    grid_a = {
        "planner.horizon": [3, 5, 7],
        "planner.decay": [0.8, 0.9],
    }
    grid_b = {
        "planner.decay": [0.9, 0.8],
        "planner.horizon": [7, 5, 3],
    }
    assert grid_resolution(grid_a) == 6
    assert grid_resolution({}) == 1
    assert grid_paths_ordered(grid_a) == ("planner.decay", "planner.horizon")

    arms_a = expand_sweep_arms(base, grid_a)
    arms_b = expand_sweep_arms(base, SweepGrid(paths=grid_b))
    assert len(arms_a) == 6
    assert {a.pipeline_hash for a in arms_a} == {b.pipeline_hash for b in arms_b}
    # Sorted paths then product: decay first, then horizon.
    expected_patches = [
        {"planner.decay": 0.8, "planner.horizon": 3},
        {"planner.decay": 0.8, "planner.horizon": 5},
        {"planner.decay": 0.8, "planner.horizon": 7},
        {"planner.decay": 0.9, "planner.horizon": 3},
        {"planner.decay": 0.9, "planner.horizon": 5},
        {"planner.decay": 0.9, "planner.horizon": 7},
    ]
    assert [dict(a.patch) for a in arms_a] == expected_patches
    # Same ordering contract as expand_grid.
    assert [a.pipeline_hash for a in arms_a] == [
        a.pipeline_hash for a in expand_grid(base, grid_a)
    ]


def test_sweep_grid_validation() -> None:
    with pytest.raises(ValidationError):
        SweepGrid(paths={"": [1.0]})
    with pytest.raises(ValidationError):
        SweepGrid(paths={"planner.horizon": []})
    with pytest.raises(ValidationError):
        SweepGrid(paths={"planner.horizon": "not-a-sequence"})  # type: ignore[dict-item]


def test_response_curve_on_synthetic_quadratic() -> None:
    """Quadratic metric −(x−3)² peaks at x=3; curve ordered; that point selected."""
    base = _base()
    path = "planner.horizon"
    xs = [1, 2, 3, 4, 5]
    arms = expand_sweep_arms(base, {path: xs})
    # Oriented: higher better. Peak at x=3 → metric 0; neighbours negative.
    metrics = {arm_key(arm): -((float(arm.patch[path]) - 3.0) ** 2) for arm in arms}
    selected = select_sweep_point(metrics)
    peak = next(a for a in arms if a.patch[path] == 3)
    assert selected == arm_key(peak)
    assert math.isclose(metrics[selected], 0.0)

    curve = build_response_curve(
        arms,
        metrics,
        path=path,
        metric="season_points",
        window="primary",
        selected_arm=selected,
        ci={selected: (-0.1, 0.1)},
    )
    ResponseCurveSchema.validate(curve)
    assert curve["param_value"].to_list() == [float(x) for x in xs]
    assert curve["value"].to_list() == [metrics[arm_key(a)] for a in arms]
    assert curve.filter(pl.col("selected"))["arm"].to_list() == [selected]
    assert curve.filter(pl.col("selected"))["param_value"].to_list() == [3.0]


def test_heatmap_two_param_grid() -> None:
    base = _base()
    grid = {
        "planner.horizon": [3, 5],
        "planner.decay": [0.85, 0.9],
    }
    arms = expand_sweep_arms(base, grid)
    metrics = {
        arm_key(arm): float(arm.patch["planner.horizon"])
        + float(arm.patch["planner.decay"])
        for arm in arms
    }
    selected = select_sweep_point(metrics)
    table = build_heatmap(
        arms,
        metrics,
        path_x="planner.decay",
        path_y="planner.horizon",
        metric="season_points",
        selected_arm=selected,
    )
    HeatmapSchema.validate(table)
    assert table.height == 4
    # Ordered by x then y.
    assert table["param_value_x"].to_list() == [0.85, 0.85, 0.9, 0.9]
    assert table["param_value_y"].to_list() == [3, 5, 3, 5]
    assert table.filter(pl.col("selected")).height == 1


def test_holdout_only_for_chosen_point() -> None:
    """Holdout re-test keeps only the selected treatment arm (extras dropped)."""
    base = _base()
    path = "planner.horizon"
    arms = expand_sweep_arms(base, {path: [3, 5, 7]})
    metrics = {arm_key(arm): float(arm.patch[path]) for arm in arms}
    result = run_sweep(
        base,
        {path: [3, 5, 7]},
        selection_scores=metrics,
        metric="season_points",
        holdout_series={
            arm_key(arms[0]): [0.1] * 10,
            arm_key(arms[1]): [0.2] * 10,
            arm_key(arms[2]): [0.9] * 10,  # winner (horizon=7)
        },
    )
    assert result.selected_arm == arm_key(arms[2])
    assert result.holdout_arms == holdout_arms_to_test(result.selected_arm)
    assert result.holdout_arms == ("control", result.selected_arm)
    filtered = holdout_series_for_selected(
        {
            arm_key(arms[0]): [0.1] * 10,
            arm_key(arms[1]): [0.2] * 10,
            arm_key(arms[2]): [0.9] * 10,
        },
        result.selected_arm or "",
    )
    assert set(filtered) == {result.selected_arm}
    assert result.response_curve is not None
    ResponseCurveSchema.validate(result.response_curve)
    assert result.heatmap is None
    selected_rows = result.response_curve.filter(pl.col("selected"))
    assert selected_rows["param_value"].to_list() == [7.0]


def test_run_sweep_heatmap_and_empty_selection() -> None:
    base = _base()
    grid = {"planner.horizon": [3, 5], "planner.decay": [0.85, 0.9]}
    arms = expand_sweep_arms(base, grid)
    metrics = {arm_key(a): 1.0 for a in arms}
    # Tie → lexicographic arm name via select_arm.
    result = run_sweep(
        base,
        grid,
        selection_scores=metrics,
        metric="season_points",
    )
    assert result.heatmap is not None
    assert result.response_curve is None
    assert result.selected_arm is not None
    assert result.holdout_arms == ("control", result.selected_arm)

    empty = run_sweep(
        base,
        {},
        selection_scores={},
        metric="season_points",
    )
    assert len(empty.arms) == 1
    assert empty.selected_arm is None
    assert empty.holdout_arms == ()
    assert empty.response_curve is None
    assert empty.heatmap is None


def test_build_curve_errors() -> None:
    base = _base()
    arms = expand_sweep_arms(base, {"planner.horizon": [3, 5]})
    metrics = {arm_key(a): 1.0 for a in arms}
    with pytest.raises(ValueError, match="non-empty"):
        build_response_curve(arms, metrics, path="", metric="m")
    with pytest.raises(ValueError, match="does not include"):
        build_response_curve(arms, metrics, path="planner.decay", metric="m")
    with pytest.raises(ValueError, match="duplicate param_value"):
        build_response_curve(
            [arms[0], arms[0]], metrics, path="planner.horizon", metric="m"
        )
    with pytest.raises(ValueError, match="must differ"):
        build_heatmap(
            arms,
            metrics,
            path_x="planner.horizon",
            path_y="planner.horizon",
            metric="m",
        )
    with pytest.raises(ValueError, match="non-empty"):
        build_heatmap(arms, metrics, path_x="", path_y="planner.horizon", metric="m")
    with pytest.raises(ValueError, match="must include"):
        build_heatmap(
            arms,
            metrics,
            path_x="planner.horizon",
            path_y="planner.decay",
            metric="m",
        )
    two = expand_sweep_arms(
        base,
        {"planner.horizon": [3], "planner.decay": [0.85]},
    )
    with pytest.raises(ValueError, match="duplicate heatmap"):
        build_heatmap(
            [two[0], two[0]],
            {arm_key(two[0]): 1.0},
            path_x="planner.decay",
            path_y="planner.horizon",
            metric="m",
        )
    with pytest.raises(ValueError, match="treatment arm"):
        holdout_series_for_selected({"control": [1.0]}, "control")
    assert holdout_series_for_selected({"other": [1.0]}, "missing") == {}
    with pytest.raises(ValidationError):
        SweepGrid(paths=123)  # type: ignore[arg-type]


def test_numeric_param_coercion_rejects_non_numeric() -> None:
    base = _base()
    # Component substitution is a valid patch but not a numeric sweep axis.
    arms = expand_sweep_arms(
        base,
        {"model.components.minutes": ["empirical_minutes_v1"]},
    )
    with pytest.raises(ValueError, match="numeric"):
        build_response_curve(
            arms,
            {arm_key(arms[0]): 0.0},
            path="model.components.minutes",
            metric="brier",
        )


def test_nan_metrics_and_nonfinite_param() -> None:
    from fplt.models.pipeline_patch import ResolvedArm

    base = _base()
    arms = expand_sweep_arms(base, {"planner.horizon": [3, 5]})
    key = arm_key(arms[0])
    curve = build_response_curve(
        arms,
        {key: float("nan")},
        path="planner.horizon",
        metric="season_points",
        ci={key: (float("nan"), float("inf"))},
    )
    assert curve.filter(pl.col("arm") == key)["value"].to_list() == [None]
    assert curve.filter(pl.col("arm") == key)["ci_lo"].to_list() == [None]

    bad = ResolvedArm(
        patch={"planner.horizon": float("inf")},
        pipeline=base,
        pipeline_hash="deadbeef",
        label="inf_arm",
    )
    with pytest.raises(ValueError, match="finite"):
        build_response_curve(
            [bad], {"inf_arm": 0.0}, path="planner.horizon", metric="m"
        )


def test_three_param_grid_expands_without_tables() -> None:
    base = _base()
    grid = {
        "planner.horizon": [3, 5],
        "planner.decay": [0.85],
        "policy.hit_min_gain": [4.0, 5.0],
    }
    assert grid_resolution(grid) == 4
    result = run_sweep(
        base,
        grid,
        selection_scores={},
        metric="season_points",
    )
    assert len(result.arms) == 4
    assert result.response_curve is None
    assert result.heatmap is None
