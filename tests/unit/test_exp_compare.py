"""Compare-engine stage 1 for non-layered EvalSpec arms (model review B2a)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
import yaml

from fplt.backtest.compare import CompareResult
from fplt.backtest.exp_compare import (
    COMPARE_ENGINE,
    COMPARE_STAGE1_LOSSES,
    arm_metrics_from_ledger,
    compare_arm_labels,
    is_layered_spec,
    run_compare_stage1,
    uses_compare_engine,
)
from fplt.backtest.exp_run import (
    decide_and_summarise,
    run_experiment,
    validate_eval_spec,
)
from fplt.backtest.intervals import per_gw_losses
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.store.experiment_submit import load_eval_ref
from fplt.store.experiments import experiment_dir, load_experiment_manifest
from tests.builders import build_league

_LOCK = "a" * 64
_SHA = "deadbeef"


def _ledger(model_id: str, gws: int = 3, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 5 * gws
    return pl.DataFrame(
        {
            "model_id": [model_id] * n,
            "horizon": [1] * n,
            "target_season": ["2024-25"] * n,
            "target_gw": [g for g in range(1, gws + 1) for _ in range(5)],
            "player_key": list(range(n)),
            "xpts": rng.uniform(0, 8, n).tolist(),
            "p_60": rng.uniform(0.05, 0.9, n).tolist(),
            "p_haul": rng.uniform(0.0, 0.3, n).tolist(),
            "actual_pts": rng.integers(0, 15, n).tolist(),
            "actual_minutes": rng.choice([0, 30, 60, 90], n).tolist(),
        }
    )


def test_layered_kind_detection_picks_the_engine() -> None:
    models = load_model_specs()
    assert is_layered_spec(models["dc_layered_v4"])
    assert not is_layered_spec(models["rolling_mean_v1"])
    assert not uses_compare_engine(("dc_layered_v4", "dc_layered_v2"), models)
    assert uses_compare_engine(("dc_layered_v4", "stacked_gbm_v1"), models)
    assert uses_compare_engine(("rolling_mean_v1", "rolling_mean_v2"), models)


def test_compare_arm_labels() -> None:
    assert compare_arm_labels("c", "t", ["a2"]) == {
        "control": "c",
        "treatment": "t",
        "a2": "a2",
    }
    with pytest.raises(ValueError, match="distinct ModelSpec per arm"):
        compare_arm_labels("c", "c", [])


def test_arm_metrics_from_ledger_uses_per_gw_loss_definitions() -> None:
    ledger = pl.concat(
        [
            _ledger("id_c", seed=1),
            _ledger("id_t", seed=2),
            # Other horizons, unscored rows and other models are ignored.
            _ledger("id_c", seed=3).with_columns(
                pl.lit(2, dtype=pl.Int64).alias("horizon")
            ),
            _ledger("id_x", seed=4),
        ]
    )
    ledger = pl.concat(
        [
            ledger,
            _ledger("id_c", gws=1, seed=5).with_columns(
                pl.lit(None, dtype=pl.Int64).alias("actual_pts")
            ),
        ],
        how="vertical_relaxed",
    )
    metrics, by_gw = arm_metrics_from_ledger(
        ledger, model_ids={"control": "id_c", "treatment": "id_t"}, window="w"
    )
    ArmMetricsSchema.validate(metrics)
    ArmMetricsByGwSchema.validate(by_gw)
    assert set(metrics["arm"]) == {"control", "treatment"}
    assert set(metrics["stage"]) == {"prediction"}
    names = set(metrics["metric"])
    assert {"rmse", "mse_mean", "mae", "brier_60", "brier_haul", "log_haul"} <= names
    assert names <= {"mse_mean", *COMPARE_STAGE1_LOSSES}
    # Event losses without probability columns (goal, assist ...) are absent.
    assert not any(m.endswith(("goal", "assist", "_cs", "played")) for m in names)
    control = _ledger("id_c", seed=1)
    expected = per_gw_losses(control, model_id="id_c", metric="rmse")
    got = by_gw.filter(
        (pl.col("arm") == "control") & (pl.col("metric") == "rmse")
    ).sort("gw")
    assert got["value"].to_list() == pytest.approx(expected["loss"].to_list())
    assert got["n"].to_list() == [5, 5, 5]
    mse = by_gw.filter(
        (pl.col("arm") == "control") & (pl.col("metric") == "mse_mean")
    ).sort("gw")
    assert mse["value"].to_list() == pytest.approx(
        [v**2 for v in expected["loss"].to_list()]
    )
    pooled = metrics.filter(
        (pl.col("arm") == "control") & (pl.col("metric") == "mse_mean")
    ).row(0, named=True)
    errors = (control["xpts"] - control["actual_pts"]).to_numpy()
    assert pooled["value"] == pytest.approx(float(np.mean(errors**2)))
    assert pooled["n"] == 15
    assert pooled["window"] == "w"
    no_haul, _ = arm_metrics_from_ledger(
        _ledger("id_c").with_columns(pl.lit(None, dtype=pl.Float64).alias("p_haul")),
        model_ids={"control": "id_c"},
        window="w",
    )
    assert "brier_haul" not in set(no_haul["metric"])
    assert "rmse" in set(no_haul["metric"])
    empty, empty_gw = arm_metrics_from_ledger(
        ledger, model_ids={"control": "missing"}, window="w"
    )
    assert empty.is_empty()
    assert empty_gw.is_empty()


def _compare_result(runs: tuple[Any, ...] = ()) -> CompareResult:
    return CompareResult(
        season="2024-25",
        test_from_gw=1,
        test_to_gw=1,
        fit_gw=1,
        seasons_back=None,
        modes=("walk_forward",),
        runs=runs,
        summary=pl.DataFrame(),
        detail=pl.DataFrame(),
        output_dir=Path("."),
    )


def test_run_compare_stage1_raises_when_an_arm_scored_nothing(tmp_path: Path) -> None:
    with (
        patch(
            "fplt.backtest.exp_compare.compare_models", return_value=_compare_result()
        ) as called,
        pytest.raises(ValueError, match=r"scored no rows for arm\(s\)"),
    ):
        run_compare_stage1(
            tmp_path,
            labels={"control": "rolling_mean_v1", "treatment": "rolling_mean_v2"},
            season="2024-25",
            from_gw=1,
            to_gw=1,
            window="2024-25:1-1",
            seasons_back=None,
            eval_seed=7,
            output_dir=tmp_path / "out",
        )
    kwargs = called.call_args.kwargs
    assert kwargs["models"] == ["rolling_mean_v1", "rolling_mean_v2"]
    assert kwargs["modes"] == ["walk_forward"]
    assert kwargs["fit_gw"] == 1
    assert kwargs["eval_seed"] == 7


def _write_eval(
    folder: Path,
    *,
    name: str = "rolling_compare",
    screen_metric: str | None = None,
    control: str = "rolling_mean_v1",
    treatment: str | dict[str, Any] = "rolling_mean_v2",
) -> None:
    payload: dict[str, Any] = {
        "name": name,
        "kind": "model",
        "question": "Does the v2 rolling window help?",
        "change": {"lever": "model_fork", "orientation": "opt_in", "diff": ["name"]},
        "control": control,
        "treatment": treatment,
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 1,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "steps": 1},
        "gates": {"keep_if": {"prediction_any": ["rmse"]}},
    }
    if screen_metric is not None:
        payload["screen_metric"] = screen_metric
    (folder / f"{name}.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")


def _skip_structural(monkeypatch: pytest.MonkeyPatch) -> None:
    # The builder league has one GW; the stage-1 GW floor is not under test.
    monkeypatch.setattr(
        "fplt.backtest.eval_structure.structural_eval_failures", lambda *a, **k: []
    )


def test_validate_eval_spec_routes_non_layered_arms_to_the_compare_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skip_structural(monkeypatch)
    _write_eval(tmp_path)
    spec = load_eval_ref("rolling_compare", evals_dir=tmp_path)
    assert validate_eval_spec(spec) == COMPARE_ENGINE
    _write_eval(tmp_path, name="declared", screen_metric="prediction/mae")
    assert (
        validate_eval_spec(load_eval_ref("declared", evals_dir=tmp_path))
        == COMPARE_ENGINE
    )
    _write_eval(tmp_path, name="component_screen", screen_metric="components/rps")
    with pytest.raises(ValueError, match="scores stage 'prediction' only"):
        validate_eval_spec(load_eval_ref("component_screen", evals_dir=tmp_path))


def test_compare_engine_rejects_patched_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _skip_structural(monkeypatch)
    _write_eval(
        tmp_path,
        name="patched",
        treatment={"base": "rolling_mean_v1", "patch": {"params.window": 3}},
    )
    with pytest.raises(ValueError, match="patched arms .* need layered arms"):
        validate_eval_spec(load_eval_ref("patched", evals_dir=tmp_path))
    with pytest.raises(ValueError, match="patched arms .* need layered arms"):
        run_experiment(tmp_path / "data", "patched", evals_dir=tmp_path)


def test_stacked_residual_spec_validates_through_the_compare_engine() -> None:
    spec = load_eval_ref("stacked_residual_ab")
    assert validate_eval_spec(spec) == COMPARE_ENGINE


def test_exp_run_screens_non_layered_arms_and_resumes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    build_league(DataStore(data_dir))
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    first = run_experiment(
        data_dir,
        "rolling_compare",
        evals_dir=evals,
        batch_id="batch_20261204T020000Z_bbbbbb",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_b2a",
        host="test",
        submitted_by="test",
    )
    assert first.resumed is False
    assert first.stage1_n_sims is None
    assert first.screen_metric == "prediction/mse_mean"
    assert set(first.arm_models) == {"control", "treatment"}
    assert first.arm_models["treatment"].name == "rolling_mean_v2"
    ArmMetricsSchema.validate(first.arm_metrics)
    assert set(first.arm_metrics["arm"]) == {"control", "treatment"}
    root = experiment_dir(data_dir, first.experiment_id)
    for name in ("arm_metrics", "arm_metrics_by_gw", "screen"):
        assert (root / "results" / f"{name}.parquet").is_file()
    treated = first.screen.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert treated["stop_reason"] == "stage1_insufficient_gws"
    mse = first.arm_metrics.filter(pl.col("metric") == "mse_mean")
    assert all(math.isfinite(v) for v in mse["value"].to_list())
    assert load_experiment_manifest(data_dir, first.experiment_id).stage1_n_sims is None

    with patch(
        "fplt.backtest.exp_compare.compare_models",
        side_effect=AssertionError("resume must not refit"),
    ):
        second = run_experiment(
            data_dir,
            "rolling_compare",
            evals_dir=evals,
            code_sha=_SHA,
            lockfile_hash=_LOCK,
            build_id="build_b2a",
            host="test",
            submitted_by="test",
        )
    assert second.resumed is True
    assert second.experiment_id == first.experiment_id
    assert second.skipped_arms == ("control", "treatment")
    assert second.screen.equals(first.screen)
    assert second.arm_models["control"].name == "rolling_mean_v1"
    # Stage 2 accepts the registered (non-layered) ModelSpecs; the one-GW
    # window leaves no testable survivor, so it stops without simulating.
    decision = decide_and_summarise(data_dir, second)
    assert decision is not None
    assert decision.label == "inconclusive"
    assert (root / "results" / "verdict.json").is_file()
