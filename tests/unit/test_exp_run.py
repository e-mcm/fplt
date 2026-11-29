"""Loop #445: fplt exp run submit + stage-1 screen."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.exp_run import (
    eval_window_label,
    run_experiment,
    stage1_component_slot,
    stage1_scores_from_arm_metrics,
    treatment_patches_from_eval,
)
from fplt.backtest.promote_eval import load_eval_spec
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.schemas.experiment_results import ArmMetricsSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiments import (
    experiment_dir,
    is_stage1_arm_complete,
    load_experiment_manifest,
)
from tests.builders import build_league

_LOCK = "a" * 64
_SHA = "deadbeef"
_TS = datetime(2026, 11, 29, 2, 0, 0, tzinfo=UTC)


def _league(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    build_league(DataStore(root))
    return root


def _write_eval(folder: Path, *, name: str = "minutes_stage1") -> Path:
    payload = {
        "name": name,
        "kind": "config",
        "question": "Does a stronger logistic blend help minutes?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "slot": "minutes",
            "allow_multi_lever": True,
            "diff": ["components.minutes.params.logistic_blend"],
        },
        "control": "dc_layered_v4",
        "treatment": "dc_layered_v2",
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 1,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {
            "min_coverage": 0.5,
            "keep_if": {
                "components_any": ["minutes_brier_60"],
                "prediction_any": ["rmse"],
            },
            "drop_if": {
                "coverage_below_min": True,
                "mean_ppg_gate_fail": True,
            },
        },
    }
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_eval_helpers_window_slot_patches(tmp_path: Path) -> None:
    path = _write_eval(tmp_path)
    spec = load_eval_spec(path.stem, directory=tmp_path)
    assert eval_window_label(spec) == "2024-25:1-1"
    assert stage1_component_slot(spec) == "minutes"
    patches, labels = treatment_patches_from_eval(spec)
    assert labels == ["treatment"]
    assert patches == [{"model": "dc_layered_v2"}]


def test_stage1_scores_from_arm_metrics_loss_orientation() -> None:
    arm_metrics = pl.DataFrame(
        {
            "arm": ["control", "treatment"],
            "window": ["w", "w"],
            "metric": ["brier_60", "brier_60"],
            "value": [0.25, 0.20],
            "se": [None, None],
            "n": [10, 10],
            "stage": ["components", "components"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    ArmMetricsSchema.validate(arm_metrics)
    scores = stage1_scores_from_arm_metrics(arm_metrics)
    assert len(scores) == 1
    assert scores[0].arm == "treatment"
    assert scores[0].effect == pytest.approx(0.05)


def test_exp_run_e2e_schema_cache_and_resume(tmp_path: Path) -> None:
    """Builder e2e: results schema, cache reuse, resume skips completed arms."""
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    first = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        batch_label="stage1-test",
        batch_id="batch_20261129T020000Z_aaaaaa",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_exp_run",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert first.resumed is False
    assert first.stage1_n_sims == 40
    ArmMetricsSchema.validate(first.arm_metrics)
    TwoStageScreenSchema.validate(first.screen)
    root = experiment_dir(data_dir, first.experiment_id)
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
    manifest = load_experiment_manifest(data_dir, first.experiment_id)
    assert manifest.stage1_n_sims == 40
    assert manifest.flavour == "ab"
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "control")
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "treatment")
    # Control fills the cache; shared slots are reused on the treatment arm.
    assert sum(first.cache.hits.values()) >= 1
    assert (
        first.cache.misses.get("minutes", 0) >= 1
        or first.cache.hits.get("minutes", 0) >= 1
    )

    second = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        batch_label="stage1-test",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_exp_run",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert second.resumed is True
    assert second.experiment_id == first.experiment_id
    assert "control" in second.skipped_arms
    assert "treatment" in second.skipped_arms
    assert sum(second.cache.misses.values()) == 0
    TwoStageScreenSchema.validate(second.screen)


def test_cli_exp_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="cli_stage1")
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    main(
        [
            "exp",
            "run",
            "cli_stage1",
            "--evals-dir",
            str(evals),
            "--batch",
            "cli",
            "--n-sims",
            "40",
            "--stage1-n-sims",
            "40",
            "--build-id",
            "cli_build",
        ]
    )
