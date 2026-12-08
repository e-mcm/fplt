"""Toolkit 11 / §4: screening n_sims, fit_fp reuse, experiment timing."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.component_experiment import run_component_experiment
from fplt.backtest.experiment_speed import (
    DEFAULT_STAGE1_N_SIMS,
    EXPERIMENT_TIMING_KIND,
    experiment_timing_path,
    n_sims_for_screening_stage,
    production_n_sims_from_params,
    reuse_fitted_component,
    upstream_fit_fp,
    write_experiment_timing,
)
from fplt.backtest.two_stage_screening import ScreeningConfig
from fplt.data.store import DataStore
from fplt.models.component_cache import component_cache_key
from fplt.store.experiments import load_experiment_manifest
from fplt.types import GWKey
from fplt.utils.timing import TimingSession, timed_phase, timing_session
from tests.builders import add_declared_sources, build_league

_LOCK = "b" * 64
_SHA = "cafebabe"


def _league(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    add_declared_sources(build_league(DataStore(root)))
    return root


def test_n_sims_for_screening_stage_rules() -> None:
    assert (
        n_sims_for_screening_stage(
            "stage1", production_n_sims=10_000, stage1_n_sims=2_000
        )
        == 2_000
    )
    assert (
        n_sims_for_screening_stage(
            "stage1", production_n_sims=10_000, stage1_n_sims=None
        )
        == 10_000
    )
    # Stage 2 always uses production, even when stage1_n_sims is set.
    assert (
        n_sims_for_screening_stage(
            "stage2", production_n_sims=10_000, stage1_n_sims=2_000
        )
        == 10_000
    )
    with pytest.raises(ValueError, match="production_n_sims"):
        n_sims_for_screening_stage("stage1", production_n_sims=0)
    with pytest.raises(ValueError, match="stage1_n_sims"):
        n_sims_for_screening_stage("stage1", production_n_sims=10_000, stage1_n_sims=0)


def test_screening_config_stage1_n_sims_and_defaults() -> None:
    cfg = ScreeningConfig()
    assert cfg.stage1_n_sims is None
    cheap = ScreeningConfig(stage1_n_sims=DEFAULT_STAGE1_N_SIMS)
    assert cheap.stage1_n_sims == DEFAULT_STAGE1_N_SIMS
    with pytest.raises(ValidationError):
        ScreeningConfig(stage1_n_sims=0)


def test_production_n_sims_from_params() -> None:
    assert production_n_sims_from_params({"n_sims": 10_000}) == 10_000
    assert production_n_sims_from_params({}) == 10_000
    with pytest.raises(ValueError, match="positive"):
        production_n_sims_from_params({"n_sims": 0})
    with pytest.raises(ValueError, match="int"):
        production_n_sims_from_params({"n_sims": "many"})


def test_upstream_fit_fp_matches_component_cache_key() -> None:
    deadline = GWKey("2024-25", 1)
    kwargs = {
        "component_spec_hash": "a" * 64,
        "upstream_hashes": {"minutes": "b" * 64},
        "code_fingerprint": "c" * 64,
        "lockfile_hash": _LOCK,
        "data_digest": "5" * 64,
        "deadline": deadline,
    }
    assert upstream_fit_fp(**kwargs) == component_cache_key(**kwargs)


def test_reuse_fitted_component_never_calls_fit() -> None:
    fit = MagicMock(side_effect=AssertionError("must not refit"))
    component, reused = reuse_fitted_component(precomputed={"ok": True}, fit=fit)
    assert reused is True
    assert component == {"ok": True}
    fit.assert_not_called()
    with pytest.raises(ValueError, match="precomputed"):
        reuse_fitted_component(precomputed=None, fit=fit)


def test_manifest_records_n_sims_and_timing_written(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    result = run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="minutes",
        arms=[{"model.components.minutes.params.logistic_blend": 0.85}],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="speed_build",
        experiment_id="exp_20261129T061800Z_speed1",
        screening_stage="stage1",
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.stage1_n_sims == 40
    assert manifest.production_n_sims == 10_000
    assert result.stage1_n_sims == 40
    assert result.production_n_sims == 10_000
    assert result.timing_path is not None
    assert result.timing_path.exists()
    assert result.timing_path == experiment_timing_path(data_dir, result.experiment_id)
    payload = result.timing_path.read_text(encoding="utf-8")
    assert EXPERIMENT_TIMING_KIND in payload
    assert "fit" in payload
    assert "predict" in payload
    assert "exp_component" in result.phases
    # Minutes arm reuses score via fit_fp (no Dixon–Coles refit).
    assert "score" in result.cache.reused_fit_fps
    assert len(result.cache.reused_fit_fps["score"]) == 64


def test_stage1_without_reduced_n_sims_records_production_only(
    tmp_path: Path,
) -> None:
    data_dir = _league(tmp_path)
    result = run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="minutes",
        arms=[{"model.components.minutes.params.logistic_blend": 0.82}],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="stage1_prod",
        experiment_id="exp_20261129T061800Z_s1prod",
        screening_stage="stage1",
        n_sims_override=40,
        host="test",
        submitted_by="test",
    )
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.stage1_n_sims is None
    assert manifest.production_n_sims == 10_000


def test_stage2_always_uses_production_n_sims(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    result = run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="minutes",
        arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="stage2_build",
        experiment_id="exp_20261129T061800Z_stage2",
        screening_stage="stage2",
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
        # Tiny override only for wall-clock; manifest still records production.
        n_sims_override=40,
    )
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.stage1_n_sims == 40
    assert manifest.production_n_sims == 10_000
    # Without n_sims_override, stage2 resolution equals production.
    assert (
        n_sims_for_screening_stage("stage2", production_n_sims=10_000, stage1_n_sims=40)
        == 10_000
    )


def test_minutes_arm_reuses_score_without_refit_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Acceptance: minutes arm never calls Dixon–Coles / score.fit."""
    from fplt.backtest import component_experiment as mod

    data_dir = _league(tmp_path)
    fit_calls: list[str] = []
    score_cls = mod.get_component("dixon_coles")
    minutes_cls = mod.get_component("empirical_minutes_v2")
    score_fit = score_cls.fit
    minutes_fit = minutes_cls.fit

    def counting_score_fit(self, view):  # type: ignore[no-untyped-def]
        fit_calls.append("dixon_coles")
        return score_fit(self, view)

    def counting_minutes_fit(self, view):  # type: ignore[no-untyped-def]
        fit_calls.append("empirical_minutes_v2")
        return minutes_fit(self, view)

    monkeypatch.setattr(score_cls, "fit", counting_score_fit)
    monkeypatch.setattr(minutes_cls, "fit", counting_minutes_fit)
    result = run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="minutes",
        arms=[{"model.components.minutes.params.logistic_blend": 0.9}],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="norefit_build",
        experiment_id="exp_20261129T061800Z_norefit",
        n_sims_override=40,
        host="test",
        submitted_by="test",
    )
    # Control fits score once; treatment reuses via fit_fp (no second fit).
    assert fit_calls.count("dixon_coles") == 1
    assert "score" in result.cache.reused_fit_fps
    assert fit_calls.count("empirical_minutes_v2") >= 2


def test_write_experiment_timing_helper(tmp_path: Path) -> None:
    session = TimingSession()
    with timing_session(session):
        with timed_phase("fit"):
            pass
        with timed_phase("predict"):
            pass
    # Force positive durations via direct add (timed_phase may be ~0).
    session.add("fit", 0.5)
    session.add("predict", 1.25)
    path = write_experiment_timing(
        tmp_path,
        "exp_timing_demo",
        session,
        meta={"component": "minutes"},
    )
    assert path is not None
    assert path.exists()
    assert path == experiment_timing_path(tmp_path, "exp_timing_demo")
