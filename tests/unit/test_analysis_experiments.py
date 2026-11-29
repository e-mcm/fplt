"""Unit tests for Experiments page analysis helpers (#450)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.analysis.experiments import (
    arms_diff_frame,
    cumulative_ci_frame,
    experiments_catalog_frame,
    filter_experiments_catalog,
    format_effect_ci,
    headline_effect,
    holdout_paired_frame,
    stage1_detail_frame,
    timing_phases_frame,
)
from fplt.backtest.experiment_speed import write_experiment_timing
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    AsOfDeadline,
    ExperimentArm,
    ExperimentEvent,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.schemas.timing import TimingRecord
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.schemas.ui_experiments import ExperimentsCatalogSchema
from fplt.store.experiments import (
    FoldedStatus,
    append_experiment_event,
    submit_experiment,
    write_experiment_results,
)
from fplt.utils.timing import TimingSession

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)


def _arm(name: str = "control", *, role: str = "control") -> ExperimentArm:
    return ExperimentArm(
        arm=name,
        role=role,  # type: ignore[arg-type]
        spec_hash="a" * 64,
        spec_label=name,
    )


def _window() -> ExperimentWindow:
    return ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=10)


def _seed_analysed(tmp_path: Path) -> str:
    exp_id = "exp_20261126T120000Z_ui4501"
    submit_experiment(
        tmp_path,
        flavour="comparison",
        question="Does blend beat control on brier?",
        arms=[_arm("control"), _arm("blend", role="treatment")],
        windows=[_window()],
        horizon=1,
        code_sha="abc",
        lockfile_hash="b" * 64,
        gates={},
        as_of=[AsOfDeadline(season="2024-25", gw=12, deadline_utc=_TS)],
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
        stage1_n_sims=2000,
        production_n_sims=10_000,
    )
    arm_metrics = pl.DataFrame(
        {
            "arm": ["control", "blend"],
            "window": ["primary", "primary"],
            "metric": ["brier_60", "brier_60"],
            "value": [0.20, 0.15],
            "se": [None, None],
            "n": [10, 10],
            "stage": ["components", "components"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    screen = pl.DataFrame(
        {
            "arm": ["control", "blend"],
            "stop_stage": ["control", "stage2"],
            "stop_reason": ["control", "stage2_complete"],
            "stage1_effect": [None, 0.05],
            "stage1_p": [None, 0.02],
            "stage1_q": [None, 0.04],
            "stage1_pass": [False, True],
            "stage2_selected": [False, True],
            "stage2_effect": [None, 1.5],
            "stage2_p": [None, 0.03],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    TwoStageScreenSchema.validate(screen)
    paired = pl.DataFrame(
        {
            "treatment_arm": ["blend", "blend"],
            "control_arm": ["control", "control"],
            "window": ["primary", "holdout"],
            "metric": ["season_pts", "season_pts"],
            "diff": [1.5, 0.4],
            "ci_lo": [0.2, -0.1],
            "ci_hi": [2.8, 0.9],
            "p": [0.03, 0.2],
            "method": ["paired", "paired"],
            "stage": ["decision", "decision"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    per_unit = pl.DataFrame(
        {
            "treatment_arm": ["blend", "blend", "blend"],
            "control_arm": ["control", "control", "control"],
            "window": ["primary", "primary", "primary"],
            "metric": ["season_pts", "season_pts", "season_pts"],
            "unit_season": ["2024-25", "2024-25", "2024-25"],
            "unit_gw": [1, 2, 3],
            "player_key": [None, None, None],
            "diff": [0.5, 0.4, 0.6],
            "stage": ["decision", "decision", "decision"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    write_experiment_results(
        tmp_path,
        exp_id,
        arm_metrics=arm_metrics,
        screen=screen,
        paired=paired,
        per_unit=per_unit,
        verdict=ExperimentVerdict(
            overall="pass",
            gates=[{"name": "margin", "passed": True}],
            computed_at=_TS,
            eval_spec_hash=None,
        ),
        report_md="# Blend wins\n\nCaveat: toy fixture.\n",
    )
    append_experiment_event(
        tmp_path,
        exp_id,
        ExperimentEvent(event="analysed", at=_TS),
    )
    session = TimingSession()
    session.add("fit", 12.0)
    session.add("predict", 30.0)
    write_experiment_timing(tmp_path, exp_id, session, meta={"n_sims": 2000})
    return exp_id


def test_catalog_and_detail_shaping(tmp_path: Path) -> None:
    from fplt.ui.data import DashboardStore

    exp_id = _seed_analysed(tmp_path)
    store = DashboardStore(tmp_path)
    snaps = store.experiment_snapshots()
    assert len(snaps) == 1
    catalog = experiments_catalog_frame(snaps)
    ExperimentsCatalogSchema.validate(catalog)
    assert catalog["experiment_id"][0] == exp_id
    assert catalog["verdict"][0] == "pass"
    assert catalog["stop_stage"][0] == "stage2"
    assert catalog["effect"][0] == pytest.approx(1.5)
    assert catalog["ci_lo"][0] == pytest.approx(0.2)
    assert catalog["component"][0] == "components"
    assert catalog["gw"][0] == 12
    assert catalog["cost_s"][0] == pytest.approx(42.0)

    filtered = filter_experiments_catalog(catalog, verdict="pass", gw=12)
    assert filtered.height == 1
    assert filter_experiments_catalog(catalog, verdict="fail").is_empty()

    snap = snaps[0]
    effect, ci_lo, ci_hi = headline_effect(snap)
    assert format_effect_ci(effect, ci_lo, ci_hi).startswith("+1.500")

    arms = arms_diff_frame(snap.manifest)
    assert arms.height == 2
    stage1 = stage1_detail_frame(snap.arm_metrics, snap.screen)
    assert "stage1_q" in stage1.columns
    assert stage1.filter(pl.col("arm") == "blend")["stage1_q"][0] == pytest.approx(0.04)
    holdout = holdout_paired_frame(snap.paired)
    assert holdout.height == 1
    cum = cumulative_ci_frame(snap.per_unit)
    assert cum["cum_diff"].to_list() == pytest.approx([0.5, 0.9, 1.5])
    phases = timing_phases_frame(snap.timing)
    assert set(phases["phase"].to_list()) == {"fit", "predict"}
    assert snap.report_md is not None
    assert "Blend wins" in snap.report_md
    assert snap.verdict is not None
    assert snap.verdict.overall == "pass"


def test_empty_catalog_and_filters() -> None:
    empty = experiments_catalog_frame([])
    assert empty.is_empty()
    ExperimentsCatalogSchema.validate(empty)
    assert filter_experiments_catalog(empty).is_empty()
    assert cumulative_ci_frame(pl.DataFrame()).is_empty()
    assert stage1_detail_frame(pl.DataFrame(), pl.DataFrame()).is_empty()
    assert timing_phases_frame(None).is_empty()
    assert format_effect_ci(None, None, None) == "—"


def test_status_only_snapshot_without_results(tmp_path: Path) -> None:
    from fplt.ui.data import DashboardStore

    exp_id = "exp_20261126T120000Z_ui4502"
    submit_experiment(
        tmp_path,
        flavour="comparison",
        question="still running?",
        arms=[_arm("control"), _arm("x", role="treatment")],
        windows=[_window()],
        horizon=1,
        code_sha="abc",
        lockfile_hash="b" * 64,
        gates={},
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
    )
    snap = DashboardStore(tmp_path).experiment_snapshot(exp_id)
    catalog = experiments_catalog_frame([snap])
    assert catalog["verdict"][0] is None
    assert catalog["status"][0] == "running"
    assert isinstance(snap.status, FoldedStatus)


def test_timing_phases_skips_nested() -> None:
    record = TimingRecord(
        schema_version=1,
        kind="experiment",
        recorded_at=_TS,
        phases={"fit": 1.0, "fit/score": 0.2, "predict": 2.0},
        total_s=3.0,
    )
    phases = timing_phases_frame(record)
    assert set(phases["phase"].to_list()) == {"fit", "predict"}
