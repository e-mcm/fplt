"""Unit tests for Experiments page analysis helpers (#450)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandera.polars as pa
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


def _per_unit_rows(
    seasons: list[str], gws: list[int], diffs: list[float]
) -> pl.DataFrame:
    n = len(diffs)
    return pl.DataFrame(
        {
            "treatment_arm": ["blend"] * n,
            "control_arm": ["control"] * n,
            "window": ["primary"] * n,
            "metric": ["season_points"] * n,
            "unit_season": seasons,
            "unit_gw": gws,
            "player_key": [None] * n,
            "diff": diffs,
            "stage": ["decision"] * n,
            "schema_version": [SCHEMA_VERSION] * n,
        }
    )


def test_cumulative_ci_keeps_season_in_the_row_identity() -> None:
    """Regression (grain): two seasons gave two rows per (arm, metric, GW).

    The sum restarts each season, but ``unit_season`` was dropped, so the
    ribbon drew both seasons on one line, jumping back at the season break.
    """
    per_unit = _per_unit_rows(
        ["2023-24", "2023-24", "2024-25", "2024-25"],
        [1, 2, 1, 2],
        [1.0, 2.0, -1.0, 0.5],
    )
    cum = cumulative_ci_frame(per_unit)
    assert cum.select("unit_season", "unit_gw", "cum_diff").rows() == [
        ("2023-24", 1, 1.0),
        ("2023-24", 2, 3.0),
        ("2024-25", 1, -1.0),
        ("2024-25", 2, -0.5),
    ]


def test_cumulative_ci_rejects_two_rows_for_one_gameweek() -> None:
    """Per-player rows of one GW cannot be one point of the season series."""
    per_unit = _per_unit_rows(["2024-25", "2024-25"], [1, 1], [1.0, 2.0])
    per_unit = per_unit.with_columns(pl.Series("player_key", [7, 8]))
    with pytest.raises(pa.errors.SchemaError, match="not unique"):
        cumulative_ci_frame(per_unit)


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


def test_filter_by_component_and_format_helpers() -> None:
    from fplt.analysis.experiments import format_submitted_date

    catalog = pl.DataFrame(
        {
            "experiment_id": ["e1", "e2"],
            "hypothesis": ["h1", "h2"],
            "gap": [None, None],
            "verdict": ["pass", "fail"],
            "effect": [1.0, -0.5],
            "ci_lo": [0.0, None],
            "ci_hi": [2.0, None],
            "stop_stage": ["stage2", "stage1"],
            "cost_s": [10.0, 5.0],
            "submitted_at": [_TS, _TS],
            "component": ["components", "forecast"],
            "gw": [12, 13],
            "status": ["analysed", "analysed"],
        }
    )
    ExperimentsCatalogSchema.validate(catalog)
    assert filter_experiments_catalog(catalog, component="forecast").height == 1
    assert format_effect_ci(1.25, None, None) == "+1.250"
    assert "2026-11-26" in format_submitted_date(_TS)


def test_stage1_fallback_and_empty_screen() -> None:
    metrics = pl.DataFrame(
        {
            "arm": ["a"],
            "window": ["primary"],
            "metric": ["x"],
            "value": [1.0],
            "se": [None],
            "n": [1],
            "stage": ["decision"],
            "schema_version": [SCHEMA_VERSION],
        }
    )
    # No component/forecast rows → keep all metrics; empty screen → null q-values.
    out = stage1_detail_frame(metrics, pl.DataFrame())
    assert out.height == 1
    assert out["stage1_q"][0] is None


def test_headline_effect_edge_paths(tmp_path: Path) -> None:
    from fplt.analysis.experiments import ExperimentSnapshot
    from fplt.store.experiments import experiment_status, load_experiment_manifest

    exp_id = "exp_20261126T120000Z_ui4503"
    submit_experiment(
        tmp_path,
        flavour="ab",
        question="eval_spec component path?",
        arms=[_arm("control"), _arm("t", role="treatment")],
        windows=[_window()],
        horizon=1,
        code_sha="abc",
        lockfile_hash="b" * 64,
        gates={},
        eval_spec="demo_ab",
        eval_spec_hash="c" * 64,
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
    )
    manifest = load_experiment_manifest(tmp_path, exp_id)
    status = experiment_status(tmp_path, exp_id)

    # Nested-only timing phases → empty top-level frame.
    nested_only = TimingRecord(
        schema_version=1,
        kind="experiment",
        recorded_at=_TS,
        phases={"fit/score": 1.0},
        total_s=1.0,
    )
    assert timing_phases_frame(nested_only).is_empty()

    # Control-only screen falls back to control row; stage1 effect used.
    control_screen = pl.DataFrame(
        {
            "arm": ["control"],
            "stop_stage": ["control"],
            "stop_reason": ["control"],
            "stage1_effect": [0.0],
            "stage1_p": [None],
            "stage1_q": [None],
            "stage1_pass": [False],
            "stage2_selected": [False],
            "stage2_effect": [None],
            "stage2_p": [None],
            "schema_version": [SCHEMA_VERSION],
        }
    )
    snap_control = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=control_screen,
        paired=pl.DataFrame(),
        per_unit=pl.DataFrame(),
        verdict=None,
        report_md=None,
        timing=None,
    )
    assert headline_effect(snap_control)[0] == pytest.approx(0.0)
    # No arm_metrics → component from eval_spec.
    assert experiments_catalog_frame([snap_control])["component"][0] == "demo_ab"
    # No as_of → GW from window.
    assert experiments_catalog_frame([snap_control])["gw"][0] == 1

    # Screen with null effects; paired supplies diff + CI.
    screen = pl.DataFrame(
        {
            "arm": ["control", "t"],
            "stop_stage": ["control", "stage1"],
            "stop_reason": ["control", "stage1_fail"],
            "stage1_effect": [None, None],
            "stage1_p": [None, 0.5],
            "stage1_q": [None, 0.5],
            "stage1_pass": [False, False],
            "stage2_selected": [False, False],
            "stage2_effect": [None, None],
            "stage2_p": [None, None],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    paired = pl.DataFrame(
        {
            "treatment_arm": ["t"],
            "control_arm": ["control"],
            "window": ["primary"],
            "metric": ["pts"],
            "diff": [0.7],
            "ci_lo": [0.1],
            "ci_hi": [1.2],
            "p": [0.05],
            "method": ["paired"],
            "stage": ["decision"],
            "schema_version": [SCHEMA_VERSION],
        }
    )
    snap_paired = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=screen,
        paired=paired,
        per_unit=pl.DataFrame(),
        verdict=None,
        report_md=None,
        timing=None,
    )
    effect, lo, hi = headline_effect(snap_paired)
    assert effect == pytest.approx(0.7)
    assert lo == pytest.approx(0.1)
    assert hi == pytest.approx(1.2)

    # No screen → paired-only headline.
    snap_no_screen = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(),
        paired=paired,
        per_unit=pl.DataFrame(),
        verdict=None,
        report_md=None,
        timing=None,
    )
    assert headline_effect(snap_no_screen)[0] == pytest.approx(0.7)

    # Screen arm with no matching paired rows → effect stays None.
    screen_other = pl.DataFrame(
        {
            "arm": ["control", "other"],
            "stop_stage": ["control", "stage1"],
            "stop_reason": ["control", "stage1_fail"],
            "stage1_effect": [None, None],
            "stage1_p": [None, 0.5],
            "stage1_q": [None, 0.5],
            "stage1_pass": [False, False],
            "stage2_selected": [False, False],
            "stage2_effect": [None, None],
            "stage2_p": [None, None],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    snap_miss = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(
            {
                "arm": ["t"],
                "window": ["primary"],
                "metric": ["x"],
                "value": [1.0],
                "se": [None],
                "n": [1],
                "stage": ["decision"],
                "schema_version": [SCHEMA_VERSION],
            }
        ),
        screen=screen_other,
        paired=paired,
        per_unit=pl.DataFrame(),
        verdict=None,
        report_md=None,
        timing=None,
    )
    assert headline_effect(snap_miss)[0] is None
    # decision-only arm_metrics → component from eval_spec.
    assert experiments_catalog_frame([snap_miss])["component"][0] == "demo_ab"
