"""AppTest smoke for the Experiments page (#450)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    AsOfDeadline,
    ExperimentArm,
    ExperimentEvent,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.settings import get_settings
from fplt.store.experiments import (
    append_experiment_event,
    submit_experiment,
    write_experiment_results,
)

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)
_APP = Path(__file__).resolve().parents[2] / "src" / "fplt" / "ui" / "app.py"


def _arm(name: str = "control", *, role: str = "control") -> ExperimentArm:
    return ExperimentArm(
        arm=name,
        role=role,  # type: ignore[arg-type]
        spec_hash="a" * 64,
        spec_label=name,
    )


def _seed_experiment(data_dir: Path) -> None:
    exp_id = "exp_20261126T120000Z_smoke45"
    submit_experiment(
        data_dir,
        flavour="comparison",
        question="Smoke screen + arm_metrics?",
        arms=[_arm("control"), _arm("blend", role="treatment")],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=10)
        ],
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
            "value": [0.2, 0.15],
            "se": [None, None],
            "n": [10, 10],
            "stage": ["components", "components"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    screen = pl.DataFrame(
        {
            "arm": ["control", "blend"],
            "stop_stage": ["control", "stage1"],
            "stop_reason": ["control", "stage1_fail"],
            "stage1_effect": [None, -0.01],
            "stage1_p": [None, 0.8],
            "stage1_q": [None, 0.8],
            "stage1_pass": [False, False],
            "stage2_selected": [False, False],
            "stage2_effect": [None, None],
            "stage2_p": [None, None],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    TwoStageScreenSchema.validate(screen)
    write_experiment_results(
        data_dir,
        exp_id,
        arm_metrics=arm_metrics,
        screen=screen,
        verdict=ExperimentVerdict(
            overall="fail",
            gates=[],
            computed_at=_TS,
            eval_spec_hash=None,
        ),
        report_md="# smoke\n",
    )
    append_experiment_event(
        data_dir,
        exp_id,
        ExperimentEvent(event="analysed", at=_TS),
    )


def test_experiments_app_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_experiment(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "fplt.ui.pages.experiments.list_experiment_workflow_runs",
        lambda **_k: [],
    )
    get_settings.cache_clear()
    try:

        def _experiments_only() -> None:
            from fplt.ui.pages.experiments import render

            render()

        app = AppTest.from_function(_experiments_only, default_timeout=15)
        app.run()
        assert not app.exception
        titles = [str(item.value).lower() for item in app.title]
        assert any("experiment" in value for value in titles)
        assert len(app.dataframe) >= 1
        texts = " ".join(str(item.value) for item in app.markdown)
        assert "Smoke screen" in texts or "Hypothesis" in texts
    finally:
        get_settings.cache_clear()


def test_experiments_empty_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "fplt.ui.pages.experiments.list_experiment_workflow_runs",
        lambda **_k: [],
    )
    get_settings.cache_clear()
    try:

        def _experiments_only() -> None:
            from fplt.ui.pages.experiments import render

            render()

        app = AppTest.from_function(_experiments_only, default_timeout=10)
        app.run()
        assert not app.exception
        texts = [str(item.value) for item in app.markdown] + [
            str(item.value) for item in app.text
        ]
        assert any("No experiments under" in text for text in texts)
    finally:
        get_settings.cache_clear()


def test_apply_filters_empty_and_render_detail_branches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from fplt.analysis.experiments import ExperimentSnapshot, experiments_catalog_frame
    from fplt.schemas.timing import TimingRecord
    from fplt.store.experiments import experiment_status, load_experiment_manifest
    from fplt.ui.pages import experiments as experiments_page
    from fplt.ui.renderers import get_renderer

    exp_id = "exp_20261126T120000Z_detail1"
    submit_experiment(
        tmp_path,
        flavour="comparison",
        question="detail branches?",
        arms=[_arm("control"), _arm("blend", role="treatment")],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=10)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="b" * 64,
        gates={},
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
    )
    # Minimal results: no stage1 metrics, no paired, no report, no timing.
    write_experiment_results(
        tmp_path,
        exp_id,
        screen=pl.DataFrame(
            {
                "arm": ["control"],
                "stop_stage": ["control"],
                "stop_reason": ["control"],
                "stage1_effect": [None],
                "stage1_p": [None],
                "stage1_q": [None],
                "stage1_pass": [False],
                "stage2_selected": [False],
                "stage2_effect": [None],
                "stage2_p": [None],
                "schema_version": [SCHEMA_VERSION],
            }
        ),
    )
    manifest = load_experiment_manifest(tmp_path, exp_id)
    status = experiment_status(tmp_path, exp_id)
    snap = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(),
        paired=pl.DataFrame(),
        per_unit=pl.DataFrame(),
        verdict=None,
        report_md=None,
        timing=None,
    )

    fake_st = MagicMock()
    fake_st.columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    # Filters that match nothing.
    fake_st.selectbox.side_effect = ["fail", "missing-component", "99"]
    monkeypatch.setattr(experiments_page, "st", fake_st)
    catalog = experiments_catalog_frame([snap])
    filtered = experiments_page._apply_filters(catalog)
    assert filtered.is_empty()

    # Empty-detail branches (no stage1 / paired / holdout / verdict / report / timing).
    fake_st2 = MagicMock()
    monkeypatch.setattr(experiments_page, "st", fake_st2)
    experiments_page._render_detail(snap, get_renderer("table"))
    assert experiments_page._stop_label(snap) == "—"

    # Rich detail: cumulative CI + holdout + gates + timing chart paths.
    per_unit = pl.DataFrame(
        {
            "treatment_arm": ["blend", "blend"],
            "control_arm": ["control", "control"],
            "window": ["primary", "primary"],
            "metric": ["pts", "pts"],
            "unit_season": ["2024-25", "2024-25"],
            "unit_gw": [1, 2],
            "player_key": [None, None],
            "diff": [0.5, 0.5],
            "stage": ["decision", "decision"],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    paired = pl.DataFrame(
        {
            "treatment_arm": ["blend"],
            "control_arm": ["control"],
            "window": ["holdout"],
            "metric": ["pts"],
            "diff": [0.2],
            "ci_lo": [None],
            "ci_hi": [None],
            "p": [None],
            "method": [None],
            "stage": ["decision"],
            "schema_version": [SCHEMA_VERSION],
        }
    )
    screen = pl.DataFrame(
        {
            "arm": ["control", "blend"],
            "stop_stage": ["control", "stage2"],
            "stop_reason": ["control", "stage2_complete"],
            "stage1_effect": [None, 0.1],
            "stage1_p": [None, 0.1],
            "stage1_q": [None, 0.1],
            "stage1_pass": [False, True],
            "stage2_selected": [False, True],
            "stage2_effect": [None, 1.0],
            "stage2_p": [None, 0.05],
            "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
        }
    )
    rich = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(
            {
                "arm": ["blend"],
                "window": ["primary"],
                "metric": ["brier"],
                "value": [0.1],
                "se": [None],
                "n": [1],
                "stage": ["components"],
                "schema_version": [SCHEMA_VERSION],
            }
        ),
        screen=screen,
        paired=paired,
        per_unit=per_unit,
        verdict=ExperimentVerdict(
            overall="pass",
            gates=[{"name": "margin", "passed": True}],
            computed_at=_TS,
        ),
        report_md="# ok\n",
        timing=TimingRecord(
            schema_version=1,
            kind="experiment",
            recorded_at=_TS,
            phases={"fit": 1.0, "predict": 2.0},
            total_s=3.0,
        ),
    )
    experiments_page._render_detail(rich, get_renderer("table"))
    assert experiments_page._stop_label(rich) == "stage2"

    # Cumulative CI KeyError fallback + timing Exception fallback.
    monkeypatch.setattr(
        experiments_page,
        "get_renderer",
        lambda name: (
            (_ for _ in ()).throw(KeyError(name))
            if name == "cumulative_ci"
            else get_renderer(name)
        ),
    )
    experiments_page._render_detail(rich, get_renderer("table"))

    def _boom_timing(name: str):
        if name == "timing_stacked_bar":
            raise RuntimeError("no plotly")
        if name == "cumulative_ci":
            raise KeyError(name)
        return get_renderer(name)

    monkeypatch.setattr(experiments_page, "get_renderer", _boom_timing)
    experiments_page._render_detail(rich, get_renderer("table"))


def test_render_info_when_filters_match_nothing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from fplt.ui.data import DashboardStore
    from fplt.ui.pages import experiments as experiments_page

    fake_st = MagicMock()
    fake_st.columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    fake_st.selectbox.side_effect = ["fail", "(any)", "(any)"]
    monkeypatch.setattr(experiments_page, "st", fake_st)

    catalog = pl.DataFrame(
        {
            "experiment_id": ["e1"],
            "hypothesis": ["h"],
            "gap": [None],
            "verdict": ["pass"],
            "effect": [1.0],
            "ci_lo": [None],
            "ci_hi": [None],
            "stop_stage": ["stage1"],
            "cost_s": [1.0],
            "submitted_at": [_TS],
            "component": ["components"],
            "gw": [1],
            "status": ["analysed"],
        }
    )
    store = MagicMock(spec=DashboardStore)
    store.data_dir = Path("/tmp")
    store.experiment_snapshots.return_value = []
    store.loop_briefs.return_value = []
    monkeypatch.setattr(
        experiments_page,
        "list_experiment_workflow_runs",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        experiments_page,
        "experiments_catalog_frame",
        lambda snaps: catalog,
    )
    experiments_page.render(store, repo_root=tmp_path)  # no real proposals
    fake_st.info.assert_called()


def test_render_warns_when_selected_experiment_missing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from unittest.mock import MagicMock

    from fplt.ui.data import DashboardStore
    from fplt.ui.pages import experiments as experiments_page

    fake_st = MagicMock()
    fake_st.columns.return_value = (MagicMock(), MagicMock(), MagicMock())
    fake_st.selectbox.side_effect = ["(any)", "(any)", "(any)", "ghost-exp"]
    monkeypatch.setattr(experiments_page, "st", fake_st)

    catalog = pl.DataFrame(
        {
            "experiment_id": ["ghost-exp"],
            "hypothesis": ["h"],
            "gap": [None],
            "verdict": ["pass"],
            "effect": [1.0],
            "ci_lo": [None],
            "ci_hi": [None],
            "stop_stage": ["stage1"],
            "cost_s": [1.0],
            "submitted_at": [_TS],
            "component": ["components"],
            "gw": [1],
            "status": ["analysed"],
        }
    )
    store = MagicMock(spec=DashboardStore)
    store.data_dir = Path("/tmp")
    store.experiment_snapshots.return_value = []
    store.loop_briefs.return_value = []
    monkeypatch.setattr(
        experiments_page,
        "list_experiment_workflow_runs",
        lambda **_k: [],
    )
    monkeypatch.setattr(
        experiments_page,
        "experiments_catalog_frame",
        lambda snaps: catalog,
    )
    experiments_page.render(store, repo_root=tmp_path)  # no real proposals
    fake_st.warning.assert_called()


def _context_page() -> None:
    from fplt.ui.pages.experiments import render

    render()


def test_experiments_app_shows_context_pack(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.schemas.loop_context import LoopContext

    run = tmp_path / "runs" / "run=r1"
    run.mkdir(parents=True)
    ctx = LoopContext(
        season="2026-27",
        gw=12,
        run_id="r1",
        holdout_season="2025-26",
        holdout_excluded=True,
    )
    (run / "context.json").write_text(ctx.model_dump_json(), encoding="utf-8")
    (run / "context.md").write_text("# Idea-generation context\n", encoding="utf-8")
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "fplt.ui.pages.experiments.list_experiment_workflow_runs", lambda **_k: []
    )
    get_settings.cache_clear()
    try:
        app = AppTest.from_function(_context_page, default_timeout=15)
        app.run()
        assert not app.exception
        assert any("Context pack" in str(h.value) for h in app.subheader)
        assert any("Idea-generation context" in str(c.value) for c in app.code)
        assert any("Holdout season" in str(w.value) for w in app.warning)
        picks = [s.value for s in app.selectbox if s.key == "ctx_pack_gw"]
        assert picks == ["2026-27 GW12"]
    finally:
        get_settings.cache_clear()


def test_experiments_app_context_pack_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "fplt.ui.pages.experiments.list_experiment_workflow_runs", lambda **_k: []
    )
    get_settings.cache_clear()
    try:
        app = AppTest.from_function(_context_page, default_timeout=15)
        app.run()
        assert not app.exception
        assert any("No context pack" in str(m.value) for m in app.markdown)
    finally:
        get_settings.cache_clear()
