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
