"""AppTest / handler smoke for proposals + Run button (#451)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest

from fplt.schemas.loop_brief import (
    BRIEF_SCHEMA_VERSION,
    BriefGap,
    GapEvidence,
    LoopBrief,
)
from fplt.settings import get_settings

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)


def _seed_brief(data_dir: Path) -> None:
    import json

    run = data_dir / "runs" / "run=r_20261126T120000Z_brief1"
    run.mkdir(parents=True)
    brief = LoopBrief(
        schema_version=BRIEF_SCHEMA_VERSION,
        season="2025-26",
        gw=12,
        run_id="r_20261126T120000Z_brief1",
        gaps=[
            BriefGap(
                gap_id="minutes.signal.x",
                kind="signal",
                component="minutes",
                evidence=GapEvidence(
                    statistic=0.1,
                    ci_lo=0.0,
                    ci_hi=0.2,
                    n=10,
                    table="signal_screen",
                ),
                approx_ev=1.0,
                oracle_share=0.1,
                effect_size=0.1,
                ci_width=0.2,
                rank=1,
            )
        ],
    )
    (run / "brief.json").write_text(
        json.dumps(brief.model_dump(mode="json")), encoding="utf-8"
    )
    (run / "brief.md").write_text("# brief\n", encoding="utf-8")


def test_proposals_queue_app_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_brief(tmp_path)
    repo = tmp_path / "repo"
    exp = repo / "configs" / "experiments"
    exp.mkdir(parents=True)
    (exp / "proposals").mkdir(parents=True)
    (exp / "proposals" / "demo.yaml").write_text(
        "hypothesis: demo\n"
        "gap_ids: [minutes.signal.x]\n"
        "base: production\n"
        "intervention:\n"
        "  patch:\n"
        "    model.components.minutes.params.logistic_blend: 0.8\n"
        "measures:\n"
        "  - stage: component:minutes\n"
        "    metrics: [brier_60]\n"
        "expected_effect:\n"
        "  direction: improve\n"
        "  rough_size: 0.02\n"
        "gates:\n"
        "  type: superiority\n"
        "  primary:\n"
        "    stage: season\n"
        "    metric: season_points\n"
        "est_cost_minutes: 30\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.chdir(repo)
    monkeypatch.setattr(
        "fplt.ui.pages.experiments.list_experiment_workflow_runs",
        lambda **_k: [
            {
                "databaseId": 9,
                "status": "queued",
                "conclusion": None,
                "displayTitle": "experiment",
                "createdAt": _TS.isoformat(),
                "headBranch": "main",
                "url": "https://example/run/9",
                "event": "workflow_dispatch",
            }
        ],
    )
    get_settings.cache_clear()
    try:

        def _page() -> None:
            from fplt.ui.pages.experiments import render

            render()

        app = AppTest.from_function(_page, default_timeout=15)
        app.run()
        assert not app.exception
        titles = " ".join(str(t.value) for t in app.title)
        assert "Experiment" in titles
        # Proposals table + queue table (results empty).
        assert len(app.dataframe) >= 2
        subheaders = " ".join(str(s.value) for s in app.subheader)
        assert "Proposals" in subheaders
        assert "Queue" in subheaders
    finally:
        get_settings.cache_clear()


def test_run_button_handler_dispatches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    calls: list[str] = []

    def fake_dispatch(spec: str, **kwargs: Any) -> SimpleNamespace:
        calls.append(spec)
        return SimpleNamespace(
            ok=True, argv=("gh",), stdout="dispatched", stderr="", returncode=0
        )

    monkeypatch.setattr(experiments_page, "dispatch_experiment", fake_dispatch)
    monkeypatch.setattr(
        experiments_page,
        "list_experiment_workflow_runs",
        lambda **_k: [],
    )

    panel = __import__("polars").DataFrame(
        {
            "season": ["2025-26"],
            "gw": [12],
            "gap_id": ["minutes.signal.x"],
            "kind": ["signal"],
            "component": ["minutes"],
            "approx_ev": [1.0],
            "rank": [1],
            "spec": ["configs/experiments/demo.yaml"],
            "summary": ["demo"],
            "validation": ["ok"],
            "est_gha_minutes": [30.0],
        }
    )
    fake_st = MagicMock()
    fake_st.selectbox.return_value = "configs/experiments/demo.yaml"
    fake_st.button.return_value = True
    monkeypatch.setattr(experiments_page, "st", fake_st)

    store = MagicMock()
    store.data_dir = tmp_path
    store.loop_briefs.return_value = []
    monkeypatch.setattr(
        experiments_page,
        "scan_experiment_specs",
        lambda _root: [
            {
                "path": "configs/experiments/demo.yaml",
                "gap_id": "minutes.signal.x",
                "summary": "demo",
                "validation": "ok",
                "est_gha_minutes": 30.0,
            }
        ],
    )
    monkeypatch.setattr(
        experiments_page,
        "proposals_panel_frame",
        lambda _briefs, _specs: panel,
    )
    experiments_page._render_proposals(store, tmp_path, lambda f: f)
    assert calls == ["configs/experiments/demo.yaml"]
    fake_st.success.assert_called()


def test_run_button_handler_reports_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    monkeypatch.setattr(
        experiments_page,
        "dispatch_experiment",
        lambda *_a, **_k: SimpleNamespace(
            ok=False,
            argv=("gh", "workflow", "run"),
            stdout="",
            stderr="auth required",
            returncode=1,
        ),
    )
    panel = __import__("polars").DataFrame(
        {
            "season": ["2025-26"],
            "gw": [12],
            "gap_id": ["minutes.signal.x"],
            "kind": ["signal"],
            "component": ["minutes"],
            "approx_ev": [1.0],
            "rank": [1],
            "spec": ["configs/experiments/demo.yaml"],
            "summary": ["demo"],
            "validation": ["ok"],
            "est_gha_minutes": [30.0],
        }
    )
    fake_st = MagicMock()
    fake_st.selectbox.return_value = "configs/experiments/demo.yaml"
    fake_st.button.return_value = True
    monkeypatch.setattr(experiments_page, "st", fake_st)
    store = MagicMock()
    store.loop_briefs.return_value = []
    monkeypatch.setattr(
        experiments_page,
        "scan_experiment_specs",
        lambda _root: [],
    )
    monkeypatch.setattr(
        experiments_page,
        "proposals_panel_frame",
        lambda _briefs, _specs: panel,
    )
    experiments_page._render_proposals(store, tmp_path, lambda f: f)
    fake_st.error.assert_called()


def test_runnable_specs_filters_invalid() -> None:
    import polars as pl

    from fplt.ui.pages.experiments import _runnable_specs

    panel = pl.DataFrame(
        {
            "spec": ["a.yaml", None, "b.yaml", "a.yaml"],
            "validation": ["ok", "ok", "invalid:x", "ok"],
        }
    )
    assert _runnable_specs(panel) == ["a.yaml"]
    assert _runnable_specs(pl.DataFrame()) == []
