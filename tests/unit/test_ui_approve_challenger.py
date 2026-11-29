"""Handler smoke for Approve-as-challenger button (#453)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import polars as pl
import pytest

from fplt.analysis.experiments import ExperimentSnapshot
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.store.experiments import experiment_status, submit_experiment

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)


def test_approve_challenger_button_builds_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    exp_id = "exp_20261126T120000Z_keep01"
    submit_experiment(
        tmp_path,
        flavour="comparison",
        question="approve me?",
        arms=[
            ExperimentArm(
                arm="control", role="control", spec_hash="a" * 64, spec_label="c"
            ),
            ExperimentArm(
                arm="blend",
                role="treatment",
                spec_hash="b" * 64,
                spec_label="dc_blend_v1",
            ),
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=5)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="d" * 64,
        gates={},
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
    )
    from fplt.store.experiments import load_experiment_manifest

    manifest = load_experiment_manifest(tmp_path, exp_id)
    status = experiment_status(tmp_path, exp_id)
    snap = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(
            {
                "arm": ["control", "blend"],
                "stop_stage": ["control", "stage2"],
                "stop_reason": ["control", "ok"],
                "stage1_effect": [None, 0.1],
                "stage1_p": [None, 0.01],
                "stage1_q": [None, 0.01],
                "stage1_pass": [False, True],
                "stage2_selected": [False, True],
                "stage2_effect": [None, 1.0],
                "stage2_p": [None, 0.01],
                "schema_version": [SCHEMA_VERSION, SCHEMA_VERSION],
            }
        ),
        paired=pl.DataFrame(),
        per_unit=pl.DataFrame(),
        verdict=ExperimentVerdict(
            overall="keep", gates=[], computed_at=_TS, eval_spec_hash=None
        ),
        report_md=None,
        timing=None,
    )

    prod = tmp_path / "configs" / "ops"
    prod.mkdir(parents=True)
    (prod / "production.yaml").write_text(
        Path("configs/ops/production.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    calls: list[list[str]] = []

    def fake_run(argv: list[str], **_k: Any) -> SimpleNamespace:
        calls.append(list(argv))
        return SimpleNamespace(returncode=1, stdout="", stderr="no branch")

    monkeypatch.setattr(experiments_page, "run_command", fake_run)
    fake_st = MagicMock()
    fake_st.button.return_value = True
    monkeypatch.setattr(experiments_page, "st", fake_st)

    experiments_page._render_approve_challenger(snap)
    assert calls
    assert calls[0][:3] == ["gh", "pr", "create"]
    fake_st.warning.assert_called()
    # Non-keep hides the button.
    snap_fail = ExperimentSnapshot(
        manifest=manifest,
        status=status,
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(),
        paired=pl.DataFrame(),
        per_unit=pl.DataFrame(),
        verdict=ExperimentVerdict(overall="fail", gates=[], computed_at=_TS),
        report_md=None,
        timing=None,
    )
    fake_st2 = MagicMock()
    monkeypatch.setattr(experiments_page, "st", fake_st2)
    experiments_page._render_approve_challenger(snap_fail)
    fake_st2.button.assert_not_called()
