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


def _keep_snapshot(data_dir: Path, *, verdict: ExperimentVerdict | None):
    from fplt.store.experiments import load_experiment_manifest

    exp_id = "exp_20261126T120000Z_keep02"
    submit_experiment(
        data_dir,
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
    return ExperimentSnapshot(
        manifest=load_experiment_manifest(data_dir, exp_id),
        status=experiment_status(data_dir, exp_id),
        arm_metrics=pl.DataFrame(),
        screen=pl.DataFrame(),
        paired=pl.DataFrame(),
        per_unit=pl.DataFrame(),
        verdict=verdict,
        report_md=None,
        timing=None,
    )


def _keep_verdict() -> ExperimentVerdict:
    return ExperimentVerdict(overall="keep", gates=[], computed_at=_TS)


def _install_prod(root: Path, text: str) -> None:
    prod = root / "configs" / "ops"
    prod.mkdir(parents=True)
    (prod / "production.yaml").write_text(text, encoding="utf-8")


def _patch_st(monkeypatch: pytest.MonkeyPatch, *, clicked: bool = True) -> MagicMock:
    from fplt.ui.pages import experiments as experiments_page

    fake_st = MagicMock()
    fake_st.button.return_value = clicked
    monkeypatch.setattr(experiments_page, "st", fake_st)
    return fake_st


def test_approve_challenger_hidden_without_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=None)
    fake_st = _patch_st(monkeypatch)
    experiments_page._render_approve_challenger(snap)
    fake_st.button.assert_not_called()


def test_approve_challenger_not_clicked_runs_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    fake_st = _patch_st(monkeypatch, clicked=False)

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("run_command must not run without a click")

    monkeypatch.setattr(experiments_page, "run_command", boom)
    experiments_page._render_approve_challenger(snap)
    fake_st.button.assert_called_once()
    fake_st.error.assert_not_called()


def test_approve_challenger_missing_production_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    monkeypatch.chdir(tmp_path)
    fake_st = _patch_st(monkeypatch)
    experiments_page._render_approve_challenger(snap)
    fake_st.error.assert_called_once()
    assert "Missing" in fake_st.error.call_args.args[0]


def test_approve_challenger_unbuildable_yaml_shows_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    _install_prod(tmp_path, "lines:\n  - {line: v4_h3, role: primary}\n")
    monkeypatch.chdir(tmp_path)
    fake_st = _patch_st(monkeypatch)

    def boom(*_a: Any, **_k: Any) -> None:
        raise AssertionError("no PR may be opened for an unbuildable bundle")

    monkeypatch.setattr(experiments_page, "run_command", boom)
    experiments_page._render_approve_challenger(snap)
    fake_st.error.assert_called_once()
    assert "Cannot build challenger PR" in fake_st.error.call_args.args[0]


def test_approve_challenger_gh_missing_falls_back_to_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    _install_prod(tmp_path, Path("configs/ops/production.yaml").read_text("utf-8"))
    monkeypatch.chdir(tmp_path)
    fake_st = _patch_st(monkeypatch)

    def no_gh(*_a: Any, **_k: Any) -> None:
        raise FileNotFoundError("gh")

    monkeypatch.setattr(experiments_page, "run_command", no_gh)
    experiments_page._render_approve_challenger(snap)
    fake_st.error.assert_called_once()
    assert "`gh` missing" in fake_st.error.call_args.args[0]
    fake_st.info.assert_called_once()
    shown = [c.args[0] for c in fake_st.code.call_args_list]
    assert any("challenger_h3" in s and "dc_blend_v1" in s for s in shown)
    fake_st.success.assert_not_called()


@pytest.mark.parametrize(
    ("stdout", "expect_url"), [("https://x/pr/1\n", True), ("", False)]
)
def test_approve_challenger_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stdout: str,
    expect_url: bool,
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    _install_prod(tmp_path, Path("configs/ops/production.yaml").read_text("utf-8"))
    monkeypatch.chdir(tmp_path)
    fake_st = _patch_st(monkeypatch)
    monkeypatch.setattr(
        experiments_page,
        "run_command",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=stdout, stderr=""),
    )
    experiments_page._render_approve_challenger(snap)
    fake_st.success.assert_called_once()
    assert "exp_20261126T120000Z_keep02" in fake_st.success.call_args.args[0]
    fake_st.warning.assert_not_called()
    shown = [c.args[0] for c in fake_st.code.call_args_list]
    assert ("https://x/pr/1" in shown) is expect_url


def test_approve_challenger_failure_shows_stderr(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.ui.pages import experiments as experiments_page

    snap = _keep_snapshot(tmp_path, verdict=_keep_verdict())
    _install_prod(tmp_path, Path("configs/ops/production.yaml").read_text("utf-8"))
    monkeypatch.chdir(tmp_path)
    fake_st = _patch_st(monkeypatch)
    monkeypatch.setattr(
        experiments_page,
        "run_command",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr="boom\n"),
    )
    experiments_page._render_approve_challenger(snap)
    fake_st.warning.assert_called_once()
    shown = [c.args[0] for c in fake_st.code.call_args_list]
    assert "boom" in shown
    fake_st.success.assert_not_called()
