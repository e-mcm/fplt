"""Tests for experiment ``gh`` command builders and dispatch (#451)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from fplt.ui.experiment_dispatch import (
    build_run_command,
    build_run_list_argv,
    build_workflow_run_argv,
    dispatch_experiment,
    list_experiment_workflow_runs,
    list_workflow_runs,
    queue_rows,
)


def test_build_run_command() -> None:
    argv = build_run_command(
        "configs/experiments/demo.yaml", ref="main", repo="e-mcm/fplt"
    )
    assert argv[:4] == ["gh", "workflow", "run", "experiment.yml"]
    assert "-f" in argv
    assert "spec=configs/experiments/demo.yaml" in argv
    assert "ref=main" in argv
    assert argv[-2:] == ["--repo", "e-mcm/fplt"]


def test_build_run_command_rejects_blank() -> None:
    with pytest.raises(ValueError, match="spec"):
        build_run_command("  ")
    with pytest.raises(ValueError, match="ref"):
        build_run_command("x.yaml", ref="")
    assert build_workflow_run_argv is build_run_command
    assert list_workflow_runs is list_experiment_workflow_runs


def test_build_run_list_argv() -> None:
    argv = build_run_list_argv(limit=5)
    assert argv[:3] == ["gh", "run", "list"]
    assert "--workflow" in argv
    assert "experiment.yml" in argv
    assert "--limit" in argv
    assert "5" in argv
    with pytest.raises(ValueError, match="limit"):
        build_run_list_argv(limit=0)


def test_dispatch_experiment_mocked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[str]] = []

    def fake_run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append(list(argv))
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr("fplt.ui.experiment_dispatch.run_command", fake_run)
    result = dispatch_experiment("configs/experiments/a.yaml")
    assert result.ok
    assert result.argv[0] == "gh"
    assert "spec=configs/experiments/a.yaml" in result.argv
    assert len(calls) == 1
    assert calls[0][0] == "gh"
    assert "spec=configs/experiments/a.yaml" in calls[0]


def test_list_runs_handles_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "fplt.ui.experiment_dispatch.run_command",
        lambda *_a, **_k: SimpleNamespace(returncode=1, stdout="", stderr="denied"),
    )
    assert list_experiment_workflow_runs() == []

    monkeypatch.setattr(
        "fplt.ui.experiment_dispatch.run_command",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("no gh")),
    )
    assert list_experiment_workflow_runs() == []

    monkeypatch.setattr(
        "fplt.ui.experiment_dispatch.run_command",
        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout="{not-json", stderr=""),
    )
    assert list_experiment_workflow_runs() == []

    monkeypatch.setattr(
        "fplt.ui.experiment_dispatch.run_command",
        lambda *_a, **_k: SimpleNamespace(
            returncode=0, stdout='{"not":"a list"}', stderr=""
        ),
    )
    assert list_experiment_workflow_runs() == []


def test_dispatch_experiment_missing_gh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise FileNotFoundError("executable not found on PATH: gh")

    monkeypatch.setattr("fplt.ui.experiment_dispatch.run_command", boom)
    result = dispatch_experiment("configs/experiments/a.yaml")
    assert not result.ok
    assert result.returncode == 127


def test_list_runs_and_queue_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = (
        '[{"databaseId":1,"status":"in_progress","conclusion":null,'
        '"displayTitle":"exp","createdAt":"2026-11-29T00:00:00Z",'
        '"headBranch":"main","url":"https://example","event":"workflow_dispatch"}]'
    )

    def fake_run(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        return SimpleNamespace(returncode=0, stdout=payload, stderr="")

    monkeypatch.setattr("fplt.ui.experiment_dispatch.run_command", fake_run)
    runs = list_experiment_workflow_runs()
    assert len(runs) == 1
    rows = queue_rows(runs)
    assert rows[0]["status"] == "in_progress"
    assert rows[0]["id"] == 1
