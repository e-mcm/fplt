"""Workflow contract for experiment-validate.yml (#444)."""

from __future__ import annotations

from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_WORKFLOW = _ROOT / ".github" / "workflows" / "experiment-validate.yml"


def _load() -> dict:
    return yaml.safe_load(_WORKFLOW.read_text(encoding="utf-8"))


def _on(doc: dict) -> dict:
    value = doc.get("on", doc.get(True))
    assert isinstance(value, dict), "workflow missing on:"
    return value


def test_experiment_validate_triggers_on_experiments_paths() -> None:
    """PR path filter covers configs/experiments/**."""
    doc = _load()
    paths = _on(doc)["pull_request"]["paths"]
    assert "configs/experiments/**" in paths


def test_experiment_validate_job_shape() -> None:
    """Single validate job with timeout and fplt exp validate."""
    doc = _load()
    job = doc["jobs"]["validate"]
    assert job["timeout-minutes"] == 15
    assert doc["permissions"]["contents"] == "read"
    steps = job["steps"]
    run_steps = [s for s in steps if "run" in s]
    assert any("fplt exp validate" in str(s.get("run", "")) for s in run_steps)
