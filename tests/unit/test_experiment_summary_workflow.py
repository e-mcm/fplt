"""Workflow contract for experiment-summary.yml (#582)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment-summary.yml").read_text(
    encoding="utf-8"
)
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)
_JOB: dict[str, Any] = _DOC["jobs"]["summary"]


def _send_step() -> dict[str, Any]:
    return next(s for s in _JOB["steps"] if "exp summary" in s.get("run", ""))


def test_dispatch_only_inputs_and_concurrency() -> None:
    on = _DOC.get("on", _DOC.get(True))
    assert set(on) == {"workflow_dispatch"}
    inputs = on["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"experiment_id", "ref", "report_expire_hours"}
    assert inputs["experiment_id"]["required"] is True
    assert _DOC["concurrency"] == {
        "group": "experiment-summary",
        "cancel-in-progress": False,
    }
    assert _DOC["permissions"] == {"contents": "read"}


def test_job_shape() -> None:
    assert _JOB["timeout-minutes"] == 20
    assert _JOB["environment"] == "r2"


def test_runs_only_the_summary_command_lab_only() -> None:
    step = _send_step()
    run = step["run"]
    assert "set -euo pipefail" in run
    assert "fplt exp summary" in run
    assert "--pull" in run
    assert "--notify" in run
    assert 'tee -a "$RUNNER_TEMP/console.log"' in run
    assert step["env"]["FPLT_LOG_FORMAT"] == "text"
    assert "FPLT_LAB_BUCKET" in step["env"]
    assert "FPLT_DATA_BUCKET" not in _TEXT  # never reads or writes fplt-data
    for forbidden in ("exp run", "exp publish", "data pull", "release", "production"):
        assert forbidden not in "\n".join(s.get("run", "") for s in _JOB["steps"])


def test_inputs_reach_the_shell_only_through_env() -> None:
    for step in _JOB["steps"]:
        assert "${{ inputs." not in step.get("run", "")
    run = _send_step()["run"]
    assert "^exp_[A-Za-z0-9_]+$" in run  # id validated before use


def test_job_report_is_last_and_never_fails() -> None:
    last = _JOB["steps"][-1]
    assert last["name"] == "Job report"
    assert "always()" in last["if"]
    assert last["continue-on-error"] is True
    run = " ".join(last["run"].split())
    assert "--workflow experiment-summary" in run
    assert "--console-log" in run
