"""Lint: the long-running workflows end with a never-failing job report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
# workflow file -> (job id, workflow label passed to ci_report)
_CASES = {
    "ops-tick.yml": ("tick", "ops-tick"),
    "ops-catchup.yml": ("catchup", "ops-catchup"),
    "curate.yml": ("curate", "curate"),
    "curate-full.yml": ("curate_full", "curate-full"),
    "experiment.yml": ("run", "experiment"),
    "experiment-summary.yml": ("summary", "experiment-summary"),
}


def _steps(fname: str, job: str) -> list[dict[str, Any]]:
    doc = yaml.safe_load((_WORKFLOWS / fname).read_text(encoding="utf-8"))
    return doc["jobs"][job]["steps"]


@pytest.mark.parametrize(("fname", "case"), list(_CASES.items()))
def test_job_report_is_last_always_and_never_fails(
    fname: str, case: tuple[str, str]
) -> None:
    """The report step is last, ``always()``, continue-on-error, one thin call."""
    job, label = case
    last = _steps(fname, job)[-1]
    assert last["name"] == "Job report"
    assert "always()" in last["if"]
    assert last["continue-on-error"] is True
    assert last["env"]["CI_JOB_STATUS"] == "${{ job.status }}"
    run = " ".join(last["run"].split())
    assert "python -m fplt.automation.ci_report" in run
    assert f"--workflow {label} " in run
    assert "--console-log" in run


@pytest.mark.parametrize(("fname", "case"), list(_CASES.items()))
def test_console_is_text_and_tee_d(fname: str, case: tuple[str, str]) -> None:
    """Console format is text and the main step tees to the report's log file."""
    job, _ = case
    steps = _steps(fname, job)
    fmt_steps = [s for s in steps if "FPLT_LOG_FORMAT" in s.get("env", {})]
    assert fmt_steps
    assert all(s["env"]["FPLT_LOG_FORMAT"] == "text" for s in fmt_steps)
    main = fmt_steps[0]["run"]
    assert "set -euo pipefail" in main
    assert 'tee -a "$RUNNER_TEMP/console.log"' in main
