"""Workflow contract for experiment.yml (#447)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment.yml").read_text(encoding="utf-8")
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)


def _run_job() -> dict[str, Any]:
    return _DOC["jobs"]["run"]


def _runs() -> str:
    return "\n".join(str(s.get("run", "")) for s in _run_job()["steps"])


def test_dispatch_inputs_and_concurrency() -> None:
    on = _DOC.get("on", _DOC.get(True))
    inputs = on["workflow_dispatch"]["inputs"]
    assert {"spec", "ref", "simulate_failure"} <= set(inputs)
    assert inputs["spec"]["required"] is True
    assert _DOC["concurrency"] == {"group": "experiments", "cancel-in-progress": False}
    assert set(on) == {"workflow_dispatch"}


def test_run_job_shape() -> None:
    job = _run_job()
    assert job["timeout-minutes"] == 360
    assert job["environment"] == "r2"
    assert _DOC["permissions"] == {"contents": "read"}
    checkout = job["steps"][1]
    assert checkout["with"]["ref"] == "${{ inputs.ref }}"


def test_steps_pull_run_publish_in_order() -> None:
    runs = _runs()
    validate = runs.index('fplt exp run "$SPEC" --validate-only')
    pull = runs.index("fplt data pull --build latest")
    run = runs.index('fplt exp run "$SPEC" 2>&1')
    publish = runs.index("fplt exp publish")
    # B6d: the config-only validation runs before the data pull.
    assert validate < pull < run < publish
    assert "uv sync --frozen" in runs
    assert "--experiments" not in runs


def test_no_fplt_data_writes_and_no_prod_touch() -> None:
    assert "DATA_BUCKET" in _TEXT  # read-only pull step only
    for forbidden in ("push-raw", "release", "production.yaml", "checkout-prod"):
        assert forbidden not in _TEXT
    publish = next(s for s in _run_job()["steps"] if "exp publish" in s.get("run", ""))
    assert "FPLT_DATA_BUCKET" not in publish["env"]
    assert "FPLT_LAB_BUCKET" in publish["env"]


def test_inputs_pass_through_env_not_shell_interpolation() -> None:
    for step in _run_job()["steps"]:
        assert "${{ inputs." not in step.get("run", "")


def test_alerts_job_notifies_on_failure_only() -> None:
    steps = _DOC["jobs"]["alerts"]["steps"]
    ifs = {s.get("name"): s.get("if") for s in steps}
    assert ifs["Heartbeat"] == "needs.run.result == 'success'"
    assert ifs["Notify failure"] == (
        "needs.run.result != 'success' && needs.run.result != 'skipped'"
    )


def test_run_job_plans_challenger_mint_after_publish() -> None:
    job = _run_job()
    assert job["outputs"]["mint_name"] == "${{ steps.keep.outputs.mint_name }}"
    assert job["outputs"]["mint_arm"] == "${{ steps.keep.outputs.mint_arm }}"
    names = [s.get("name", "") for s in job["steps"]]
    publish = next(i for i, n in enumerate(names) if n.startswith("Publish"))
    keep = next(i for i, s in enumerate(job["steps"]) if s.get("id") == "keep")
    assert publish < keep
    step = job["steps"][keep]
    assert step["continue-on-error"] is True  # never fails a finished run
    assert 'fplt spec challenger "$SPEC" --experiment "$EXPERIMENT_ID"' in step["run"]
    assert "s/^mint=//p" in step["run"]
    assert "s/^arm=//p" in step["run"]


def test_challenger_job_mints_and_opens_pr_with_least_privilege() -> None:
    job = _DOC["jobs"]["challenger"]
    assert job["needs"] == "run"
    assert job["if"] == "needs.run.outputs.mint_name != ''"
    assert job["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
        "actions": "write",
    }
    assert "environment" not in job  # no R2 secrets
    assert job["timeout-minutes"] <= 15
    checkout = job["steps"][0]
    assert checkout["with"] == {
        "ref": "${{ inputs.ref }}",
        "persist-credentials": False,
    }
    runs = "\n".join(str(s.get("run", "")) for s in job["steps"])
    mint = runs.index('fplt spec mint "$SPEC" --arm "$ARM" --name "$NAME"')
    body = runs.index('--verdict keep --arm "$ARM" --body-out')
    guard = runs.index("mint changed unexpected files")
    pr = runs.index('"repos/${GITHUB_REPOSITORY}/pulls"')
    ci = runs.index('gh workflow run ci.yml --ref "$branch"')
    assert mint < body < guard < pr < ci
    assert "-f base=main" in runs
    assert "git push" not in runs
    for step in job["steps"]:
        run = step.get("run", "")
        assert "${{" not in run
        if "\n" in run.strip():
            assert "set -euo pipefail" in run


def test_control_runs_pull_reads_the_lab_before_the_power_gate() -> None:
    steps = _run_job()["steps"]
    runs = _runs()
    build = runs.index("fplt data pull --build latest")
    control = runs.index('fplt exp pull-control-runs "$SPEC"')
    run = runs.index('fplt exp run "$SPEC" 2>&1')
    # The power gate is the first step of `fplt exp run`; it needs the runs.
    assert build < control < run
    step = next(s for s in steps if "pull-control-runs" in s.get("run", ""))
    assert step["env"]["FPLT_LAB_BUCKET"] == "${{ vars.LAB_BUCKET }}"
    assert "FPLT_DATA_BUCKET" not in step["env"]  # lab-only, read-only pull
    assert step["env"]["SPEC"] == "${{ inputs.spec }}"
    assert "set -euo pipefail" in step["run"]
