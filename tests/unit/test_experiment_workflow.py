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
    assert "success" in ifs["Heartbeat"]
    assert "failure" in ifs["Notify failure"]
    assert "cancelled" in ifs["Notify failure"]
