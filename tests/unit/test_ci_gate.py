"""The CI ``gate`` job passes only on success or skipped (bug kind: workflow).

It used to fail on ``failure`` and ``cancelled`` only. A macOS job that GitHub
never gave a runner ends ``abandoned``, so the nightly gate passed, sent no
alert and pinged the healthcheck while the run was red.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

_CI = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
_JOBS: dict[str, Any] = yaml.safe_load(_CI.read_text(encoding="utf-8"))["jobs"]
_GATE: dict[str, Any] = _JOBS["gate"]


def _run_gate(needs: str) -> subprocess.CompletedProcess[str]:
    """Run the gate step's own script on a ``toJSON(needs)`` value."""
    step = _GATE["steps"][0]
    assert step["env"] == {"NEEDS": "${{ toJSON(needs) }}"}
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(  # noqa: S603 - fixed bash on the committed gate script
        [bash, "-e", "-c", step["run"]],
        env={"PATH": os.environ["PATH"], "NEEDS": needs},
        capture_output=True,
        text=True,
        check=False,
    )


def _needs(**results: str) -> str:
    return json.dumps({k: {"result": v, "outputs": {}} for k, v in results.items()})


def test_gate_needs_every_other_job() -> None:
    assert set(_GATE["needs"]) == set(_JOBS) - {"gate"}
    assert _GATE["if"] == "always()"


def test_gate_passes_on_success_and_skipped() -> None:
    done = _run_gate(_needs(lint="success", mc="skipped"))
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == ["lint=success", "mc=skipped", "gate ok"]


@pytest.mark.parametrize(
    "result", ["failure", "cancelled", "abandoned", "", "some_future_result"]
)
def test_gate_fails_on_any_other_result(result: str) -> None:
    done = _run_gate(_needs(lint="success", mac=result, test="skipped"))
    assert done.returncode == 1
    assert f"mac={result}" in done.stdout.splitlines()
    assert "gate ok" not in done.stdout


@pytest.mark.parametrize("needs", ["{}", "", "not json"])
def test_gate_fails_closed_on_an_unreadable_needs_context(needs: str) -> None:
    done = _run_gate(needs)
    assert done.returncode != 0
    assert "gate ok" not in done.stdout
