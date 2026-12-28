"""Every GHA step that reaches R2 runs after rclone is installed (bug: workflow).

``fplt`` talks to R2 through the ``rclone`` binary, which GitHub-hosted runners
do not ship. ``experiment-register-sync.yml`` never installed it, so every run
failed with "rclone is not installed".
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

_WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
_INSTALL_ACTION = "./.github/actions/install-rclone"
_STATUS_ACTION = "./.github/actions/capture-status"
# Passed R2 credentials but never transfers: ``fplt auth check`` reads the
# local store only.
_NO_TRANSFER = frozenset({("auth-check.yml", "Auth check")})


def _installs_rclone(step: dict[str, Any]) -> bool:
    run = str(step.get("run", ""))
    return step.get("uses") == _INSTALL_ACTION or (
        "apt-get install" in run and "rclone" in run
    )


def _needs_rclone(step: dict[str, Any]) -> bool:
    env = step.get("env") or {}
    return "FPLT_R2_ACCESS_KEY_ID" in env or step.get("uses") == _STATUS_ACTION


def _steps_without_rclone(doc: dict[str, Any]) -> list[str]:
    """Name each R2 step with no earlier install that runs whenever it does."""
    missing: list[str] = []
    for job in doc["jobs"].values():
        install_conditions: list[str | None] = []
        for step in job.get("steps", []):
            if _installs_rclone(step):
                install_conditions.append(step.get("if"))
            elif _needs_rclone(step) and not (
                None in install_conditions or step.get("if") in install_conditions
            ):
                missing.append(str(step.get("name")))
    return missing


@pytest.mark.parametrize("path", sorted(_WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_r2_steps_run_after_an_rclone_install(path: Path) -> None:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    missing = [
        name
        for name in _steps_without_rclone(doc)
        if (path.name, name) not in _NO_TRANSFER
    ]
    assert missing == []


_INSTALL: dict[str, Any] = {"uses": _INSTALL_ACTION}
_APT: dict[str, Any] = {"run": "sudo apt-get install -y -qq rclone"}
_PULL: dict[str, Any] = {"name": "pull", "env": {"FPLT_R2_ACCESS_KEY_ID": "x"}}
_STATUS: dict[str, Any] = {"name": "status", "uses": _STATUS_ACTION}


@pytest.mark.parametrize(
    ("steps", "missing"),
    [
        ([_PULL], ["pull"]),
        ([_STATUS], ["status"]),
        ([_PULL, _INSTALL], ["pull"]),
        ([_INSTALL, _PULL, _STATUS], []),
        ([_APT, _PULL], []),
        ([{**_INSTALL, "if": "a"}, _PULL], ["pull"]),
        ([{**_INSTALL, "if": "a"}, {**_PULL, "if": "a"}], []),
        ([{"run": "echo no R2 here"}], []),
    ],
    ids=[
        "none",
        "status-action",
        "too-late",
        "action",
        "apt",
        "conditional-install",
        "same-condition",
        "no-r2",
    ],
)
def test_guard_sees_missing_late_and_conditional_installs(
    steps: list[dict[str, Any]], missing: list[str]
) -> None:
    assert _steps_without_rclone({"jobs": {"job": {"steps": steps}}}) == missing
