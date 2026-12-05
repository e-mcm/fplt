"""Workflow contract for experiment-command.yml (#448)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment-command.yml").read_text(
    encoding="utf-8"
)
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)


def _job() -> dict[str, Any]:
    return _DOC["jobs"]["dispatch"]


def _runs() -> str:
    return "\n".join(str(s.get("run", "")) for s in _job()["steps"])


def test_triggers_on_issue_comment_run_experiment() -> None:
    on = _DOC.get("on", _DOC.get(True))
    assert set(on) == {"issue_comment"}
    assert on["issue_comment"]["types"] == ["created"]
    assert _job()["if"] == "contains(github.event.comment.body, '/run-experiment')"
    assert _DOC["concurrency"]["cancel-in-progress"] is False
    assert "experiment-command-" in str(_DOC["concurrency"]["group"])
    # Intentional trigger; owner/admin gate + env-only inputs justify the ignore.
    assert "zizmor: ignore[dangerous-triggers]" in _TEXT


def test_least_privilege_no_r2_and_main_checkout() -> None:
    assert _DOC["permissions"] == {"contents": "read"}
    job = _job()
    assert job["permissions"] == {
        "contents": "read",
        "actions": "write",
        "issues": "write",
    }
    assert "environment" not in job  # no R2; specs come from main checkout
    assert job["timeout-minutes"] <= 15
    checkout = job["steps"][0]
    assert checkout["with"]["ref"] == "main"
    assert checkout["with"]["persist-credentials"] is False
    for forbidden in ("DATA_BUCKET", "LAB_BUCKET", "R2_", "production.yaml"):
        assert forbidden not in _TEXT


def test_plan_gates_dispatch_and_reply() -> None:
    runs = _runs()
    plan = runs.index("fplt loop run-command")
    dispatch = runs.index("gh workflow run experiment.yml")
    reply = runs.index("issues/${ISSUE_NUMBER}/comments")
    assert plan < dispatch < reply
    assert "-f ref=main" in runs
    assert "s/^dispatch=" in runs
    assert "s/^allowed=" in runs
    assert "not authorized or not a command; ignoring" in runs


def test_untrusted_inputs_pass_through_env_not_shell_interpolation() -> None:
    for step in _job()["steps"]:
        run = step.get("run", "")
        assert "${{" not in run
        if "\n" in run.strip():
            assert "set -euo pipefail" in run
    plan = next(s for s in _job()["steps"] if s.get("id") == "plan")
    assert plan["env"]["COMMENT_BODY"] == "${{ github.event.comment.body }}"
    assert (
        plan["env"]["AUTHOR_ASSOCIATION"]
        == "${{ github.event.comment.author_association }}"
    )
    assert plan["env"]["ACTOR"] == "${{ github.event.comment.user.login }}"
