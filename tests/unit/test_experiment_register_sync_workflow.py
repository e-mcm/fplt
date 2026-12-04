"""Workflow contract for experiment-register-sync.yml (B4 step 4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment-register-sync.yml").read_text(
    encoding="utf-8"
)
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)


def _job() -> dict[str, Any]:
    return _DOC["jobs"]["sync"]


def _runs() -> str:
    return "\n".join(str(s.get("run", "")) for s in _job()["steps"])


def test_scheduled_and_manual_only() -> None:
    on = _DOC.get("on", _DOC.get(True))
    assert set(on) == {"schedule", "workflow_dispatch"}
    assert _DOC["concurrency"] == {
        "group": "experiment-register-sync",
        "cancel-in-progress": False,
    }


def test_least_privilege_and_lab_read_only() -> None:
    assert _DOC["permissions"] == {"contents": "read"}
    job = _job()
    assert job["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
        "actions": "write",
    }
    assert job["environment"] == "r2"
    assert job["timeout-minutes"] <= 15
    checkout = job["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["persist-credentials"] is False
    # Reads fplt-lab only; never fplt-data, production config or main.
    for forbidden in ("DATA_BUCKET", "production.yaml", "git push", "heads/main"):
        assert forbidden not in _TEXT


def test_sync_then_pr_on_a_bot_branch() -> None:
    runs = _runs()
    sync = runs.index("fplt loop ideas sync --pull")
    diff = runs.index('git diff --quiet -- "$REGISTER"')
    branch = runs.index('branch="bot/register-sync-${GITHUB_RUN_ID}"')
    pr = runs.index('"repos/${GITHUB_REPOSITORY}/pulls"')
    ci = runs.index('gh workflow run ci.yml --ref "$branch"')
    assert sync < diff < branch < pr < ci
    # Bot PRs get no pull_request run; the body says how CI starts.
    assert "CI does not start on its own for a bot PR" in runs
    assert "-f base=main" in runs
    assert "::warning::" in runs  # PR creation may be disabled for Actions
    for step in _job()["steps"]:
        run = step.get("run", "")
        assert "${{" not in run  # values pass through env, not interpolation
        if "\n" in run.strip():
            assert "set -euo pipefail" in run
