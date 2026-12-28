"""Workflow contract for experiment-register-sync.yml (B4 step 4)."""

from __future__ import annotations

import base64
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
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
    render = runs.index("scripts/render_results.py")
    assert sync < render < diff < branch < pr < ci
    # Bot PRs get no pull_request run; the body says how CI starts.
    assert "CI does not start on its own for a bot PR" in runs
    assert "-f base=main" in runs
    assert "::warning::" in runs  # PR creation may be disabled for Actions
    for step in _job()["steps"]:
        run = step.get("run", "")
        assert "${{" not in run  # values pass through env, not interpolation
        if "\n" in run.strip():
            assert "set -euo pipefail" in run


_REGISTER = "configs/experiments/register.yaml"
_DOC_FILE = "docs/results.md"
# Logs each call's arguments, one per line, then a separator.
_GH_STUB = """#!/bin/sh
printf '%s\\n' "$@" -- >> "$GH_LOG"
echo stub
"""


def _pr_step_calls(tmp_path: Path, changed: list[str]) -> list[list[str]]:
    """Run the PR step in a repo where ``changed`` differ; return the gh calls."""
    step = next(s for s in _job()["steps"] if "bot/register-sync" in s.get("run", ""))
    bash, git = shutil.which("bash"), shutil.which("git")
    assert bash is not None
    assert git is not None
    repo, stubs, log = tmp_path / "repo", tmp_path / "bin", tmp_path / "gh.log"
    for name in (_REGISTER, _DOC_FILE):
        (repo / name).parent.mkdir(parents=True)
        (repo / name).write_text("old\n", encoding="utf-8")
    stubs.mkdir()
    (stubs / "gh").write_text(_GH_STUB, encoding="utf-8")
    (stubs / "gh").chmod(0o755)
    log.touch()
    env = {
        "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "GH_LOG": str(log),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "7",
        "BASE_SHA": "abc",
        "REGISTER": step["env"]["REGISTER"],
        "RESULTS_DOC": step["env"]["RESULTS_DOC"],
    }
    for args in (["init", "-q"], ["add", "."]):
        subprocess.run([git, *args], cwd=repo, env=env, check=True)  # noqa: S603 - fixed git calls in tmp_path
    for name in changed:
        (repo / name).write_text(f"new {name}\n", encoding="utf-8")
    subprocess.run(  # noqa: S603 - fixed bash on the committed step, gh stubbed
        [bash, "-e", "-c", step["run"]],
        cwd=repo,
        env=env,
        check=True,
        capture_output=True,
    )
    return [c.split("\n") for c in log.read_text().split("\n--\n") if c]


@pytest.mark.parametrize(
    "changed", [[_REGISTER, _DOC_FILE], [_REGISTER]], ids=["both", "register-only"]
)
def test_pr_step_commits_every_changed_file(tmp_path: Path, changed: list[str]) -> None:
    """Regression (workflow): the sync left docs/results.md stale, so CI failed."""
    calls = _pr_step_calls(tmp_path, changed)
    puts = {c[3].partition("/contents/")[2]: c for c in calls if "PUT" in c}
    assert list(puts) == changed
    for name, call in puts.items():
        content = base64.b64encode(f"new {name}\n".encode()).decode()
        assert f"content={content}" in call
        assert "branch=bot/register-sync-7" in call
    # The PR and the CI dispatch come after the last commit.
    assert "repos/o/r/pulls" in calls[-2]
    assert calls[-1][:3] == ["workflow", "run", "ci.yml"]


def test_pr_step_does_nothing_when_the_register_is_unchanged(tmp_path: Path) -> None:
    assert _pr_step_calls(tmp_path, []) == []
