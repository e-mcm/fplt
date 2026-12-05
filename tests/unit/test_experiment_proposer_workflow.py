"""Workflow contract for experiment-proposer.yml (B4 scheduled proposer)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment-proposer.yml").read_text(
    encoding="utf-8"
)
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)


def _job() -> dict[str, Any]:
    return _DOC["jobs"]["propose"]


def _step(name: str) -> dict[str, Any]:
    return next(s for s in _job()["steps"] if s.get("name") == name)


def test_schedule_dispatch_and_least_privilege() -> None:
    on = _DOC.get("on", _DOC.get(True))
    assert set(on) == {"schedule", "workflow_dispatch"}
    assert {"season", "gw", "max_budget_usd"} <= set(on["workflow_dispatch"]["inputs"])
    assert _DOC["concurrency"] == {
        "group": "experiment-proposer",
        "cancel-in-progress": False,
    }
    assert _DOC["permissions"] == {"contents": "read"}
    job = _job()
    assert job["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
        "actions": "write",
    }
    assert job["environment"] == "r2"
    assert job["timeout-minutes"] <= 45
    assert job["steps"][0]["with"]["persist-credentials"] is False
    for forbidden in ("production.yaml", "git push", "heads/main", "push-raw"):
        assert forbidden not in _TEXT


def test_missing_key_skips_before_anything_else() -> None:
    gate = _step("Gate on the agent's API key")
    names = [s.get("name") for s in _job()["steps"]]
    assert names.index("Gate on the agent's API key") < names.index(
        "Pull briefs, context packs and experiment status (read-only)"
    )
    assert "fplt loop proposer --gate-only" in gate["run"]
    assert "::notice title=experiment-proposer skipped::" in gate["run"]
    assert "exit 1" not in gate["run"]
    later = _job()["steps"][names.index("Gate on the agent's API key") + 1 :]
    for step in later:
        cond = str(step.get("if", ""))
        assert "steps.gate.outputs.enabled == 'true'" in cond or (
            "steps.plan.outputs.branch != ''" in cond
        ), step.get("name")


def test_agent_gets_no_repo_or_r2_credentials() -> None:
    agent = _step("Run the proposer agent")
    assert set(agent["env"]) == {"ANTHROPIC_API_KEY", "FPLT_DATA_DIR", "BUDGET"}
    run = agent["run"]
    assert "@anthropic-ai/claude-code@2.1.332" in run  # pinned version
    assert '"Bash(uv run fplt:*)"' in run
    assert "--max-budget-usd" in run


def test_job_validates_guards_and_opens_pr_then_ci() -> None:
    run = _step("Validate and open the proposals PR")["run"]
    guard = run.index("outside configs/experiments/")
    validate = run.index("fplt exp validate --allow-missing-brief")
    pr = run.index('"repos/${GITHUB_REPOSITORY}/pulls"')
    ci = run.index('gh workflow run ci.yml --ref "$BRANCH"')
    assert guard < validate < pr < ci
    assert "CI does not start on its own for a bot PR" in run
    for step in _job()["steps"]:
        body = step.get("run", "")
        assert "${{" not in body
        if "\n" in body.strip():
            assert "set -euo pipefail" in body


def test_plan_fetches_open_proposal_prs_for_content_dedup() -> None:
    plan = _step("Plan the proposer run")["run"]
    branch_check = plan.index("already exists")
    fetch = plan.index('"repos/${GITHUB_REPOSITORY}/pulls?state=open&per_page=100"')
    output = plan.index('echo "branch=${branch}" >> "$GITHUB_OUTPUT"')
    assert branch_check < fetch < output
    assert 'open_dir="$FPLT_DATA_DIR/open-proposals"' in plan
    assert "ref=refs/pull/${pr}/head" in plan
    assert "configs/experiments/proposals/" in plan
    final = _step("Validate and open the proposals PR")["run"]
    assert (
        "fplt exp validate --allow-missing-brief --open-proposals "
        '"$FPLT_DATA_DIR/open-proposals"'
    ) in final
