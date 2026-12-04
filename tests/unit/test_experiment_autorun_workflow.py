"""Workflow contract for experiment-autorun.yml (B4 step 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_TEXT = (_ROOT / ".github" / "workflows" / "experiment-autorun.yml").read_text(
    encoding="utf-8"
)
_DOC: dict[str, Any] = yaml.safe_load(_TEXT)


def _job() -> dict[str, Any]:
    return _DOC["jobs"]["dispatch"]


def _runs() -> str:
    return "\n".join(str(s.get("run", "")) for s in _job()["steps"])


def test_triggers_on_merged_proposals_only() -> None:
    on = _DOC.get("on", _DOC.get(True))
    assert set(on) == {"push"}
    assert on["push"]["branches"] == ["main"]
    assert on["push"]["paths"] == ["configs/experiments/proposals/**"]
    assert _DOC["concurrency"] == {
        "group": "experiment-autorun",
        "cancel-in-progress": False,
    }


def test_least_privilege_and_lab_read_only() -> None:
    assert _DOC["permissions"] == {"contents": "read"}
    job = _job()
    assert job["permissions"] == {"contents": "read", "actions": "write"}
    assert job["environment"] == "r2"
    assert job["timeout-minutes"] <= 15
    # Never reads or writes fplt-data, never touches production config.
    for forbidden in ("DATA_BUCKET", "production.yaml", "push-raw", "exp publish"):
        assert forbidden not in _TEXT


def test_plan_gates_dispatch() -> None:
    runs = _runs()
    added = runs.index("--diff-filter=A")
    plan = runs.index("fplt loop auto-run")
    dispatch = runs.index("gh workflow run experiment.yml")
    assert added < plan < dispatch
    assert "s/^dispatch=" in runs
    assert '-f ref="$REF"' in runs
    for step in _job()["steps"]:
        run = step.get("run", "")
        assert "${{" not in run  # values pass through env, not interpolation
        if "\n" in run.strip():
            assert "set -euo pipefail" in run
