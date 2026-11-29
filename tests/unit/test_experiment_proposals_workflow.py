"""GHA experiment-proposals.yml wiring (#442)."""

from __future__ import annotations

from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[2]
_WORKFLOWS = _REPO / ".github" / "workflows"


def _load(name: str) -> dict:
    return yaml.safe_load((_WORKFLOWS / name).read_text(encoding="utf-8"))


def _on(doc: dict) -> dict:
    value = doc.get("on", doc.get(True))
    assert isinstance(value, dict), "workflow missing on:"
    return value


def test_experiment_proposals_triggers_on_schedule_and_dispatch() -> None:
    """Scheduled check (post ops-tick offsets) + manual dispatch (#442)."""
    doc = _load("experiment-proposals.yml")
    on = _on(doc)
    crons = [entry["cron"] for entry in on["schedule"]]
    assert "17,47 * * * *" in crons
    assert "workflow_dispatch" in on
    assert doc["concurrency"]["group"] == "experiment-proposals"
    assert doc["concurrency"]["cancel-in-progress"] is False


def test_experiment_proposals_permissions_are_issues_write() -> None:
    """Job needs issues: write only (plus contents: read for checkout)."""
    doc = _load("experiment-proposals.yml")
    assert doc["permissions"]["contents"] == "read"
    job = doc["jobs"]["open"]
    assert job["permissions"]["issues"] == "write"
    assert job["permissions"]["contents"] == "read"
    assert job["timeout-minutes"] == 20
    assert job["environment"] == "r2"


def test_experiment_proposals_opens_via_cli() -> None:
    """Workflow ensures the label and calls ``fplt loop proposals``."""
    text = (_WORKFLOWS / "experiment-proposals.yml").read_text(encoding="utf-8")
    assert "experiment-proposal" in text
    assert "fplt loop proposals" in text
    assert "brief.json" in text
    assert "brief.md" in text
    steps = _load("experiment-proposals.yml")["jobs"]["open"]["steps"]
    assert any(
        isinstance(s, dict) and s.get("uses") == "./.github/actions/check-nonempty-env"
        for s in steps
    )
    assert any(
        isinstance(s, dict) and s.get("uses") == "./.github/actions/install-rclone"
        for s in steps
    )
