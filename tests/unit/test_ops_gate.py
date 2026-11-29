"""Pure ops live gate (#439): live / OPS_PAUSE / force_live."""

from __future__ import annotations

from pathlib import Path

import pytest

from fplt.automation.ops_gate import (
    force_live_from_input,
    gate_decision,
    paused_from_env,
    read_live_flag,
    read_live_flag_from_path,
)


@pytest.mark.parametrize(
    ("live", "paused", "force_live", "enabled", "reason"),
    [
        (False, False, False, False, "not live"),
        (False, False, True, True, "force_live"),
        (False, True, False, False, "paused (OPS_PAUSE)"),
        (False, True, True, True, "force_live"),
        (True, False, False, True, "live (config)"),
        (True, False, True, True, "force_live"),
        (True, True, False, False, "paused (OPS_PAUSE)"),
        (True, True, True, True, "force_live"),
    ],
)
def test_gate_decision_all_combinations(
    live: bool,
    paused: bool,
    force_live: bool,
    enabled: bool,
    reason: str,
) -> None:
    got_enabled, got_reason = gate_decision(live, paused, force_live)
    assert got_enabled is enabled
    assert got_reason == reason


def test_read_live_flag_defaults_false_when_absent() -> None:
    assert read_live_flag("models:\n  - x\nplan_horizon: 3\n") is False
    assert read_live_flag("# comment only\n") is False


def test_read_live_flag_parses_true_false() -> None:
    assert read_live_flag("live: true\nmodels:\n  - x\n") is True
    assert read_live_flag("live: false\n") is False
    assert read_live_flag("live: TRUE  # go\n") is True
    assert read_live_flag("live: False\n") is False


def test_read_live_flag_ignores_indented_and_rejects_non_bool() -> None:
    text = "pipeline:\n  live: true\nlive: false\n"
    assert read_live_flag(text) is False
    with pytest.raises(ValueError, match="boolean"):
        read_live_flag("live: yes\n")
    with pytest.raises(ValueError, match="boolean"):
        read_live_flag("live: 1\n")


def test_read_live_flag_from_path(tmp_path: Path) -> None:
    path = tmp_path / "production.yaml"
    path.write_text("live: true\n", encoding="utf-8")
    assert read_live_flag_from_path(path) is True
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError, match="production ops"):
        read_live_flag_from_path(missing)


def test_paused_and_force_live_helpers() -> None:
    assert paused_from_env("true") is True
    assert paused_from_env("True") is False
    assert paused_from_env("") is False
    assert paused_from_env(None) is False
    assert force_live_from_input(True) is True
    assert force_live_from_input("true") is True
    assert force_live_from_input("FALSE") is False
    assert force_live_from_input(None) is False


def test_ops_live_gate_script_writes_github_output(tmp_path: Path) -> None:
    """scripts/ops_live_gate.py is stdlib-only and usable before uv sync."""
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[2]
    config = tmp_path / "production.yaml"
    config.write_text("live: true\n", encoding="utf-8")
    out = tmp_path / "github_output"
    proc = subprocess.run(
        [
            sys.executable,
            str(root / "scripts" / "ops_live_gate.py"),
            "--config",
            str(config),
            "--paused",
            "",
            "--force-live",
            "false",
            "--github-output",
            str(out),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(root),
    )
    assert proc.returncode == 0, proc.stderr
    assert "reason=live (config)" in proc.stdout
    assert "enabled=true" in proc.stdout
    payload = out.read_text(encoding="utf-8")
    assert "enabled=true\n" in payload
    assert "reason=live (config)\n" in payload
