"""``fplt loop ideas sync``: fold register_updates.jsonl into the register (#506)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from fplt.backtest.results_registry import load_results_registry
from fplt.cli import _loop
from fplt.loop.ideas import load_idea_register
from fplt.loop.ideas_sync import read_updates, sync_register

HEADER = "# register header\n"


def _register(path: Path, **statuses: str) -> Path:
    ideas = [
        {
            "id": idea_id,
            "hypothesis": "h",
            "spec": f"{idea_id}.yaml",
            "status": status,
        }
        for idea_id, status in statuses.items()
    ]
    path.write_text(
        HEADER + yaml.safe_dump({"schema_version": 2, "entries": ideas}),
        encoding="utf-8",
    )
    return path


def _row(idea_id: str, status: str, at: str, exp: str = "e1", **extra: Any) -> str:
    row = {
        "idea_id": idea_id,
        "status": status,
        "experiment_id": exp,
        "decided_at": at,
        **extra,
    }
    return json.dumps(row)


def _jsonl(path: Path, *rows: str) -> Path:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def test_applies_valid_transition_and_preserves_header(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("a", "keep", "2026-01-02T00:00:00+00:00", reason="won"),
    )
    result = sync_register(ups, reg)
    assert result.applied == ["a"]
    assert reg.read_text(encoding="utf-8").startswith(HEADER)
    entry = load_idea_register(reg).ideas[0]
    assert (entry.status, entry.experiment_id, entry.reason) == ("keep", "e1", "won")
    assert entry.decided_at is not None


def test_sync_keeps_written_calls_on_the_register(tmp_path: Path) -> None:
    """B2c: the register also holds written calls; sync must not drop them."""
    reg = _register(tmp_path / "r.yaml", a="running")
    payload = yaml.safe_load(reg.read_text(encoding="utf-8"))
    call = {"date": "2026-11-23", "path": "modelspec", "verdict": "keep"}
    payload["entries"].insert(0, {"id": "call", "status": "keep", "written": call})
    reg.write_text(HEADER + yaml.safe_dump(payload), encoding="utf-8")
    ups = _jsonl(tmp_path / "u.jsonl", _row("a", "keep", "2026-01-02T00:00:00+00:00"))
    assert sync_register(ups, reg).applied == ["a"]
    written = load_results_registry(reg, require_audits=False)
    assert [(e.id, e.verdict) for e in written.entries] == [("call", "keep")]
    assert [e.status for e in load_idea_register(reg).ideas] == ["keep"]


def test_replay_is_noop(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    ups = _jsonl(tmp_path / "u.jsonl", _row("a", "keep", "2026-01-02T00:00:00+00:00"))
    sync_register(ups, reg)
    first = reg.read_text(encoding="utf-8")
    again = sync_register(ups, reg)
    assert (again.applied, again.skipped, again.rejected) == ([], ["a"], [])
    assert reg.read_text(encoding="utf-8") == first


def test_invalid_transition_reported_not_applied(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="proposed")
    before = reg.read_text(encoding="utf-8")
    ups = _jsonl(tmp_path / "u.jsonl", _row("a", "keep", "2026-01-02T00:00:00+00:00"))
    result = sync_register(ups, reg)
    assert result.applied == []
    assert "cannot transition" in result.rejected[0]
    assert reg.read_text(encoding="utf-8") == before


def test_conflicting_terminal_status_rejected(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="keep")
    ups = _jsonl(tmp_path / "u.jsonl", _row("a", "revert", "2026-01-02T00:00:00+00:00"))
    assert len(sync_register(ups, reg).rejected) == 1


def test_unknown_idea_reported(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    ups = _jsonl(tmp_path / "u.jsonl", _row("zzz", "keep", "2026-01-02T00:00:00+00:00"))
    result = sync_register(ups, reg)
    assert result.applied == []
    assert "unknown idea_id 'zzz'" in result.rejected[0]


def test_ordered_by_decided_at(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="queued")
    # File order is reversed; only decided_at order makes both edges valid.
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("a", "keep", "2026-01-03T00:00:00+00:00", exp="e2"),
        _row("a", "running", "2026-01-02T00:00:00+00:00", exp="e2"),
    )
    result = sync_register(ups, reg)
    assert (result.applied, result.rejected) == (["a", "a"], [])
    assert load_idea_register(reg).ideas[0].status == "keep"


def test_missing_and_empty_jsonl(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    before = reg.read_text(encoding="utf-8")
    assert read_updates(tmp_path / "nope.jsonl") == ([], [])
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n\n", encoding="utf-8")
    for path in (tmp_path / "nope.jsonl", empty):
        result = sync_register(path, reg)
        assert (result.applied, result.skipped, result.rejected) == ([], [], [])
    assert reg.read_text(encoding="utf-8") == before


def test_malformed_line_reported_others_applied(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        "not json",
        '{"idea_id": "a"}',
        _row("a", "keep", "2026-01-02T00:00:00+00:00"),
    )
    result = sync_register(ups, reg)
    assert result.applied == ["a"]
    assert len(result.rejected) == 2
    assert result.rejected[0].startswith("line 1")


def test_dry_run_does_not_write(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    before = reg.read_text(encoding="utf-8")
    ups = _jsonl(tmp_path / "u.jsonl", _row("a", "keep", "2026-01-02T00:00:00+00:00"))
    assert sync_register(ups, reg, dry_run=True).applied == ["a"]
    assert reg.read_text(encoding="utf-8") == before


def test_cli_sync(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("a", "keep", "2026-01-02T00:00:00+00:00"),
        _row("zzz", "keep", "2026-01-03T00:00:00+00:00"),
    )

    def run(dry: bool) -> None:
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command="sync",
                register=reg,
                updates=ups,
                dry_run=dry,
            )
        )

    run(True)
    captured = capsys.readouterr()
    assert "would apply=1" in captured.out
    assert "rejected: unknown idea_id 'zzz'" in captured.err
    run(False)
    assert "applied=1 already_applied=0 rejected=1" in capsys.readouterr().out


def test_cli_sync_default_updates_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "data"))
    from fplt.settings import get_settings

    get_settings.cache_clear()
    try:
        reg = _register(tmp_path / "r.yaml", a="running")
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command="sync",
                register=reg,
                updates=None,
                dry_run=False,
            )
        )
    finally:
        get_settings.cache_clear()
    assert "applied=0 already_applied=0 rejected=0" in capsys.readouterr().out


def test_cli_sync_missing_register_exits(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exited:
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command="sync",
                register=tmp_path / "missing.yaml",
                updates=tmp_path / "u.jsonl",
                dry_run=False,
            )
        )
    assert exited.value.code == 1


def test_main_parses_sync_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fplt.cli import main

    reg = _register(tmp_path / "r.yaml", a="running")
    main(
        [
            "loop",
            "ideas",
            "sync",
            "--register",
            str(reg),
            "--updates",
            str(tmp_path / "none.jsonl"),
            "--dry-run",
        ]
    )
    assert "would apply=0" in capsys.readouterr().out
