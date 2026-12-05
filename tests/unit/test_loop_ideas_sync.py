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


def _seed(idea_id: str, **extra: Any) -> dict[str, Any]:
    return {
        "idea_id": idea_id,
        "hypothesis": "seeded h",
        "gap_ids": ["g1"],
        "spec": f"configs/evals/{idea_id}.yaml",
        "base": "dc_layered_v1",
        **extra,
    }


def test_entry_seeds_unknown_idea_then_applies_lifecycle(tmp_path: Path) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    # The seed's own status/decision fields are ignored: it enters at proposed.
    seed = _seed("new", status="keep", experiment_id="old", reason="stale")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("new", "queued", "2026-01-02T00:00:00+00:00", entry=seed),
        _row("new", "running", "2026-01-02T00:00:01+00:00", entry=seed),
        _row("new", "keep", "2026-01-02T00:00:02+00:00", entry=seed),
    )
    result = sync_register(ups, reg)
    assert result.seeded == ["new"]
    assert result.applied == ["new", "new", "new"]
    assert result.rejected == []
    text = reg.read_text(encoding="utf-8")
    assert text.startswith(HEADER)
    ideas = load_idea_register(reg).ideas
    assert [i.idea_id for i in ideas] == ["a", "new"]
    new = ideas[1]
    assert new.status == "keep"
    assert new.experiment_id == "e1"
    assert new.reason is None
    assert new.hypothesis == "seeded h"
    assert new.gap_ids == ["g1"]
    assert new.base == "dc_layered_v1"
    # Replay: the idea now exists, nothing is seeded or re-applied.
    again = sync_register(ups, reg)
    assert again.seeded == []
    assert again.applied == []
    assert reg.read_text(encoding="utf-8") == text


def test_seed_with_illegal_first_transition_is_rejected_not_written(
    tmp_path: Path,
) -> None:
    reg = _register(tmp_path / "r.yaml", a="running")
    before = reg.read_text(encoding="utf-8")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("new", "keep", "2026-01-02T00:00:00+00:00", entry=_seed("new")),
    )
    result = sync_register(ups, reg, dry_run=True)
    assert result.seeded == ["new"]
    assert result.applied == []
    assert len(result.rejected) == 1
    assert reg.read_text(encoding="utf-8") == before


def test_entry_idea_id_mismatch_is_malformed(tmp_path: Path) -> None:
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("new", "queued", "2026-01-02T00:00:00+00:00", entry=_seed("other")),
    )
    updates, errors = read_updates(ups)
    assert updates == []
    assert len(errors) == 1
    assert "entry.idea_id 'other' != idea_id 'new'" in errors[0]


def _sync_args(reg: Path, ups: Path, **extra: Any) -> SimpleNamespace:
    return SimpleNamespace(
        loop_command="ideas",
        ideas_command="sync",
        register=reg,
        updates=ups,
        dry_run=False,
        **extra,
    )


def test_cli_sync_pull_mirrors_lab_status_first(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.data.remote import Remote
    from fplt.loop import runner
    from fplt.store import pull_experiments

    reg = _register(tmp_path / "r.yaml", a="running")
    ups = tmp_path / "u.jsonl"
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    calls: list[tuple[Path, Remote]] = []

    def fake_pull(data_dir: Path, remote: Remote) -> Path:
        # The pull lands the lab file before sync reads it.
        calls.append((data_dir, remote))
        _jsonl(
            ups,
            _row("new", "queued", "2026-01-02T00:00:00+00:00", entry=_seed("new")),
        )
        return data_dir

    monkeypatch.setattr(pull_experiments, "require_lab_remote", lambda: lab)
    monkeypatch.setattr(runner, "pull_status", fake_pull)
    _loop(_sync_args(reg, ups, pull=True))
    assert len(calls) == 1
    assert calls[0][1] is lab
    out = capsys.readouterr().out
    assert "applied=1 already_applied=0 rejected=0 seeded=1" in out
    assert load_idea_register(reg).ideas[1].status == "queued"


def test_cli_sync_pull_remote_error_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.data.remote import RemoteError
    from fplt.store import pull_experiments

    def no_remote() -> None:
        raise RemoteError("FPLT_LAB_BUCKET is not set")

    monkeypatch.setattr(pull_experiments, "require_lab_remote", no_remote)
    reg = _register(tmp_path / "r.yaml", a="running")
    with pytest.raises(SystemExit) as exited:
        _loop(_sync_args(reg, tmp_path / "u.jsonl", pull=True))
    assert exited.value.code == 1
    assert "FPLT_LAB_BUCKET is not set" in capsys.readouterr().err


def test_rerun_verdict_supersedes_and_old_rows_replay_as_history(
    tmp_path: Path,
) -> None:
    """Regression: an EvalSpec re-run publishes only its verdict row.

    anchored_shape_ab ran twice (the first holdout verdict was voided by a
    framework fix); the re-run's inconclusive -> inconclusive was rejected, so
    the register kept citing the voided experiment.
    """
    reg = _register(tmp_path / "r.yaml", a="running", b="running")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("a", "inconclusive", "2026-01-01T00:00:00+00:00", exp="e1"),
        _row("a", "inconclusive", "2026-01-02T00:00:00+00:00", exp="e2", reason="r2"),
        _row("b", "inconclusive", "2026-01-01T00:00:00+00:00", exp="e1"),
        _row("b", "keep", "2026-01-03T00:00:00+00:00", exp="e3"),
    )
    result = sync_register(ups, reg)
    assert result.rejected == []
    assert result.applied == ["a", "b", "a", "b"]
    ideas = {e.idea_id: e for e in load_idea_register(reg).ideas}
    assert (ideas["a"].status, ideas["a"].experiment_id) == ("inconclusive", "e2")
    assert ideas["a"].reason == "r2"
    assert (ideas["b"].status, ideas["b"].experiment_id) == ("keep", "e3")
    # Full replay: the superseded run's rows are history, not conflicts.
    again = sync_register(ups, reg)
    assert (again.applied, again.rejected) == ([], [])
    assert sorted(again.skipped) == ["a", "a", "b", "b"]


def test_decided_experiment_lifecycle_rows_replay_as_skipped(tmp_path: Path) -> None:
    """queued/running rows of an already-decided run are skipped, not rejected."""
    reg = _register(tmp_path / "r.yaml", a="proposed")
    ups = _jsonl(
        tmp_path / "u.jsonl",
        _row("a", "queued", "2026-01-01T00:00:00+00:00"),
        _row("a", "running", "2026-01-01T00:00:01+00:00"),
        _row("a", "keep", "2026-01-01T00:00:02+00:00"),
    )
    assert sync_register(ups, reg).applied == ["a", "a", "a"]
    again = sync_register(ups, reg)
    assert (again.applied, again.skipped, again.rejected) == ([], ["a"] * 3, [])
