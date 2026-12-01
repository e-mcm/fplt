"""Loop #447: experiment runner library (lab push, budget ledger, register, ntfy)."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from fplt.data.remote import Remote
from fplt.loop import runner
from fplt.loop.ideas import load_idea_register
from fplt.loop.ideas_sync import sync_register
from fplt.schemas.loop_budget import BudgetLedger, BudgetRun
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentManifest,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.store.experiments import experiment_dir, write_experiment_manifest

_TS = datetime(2026, 11, 29, 12, 0, 0, tzinfo=UTC)  # ISO week 2026-W48


def _manifest(run_id: str | None = None) -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id="exp_1",
        flavour="comparison",
        question="Does blend beat control?",
        arms=[
            ExperimentArm(
                arm="control",
                role="control",
                spec_hash="a" * 64,
                spec_label="control",
                run_id=run_id,
            ),
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=2)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
    )


def _register(
    tmp_path: Path, spec: str = "2026-27-gw13-blend", status: str = "running"
) -> Path:
    path = tmp_path / "register.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "ideas": [
                    {
                        "idea_id": "idea-1",
                        "hypothesis": "h",
                        "spec": f"configs/experiments/proposals/{spec}.yaml",
                        "status": status,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


class _FakeBucket:
    """Local-dir stand-in for ``fplt-lab``: records every write key."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.writes: list[str] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def push(remote: Remote, src: Path, prefix: str) -> None:
            self.writes.append(prefix)
            shutil.copytree(src, self.root / prefix, dirs_exist_ok=True)

        def push_replace(remote: Remote, src: Path, key: str) -> None:
            self.writes.append(key)
            (self.root / key).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, self.root / key)

        def lsf(remote: Remote, prefix: str, **_: Any) -> list[str]:
            base = self.root / prefix
            return [p.name for p in base.glob("*")] if base.is_dir() else []

        def pull(remote: Remote, prefix: str, dest: Path) -> list[Path]:
            shutil.copytree(self.root / prefix, dest, dirs_exist_ok=True)
            return []

        monkeypatch.setattr(runner, "push", push)
        monkeypatch.setattr(runner, "push_replace", push_replace)
        monkeypatch.setattr(runner, "lsf", lsf)
        monkeypatch.setattr(runner, "pull", pull)


def _lab() -> Remote:
    return Remote(target="fplt:fplt-lab", kind="lab", env={})


def _seed_experiment(data: Path, *, overall: str | None, run_id: str | None) -> None:
    write_experiment_manifest(data, _manifest(run_id))
    if overall is not None:
        verdict = ExperimentVerdict(overall=overall, computed_at=_TS)
        (experiment_dir(data, "exp_1") / "results" / "verdict.json").write_text(
            verdict.model_dump_json(), encoding="utf-8"
        )
    if run_id is not None:
        run = data / "runs" / f"run={run_id}"
        run.mkdir(parents=True)
        (run / "_SUCCESS").write_text("", encoding="utf-8")


def test_iso_week_key_and_week_minutes() -> None:
    assert runner.iso_week_key(_TS) == "2026-W48"
    ledger = runner.record_run(
        BudgetLedger(),
        BudgetRun(experiment_id="a", spec="s", minutes=10.5, finished_at=_TS),
    )
    ledger = runner.record_run(
        ledger,
        BudgetRun(
            experiment_id="b",
            spec="s",
            minutes=4.5,
            finished_at=datetime(2026, 11, 24, tzinfo=UTC),
        ),
    )
    assert runner.week_minutes(ledger, _TS) == 15.0
    assert runner.week_minutes(ledger, datetime(2026, 12, 8, tzinfo=UTC)) == 0.0


def test_record_run_does_not_mutate_input() -> None:
    base = BudgetLedger()
    runner.record_run(
        base, BudgetRun(experiment_id="a", spec="s", minutes=1, finished_at=_TS)
    )
    assert base.weeks == {}


def test_load_budget_missing_and_roundtrip(tmp_path: Path) -> None:
    assert runner.load_budget(tmp_path / "none.json") == BudgetLedger()
    ledger = runner.record_run(
        BudgetLedger(),
        BudgetRun(experiment_id="a", spec="s", minutes=2, finished_at=_TS),
    )
    path = tmp_path / "b.json"
    path.write_text(ledger.model_dump_json(), encoding="utf-8")
    assert runner.load_budget(path) == ledger


@pytest.mark.parametrize(
    ("overall", "status"),
    [
        ("keep", "keep"),
        ("revert", "revert"),
        ("inconclusive", "inconclusive"),
        ("none", "inconclusive"),
        (None, "inconclusive"),
    ],
)
def test_verdict_status(overall: str | None, status: str) -> None:
    assert runner.verdict_status(overall) == status


def test_register_update_row_matches_by_stem_and_skips_unknown(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    reg = _register(tmp_path)
    row = runner.register_update_row(
        "2026-27-gw13-blend", "exp_1", "keep", _TS, register_path=reg
    )
    assert row == {
        "idea_id": "idea-1",
        "status": "keep",
        "experiment_id": "exp_1",
        "decided_at": _TS.isoformat(),
    }
    exact = runner.register_update_row(
        "configs/experiments/proposals/2026-27-gw13-blend.yaml",
        "exp_1",
        "revert",
        _TS,
        register_path=reg,
    )
    assert exact is not None
    assert exact["status"] == "revert"
    with caplog.at_level("WARNING"):
        assert (
            runner.register_update_row("other", "exp_1", "keep", _TS, register_path=reg)
            is None
        )
    assert "no idea-register entry" in caplog.text


def test_format_verdict_line() -> None:
    assert (
        runner.format_verdict_line("exp_1", "configs/x/blend.yaml", "keep")
        == "exp exp_1 (blend): KEEP"
    )
    assert runner.format_verdict_line("exp_1", "blend", None).endswith("NO VERDICT")


def test_read_verdict_absent(tmp_path: Path) -> None:
    write_experiment_manifest(tmp_path, _manifest())
    assert runner.read_verdict(tmp_path, "exp_1") is None


def test_publish_writes_only_lab_and_updates_ledgers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    bucket = _FakeBucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    _seed_experiment(data, overall="keep", run_id="r1")
    sent: list[Any] = []
    line = runner.publish_experiment(
        data,
        "exp_1",
        spec="2026-27-gw13-blend",
        minutes=12.0,
        lab=_lab(),
        ntfy_url="https://ntfy.example/topic",
        now=_TS,
        post=sent.append,
        register_path=_register(tmp_path),
        report_expire=None,
    )
    assert line == "exp exp_1 (2026-27-gw13-blend): KEEP"
    assert len(sent) == 1
    assert sent[0].data.decode().startswith(line)
    assert "ops-runbook.md" in sent[0].data.decode()
    assert bucket.writes == [
        "experiments/exp=exp_1",
        "runs/run=r1",
        runner.BUDGET_KEY,
        runner.REGISTER_UPDATES_KEY,
    ]
    budget = runner.load_budget(bucket.root / runner.BUDGET_KEY)
    assert runner.week_minutes(budget, _TS) == 12.0
    rows = [
        json.loads(x)
        for x in (bucket.root / runner.REGISTER_UPDATES_KEY).read_text().splitlines()
    ]
    assert rows[0]["idea_id"] == "idea-1"
    assert rows[0]["status"] == "keep"


def test_publish_appends_to_existing_ledgers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    bucket = _FakeBucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    (bucket.root / "status" / "experiments").mkdir(parents=True)
    prior = runner.record_run(
        BudgetLedger(),
        BudgetRun(experiment_id="old", spec="s", minutes=30, finished_at=_TS),
    )
    (bucket.root / runner.BUDGET_KEY).write_text(prior.model_dump_json())
    (bucket.root / runner.REGISTER_UPDATES_KEY).write_text('{"idea_id": "x"}\n')
    _seed_experiment(data, overall=None, run_id=None)
    runner.publish_experiment(
        data,
        "exp_1",
        spec="2026-27-gw13-blend",
        minutes=5.0,
        lab=_lab(),
        now=_TS,
        register_path=_register(tmp_path),
    )
    budget = runner.load_budget(bucket.root / runner.BUDGET_KEY)
    assert runner.week_minutes(budget, _TS) == 35.0
    lines = (bucket.root / runner.REGISTER_UPDATES_KEY).read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["status"] == "inconclusive"
    assert "runs/run=r1" not in bucket.writes


def test_publish_without_register_entry_skips_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    bucket = _FakeBucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    _seed_experiment(data, overall="revert", run_id=None)
    runner.publish_experiment(
        data,
        "exp_1",
        spec="unregistered",
        minutes=1.0,
        lab=_lab(),
        now=_TS,
        register_path=_register(tmp_path),
    )
    assert runner.REGISTER_UPDATES_KEY not in bucket.writes
    assert runner.BUDGET_KEY in bucket.writes


def test_publish_refuses_data_bucket(tmp_path: Path) -> None:
    data_remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(ValueError, match="lab bucket"):
        runner.publish_experiment(
            tmp_path, "exp_1", spec="s", minutes=1.0, lab=data_remote
        )


_VERDICT_ROW = {
    "idea_id": "idea-1",
    "status": "keep",
    "experiment_id": "exp_1",
    "decided_at": _TS.isoformat(),
}


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        ("proposed", ["queued", "running", "keep"]),
        ("queued", ["running", "keep"]),
        ("running", ["keep"]),
        ("keep", ["keep"]),
        ("rejected", ["keep"]),
    ],
)
def test_lifecycle_rows_emit_legal_ordered_sequence(
    current: str, expected: list[str]
) -> None:
    rows = runner.lifecycle_rows(_VERDICT_ROW, current)
    assert [r["status"] for r in rows] == expected
    stamps = [datetime.fromisoformat(r["decided_at"]) for r in rows]
    assert stamps == sorted(stamps)
    assert len(set(stamps)) == len(stamps)
    assert rows[-1] == _VERDICT_ROW
    assert {r["experiment_id"] for r in rows} == {"exp_1"}


def test_current_idea_status_prefers_updates_then_register(tmp_path: Path) -> None:
    reg = _register(tmp_path, status="proposed")
    jsonl = tmp_path / "u.jsonl"
    assert runner.current_idea_status("idea-1", jsonl, register_path=reg) == "proposed"
    assert runner.current_idea_status("nope", jsonl, register_path=reg) == "proposed"
    jsonl.write_text(
        "garbage\n"
        + json.dumps({**_VERDICT_ROW, "status": "queued"})
        + "\n"
        + json.dumps({**_VERDICT_ROW, "idea_id": "other", "status": "running"})
        + "\n",
        encoding="utf-8",
    )
    assert runner.current_idea_status("idea-1", jsonl, register_path=reg) == "queued"


@pytest.mark.parametrize("start", ["proposed", "queued", "running"])
def test_publish_emits_ordered_legal_rows_and_sync_applies_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: str
) -> None:
    data = tmp_path / "data"
    bucket = _FakeBucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    _seed_experiment(data, overall="keep", run_id=None)
    reg = _register(tmp_path, status=start)
    runner.publish_experiment(
        data,
        "exp_1",
        spec="2026-27-gw13-blend",
        minutes=1.0,
        lab=_lab(),
        now=_TS,
        register_path=reg,
    )
    updates = bucket.root / runner.REGISTER_UPDATES_KEY
    statuses = [json.loads(x)["status"] for x in updates.read_text().splitlines()]
    order = ["queued", "running", "keep"]
    assert statuses == order[order.index(start) + 1 if start != "proposed" else 0 :]
    result = sync_register(updates, reg)
    assert result.rejected == []
    assert result.applied == ["idea-1"] * len(statuses)
    assert load_idea_register(reg).ideas[0].status == "keep"


def test_publish_twice_does_not_re_emit_intermediate_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    bucket = _FakeBucket(tmp_path / "lab")
    bucket.install(monkeypatch)
    _seed_experiment(data, overall="keep", run_id=None)
    reg = _register(tmp_path, status="proposed")
    for _ in range(2):
        runner.publish_experiment(
            data,
            "exp_1",
            spec="2026-27-gw13-blend",
            minutes=1.0,
            lab=_lab(),
            now=_TS,
            register_path=reg,
        )
    updates = bucket.root / runner.REGISTER_UPDATES_KEY
    statuses = [json.loads(x)["status"] for x in updates.read_text().splitlines()]
    assert statuses == ["queued", "running", "keep", "keep"]
