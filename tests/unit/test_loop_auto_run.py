"""Auto-dispatch of merged proposals within the weekly budget (B4 step 3)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pytest
import yaml

from fplt.data.remote import Remote
from fplt.loop import auto_run as auto_run_mod
from fplt.loop.auto_run import (
    AutoRunDecision,
    format_decision,
    plan_auto_runs,
    pull_budget_ledger,
)
from fplt.loop.auto_run_cli import run_auto_run_cli
from fplt.loop.config import LoopConfig
from fplt.loop.runner import iso_week_key
from fplt.loop.validate import ValidationIssue, ValidationResult
from fplt.schemas.loop_budget import BudgetLedger, BudgetRun
from tests.unit.test_loop_validate import _payload

_NOW = datetime(2026, 12, 2, 12, 0, tzinfo=UTC)


def _proposal(folder: Path, slug: str, cost: float = 30) -> Path:
    path = folder / f"2026-27-gw14-{slug}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(_payload(est_cost_minutes=cost), sort_keys=False),
        encoding="utf-8",
    )
    return path


def _ledger(minutes: float) -> BudgetLedger:
    run = BudgetRun(experiment_id="e1", spec="s", minutes=minutes, finished_at=_NOW)
    return BudgetLedger(weeks={iso_week_key(_NOW): [run]})


def _ok(_spec: Path) -> ValidationResult:
    return ValidationResult(ok=True, issues=())


def _on(**over: Any) -> LoopConfig:
    return LoopConfig(auto_run=True, budget_gha_minutes_per_week=100, **over)


def test_auto_run_off_dispatches_nothing(tmp_path: Path) -> None:
    """Default config: every merged proposal waits for a manual run."""
    spec = _proposal(tmp_path, "a")
    assert LoopConfig().auto_run is False
    decisions = plan_auto_runs(
        [spec], config=LoopConfig(), ledger=BudgetLedger(), now=_NOW, validator=_ok
    )
    assert decisions == [
        AutoRunDecision(spec, False, "auto_run is off (configs/loop.yaml)")
    ]


def test_budget_is_spent_in_order(tmp_path: Path) -> None:
    """60 of 100 minutes spent: a 30-minute proposal fits, the next does not."""
    first = _proposal(tmp_path, "a", cost=30)
    second = _proposal(tmp_path, "b", cost=30)
    decisions = plan_auto_runs(
        [second, first], config=_on(), ledger=_ledger(60), now=_NOW, validator=_ok
    )
    assert [(d.spec, d.dispatch) for d in decisions] == [
        (first, True),
        (second, False),
    ]
    assert decisions[0].reason == "within budget (10 min left after)"
    assert decisions[1].reason == "over weekly budget (est 30 min > 10 min left)"
    assert decisions[1].est_cost_minutes == 30


def test_last_week_runs_do_not_count(tmp_path: Path) -> None:
    spec = _proposal(tmp_path, "a", cost=90)
    later = datetime(2026, 12, 9, 12, 0, tzinfo=UTC)
    [decision] = plan_auto_runs(
        [spec], config=_on(), ledger=_ledger(60), now=later, validator=_ok
    )
    assert decision.dispatch is True


def test_skips_non_proposals_unloadable_and_invalid(tmp_path: Path) -> None:
    template = tmp_path / "_template.yaml"
    template.write_text("x: 1\n", encoding="utf-8")
    broken = tmp_path / "2026-27-gw14-broken.yaml"
    broken.write_text("hypothesis: [unclosed\n", encoding="utf-8")
    invalid = _proposal(tmp_path, "invalid")

    def validator(spec: Path) -> ValidationResult:
        issues = (
            ValidationIssue(rule="inert", message="x"),
            ValidationIssue(rule="budget", message="y"),
        )
        return ValidationResult(ok=False, issues=issues)

    decisions = plan_auto_runs(
        [template, broken, invalid],
        config=_on(),
        ledger=BudgetLedger(),
        now=_NOW,
        validator=validator,
    )
    by_spec = {d.spec: d for d in decisions}
    assert by_spec[template].reason == "not a <season>-gw<N> proposal"
    assert by_spec[broken].reason.startswith("cannot load:")
    assert by_spec[invalid].reason == "validate failed (budget, inert)"
    assert not any(d.dispatch for d in decisions)


def test_default_validator_runs_real_validation(tmp_path: Path) -> None:
    """Without a stub the real rules run (brief rule off, as in CI)."""
    spec = _proposal(tmp_path, "real")
    [decision] = plan_auto_runs([spec], config=_on(), ledger=BudgetLedger(), now=_NOW)
    assert decision.dispatch is True, decision.reason


def test_format_decision() -> None:
    spec = Path("configs/experiments/proposals/2026-27-gw14-a.yaml")
    assert format_decision(AutoRunDecision(spec, True, "ok")) == (
        f"dispatch={spec.as_posix()} reason=ok"
    )
    assert format_decision(AutoRunDecision(spec, False, "no")).startswith("skip=")


def _lab(kind: Literal["data", "lab"] = "lab") -> Remote:
    return Remote(target="fplt:fplt-lab", kind=kind, env={})


def test_pull_budget_ledger_reads_lab_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pulled: list[tuple[str, Path]] = []

    def fake_pull(remote: Remote, prefix: str, dest: Path) -> list[Path]:
        pulled.append((prefix, dest))
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "budget.json").write_text(_ledger(25).model_dump_json())
        return [dest / "budget.json"]

    monkeypatch.setattr(auto_run_mod, "lsf", lambda *_a, **_k: ["budget.json"])
    monkeypatch.setattr(auto_run_mod, "pull", fake_pull)
    ledger = pull_budget_ledger(tmp_path, _lab())
    assert pulled == [("status/experiments", tmp_path / "status" / "experiments")]
    assert ledger == _ledger(25)
    monkeypatch.setattr(auto_run_mod, "lsf", lambda *_a, **_k: [])
    assert pull_budget_ledger(tmp_path / "empty", _lab()) == BudgetLedger()
    with pytest.raises(ValueError, match="lab bucket"):
        pull_budget_ledger(tmp_path, _lab("data"))


def _args(tmp_path: Path, *specs: Path, **over: Any) -> SimpleNamespace:
    config = tmp_path / "loop.yaml"
    if not config.exists():
        config.write_text(
            "auto_run: true\nbudget_gha_minutes_per_week: 100\n", encoding="utf-8"
        )
    base: dict[str, Any] = {
        "specs": list(specs),
        "budget": None,
        "config": config,
        "data_dir": tmp_path / "data",
    }
    base.update(over)
    return SimpleNamespace(**base)


def test_cli_off_reads_nothing_from_r2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    off = tmp_path / "off.yaml"
    off.write_text("auto_run: false\n", encoding="utf-8")
    spec = _proposal(tmp_path, "a")
    run_auto_run_cli(_args(tmp_path, spec, config=off))
    out = capsys.readouterr().out
    assert "auto_run=false" in out
    assert f"skip={spec.as_posix()} reason=auto_run is off" in out


class _FrozenDatetime(datetime):
    """``datetime`` whose ``now`` is ``_NOW``, so the CLI reads the ledger's week."""

    @classmethod
    def now(cls, tz: Any = None) -> datetime:
        return _NOW if tz is None else _NOW.astimezone(tz)


def test_cli_on_with_local_budget_and_no_specs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The ledger sits in _NOW's ISO week; pin the CLI clock to it (the test
    # failed once the wall clock left that week, 2026-12-07).
    monkeypatch.setattr("fplt.loop.auto_run_cli.datetime", _FrozenDatetime)
    budget = tmp_path / "budget.json"
    budget.write_text(_ledger(80).model_dump_json(), encoding="utf-8")
    spec = _proposal(tmp_path, "a", cost=30)
    run_auto_run_cli(_args(tmp_path, spec, budget=budget))
    assert "skip=" in capsys.readouterr().out  # 20 of 100 minutes left
    run_auto_run_cli(_args(tmp_path, budget=budget))
    assert "no proposals added" in capsys.readouterr().out


def test_cli_on_pulls_lab_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_pull(data_dir: Path, lab: Remote) -> BudgetLedger:
        seen["data_dir"] = data_dir
        return BudgetLedger()

    monkeypatch.setattr("fplt.loop.auto_run_cli.pull_budget_ledger", fake_pull)
    monkeypatch.setattr(
        "fplt.store.pull_experiments.require_lab_remote", lambda: _lab()
    )
    monkeypatch.setattr(
        "fplt.loop.auto_run.validate_proposal_path",
        lambda *_a, **_k: ValidationResult(ok=True, issues=()),
    )
    spec = _proposal(tmp_path, "a", cost=30)
    run_auto_run_cli(_args(tmp_path, spec))
    assert seen["data_dir"] == tmp_path / "data"
    assert f"dispatch={spec.as_posix()}" in capsys.readouterr().out


def test_cli_budget_unreadable_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """No lab credentials (FPLT_* stripped in tests): exit 1, not a traceback."""
    spec = _proposal(tmp_path, "a")
    with pytest.raises(SystemExit) as exited:
        run_auto_run_cli(_args(tmp_path, spec))
    assert exited.value.code == 1
    assert "cannot read the budget" in capsys.readouterr().err
