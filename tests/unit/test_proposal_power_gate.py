"""Proposals the primary window cannot resolve fail before submit (E1 / E4)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest

from fplt.backtest.decision_engine import DecisionSpec, PrimaryMetric
from fplt.backtest.power_gate import UnderpoweredExperimentError
from fplt.loop import proposal_run
from fplt.loop.proposal_submit import decision_from_gates
from fplt.loop.validate import ValidationIssue
from fplt.schemas.loop_ideas import ProposalGates, ProposalSpec


def _gates(**extra: Any) -> ProposalGates:
    return ProposalGates.model_validate(
        {"primary": {"stage": "prediction", "metric": "rmse"}, **extra}
    )


def _proposal(**gate_extra: Any) -> ProposalSpec:
    # Only ``gates`` is read on these paths; the power check itself is stubbed.
    return ProposalSpec.model_construct(gates=_gates(**gate_extra))


def _issues(*messages: str):  # noqa: ANN202 - test helper
    def check(*_a: Any, **_kw: Any) -> tuple[list[ValidationIssue], str]:
        return [ValidationIssue(rule="power", message=m) for m in messages], "note"

    return check


def test_unset_override_is_omitted_from_dumps() -> None:
    assert "allow_underpowered" not in _gates().model_dump(mode="json")
    decision = decision_from_gates(_gates())
    assert decision.allow_underpowered is None
    assert "allow_underpowered" not in decision.model_dump(mode="json")


def test_override_flows_from_gates_into_the_frozen_decision() -> None:
    gates = _gates(allow_underpowered="exploratory")
    assert gates.model_dump(mode="json")["allow_underpowered"] == "exploratory"
    decision = decision_from_gates(gates)
    assert decision.allow_underpowered == "exploratory"
    dumped = decision.model_dump(mode="json")
    assert dumped["allow_underpowered"] == "exploratory"
    assert DecisionSpec.model_validate(dumped).allow_underpowered == "exploratory"


def test_override_needs_a_reason() -> None:
    with pytest.raises(ValueError, match="at least 1 character"):
        _gates(allow_underpowered="")
    with pytest.raises(ValueError, match="at least 1 character"):
        DecisionSpec(
            type="superiority",
            primary=PrimaryMetric(stage="prediction", metric="rmse"),
            allow_underpowered="",
        )


def test_require_proposal_power_raises_without_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        proposal_run, "proposal_power_check", _issues("gates.margin: too tight")
    )
    with pytest.raises(UnderpoweredExperimentError) as excinfo:
        proposal_run.require_proposal_power(_proposal(), "p1", tmp_path)
    assert "proposal 'p1' cannot pass on its primary window" in str(excinfo.value)
    assert "gates.margin: too tight" in str(excinfo.value)


def test_require_proposal_power_logs_accepted_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(proposal_run, "proposal_power_check", _issues("small"))
    with caplog.at_level(logging.WARNING, logger="fplt.loop.proposal_run"):
        proposal_run.require_proposal_power(
            _proposal(allow_underpowered="one season"), "p1", tmp_path
        )
    assert "allow_underpowered: one season" in caplog.text
    assert "capped at inconclusive" in caplog.text


def test_require_proposal_power_passes_resolvable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def check(proposal: ProposalSpec, **kw: Any) -> tuple[list[ValidationIssue], str]:
        seen.update(kw)
        return [], "note"

    monkeypatch.setattr(proposal_run, "proposal_power_check", check)
    proposal_run.require_proposal_power(_proposal(), "p1", tmp_path)
    assert seen["data_dir"] == tmp_path


def test_run_proposal_experiment_refuses_before_submitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        proposal_run, "resolve_proposal_path", lambda *_a, **_k: tmp_path / "p1.yaml"
    )
    monkeypatch.setattr(proposal_run, "load_proposal_spec", lambda _p: _proposal())
    monkeypatch.setattr(proposal_run, "component_slot", lambda _p: "minutes")
    monkeypatch.setattr(proposal_run, "proposal_power_check", _issues("small"))

    def no_submit(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("must not resolve arms or submit")

    monkeypatch.setattr(proposal_run, "resolve_proposal_arms", no_submit)
    monkeypatch.setattr(proposal_run, "submit_proposal", no_submit)
    with pytest.raises(UnderpoweredExperimentError):
        proposal_run.run_proposal_experiment(tmp_path, "p1")
