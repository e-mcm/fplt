"""Impossible proposals fail before submit: power (E1 / E2 / E4), inert arms."""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
from typing import Any

import pytest
import yaml

from fplt.backtest.decision_engine import DecisionSpec, PrimaryMetric
from fplt.backtest.power_gate import UnderpoweredExperimentError
from fplt.loop import proposal_run
from fplt.loop.proposal_submit import decision_from_gates
from fplt.loop.validate import ProposalValidationError, ValidationIssue
from fplt.models.pipeline_patch import ResolvedArm, apply_patch
from fplt.models.pipeline_spec import (
    PipelineSpec,
    behaviour_pipeline_hash,
    live_pipeline_defaults,
    pipeline_hash,
)
from fplt.models.spec import load_model_specs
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
        raise AssertionError("must not submit")

    # Arms resolve first (config only) so an inert arm fails before power.
    monkeypatch.setattr(
        proposal_run,
        "resolve_proposal_arms",
        lambda *_a, **_kw: _live_arms(),
    )
    monkeypatch.setattr(proposal_run, "submit_proposal", no_submit)
    with pytest.raises(UnderpoweredExperimentError):
        proposal_run.run_proposal_experiment(tmp_path, "p1")


def test_require_proposal_power_requires_an_estimate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E2: at run time no estimate is a refusal, not a skipped check."""
    seen: dict[str, Any] = {}

    def check(proposal: ProposalSpec, **kw: Any) -> tuple[list[ValidationIssue], str]:
        seen.update(kw)
        return [], "note"

    monkeypatch.setattr(proposal_run, "proposal_power_check", check)
    proposal_run.require_proposal_power(_proposal(), "p1", tmp_path)
    assert seen["require_estimate"] is True


def _base_pipeline() -> PipelineSpec:
    return live_pipeline_defaults(
        model="dc_layered_v4", mc_backend="python", name="production"
    )


_BLEND = "model.components.minutes.params.logistic_blend"


def _live_arms() -> tuple[ResolvedArm, list[ResolvedArm]]:
    base = _base_pipeline()
    control = ResolvedArm(
        patch={}, pipeline=base, pipeline_hash=pipeline_hash(base), label="control"
    )
    return control, [apply_patch(base, {_BLEND: 0.8})]


def test_require_live_arms_refuses_an_arm_equal_to_the_base() -> None:
    base = _base_pipeline()
    control, [live] = _live_arms()
    proposal_run.require_live_arms("p1", control, [live])
    same = dataclasses.replace(live, pipeline=base, label="blend=0.5")
    # Declarations alone never change predictions (owner decision 2026-12-07).
    sources = "model.components.score.data_sources.match_odds.predict_coverage"
    declared = apply_patch(base, {sources: 0.95})
    assert declared.pipeline_hash != control.pipeline_hash
    with pytest.raises(ProposalValidationError) as excinfo:
        proposal_run.require_live_arms("p1", control, [live, same, declared])
    message = str(excinfo.value)
    assert "proposal 'p1' is inert before compute" in message
    assert f"['blend=0.5', {declared.label!r}]" in message
    assert f"behaviour_pipeline_hash {behaviour_pipeline_hash(base)[:12]}" in message


def _noop_proposal(tmp_path: Path) -> Path:
    minutes = load_model_specs()["dc_layered_v4"].components["minutes"]
    payload = {
        "hypothesis": "A no-op blend patch.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": "dc_layered_v4",
        "intervention": {
            "patch": {
                "model.components.minutes.params.logistic_blend": minutes.params[
                    "logistic_blend"
                ]
            }
        },
        "measures": [{"stage": "component:minutes", "metrics": ["brier_60"]}],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {"stage": "season", "metric": "season_points"},
        },
        "est_cost_minutes": 5,
        "windows": {"primary": "2024-25:1-2"},
    }
    path = tmp_path / "noop.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_validate_proposal_ref_refuses_a_noop_arm(tmp_path: Path) -> None:
    path = _noop_proposal(tmp_path)
    with pytest.raises(ProposalValidationError, match="inert before compute"):
        proposal_run.validate_proposal_ref(
            str(path), base_loader=lambda _: _base_pipeline()
        )


def test_run_proposal_experiment_refuses_a_noop_arm_before_power(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_call(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("inert arms must fail before power or submit")

    monkeypatch.setattr(proposal_run, "require_proposal_power", no_call)
    monkeypatch.setattr(proposal_run, "submit_proposal", no_call)
    path = _noop_proposal(tmp_path)
    with pytest.raises(ProposalValidationError):
        proposal_run.run_proposal_experiment(
            tmp_path, str(path), base_loader=lambda _: _base_pipeline()
        )
