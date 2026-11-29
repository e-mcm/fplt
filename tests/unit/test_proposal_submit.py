"""Proposal-flavour experiments: submit_proposal, decision freeze (#502, #493)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fplt.backtest.decision_engine import load_frozen_decision
from fplt.loop.proposal_submit import (
    decision_from_gates,
    proposal_hash,
    resolve_proposal_arms,
    submit_proposal,
)
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.loop_ideas import ProposalGates, ProposalSpec
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest, ExperimentWindow
from fplt.store.experiments import (
    find_experiment_by_proposal_hash,
    load_experiment_manifest,
)

_BLEND = "model.components.minutes.params.logistic_blend"
_WHEN = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _base():
    return live_pipeline_defaults(
        model="dc_layered_v4", mc_backend="python", name="production"
    )


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Stronger logistic blend improves minutes Brier.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": "production",
        "intervention": {"patch": {_BLEND: 0.8}},
        "measures": [
            {"stage": "component:minutes", "metrics": ["brier_played", "brier_60"]},
            {"stage": "season", "metrics": ["season_points"]},
        ],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {
                "stage": "season",
                "metric": "season_points",
                "window": "holdout",
            },
            "gates": [
                {
                    "stage": "component:minutes",
                    "metric": "brier_played",
                    "rule": "diff <= 0",
                }
            ],
        },
        "est_cost_minutes": 30,
        "windows": {"primary": "2023-24", "confirm": "2024-25:1-20"},
    }
    payload.update(overrides)
    return payload


def _proposal(**overrides: Any) -> ProposalSpec:
    return ProposalSpec.model_validate(_payload(**overrides))


def _submit(tmp_path: Path, proposal: ProposalSpec | Path, **kwargs: Any):
    return submit_proposal(
        tmp_path,
        proposal,
        base_loader=lambda _: _base(),
        code_sha="abc123",
        lockfile_hash="lock456",
        host="test-host",
        submitted_at=_WHEN,
        holdout_season="2025-26",
        **kwargs,
    )


def test_decision_from_gates_carries_type_primary_and_gates() -> None:
    decision = decision_from_gates(_proposal().gates)
    assert decision.type == "superiority"
    assert decision.primary is not None
    assert (decision.primary.stage, decision.primary.metric) == (
        "season",
        "season_points",
    )
    assert decision.primary.window == "holdout"
    assert [(g.stage, g.metric, g.rule) for g in decision.gates] == [
        ("component:minutes", "brier_played", "diff <= 0")
    ]
    assert decision.alpha == 0.05


def test_decision_from_gates_none_type_needs_no_primary() -> None:
    gates = ProposalGates.model_validate(
        {
            "type": "none",
            "gates": [{"stage": "components", "metric": "brier_played"}],
        }
    )
    decision = decision_from_gates(gates)
    assert decision.type == "none"
    assert decision.primary is None


def test_decision_from_gates_rejects_superiority_without_primary() -> None:
    """Regression: ProposalGates accepted gates-only superiority, DecisionSpec
    does not, so such a proposal validated fine and then failed at submit."""
    gates = ProposalGates.model_validate(
        {
            "type": "superiority",
            "gates": [{"stage": "components", "metric": "brier_played"}],
        }
    )
    with pytest.raises(ValueError, match="primary"):
        decision_from_gates(gates)


def test_decision_from_gates_rejects_non_inferiority_without_margin() -> None:
    gates = ProposalGates.model_validate(
        {
            "type": "non_inferiority",
            "primary": {"stage": "season", "metric": "season_points"},
        }
    )
    with pytest.raises(ValueError, match="margin"):
        decision_from_gates(gates)


def test_resolve_arms_patch_gives_control_plus_one_treatment() -> None:
    control, treatments = resolve_proposal_arms(
        _proposal(), base_loader=lambda _: _base()
    )
    assert control.label == "control"
    assert control.patch == {}
    assert len(treatments) == 1
    assert treatments[0].pipeline_hash != control.pipeline_hash
    assert treatments[0].patch == {_BLEND: 0.8}


def test_resolve_arms_sweep_expands_grid() -> None:
    proposal = _proposal(intervention={"sweep": {_BLEND: [0.7, 0.8, 0.9]}})
    _, treatments = resolve_proposal_arms(proposal, base_loader=lambda _: _base())
    assert len(treatments) == 3
    assert len({t.pipeline_hash for t in treatments}) == 3


def test_submit_freezes_arms_windows_decision_and_hash(tmp_path: Path) -> None:
    proposal = _proposal()
    manifest = _submit(tmp_path, proposal, spec_name="2025-26-gw13-blend")

    assert manifest.flavour == "proposal"
    assert manifest.proposal_spec == "2025-26-gw13-blend"
    assert manifest.proposal_hash == proposal_hash(proposal)
    assert manifest.question == proposal.hypothesis
    assert [(a.arm, a.role) for a in manifest.arms][0] == ("control", "control")
    assert [a.role for a in manifest.arms[1:]] == ["treatment"]
    assert [(w.role, w.seasons, w.from_gw, w.to_gw) for w in manifest.windows] == [
        ("primary", ["2023-24"], 1, 38),
        ("confirm", ["2024-25"], 1, 20),
        ("holdout", ["2025-26"], 1, 38),
    ]
    assert manifest.metrics == ["brier_60", "brier_played", "season_points"]
    assert manifest.code_sha == "abc123"
    assert manifest.host == "test-host"
    # The pre-registered decision parses back through the engine's loader.
    assert load_frozen_decision(manifest.gates) == decision_from_gates(proposal.gates)
    assert load_experiment_manifest(tmp_path, manifest.experiment_id) == manifest


def test_submit_without_confirm_window_has_no_confirm_role(tmp_path: Path) -> None:
    proposal = _proposal(windows={"primary": "2023-24"})
    manifest = _submit(tmp_path, proposal, spec_name="p")
    assert [w.role for w in manifest.windows] == ["primary", "holdout"]


def test_resubmitting_identical_proposal_resumes_same_experiment(
    tmp_path: Path,
) -> None:
    first = _submit(tmp_path, _proposal(), spec_name="p")
    second = _submit(tmp_path, _proposal(), spec_name="p")
    assert second.experiment_id == first.experiment_id
    assert (
        find_experiment_by_proposal_hash(tmp_path, proposal_hash(_proposal()))
        == first.experiment_id
    )


def test_changed_proposal_mints_new_experiment(tmp_path: Path) -> None:
    first = _submit(tmp_path, _proposal(), spec_name="p")
    other = _submit(
        tmp_path,
        _proposal(intervention={"patch": {_BLEND: 0.9}}),
        spec_name="p",
    )
    assert other.experiment_id != first.experiment_id
    assert other.proposal_hash != first.proposal_hash


def test_submit_from_path_uses_file_stem(tmp_path: Path) -> None:
    path = tmp_path / "specs" / "2025-26-gw13-blend.yaml"
    path.parent.mkdir()
    path.write_text(yaml.safe_dump(_payload(), sort_keys=False), encoding="utf-8")
    manifest = _submit(tmp_path / "data", path)
    assert manifest.proposal_spec == "2025-26-gw13-blend"


def test_submit_in_memory_proposal_requires_spec_name(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="spec_name"):
        _submit(tmp_path, _proposal())


def test_find_by_proposal_hash_misses(tmp_path: Path) -> None:
    assert find_experiment_by_proposal_hash(tmp_path, "") is None
    assert find_experiment_by_proposal_hash(tmp_path, "deadbeef") is None


def _manifest_kwargs(**overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "experiment_id": "exp_20261129T120000Z_abcdef",
        "flavour": "proposal",
        "question": "q",
        "arms": [
            ExperimentArm(arm="control", role="control", spec_hash="h", spec_label="c")
        ],
        "windows": [
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=38)
        ],
        "horizon": 1,
        "code_sha": "c",
        "lockfile_hash": "l",
        "submitted_by": "t",
        "host": "h",
        "submitted_at": _WHEN,
        "proposal_spec": "p",
        "proposal_hash": "x",
        "gates": {"decision": {"type": "none"}},
    }
    kwargs.update(overrides)
    return kwargs


def test_manifest_proposal_requires_spec_and_hash() -> None:
    ExperimentManifest(**_manifest_kwargs())
    with pytest.raises(ValidationError, match="proposal_spec and proposal_hash"):
        ExperimentManifest(**_manifest_kwargs(proposal_hash=None))


def test_manifest_proposal_requires_frozen_decision() -> None:
    with pytest.raises(ValidationError, match="gates\\['decision'\\]"):
        ExperimentManifest(**_manifest_kwargs(gates={}))


def test_manifest_non_proposal_flavour_rejects_proposal_fields() -> None:
    with pytest.raises(ValidationError, match="require flavour=proposal"):
        ExperimentManifest(**_manifest_kwargs(flavour="comparison"))


def test_resolve_arms_uses_default_base_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ``base_loader`` the proposal's ``base`` goes to load_base_pipeline."""
    import fplt.backtest.component_experiment as harness

    seen: list[tuple[str, object]] = []

    def fake_loader(base: str, *, specs: object = None):
        seen.append((base, specs))
        return _base()

    monkeypatch.setattr(harness, "load_base_pipeline", fake_loader)
    control, treatments = resolve_proposal_arms(_proposal())
    assert seen == [("production", None)]
    assert control.label == "control"
    assert len(treatments) == 1


def test_submit_defaults_code_sha_and_lockfile_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import fplt.backtest.produce_ledger as ledger
    import fplt.loop.proposal_submit as module

    monkeypatch.setattr(module, "git_sha", lambda: "gitsha-from-head")
    monkeypatch.setattr(ledger, "uv_lock_sha256", lambda: "lock-from-uv")
    manifest = submit_proposal(
        tmp_path,
        _proposal(),
        spec_name="p",
        base_loader=lambda _: _base(),
        host="h",
        submitted_at=_WHEN,
        holdout_season="2025-26",
    )
    assert manifest.code_sha == "gitsha-from-head"
    assert manifest.lockfile_hash == "lock-from-uv"


def test_find_by_proposal_hash_skips_unreadable_manifests(tmp_path: Path) -> None:
    good = _submit(tmp_path, _proposal(), spec_name="p")
    broken = tmp_path / "experiments" / "exp=broken"
    broken.mkdir(parents=True)
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    assert (
        find_experiment_by_proposal_hash(tmp_path, proposal_hash(_proposal()))
        == good.experiment_id
    )
