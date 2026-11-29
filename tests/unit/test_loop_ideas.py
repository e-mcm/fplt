"""Loop 3: idea register, proposal schema, duplicate check (#443)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fplt.cli import _loop
from fplt.loop.ideas import (
    DuplicateIdeaError,
    IllegalStatusTransitionError,
    check_proposal,
    check_proposal_path,
    default_register_path,
    format_ideas_table,
    intervention_to_patches,
    list_ideas,
    load_idea_register,
    load_proposal_spec,
    resolve_proposal_hashes,
    transition_status,
)
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.loop_ideas import (
    STATUS_TRANSITIONS,
    IdeaEntry,
    IdeaRegister,
    InterventionSpec,
    ProposalSpec,
)


def _base_pipeline():
    return live_pipeline_defaults(
        model="dc_layered_v4",
        mc_backend="python",
        name="production",
    )


def _proposal_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Stronger logistic blend improves minutes Brier.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": "production",
        "intervention": {
            "patch": {
                "model.components.minutes.params.logistic_blend": 0.8,
            }
        },
        "measures": [
            {
                "stage": "component:minutes",
                "metrics": ["brier_played"],
            }
        ],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {
                "stage": "component:minutes",
                "metric": "brier_played",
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
        "rerun_reason": None,
    }
    payload.update(overrides)
    return payload


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_default_register_loads_empty() -> None:
    """Repo register.yaml is a valid empty IdeaRegister."""
    register = load_idea_register(default_register_path())
    assert register.schema_version == 1
    assert register.ideas == []


def test_template_proposal_validates() -> None:
    """Ship template is a valid ProposalSpec (comments stripped by YAML)."""
    root = Path(__file__).resolve().parents[2]
    spec = load_proposal_spec(
        root / "configs" / "experiments" / "proposals" / "_template.yaml"
    )
    assert "logistic_blend" in next(iter(spec.intervention.patch or {}))
    assert spec.est_cost_minutes >= 1
    assert spec.rerun_reason is None


def test_intervention_requires_exactly_one_form() -> None:
    """Intervention rejects empty / multi-form / empty patch."""
    with pytest.raises(ValidationError, match="exactly one"):
        InterventionSpec.model_validate({})
    with pytest.raises(ValidationError, match="exactly one"):
        InterventionSpec.model_validate(
            {
                "patch": {"planner.horizon": 5},
                "sweep": {"planner.horizon": [3, 5]},
            }
        )
    with pytest.raises(ValidationError, match="non-empty"):
        InterventionSpec.model_validate({"patch": {}})


def test_intervention_to_patches_swap_and_sweep() -> None:
    """Component swap and sweep expand to flat dotted patches."""
    swap = InterventionSpec.model_validate(
        {"component_swap": {"slot": "minutes", "to": "empirical_minutes_v2"}}
    )
    assert intervention_to_patches(swap) == [
        {"model.components.minutes": "empirical_minutes_v2"}
    ]
    sweep = InterventionSpec.model_validate(
        {"sweep": {"planner.horizon": [3, 5], "planner.decay": [0.85]}}
    )
    patches = intervention_to_patches(sweep)
    assert len(patches) == 2
    assert {p["planner.horizon"] for p in patches} == {3, 5}


def test_status_transitions_forward_only() -> None:
    """Register status machine allows only the documented forward edges."""
    entry = IdeaEntry(
        idea_id="gw13-blend",
        hypothesis="h",
        gap_ids=["g1"],
        spec="configs/experiments/proposals/x.yaml",
        status="proposed",
    )
    queued = transition_status(entry, "queued")
    assert queued.status == "queued"
    running = transition_status(queued, "running")
    keep = transition_status(running, "keep")
    assert keep.status == "keep"
    with pytest.raises(IllegalStatusTransitionError, match="keep"):
        transition_status(keep, "proposed")
    with pytest.raises(IllegalStatusTransitionError, match="running"):
        transition_status(entry, "running")
    # Terminal map coverage: every status key is present.
    assert set(STATUS_TRANSITIONS) == {
        "proposed",
        "queued",
        "running",
        "keep",
        "revert",
        "inconclusive",
        "rejected",
    }


def test_duplicate_detection_and_rerun_reason(tmp_path: Path) -> None:
    """check fails on matching base+hash unless rerun_reason is set."""
    proposal = ProposalSpec.model_validate(_proposal_payload())
    hashes = resolve_proposal_hashes(proposal, base_loader=lambda _: _base_pipeline())
    assert len(hashes) == 1

    register = IdeaRegister(
        ideas=[
            IdeaEntry(
                idea_id="prior-blend",
                hypothesis="old",
                gap_ids=["minutes.calibration.def.price_lt_5"],
                spec="configs/experiments/proposals/prior.yaml",
                status="keep",
                base="production",
                pipeline_hashes=list(hashes),
            )
        ]
    )
    with pytest.raises(DuplicateIdeaError, match="prior-blend"):
        check_proposal(proposal, register, base_loader=lambda _: _base_pipeline())

    allowed = ProposalSpec.model_validate(
        _proposal_payload(rerun_reason="season regime shift")
    )
    assert (
        check_proposal(allowed, register, base_loader=lambda _: _base_pipeline())
        == hashes
    )

    # Different base does not collide.
    other_base = ProposalSpec.model_validate(_proposal_payload(base="dc_layered_v4"))
    check_proposal(
        other_base,
        register,
        base_loader=lambda name: live_pipeline_defaults(
            model="dc_layered_v4",
            mc_backend="python",
            name=name,
        ),
    )


def test_check_proposal_path_round_trip(tmp_path: Path) -> None:
    """Filesystem helpers load YAML and report duplicates."""
    reg_path = _write_yaml(
        tmp_path / "register.yaml",
        {"schema_version": 1, "ideas": []},
    )
    spec_path = _write_yaml(tmp_path / "prop.yaml", _proposal_payload())
    hashes = check_proposal_path(
        spec_path,
        register_path=reg_path,
        base_loader=lambda _: _base_pipeline(),
    )
    assert len(hashes) == 1

    _write_yaml(
        reg_path,
        {
            "schema_version": 1,
            "ideas": [
                {
                    "idea_id": "dup",
                    "hypothesis": "h",
                    "gap_ids": ["g"],
                    "spec": "prop.yaml",
                    "status": "proposed",
                    "base": "production",
                    "pipeline_hashes": hashes,
                }
            ],
        },
    )
    with pytest.raises(DuplicateIdeaError):
        check_proposal_path(
            spec_path,
            register_path=reg_path,
            base_loader=lambda _: _base_pipeline(),
        )


def test_list_ideas_and_format_table() -> None:
    """list_ideas filters by status; format_ideas_table is stable."""
    register = IdeaRegister(
        ideas=[
            IdeaEntry(
                idea_id="a",
                hypothesis="ha",
                gap_ids=["g1", "g2"],
                spec="a.yaml",
                status="proposed",
            ),
            IdeaEntry(
                idea_id="b",
                hypothesis="hb",
                gap_ids=["g3"],
                spec="b.yaml",
                status="keep",
            ),
        ]
    )
    assert [e.idea_id for e in list_ideas(register)] == ["a", "b"]
    assert [e.idea_id for e in list_ideas(register, status="keep")] == ["b"]
    table = format_ideas_table(list_ideas(register))
    assert "idea_id" in table
    assert "a.yaml" in table
    assert format_ideas_table([]) == ""


def test_cli_ideas_list_and_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``fplt loop ideas list|check`` via ``_loop`` dispatch."""
    reg_path = _write_yaml(
        tmp_path / "register.yaml",
        {
            "schema_version": 1,
            "ideas": [
                {
                    "idea_id": "cli-idea",
                    "hypothesis": "h",
                    "gap_ids": ["g"],
                    "spec": "x.yaml",
                    "status": "proposed",
                    "base": "production",
                    "pipeline_hashes": [],
                }
            ],
        },
    )
    _loop(
        SimpleNamespace(
            loop_command="ideas",
            ideas_command="list",
            register=reg_path,
            status=None,
        )
    )
    out = capsys.readouterr().out
    assert "cli-idea" in out

    _loop(
        SimpleNamespace(
            loop_command="ideas",
            ideas_command="list",
            register=reg_path,
            status="keep",
        )
    )
    assert "no ideas with status=keep" in capsys.readouterr().out

    empty_reg = _write_yaml(tmp_path / "empty.yaml", {"schema_version": 1, "ideas": []})
    bad_spec = _write_yaml(tmp_path / "bad.yaml", {"hypothesis": "missing fields"})
    with pytest.raises(SystemExit) as exited:
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command="check",
                spec=bad_spec,
                register=empty_reg,
            )
        )
    assert exited.value.code == 1
    assert capsys.readouterr().err


def test_cli_ideas_check_duplicate_exit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI check maps DuplicateIdeaError to exit 1."""
    from fplt.loop import ideas_cli

    def _boom(*_a: object, **_k: object) -> list[str]:
        raise DuplicateIdeaError("duplicate")

    monkeypatch.setattr(ideas_cli, "check_proposal_path", _boom)
    with pytest.raises(SystemExit) as exited:
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command="check",
                spec=tmp_path / "x.yaml",
                register=None,
            )
        )
    assert exited.value.code == 1
    assert "duplicate" in capsys.readouterr().err


def test_cli_ideas_missing_subcommand() -> None:
    """``fplt loop ideas`` without list/check exits non-zero."""
    with pytest.raises(SystemExit, match="list or check"):
        _loop(
            SimpleNamespace(
                loop_command="ideas",
                ideas_command=None,
            )
        )


def test_load_errors(tmp_path: Path) -> None:
    """Missing / non-mapping YAML raise clear errors."""
    with pytest.raises(FileNotFoundError, match="idea register"):
        load_idea_register(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_idea_register(bad)
    broken = tmp_path / "broken.yaml"
    broken.write_text("not: a: mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        load_idea_register(broken)
    with pytest.raises(FileNotFoundError, match="proposal spec"):
        load_proposal_spec(tmp_path / "nope.yaml")
