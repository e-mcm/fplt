"""Loop 4: fplt exp validate rules (#444)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from fplt.cli import _exp
from fplt.loop.config import LoopConfig
from fplt.loop.exp_validate_cli import run_exp_validate_cli
from fplt.loop.validate import (
    ProposalValidationError,
    default_proposals_dir,
    intervention_stage,
    iter_proposal_specs,
    parse_proposal_filename,
    stage1_gate_metric_issues,
    stage_rank,
    validate_proposal,
    validate_proposal_path,
)
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.loop_brief import (
    BriefGap,
    GapEvidence,
    LoopBrief,
)
from fplt.schemas.loop_ideas import (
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


def _brief(*gap_ids: str) -> LoopBrief:
    gaps = [
        BriefGap(
            gap_id=gid,
            kind="calibration",
            component="minutes",
            evidence=GapEvidence(
                statistic=0.1,
                ci_lo=0.0,
                ci_hi=0.2,
                n=10,
                table="t",
            ),
            approx_ev=1.0,
            oracle_share=0.5,
            effect_size=0.1,
            ci_width=0.2,
            rank=i + 1,
        )
        for i, gid in enumerate(gap_ids)
    ]
    return LoopBrief(season="2025-26", gw=13, gaps=gaps)


def _payload(**overrides: Any) -> dict[str, Any]:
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
            {"stage": "component:minutes", "metrics": ["brier_played"]},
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
        "windows": {"primary": "2023-24", "confirm": "2024-25"},
        "rerun_reason": None,
    }
    payload.update(overrides)
    return payload


def _write(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _empty_register(tmp_path: Path) -> Path:
    path = tmp_path / "register.yaml"
    path.write_text("schema_version: 1\nideas: []\n", encoding="utf-8")
    return path


def _validate(payload: dict[str, Any], **kwargs: Any):
    proposal = ProposalSpec.model_validate(payload)
    return validate_proposal(
        proposal,
        brief=kwargs.pop("brief", _brief("minutes.calibration.def.price_lt_5")),
        register_path=kwargs.pop("register_path"),
        loop_config=kwargs.pop("loop_config", LoopConfig()),
        base_loader=kwargs.pop("base_loader", lambda _: _base_pipeline()),
        holdout_season=kwargs.pop("holdout_season", "2025-26"),
        require_brief=kwargs.pop("require_brief", True),
        **kwargs,
    )


def test_valid_proposal_passes(tmp_path: Path) -> None:
    """A well-formed proposal clears every Loop-4 rule."""
    result = _validate(_payload(), register_path=_empty_register(tmp_path))
    assert result.ok
    assert result.issues == ()
    assert len(result.pipeline_hashes) == 1


def test_reject_patch_does_not_resolve(tmp_path: Path) -> None:
    """Unknown patch path fails patch_resolves."""
    result = _validate(
        _payload(intervention={"patch": {"model.components.minutes.params.nope": 1.0}}),
        register_path=_empty_register(tmp_path),
    )
    assert not result.ok
    assert any(i.rule == "patch_resolves" for i in result.issues)


def test_reject_measure_before_intervention(tmp_path: Path) -> None:
    """Measuring prediction before a planner intervention fails."""
    result = _validate(
        _payload(
            intervention={"patch": {"planner.horizon": 9}},
            measures=[{"stage": "prediction", "metrics": ["rmse_points"]}],
        ),
        register_path=_empty_register(tmp_path),
    )
    assert not result.ok
    assert any(i.rule == "measure_stage" for i in result.issues)


def test_reject_unknown_gap_id(tmp_path: Path) -> None:
    """gap_ids missing from the brief fail."""
    result = _validate(
        _payload(gap_ids=["does.not.exist"]),
        brief=_brief("minutes.calibration.def.price_lt_5"),
        register_path=_empty_register(tmp_path),
    )
    assert not result.ok
    assert any(i.rule == "gap_ids" for i in result.issues)


def test_reject_holdout_in_screening_window(tmp_path: Path) -> None:
    """Standing holdout must not appear in primary/confirm."""
    result = _validate(
        _payload(windows={"primary": "2025-26", "confirm": "2024-25"}),
        register_path=_empty_register(tmp_path),
        holdout_season="2025-26",
    )
    assert not result.ok
    assert any(i.rule == "holdout_window" for i in result.issues)


@pytest.mark.parametrize(
    "windows",
    [
        {"primary": "2025-26:1-19"},
        {"primary": "2023-24", "confirm": "2024-25..2025-26"},
        {"primary": "2017-18..2025-26:1-10"},
    ],
)
def test_reject_holdout_inside_parsed_screening_window(
    tmp_path: Path, windows: dict[str, str]
) -> None:
    """Regression (#600): raw-string compare let GW-sliced / range windows through."""
    result = _validate(
        _payload(windows=windows),
        register_path=_empty_register(tmp_path),
        holdout_season="2025-26",
    )
    assert not result.ok
    (issue,) = [i for i in result.issues if i.rule == "holdout_window"]
    assert "2025-26" in issue.message


def test_range_window_without_holdout_passes(tmp_path: Path) -> None:
    result = _validate(
        _payload(windows={"primary": "2017-18..2022-23:1-19", "confirm": "2024-25"}),
        register_path=_empty_register(tmp_path),
        holdout_season="2025-26",
    )
    assert result.ok


def test_malformed_screening_window_is_an_issue(tmp_path: Path) -> None:
    result = _validate(
        _payload(windows={"primary": "2023-24..2021-22"}),
        register_path=_empty_register(tmp_path),
        holdout_season="2025-26",
    )
    assert not result.ok
    (issue,) = [i for i in result.issues if i.rule == "holdout_window"]
    assert "reversed" in issue.message


def test_reject_cost_over_budget(tmp_path: Path) -> None:
    """est_cost_minutes above weekly budget fails."""
    result = _validate(
        _payload(est_cost_minutes=999),
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(budget_gha_minutes_per_week=360),
    )
    assert not result.ok
    assert any(i.rule == "budget" for i in result.issues)


def test_reject_duplicate_without_rerun_reason(tmp_path: Path) -> None:
    """Matching register pipeline_hash fails unless rerun_reason is set."""
    proposal = ProposalSpec.model_validate(_payload())
    from fplt.loop.ideas import resolve_proposal_hashes

    hashes = resolve_proposal_hashes(proposal, base_loader=lambda _: _base_pipeline())
    reg = tmp_path / "register.yaml"
    IdeaRegister(
        ideas=[
            IdeaEntry(
                idea_id="prior",
                hypothesis="h",
                gap_ids=["minutes.calibration.def.price_lt_5"],
                spec="prior.yaml",
                status="keep",
                base="production",
                pipeline_hashes=list(hashes),
            )
        ]
    ).model_dump(mode="json")
    reg.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "ideas": [
                    {
                        "idea_id": "prior",
                        "hypothesis": "h",
                        "gap_ids": ["minutes.calibration.def.price_lt_5"],
                        "spec": "prior.yaml",
                        "status": "keep",
                        "base": "production",
                        "pipeline_hashes": hashes,
                    }
                ],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    result = _validate(_payload(), register_path=reg)
    assert not result.ok
    assert any(i.rule == "duplicate" for i in result.issues)


def test_gates_rule_via_model_construct(tmp_path: Path) -> None:
    """Empty gates with type!=none is reported (bypass schema via construct)."""
    from fplt.schemas.loop_ideas import ProposalGates

    proposal = ProposalSpec.model_validate(_payload())
    bad_gates = ProposalGates.model_construct(
        type="superiority", primary=None, gates=[], alpha=0.05, margin=None
    )
    proposal = proposal.model_copy(update={"gates": bad_gates})
    result = validate_proposal(
        proposal,
        brief=_brief("minutes.calibration.def.price_lt_5"),
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
        holdout_season="2025-26",
    )
    assert not result.ok
    assert any(i.rule == "gates" for i in result.issues)


def test_filename_and_path_helpers(tmp_path: Path) -> None:
    """Filename parse, stage ranks, and iter_proposal_specs helpers."""
    assert parse_proposal_filename(Path("_template.yaml")) is None
    assert parse_proposal_filename(Path("2025-26-gw13-blend.yaml")) == (
        "2025-26",
        13,
    )
    assert stage_rank("component:minutes") == stage_rank("components")
    assert stage_rank("season") > stage_rank("prediction")
    assert (
        intervention_stage(ProposalSpec.model_validate(_payload()).intervention)
        == "component:minutes"
    )
    d = tmp_path / "proposals"
    d.mkdir()
    _write(d / "2025-26-gw13-ok.yaml", _payload())
    _write(d / "_template.yaml", _payload())
    specs = iter_proposal_specs(d)
    assert len(specs) == 1
    assert specs[0].name == "2025-26-gw13-ok.yaml"


def test_validate_proposal_path_with_brief_file(tmp_path: Path) -> None:
    """Filesystem helper loads brief.json beside a named proposal."""
    spec = _write(tmp_path / "2025-26-gw13-blend.yaml", _payload())
    brief = _brief("minutes.calibration.def.price_lt_5")
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(
        brief.model_dump_json(),
        encoding="utf-8",
    )
    result = validate_proposal_path(
        spec,
        brief_path=brief_path,
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
        holdout_season="2025-26",
    )
    assert result.ok


def test_cli_exp_validate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """``fplt exp validate`` via ``_exp`` dispatch."""
    reg = _empty_register(tmp_path)
    spec = _write(tmp_path / "2025-26-gw13-blend.yaml", _payload())
    brief = _brief("minutes.calibration.def.price_lt_5")
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(brief.model_dump_json(), encoding="utf-8")
    _exp(
        SimpleNamespace(
            exp_command="validate",
            spec=spec,
            brief=brief_path,
            data_dir=tmp_path,
            register=reg,
            config=None,
            holdout_season="2025-26",
            allow_missing_brief=False,
        )
    )
    assert "ok" in capsys.readouterr().out

    bad = _write(
        tmp_path / "2025-26-gw13-bad.yaml",
        _payload(est_cost_minutes=9999),
    )
    with pytest.raises(SystemExit) as exited:
        _exp(
            SimpleNamespace(
                exp_command="validate",
                spec=bad,
                brief=brief_path,
                data_dir=tmp_path,
                register=reg,
                config=None,
                holdout_season="2025-26",
                allow_missing_brief=False,
            )
        )
    assert exited.value.code == 1
    assert "budget" in capsys.readouterr().err


def test_edge_paths_for_diff_cover(tmp_path: Path) -> None:
    """Cover remaining validate helpers and branch edges for diff-cover."""
    assert default_proposals_dir().name == "proposals"
    with pytest.raises(ProposalValidationError, match="unknown measure stage"):
        stage_rank("not-a-stage")

    swap = InterventionSpec.model_validate(
        {"component_swap": {"slot": "minutes", "to": "empirical_minutes_v2"}}
    )
    assert intervention_stage(swap) == "component:minutes"

    sweep = InterventionSpec.model_validate({"sweep": {"planner.horizon": [3, 5]}})
    assert intervention_stage(sweep) == "decision"

    empty = InterventionSpec.model_construct(
        patch=None, component_swap=None, sweep=None
    )
    with pytest.raises(ProposalValidationError, match="no paths"):
        intervention_stage(empty)

    from fplt.loop import validate as validate_mod

    assert validate_mod._path_to_stage("data.sources.odds_capture") == "components"
    assert validate_mod._path_to_stage("features.foo") == "components"
    assert validate_mod._path_to_stage("planner.horizon") == "decision"
    assert validate_mod._path_to_stage("policy.max_hits") == "season"
    assert validate_mod._path_to_stage("model.params.n_sims") == "prediction"
    assert validate_mod._path_to_stage("env.mc_backend") == "prediction"
    assert validate_mod._path_to_stage("other.thing") == "components"

    # measure_stage catch via unknown measure stage on a valid proposal
    proposal = ProposalSpec.model_validate(
        _payload(measures=[{"stage": "bogus", "metrics": ["x"]}])
    )
    result = validate_proposal(
        proposal,
        brief=_brief("minutes.calibration.def.price_lt_5"),
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
        holdout_season="2025-26",
    )
    assert any(i.rule == "measure_stage" for i in result.issues)

    # require_brief when brief is missing
    result = validate_proposal(
        ProposalSpec.model_validate(_payload()),
        brief=None,
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
        holdout_season="2025-26",
        require_brief=True,
    )
    assert any(i.rule == "gap_ids" for i in result.issues)

    # data_dir brief discovery + corrupt / mismatch brief.json handling
    data_dir = tmp_path / "data"
    run = data_dir / "runs" / "run=r1"
    run.mkdir(parents=True)
    (run / "brief.json").write_text("not-json", encoding="utf-8")
    run2 = data_dir / "runs" / "run=r2"
    run2.mkdir(parents=True)
    good = _brief("minutes.calibration.def.price_lt_5")
    (run2 / "brief.json").write_text(good.model_dump_json(), encoding="utf-8")
    # empty dir + no runs
    assert validate_mod._find_brief(tmp_path / "empty", season="2025-26", gw=13) is None
    found = validate_mod._find_brief(data_dir, season="2025-26", gw=13)
    assert found is not None
    assert found.gw == 13
    # wrong season ignored
    assert validate_mod._find_brief(data_dir, season="2024-25", gw=13) is None

    spec = _write(tmp_path / "2025-26-gw13-via-data.yaml", _payload())
    result = validate_proposal_path(
        spec,
        data_dir=data_dir,
        register_path=_empty_register(tmp_path),
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
        holdout_season="2025-26",
    )
    assert result.ok

    assert iter_proposal_specs(tmp_path / "missing-dir") == []
    with pytest.raises(FileNotFoundError, match="brief not found"):
        validate_mod._load_brief_json(tmp_path / "nope.json")


def test_cli_scan_empty_and_load_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI: empty proposals scan; load error path."""
    monkeypatch.setattr(
        "fplt.loop.exp_validate_cli.iter_proposal_specs",
        lambda: [],
    )
    run_exp_validate_cli(
        SimpleNamespace(
            spec=None,
            brief=None,
            data_dir=tmp_path,
            register=_empty_register(tmp_path),
            config=None,
            holdout_season=None,
            allow_missing_brief=True,
        )
    )
    assert "no proposal specs" in capsys.readouterr().out

    missing = tmp_path / "missing.yaml"
    with pytest.raises(SystemExit) as exited:
        run_exp_validate_cli(
            SimpleNamespace(
                spec=missing,
                brief=None,
                data_dir=tmp_path,
                register=_empty_register(tmp_path),
                config=None,
                holdout_season="2025-26",
                allow_missing_brief=True,
            )
        )
    assert exited.value.code == 1
    assert "ERROR" in capsys.readouterr().err


def test_validate_flags_gates_that_cannot_freeze_a_decision(tmp_path: Path) -> None:
    """A gates-only superiority proposal cannot become a DecisionSpec."""
    result = _validate(
        _payload(
            gates={
                "type": "superiority",
                "gates": [{"stage": "component:minutes", "metric": "brier_played"}],
            }
        ),
        register_path=_empty_register(tmp_path),
    )
    assert not result.ok
    assert [i.rule for i in result.issues] == ["decision"]
    assert "primary" in result.issues[0].message


def _score_gates(*metrics: str) -> dict[str, Any]:
    return {
        "type": "superiority",
        "primary": {"stage": "season", "metric": "season_points", "window": "holdout"},
        "gates": [{"stage": "component:score", "metric": m} for m in metrics],
    }


@pytest.mark.parametrize(
    "metric",
    [
        "rps",
        "logloss",
        "brier_cs_home",
        "brier_cs_away",
        "scoreline_logloss",
        "goals_logloss_home",
        "goals_logloss_away",
        "total_goals_rps",
    ],
)
def test_stage1_gate_metric_accepts_score_slot_metrics(metric: str) -> None:
    proposal = ProposalSpec.model_validate(_payload(gates=_score_gates(metric)))
    assert stage1_gate_metric_issues(proposal) == []


def test_stage1_gate_metric_rejects_unknown_score_metric(tmp_path: Path) -> None:
    """#601: a typo'd score gate metric would fail the run; catch it here."""
    result = _validate(
        _payload(gates=_score_gates("scoreline_logloss", "scoreline_loglos")),
        register_path=_empty_register(tmp_path),
    )
    issues = [i for i in result.issues if i.rule == "stage1_gate_metric"]
    assert len(issues) == 1
    assert "'scoreline_loglos'" in issues[0].message
    assert "score slot" in issues[0].message
    assert not result.ok


def test_stage1_gate_metric_ignores_unchecked_slots_and_stages() -> None:
    """Slots without a known metric list, and non-component gates, pass."""
    gates = {
        "type": "superiority",
        "primary": {"stage": "season", "metric": "season_points", "window": "holdout"},
        "gates": [
            {"stage": "component:minutes", "metric": "anything"},
            {"stage": "prediction", "metric": "mean_rps"},
            {"stage": "season", "metric": "season_points"},
        ],
    }
    proposal = ProposalSpec.model_validate(_payload(gates=gates))
    assert stage1_gate_metric_issues(proposal) == []
