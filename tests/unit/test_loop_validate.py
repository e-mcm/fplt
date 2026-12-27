"""Loop 4: fplt exp validate rules (#444)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest
import yaml

from fplt.cli import _exp
from fplt.loop.config import LoopConfig
from fplt.loop.exp_validate_cli import run_exp_validate_cli
from fplt.loop.validate import (
    ProposalValidationError,
    default_proposals_dir,
    inert_arm_issues,
    intervention_stage,
    iter_proposal_specs,
    parse_proposal_filename,
    proposal_cap_issues,
    proposal_content_keys,
    proposal_power_check,
    proposal_power_metric,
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
from tests.proposal_inputs import (
    cached_load_experiment_register,
    cached_load_proposal_spec,
    cached_model_specs,
    install_shared_parses,
)


@pytest.fixture(autouse=True)
def _shared_proposal_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse parsed proposal YAML and the model registry across cases."""
    install_shared_parses(monkeypatch)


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
        # Pinned, not "production": the patch addresses empirical minutes params,
        # which a production flip can move (lgbm_minutes nests them under base).
        "base": "dc_layered_defcon_minutes_v1",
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
    path.write_text("schema_version: 2\nentries: []\n", encoding="utf-8")
    return path


def _validate(payload: dict[str, Any], **kwargs: Any):
    proposal = ProposalSpec.model_validate(payload)
    return validate_proposal(
        proposal,
        brief=kwargs.pop("brief", _brief("minutes.calibration.def.price_lt_5")),
        register_path=kwargs.pop("register_path"),
        loop_config=kwargs.pop("loop_config", LoopConfig()),
        base_loader=kwargs.pop("base_loader", lambda _: _base_pipeline()),
        specs=kwargs.pop("specs", cached_model_specs()),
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


def test_planner_loss_is_a_citable_gap(tmp_path: Path) -> None:
    """A planner proposal may cite a hindsight loss, which is not a ranked gap."""
    gap_id = "planner.decision_regret.lineup"
    brief = LoopBrief(season="2025-26", gw=13, planner_losses=_brief(gap_id).gaps)
    register = _empty_register(tmp_path)
    cited = _validate(_payload(gap_ids=[gap_id]), register_path=register, brief=brief)
    assert not [i for i in cited.issues if i.rule == "gap_ids"]
    unknown = _validate(
        _payload(gap_ids=["planner.decision_regret.nope"]),
        register_path=register,
        brief=brief,
    )
    assert [i for i in unknown.issues if i.rule == "gap_ids"]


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
                base="dc_layered_defcon_minutes_v1",
                pipeline_hashes=list(hashes),
            )
        ]
    ).model_dump(mode="json")
    reg.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "entries": [
                    {
                        "id": "prior",
                        "hypothesis": "h",
                        "gap_ids": ["minutes.calibration.def.price_lt_5"],
                        "spec": "prior.yaml",
                        "status": "keep",
                        "base": "dc_layered_defcon_minutes_v1",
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
        specs=cached_model_specs(),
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
        specs=cached_model_specs(),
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
            open_proposals=None,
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
                open_proposals=None,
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
        specs=cached_model_specs(),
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
        specs=cached_model_specs(),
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
        specs=cached_model_specs(),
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
        lambda *_args: [],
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
            open_proposals=None,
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
                open_proposals=None,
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


# --- B4: inert arms, power, max_proposals ----------------------------------

_BLEND = "model.components.minutes.params.logistic_blend"


def _current_blend() -> float:
    spec = cached_model_specs()["dc_layered_v4"]
    return float(spec.components["minutes"].params["logistic_blend"])


def test_noop_patch_and_sweep_point_are_inert(tmp_path: Path) -> None:
    """B1 config-only: an arm equal to the base pipeline cannot differ."""
    reg = _empty_register(tmp_path)
    noop = _validate(
        _payload(intervention={"patch": {_BLEND: _current_blend()}}),
        register_path=reg,
    )
    assert [i.rule for i in noop.issues] == ["inert"]
    assert "cannot differ from control" in noop.issues[0].message
    sweep = _validate(
        _payload(intervention={"sweep": {_BLEND: [_current_blend(), 0.9]}}),
        register_path=reg,
    )
    inert = [i for i in sweep.issues if i.rule == "inert"]
    assert len(inert) == 1
    assert f"logistic_blend={_current_blend()}" in inert[0].message
    assert _validate(_payload(), register_path=reg).ok


def test_declaration_only_patch_is_inert(tmp_path: Path) -> None:
    """data_sources scope reads but never change predictions (2026-12-07)."""
    sources = "model.components.score.data_sources.match_odds.predict_coverage"
    result = _validate(
        _payload(intervention={"patch": {sources: 0.95}}),
        register_path=_empty_register(tmp_path),
    )
    assert [i.rule for i in result.issues] == ["inert"]


def test_inert_rule_leaves_unresolvable_patches_to_patch_resolves() -> None:
    proposal = ProposalSpec.model_validate(
        _payload(intervention={"patch": {"model.components.nope.params.x": 1}})
    )
    assert (
        inert_arm_issues(
            proposal,
            base_loader=lambda _: _base_pipeline(),
            specs=cached_model_specs(),
        )
        == []
    )


def _rmse_payload(rough_size: float = 0.02) -> dict[str, Any]:
    payload = _payload(
        expected_effect={"direction": "improve", "rough_size": rough_size}
    )
    payload["gates"]["primary"] = {"stage": "prediction", "metric": "rmse"}
    return payload


def _losses(values: list[float]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "target_season": ["2023-24"] * len(values),
            "target_gw": list(range(1, len(values) + 1)),
            "loss": values,
        }
    )


def test_power_metric_only_for_per_gw_primary() -> None:
    assert proposal_power_metric(ProposalSpec.model_validate(_payload())) is None
    rmse = ProposalSpec.model_validate(_rmse_payload())
    assert proposal_power_metric(rmse) == "rmse"


def test_power_rule_notes_when_not_checkable(tmp_path: Path) -> None:
    config = LoopConfig()
    loader = lambda _: _base_pipeline()  # noqa: E731
    season = ProposalSpec.model_validate(_payload())
    issues, note = proposal_power_check(
        season, data_dir=tmp_path, loop_config=config, base_loader=loader
    )
    assert issues == []
    assert "primary metric has no per-GW series" in note
    rmse = ProposalSpec.model_validate(_rmse_payload())
    _, note = proposal_power_check(
        rmse, data_dir=None, loop_config=config, base_loader=loader
    )
    assert "no data dir" in note
    issues, note = proposal_power_check(
        rmse, data_dir=tmp_path, loop_config=config, base_loader=loader
    )
    # CI: no runs catalog to read, so the rule is noted, not failed.
    assert issues == []
    assert note == f"power: not checked (no runs catalog under {tmp_path})"
    bad_window = ProposalSpec.model_validate(
        {**_rmse_payload(), "windows": {"primary": "not-a-window"}}
    )
    (tmp_path / "runs").mkdir()
    issues, note = proposal_power_check(
        bad_window, data_dir=tmp_path, loop_config=config, base_loader=loader
    )
    assert issues == []
    assert "primary window or base does not resolve" in note


def test_power_rule_fails_a_catalog_without_base_runs(tmp_path: Path) -> None:
    """E2: a runs catalog with no base-model run on the window fails."""
    (tmp_path / "runs").mkdir()
    issues, note = proposal_power_check(
        ProposalSpec.model_validate(_rmse_payload()),
        data_dir=tmp_path,
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
    )
    assert [i.rule for i in issues] == ["power"]
    message = issues[0].message
    assert message.startswith(
        "no power estimate: no earlier backtest run of base model 'dc_layered_v4' "
        "covers >= 2 GWs of 2023-24"
    )
    assert (
        "`fplt backtest --season 2023-24 --from-gw 1 --to-gw 38 "
        "--models dc_layered_v4`" in message
    )
    assert "gates.allow_underpowered" in message
    assert note.startswith("power: no estimate (no earlier backtest run")


def test_power_rule_fails_a_one_gw_window_without_reading_runs(
    tmp_path: Path,
) -> None:
    payload = {**_rmse_payload(), "windows": {"primary": "2023-24:5-5"}}
    issues, _ = proposal_power_check(
        ProposalSpec.model_validate(payload),
        data_dir=tmp_path,  # no runs catalog: the window alone decides
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
    )
    assert len(issues) == 1
    assert "primary window 2023-24:5-5 has 1 GW" in issues[0].message


def test_power_rule_requires_an_estimate_at_run_time(tmp_path: Path) -> None:
    rmse = ProposalSpec.model_validate(_rmse_payload())
    loader = lambda _: _base_pipeline()  # noqa: E731
    for data_dir, reason in (
        (None, "no data dir with earlier backtest runs"),
        (tmp_path, f"no runs catalog under {tmp_path}"),
    ):
        issues, note = proposal_power_check(
            rmse,
            data_dir=data_dir,
            loop_config=LoopConfig(),
            base_loader=loader,
            require_estimate=True,
        )
        assert [i.message.split(". ")[0] for i in issues] == [
            f"no power estimate: {reason}"
        ]
        assert note == f"power: no estimate ({reason})"
    season = ProposalSpec.model_validate(_payload())
    issues, _ = proposal_power_check(
        season,
        data_dir=None,
        loop_config=LoopConfig(),
        base_loader=loader,
        require_estimate=True,
    )
    assert issues == []  # no per-GW series: still not checked


def test_allow_underpowered_turns_power_failures_into_notes(tmp_path: Path) -> None:
    """E4 / E5: a knowingly underpowered proposal validates, capped."""
    (tmp_path / "runs").mkdir()
    reg = _empty_register(tmp_path)
    refused = _validate(_rmse_payload(), register_path=reg, data_dir=tmp_path)
    assert [i.rule for i in refused.issues] == ["power"]
    payload = _rmse_payload()
    payload["gates"]["allow_underpowered"] = "exploratory; no control backtest yet"
    accepted = _validate(payload, register_path=reg, data_dir=tmp_path)
    assert accepted.ok
    assert any(
        n.startswith(
            "power: accepted under gates.allow_underpowered (exploratory; no "
            "control backtest yet); verdict capped at inconclusive: no power "
            "estimate"
        )
        for n in accepted.notes
    )


def test_power_rule_fails_undetectable_expected_effect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B5: an expected effect below what the window detects fails validation."""
    (tmp_path / "runs").mkdir()
    seen: dict[str, Any] = {}

    def fake_losses(data_dir: Path, model: str, **kw: Any) -> pl.DataFrame:
        seen.update(model=model, **kw)
        return _losses([1.0, 1.4, 0.8, 1.2, 1.1, 0.9])

    monkeypatch.setattr("fplt.loop.validate.prior_window_losses", fake_losses)
    reg = _empty_register(tmp_path)
    small = _validate(_rmse_payload(0.001), register_path=reg, data_dir=tmp_path)
    assert [i.rule for i in small.issues] == ["power"]
    assert "will most likely end inconclusive" in small.issues[0].message
    assert any(n.startswith("power: this window detects") for n in small.notes)
    assert seen["model"] == "dc_layered_v4"
    assert list(seen["seasons"]) == ["2023-24"]
    assert seen["metric"] == "rmse"
    assert any("(alpha 0.05;" in n for n in small.notes)
    loose = _rmse_payload(0.001)
    loose["gates"]["alpha"] = 0.1
    looser = _validate(loose, register_path=reg, data_dir=tmp_path)
    assert any("(alpha 0.1;" in n for n in looser.notes)
    big = _validate(_rmse_payload(5.0), register_path=reg, data_dir=tmp_path)
    assert big.ok


def test_power_rule_survives_unreadable_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "runs").mkdir()

    def broken(*_a: Any, **_kw: Any) -> pl.DataFrame:
        raise ValueError("corrupt catalog")

    monkeypatch.setattr("fplt.loop.validate.prior_window_losses", broken)
    issues, note = proposal_power_check(
        ProposalSpec.model_validate(_rmse_payload()),
        data_dir=tmp_path,
        loop_config=LoopConfig(),
        base_loader=lambda _: _base_pipeline(),
    )
    assert [i.rule for i in issues] == ["power"]
    assert "runs catalog unreadable (corrupt catalog)" in issues[0].message
    assert note == "power: no estimate (runs catalog unreadable (corrupt catalog))"
    assert "corrupt catalog" in caplog.text


def test_power_rule_checks_the_margin_for_non_inferiority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E1: a non-inferiority margin below the detectable effect fails."""
    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(
        "fplt.loop.validate.prior_window_losses",
        lambda *_a, **_kw: _losses([1.0, 1.4, 0.8, 1.2, 1.1, 0.9]),
    )
    config = LoopConfig()
    loader = lambda _: _base_pipeline()  # noqa: E731

    def check(margin: float) -> list[str]:
        payload = _rmse_payload(5.0)  # a large rough_size never trips the rule
        payload["gates"].update(type="non_inferiority", margin=margin)
        issues, _ = proposal_power_check(
            ProposalSpec.model_validate(payload),
            data_dir=tmp_path,
            loop_config=config,
            base_loader=loader,
        )
        return [issue.message for issue in issues]

    tight = check(0.001)
    assert len(tight) == 1
    assert tight[0].startswith("gates.margin: guardrail rmse max_worsening 0.001")
    assert check(5.0) == []


def test_max_proposals_per_gameweek(tmp_path: Path) -> None:
    """B4: loop.max_proposals caps proposals per (season, gw)."""
    names = [f"2025-26-gw13-p{i}.yaml" for i in range(4)] + [
        "2025-26-gw14-only.yaml",
        "_template.yaml",
    ]
    paths = [tmp_path / name for name in names]
    issues = proposal_cap_issues(paths, LoopConfig(max_proposals=3))
    assert set(issues) == set(paths[:4])
    assert issues[paths[0]][0].rule == "max_proposals"
    assert "has 4 proposals; loop.max_proposals is 3" in issues[paths[0]][0].message
    assert proposal_cap_issues(paths, LoopConfig(max_proposals=4)) == {}


def test_cli_enforces_cap_and_prints_power_note(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    reg = _empty_register(tmp_path)
    brief_path = tmp_path / "brief.json"
    brief_path.write_text(
        _brief("minutes.calibration.def.price_lt_5").model_dump_json(), encoding="utf-8"
    )
    folder = tmp_path / "proposals"
    blends = [0.6, 0.7, 0.8, 0.9]
    specs = [
        _write(
            folder / f"2025-26-gw13-b{i}.yaml",
            _payload(intervention={"patch": {_BLEND: blend}}),
        )
        for i, blend in enumerate(blends)
    ]
    args = SimpleNamespace(
        spec=specs[0],
        brief=brief_path,
        data_dir=tmp_path,
        register=reg,
        config=None,
        holdout_season="2025-26",
        allow_missing_brief=False,
        open_proposals=None,
    )
    with pytest.raises(SystemExit) as exited:
        run_exp_validate_cli(args)
    assert exited.value.code == 1
    out = capsys.readouterr()
    assert "power: not checked" in out.out
    assert "max_proposals" in out.err
    specs[3].unlink()
    run_exp_validate_cli(args)
    assert ": ok (" in capsys.readouterr().out


# --- B4 content de-dup (duplicate_content) ---------------------------------

_BLEND_PATH = "model.components.minutes.params.logistic_blend"


def _register_with(tmp_path: Path, **specs: Path) -> Path:
    """Write a register with one seeded idea row (no hashes) per ``spec``."""
    path = tmp_path / "register.yaml"
    entries = [
        {"id": idea_id, "hypothesis": "h", "spec": str(spec), "status": "revert"}
        for idea_id, spec in specs.items()
    ]
    entries.append({"id": "ev", "hypothesis": "h", "spec": "no_such_eval_ab"})
    path.write_text(
        yaml.safe_dump({"schema_version": 2, "entries": entries}), encoding="utf-8"
    )
    return path


def _content_issues(result: Any) -> list[str]:
    return [i.message for i in result.issues if i.rule == "duplicate_content"]


def test_register_only_duplicate_is_rejected(tmp_path: Path) -> None:
    """A seeded register row stores no pipeline_hashes; the lever still matches."""
    prior = _write(tmp_path / "old" / "2025-26-gw10-blend.yaml", _payload())
    reg = _register_with(tmp_path, blend_gw10=prior)
    result = _validate(_payload(), register_path=reg, spec_name="2025-26-gw13-blend")
    assert not result.ok
    assert not [i for i in result.issues if i.rule == "duplicate"]
    assert _content_issues(result) == [
        "same behaviour_hash and lever as register idea 'blend_gw10'; set "
        "rerun_reason to allow a deliberate re-run"
    ]
    rerun = _validate(
        _payload(rerun_reason="new data"), register_path=reg, spec_name="x"
    )
    assert _content_issues(rerun) == []
    # The register row for this very proposal is not a duplicate of itself.
    itself = _validate(_payload(), register_path=reg, spec_name=prior.stem)
    assert itself.ok


def test_exact_duplicate_open_proposal_is_rejected(tmp_path: Path) -> None:
    other = _write(tmp_path / "open" / "12" / "2025-26-gw13-other.yaml", _payload())
    junk = tmp_path / "open" / "12" / "2025-26-gw13-junk.yaml"
    junk.write_text("not: [valid\n", encoding="utf-8")
    result = _validate(
        _payload(),
        register_path=_empty_register(tmp_path),
        spec_name="2025-26-gw13-blend",
        open_proposals=[junk, other],
    )
    assert _content_issues(result) == [
        f"same behaviour_hash and lever as open proposal {other}; set rerun_reason "
        "to allow a deliberate re-run"
    ]


def test_same_lever_with_a_different_value_is_allowed(tmp_path: Path) -> None:
    prior = _write(
        tmp_path / "old" / "2025-26-gw10-blend.yaml",
        _payload(intervention={"patch": {_BLEND_PATH: 0.6}}),
    )
    result = _validate(
        _payload(),
        register_path=_register_with(tmp_path, blend_gw10=prior),
        spec_name="2025-26-gw13-blend",
        open_proposals=[prior],
    )
    assert result.ok, result.issues


def test_arm_differing_only_in_data_sources_is_a_duplicate(tmp_path: Path) -> None:
    """The same inline node without its declarations is the same arm."""
    specs = cached_model_specs()
    node = specs["dc_layered_v4"].model_dump(mode="json")["components"]["minutes"]
    node["params"]["logistic_blend"] = 0.8
    node["data_sources"] = {}
    inline = _write(
        tmp_path / "open" / "2025-26-gw13-bare.yaml",
        _payload(intervention={"sweep": {"model.components.minutes": [node]}}),
    )
    result = _validate(
        _payload(),
        register_path=_empty_register(tmp_path),
        open_proposals=[inline],
        specs=specs,
    )
    assert _content_issues(result) == [
        f"same behaviour_hash as open proposal {inline}; set rerun_reason to allow a "
        "deliberate re-run"
    ]


def _without_sources(value: Any) -> Any:
    """``value`` with every ``data_sources`` key and patch path dropped."""
    if isinstance(value, dict):
        return {
            key: _without_sources(item)
            for key, item in value.items()
            if key != "data_sources" and not str(key).endswith(".data_sources")
        }
    if isinstance(value, list):
        return [_without_sources(item) for item in value]
    return value


# Proposals that gained data_sources in the step 28/30 follow-up, with the
# registered treatment whose spec_hash each arm now equals. The
# minutes_gate_relative_ab arm is dc_layered_lgbm_minutes_v3 as evaluated
# (its frozen pre-F1 spec), not v3 now: v3's F1 move also turned two read
# gates off in the involvement and minutes base nodes (design §5.2).
_DECLARED_PROPOSALS: dict[str, str | None] = {
    "crowd_transfers_ab": "dc_layered_lgbm_crowd_v1",
    "example_data_odds_prior": "dc_layered_odds_v1",
    "minutes_gate_relative_ab": None,
    "predicted_xi_ab": "dc_layered_predicted_xi_v1",
    "prematch_1x2_prior_ab": "dc_layered_1x2_prematch_v1",
}


@pytest.mark.parametrize("name", sorted(_DECLARED_PROPOSALS))
def test_declared_proposal_sources_keep_the_arm_for_dedup(
    name: str, tmp_path: Path
) -> None:
    """Owner decision 2026-12-07: declaring sources makes no arm look new."""
    from fplt.backtest.component_experiment import load_base_pipeline
    from fplt.loop.ideas import (
        intervention_to_patches,
        load_idea_register,
        load_proposal_spec,
    )
    from fplt.loop.validate import duplicate_content_issues
    from fplt.models.pipeline_patch import apply_patch
    from fplt.models.pipeline_spec import resolve_pipeline_model
    from fplt.models.spec import ModelSpec
    from fplt.models.spec_identity import behaviour_hash, spec_hash

    specs = cached_model_specs()
    path = default_proposals_dir() / f"{name}.yaml"
    declared = load_proposal_spec(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    bare = ProposalSpec.model_validate({**_without_sources(raw), "rerun_reason": None})
    assert bare.intervention != declared.intervention
    issues = duplicate_content_issues(
        bare,
        register=load_idea_register(_empty_register(tmp_path)),
        open_proposals=[path],
        specs=specs,
    )
    assert [issue.message for issue in issues] == [
        f"same behaviour_hash as open proposal {path}; set rerun_reason to allow "
        "a deliberate re-run"
    ]
    assert inert_arm_issues(declared, specs=specs) == []
    base = load_base_pipeline(declared.base, specs=specs)
    [patch] = intervention_to_patches(declared.intervention)
    arm = resolve_pipeline_model(
        apply_patch(base, patch, specs=specs).pipeline, specs=specs
    )
    treatment = _DECLARED_PROPOSALS[name]
    if treatment is not None:
        assert spec_hash(arm) == spec_hash(specs[treatment])
        return
    frozen = Path("tests/fixtures/pre_f1_specs/dc_layered_lgbm_minutes_v3.json")
    as_evaluated = ModelSpec.model_validate_json(frozen.read_text(encoding="utf-8"))
    assert behaviour_hash(arm) == spec_hash(as_evaluated)
    live = specs["dc_layered_lgbm_minutes_v3"]
    assert behaviour_hash(arm) != behaviour_hash(live)


def test_same_arm_written_another_way_matches_on_spec_hash(tmp_path: Path) -> None:
    """An inline minutes node equal to the patched one shares the spec_hash."""
    specs = cached_model_specs()
    node = specs["dc_layered_v4"].model_dump(mode="json")["components"]["minutes"]
    node["params"]["logistic_blend"] = 0.8
    inline = _write(
        tmp_path / "open" / "2025-26-gw13-inline.yaml",
        _payload(intervention={"sweep": {"model.components.minutes": [node]}}),
    )
    result = _validate(
        _payload(),
        register_path=_empty_register(tmp_path),
        open_proposals=[inline],
        specs=specs,
    )
    assert _content_issues(result) == [
        f"same behaviour_hash as open proposal {inline}; set rerun_reason to allow a "
        "deliberate re-run"
    ]


def test_content_keys_normalise_values_and_survive_unresolvable_arms() -> None:
    """Unresolvable arms keep lever keys; 1 == 1.0 and key order is ignored."""
    path = "model.components.minutes.params.not_a_param"
    one = ProposalSpec.model_validate(
        _payload(
            intervention={
                "patch": {
                    path: {"a": [1, None], "b": True, "c": "x", "d": date(2025, 1, 1)}
                }
            }
        )
    )
    two = ProposalSpec.model_validate(
        _payload(
            intervention={
                "patch": {
                    f" {path} ": {
                        "d": "2025-01-01",
                        "c": "x",
                        "b": True,
                        "a": [1.0, None],
                    }
                }
            }
        )
    )
    loader = lambda _: _base_pipeline()  # noqa: E731
    specs = cached_model_specs()
    keys = proposal_content_keys(one, base_loader=loader, specs=specs)
    assert {key[0] for key in keys} == {"lever"}
    assert keys == proposal_content_keys(two, base_loader=loader, specs=specs)


def test_cli_open_proposals_folder_rejects_a_repeat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _write(tmp_path / "2025-26-gw13-blend.yaml", _payload())
    open_dir = tmp_path / "open-proposals"
    args = SimpleNamespace(
        spec=spec,
        brief=None,
        data_dir=tmp_path,
        register=_empty_register(tmp_path),
        config=None,
        holdout_season="2025-26",
        allow_missing_brief=True,
        open_proposals=open_dir,
    )
    run_exp_validate_cli(args)  # missing folder: nothing to compare
    assert ": ok (" in capsys.readouterr().out
    _write(open_dir / "7" / "2025-26-gw13-same.yaml", _payload())
    with pytest.raises(SystemExit) as exited:
        run_exp_validate_cli(args)
    assert exited.value.code == 1
    assert "duplicate_content: same behaviour_hash and lever as open proposal" in (
        capsys.readouterr().err
    )


def test_unreadable_register_skips_the_content_rule(tmp_path: Path) -> None:
    result = _validate(_payload(), register_path=tmp_path / "missing.yaml")
    assert [i.rule for i in result.issues] == ["duplicate"]


def test_proposal_parse_cache_reloads_when_the_file_changes(tmp_path: Path) -> None:
    """Same bytes are reused; a rewrite is parsed again and still validated."""
    path = _write(tmp_path / "2025-26-gw13-blend.yaml", _payload())
    first = cached_load_proposal_spec(path)
    assert cached_load_proposal_spec(path) is first
    rewritten = _payload(hypothesis="A different claim about minutes.")
    _write(path, rewritten)
    second = cached_load_proposal_spec(path)
    assert second is not first
    assert second.hypothesis == rewritten["hypothesis"]
    result = _validate(rewritten, register_path=_empty_register(tmp_path))
    assert result.ok


def test_register_parse_cache_follows_file_bytes(tmp_path: Path) -> None:
    """A register edit is not served from the previous parse."""
    path = _empty_register(tmp_path)
    first = cached_load_experiment_register(path)
    assert cached_load_experiment_register(path) is first
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 2,
                "entries": [
                    {
                        "id": "only",
                        "hypothesis": "h",
                        "spec": "only.yaml",
                        "status": "revert",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    second = cached_load_experiment_register(path)
    assert second is not first
    assert [entry.id for entry in second.entries] == ["only"]
    missing = tmp_path / "missing.yaml"
    with pytest.raises(FileNotFoundError, match="experiment register not found"):
        cached_load_experiment_register(missing)
    bad = tmp_path / "bad.yaml"
    bad.write_text("entries: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        cached_load_experiment_register(bad)
    bad.write_text("schema_version: 2\nentries: []\n", encoding="utf-8")
    assert cached_load_experiment_register(bad).entries == []
