"""``fplt exp run <proposal>``: proposal detection and stage-1 run (#502)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.component_experiment import CacheStats
from fplt.backtest.decision_series import UnhonouredPipelineFieldError
from fplt.backtest.exp_run import ExpRunResult, execute_stage1
from fplt.cli import main
from fplt.data.remote import Remote
from fplt.loop import exp_delivery, proposal_run, runner
from fplt.loop.proposal_run import (
    component_slot,
    is_proposal_ref,
    is_score_only,
    resolve_proposal_path,
    run_proposal_experiment,
    stage1_screen_metric,
    stage2_skip_reason,
    validate_proposal_ref,
)
from fplt.schemas.experiment_results import ArmMetricsSchema
from fplt.schemas.loop_ideas import ProposalSpec
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiments import (
    experiment_dir,
    is_stage1_arm_complete,
    list_experiment_ids,
    load_experiment_manifest,
)
from tests.experiment_support import builder_league_copy, stage1_cache_copy

_BLEND = "model.components.minutes.params.logistic_blend"
_LOCK = "a" * 64
_SHA = "deadbeef"


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "hypothesis": "Stronger logistic blend improves minutes Brier.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": "dc_layered_v4",
        "intervention": {"patch": {_BLEND: 0.8}},
        "measures": [{"stage": "component:minutes", "metrics": ["brier_60"]}],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {
                "stage": "season",
                "metric": "season_points",
                "window": "holdout",
            },
        },
        "est_cost_minutes": 5,
        "windows": {"primary": "2024-25:1-1"},
    }
    payload.update(overrides)
    return payload


def _write(folder: Path, payload: dict[str, Any], name: str = "p") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _league(tmp_path: Path) -> Path:
    return builder_league_copy(tmp_path / "data")


def test_resolve_by_path_and_by_stem(tmp_path: Path) -> None:
    path = _write(tmp_path / "props", _payload(), "gw13-blend")
    assert resolve_proposal_path(str(path)) == path
    assert resolve_proposal_path("gw13-blend", proposals_dir=tmp_path / "props") == path


def test_resolve_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope"):
        resolve_proposal_path("nope", proposals_dir=tmp_path)


def test_is_proposal_ref_recognises_proposals_only(tmp_path: Path) -> None:
    props = tmp_path / "props"
    proposal = _write(props, _payload(), "real")
    assert is_proposal_ref(str(proposal))
    assert is_proposal_ref("real", proposals_dir=props)

    eval_like = _write(props, {"name": "x", "control": "a", "treatment": "b"}, "ev")
    assert not is_proposal_ref(str(eval_like))
    assert not is_proposal_ref("missing", proposals_dir=props)

    broken = props / "broken.yaml"
    broken.write_text("{not: [valid", encoding="utf-8")
    assert not is_proposal_ref(str(broken))
    scalar = props / "scalar.yaml"
    scalar.write_text("- just\n- a list\n", encoding="utf-8")
    assert not is_proposal_ref(str(scalar))


def test_component_slot_for_patch_swap_and_sweep() -> None:
    assert component_slot(ProposalSpec.model_validate(_payload())) == "minutes"
    swap = _payload(intervention={"component_swap": {"slot": "minutes", "to": "x"}})
    assert component_slot(ProposalSpec.model_validate(swap)) == "minutes"
    sweep = _payload(intervention={"sweep": {_BLEND: [0.7, 0.8]}})
    assert component_slot(ProposalSpec.model_validate(sweep)) == "minutes"


@pytest.mark.parametrize("path", ["planner.horizon", "policy.hit_cost", "env.mc"])
def test_component_slot_rejects_non_component_interventions(path: str) -> None:
    """Planner / policy / env proposals need stage-2 series (#494)."""
    proposal = ProposalSpec.model_validate(_payload(intervention={"patch": {path: 5}}))
    with pytest.raises(ValueError, match="#494"):
        component_slot(proposal)


def _run(data_dir: Path, ref: str, **kwargs: Any):
    return run_proposal_experiment(
        data_dir,
        ref,
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_proposal",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
        **kwargs,
    )


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_run_proposal_e2e_manifest_results_and_resume(tmp_path: Path) -> None:
    """Real stage 1 on the builder league: proposal manifest, results, resume."""
    data_dir = stage1_cache_copy(tmp_path / "data", "minutes_blend")
    path = _write(tmp_path / "props", _payload(), "gw13-blend")

    first = _run(data_dir, str(path))
    assert first.resumed is False
    ArmMetricsSchema.validate(first.arm_metrics)
    TwoStageScreenSchema.validate(first.screen)
    manifest = load_experiment_manifest(data_dir, first.experiment_id)
    assert manifest.flavour == "proposal"
    assert manifest.proposal_spec == "gw13-blend"
    assert manifest.stage1_n_sims == 40
    assert [a.role for a in manifest.arms] == ["control", "treatment"]
    assert manifest.gates["decision"]["type"] == "superiority"
    root = experiment_dir(data_dir, first.experiment_id)
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
    treatment = manifest.arms[1].arm
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "control")
    assert is_stage1_arm_complete(data_dir, first.experiment_id, treatment)
    assert set(first.arm_metrics["arm"].to_list()) == {"control", treatment}
    assert set(first.arm_models) == {"control", treatment}

    second = _run(data_dir, str(path))
    assert second.resumed is True
    assert second.experiment_id == first.experiment_id
    assert list_experiment_ids(data_dir) == [first.experiment_id]
    assert sum(second.cache.misses.values()) == 0
    assert set(second.arm_models) == {"control", treatment}


def test_run_proposal_by_stem(tmp_path: Path) -> None:
    data_dir = stage1_cache_copy(tmp_path / "data", "minutes_blend")
    props = tmp_path / "props"
    _write(props, _payload(), "by-stem")
    result = _run(data_dir, "by-stem", proposals_dir=props)
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.proposal_spec == "by-stem"
    assert isinstance(result.arm_metrics, pl.DataFrame)


def test_run_proposal_rejects_planner_intervention_before_submit(
    tmp_path: Path,
) -> None:
    data_dir = _league(tmp_path)
    path = _write(
        tmp_path / "props",
        _payload(intervention={"patch": {"planner.horizon": 5}}),
        "planner",
    )
    with pytest.raises(ValueError, match="#494"):
        _run(data_dir, str(path))
    assert list_experiment_ids(data_dir) == []


def test_run_proposal_rejects_unread_policy_field_before_submit(
    tmp_path: Path,
) -> None:
    """A component lever that also sets ``policy.max_hits`` fails, naming it.

    Before, stage 2 played such an arm with the control's policy.
    """
    data_dir = _league(tmp_path)
    path = _write(
        tmp_path / "props",
        _payload(intervention={"patch": {_BLEND: 0.8, "policy.max_hits": 3}}),
        "mixed",
    )
    with pytest.raises(UnhonouredPipelineFieldError, match="policy.max_hits"):
        _run(data_dir, str(path))
    assert list_experiment_ids(data_dir) == []
    with pytest.raises(UnhonouredPipelineFieldError, match="policy.max_hits"):
        validate_proposal_ref(str(path))


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_cli_exp_run_dispatches_proposals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = _league(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    path = _write(tmp_path / "props", _payload(), "cli-blend")
    argv = [
        "exp",
        "run",
        str(path),
        "--n-sims",
        "40",
        "--stage1-n-sims",
        "40",
        "--build-id",
        "cli_build",
    ]
    main(argv)
    out = capsys.readouterr().out
    exp_id = next(
        line.split("=", 1)[1]
        for line in out.splitlines()
        if line.startswith("experiment_id=")
    )
    assert "resumed=False" in out
    assert load_experiment_manifest(data_dir, exp_id).flavour == "proposal"
    main(argv)
    assert "resumed=True" in capsys.readouterr().out


def test_cli_exp_run_proposal_failure_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "data"))
    path = _write(
        tmp_path / "props",
        _payload(intervention={"patch": {"planner.horizon": 5}}),
        "bad",
    )
    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "run", str(path)])
    assert excinfo.value.code == 1


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_cli_exp_run_proposal_stage1_only_then_full_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = _league(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    measures = [
        {"stage": "component:minutes", "metrics": ["brier_60"]},
        {"stage": "season", "metrics": ["season_points"]},
    ]
    path = _write(tmp_path / "props", _payload(measures=measures), "cli-verdict")
    argv = ["exp", "run", str(path), "--n-sims", "40", "--stage1-n-sims", "40"]
    argv += ["--build-id", "cli_build"]
    main([*argv, "--stage1-only"])
    out = capsys.readouterr().out
    assert "verdict=" not in out
    (exp_id,) = list_experiment_ids(data_dir)
    results = experiment_dir(data_dir, exp_id) / "results"
    assert not (results / "verdict.json").exists()
    main(argv)
    out = capsys.readouterr().out
    # On the one-GW builder league the blend leaves brier_60 unchanged: stage 1
    # stops inconclusive (tied screen metric), never revert, and no crash.
    assert "verdict=inconclusive stopped_at=stage1" in out
    summary = (results / "summary.md").read_text()
    assert "components/brier_60 is identical" in summary
    verdict = json.loads((results / "verdict.json").read_text())
    assert verdict["overall"] == "inconclusive"
    assert "identical for control and every treatment arm" in verdict["reason"]


_SEASON_PRIMARY = {"stage": "season", "metric": "season_points", "window": "holdout"}


def _score_payload(**overrides: Any) -> dict[str, Any]:
    """Score-slot proposal screened on scoreline log-loss only (#601)."""
    fields: dict[str, Any] = {
        "hypothesis": "Faster DC decay improves scoreline log-loss.",
        "intervention": {"patch": {"model.components.score.params.xi": 0.01}},
        "measures": [{"stage": "component:score", "metrics": ["scoreline_logloss"]}],
        "gates": {
            "type": "superiority",
            "primary": _SEASON_PRIMARY,
            "gates": [{"stage": "component:score", "metric": "scoreline_logloss"}],
        },
    }
    fields.update(overrides)
    return _payload(**fields)


def _gated(gates: list[dict[str, str]]) -> ProposalSpec:
    return ProposalSpec.model_validate(
        _payload(
            gates={"type": "superiority", "primary": _SEASON_PRIMARY, "gates": gates}
        )
    )


def test_stage1_screen_metric_from_first_stage1_gate() -> None:
    assert stage1_screen_metric(ProposalSpec.model_validate(_payload())) is None
    assert stage1_screen_metric(_gated([])) is None
    assert stage1_screen_metric(_gated([{"stage": "decision", "metric": "x"}])) is None
    picked = _gated(
        [
            {"stage": "season", "metric": "season_points"},
            {"stage": " component:score ", "metric": "scoreline_logloss"},
            {"stage": "prediction", "metric": "mean_rps"},
        ]
    )
    assert stage1_screen_metric(picked) == ("components", "scoreline_logloss")
    pred = _gated([{"stage": "prediction", "metric": "mean_log_score"}])
    assert stage1_screen_metric(pred) == ("prediction", "mean_log_score")


def test_is_score_only_and_stage2_skip_reason() -> None:
    score = ProposalSpec.model_validate(_score_payload())
    assert is_score_only(score, "score")
    assert not is_score_only(score, "minutes")
    assert stage2_skip_reason(score) is not None
    with_season = ProposalSpec.model_validate(
        _score_payload(
            measures=[
                {"stage": "component:score", "metrics": ["scoreline_logloss"]},
                {"stage": "season", "metrics": ["season_points"]},
            ]
        )
    )
    assert not is_score_only(with_season, "score")
    assert stage2_skip_reason(with_season) is None
    decision = ProposalSpec.model_validate(
        _payload(measures=[{"stage": "decision", "metrics": ["xpts"]}])
    )
    assert stage2_skip_reason(decision) is None


@pytest.mark.parametrize(
    ("measures", "score_only"),
    [
        ([{"stage": "component:score", "metrics": ["scoreline_logloss"]}], True),
        (
            [
                {"stage": "component:score", "metrics": ["scoreline_logloss"]},
                {"stage": "prediction", "metrics": ["mean_rps"]},
            ],
            False,
        ),
    ],
)
def test_run_proposal_passes_score_only_and_screen_metric(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    measures: list[dict[str, Any]],
    score_only: bool,
) -> None:
    """Auto score-only on/off and the declared metric reach ``execute_stage1``."""
    captured: dict[str, Any] = {}

    def fake_execute(data_dir: Path, exp_id: str, **kwargs: Any) -> ExpRunResult:
        captured.update(kwargs)
        return ExpRunResult(
            batch_id="b",
            experiment_id=exp_id,
            arm_metrics=pl.DataFrame(),
            screen=pl.DataFrame(),
            skipped_arms=(),
            cache=CacheStats(),
            stage1_n_sims=40,
            production_n_sims=None,
        )

    monkeypatch.setattr(proposal_run, "execute_stage1", fake_execute)
    data_dir = _league(tmp_path)
    path = _write(tmp_path / "props", _score_payload(measures=measures), "score")
    result = _run(data_dir, str(path))
    assert captured["component"] == "score"
    assert captured["score_only"] is score_only
    assert captured["screen_metric"] == ("components", "scoreline_logloss")
    assert result.stage2_skip_reason is not None  # no season measure


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_run_score_only_proposal_screens_declared_metric_and_resumes(
    tmp_path: Path,
) -> None:
    """Real score-only stage 1: no prediction rows, declared metric, resume."""
    data_dir = stage1_cache_copy(tmp_path / "data", "score_two_arm")
    path = _write(tmp_path / "props", _score_payload(), "score-real")
    first = _run(data_dir, str(path))
    assert first.screen_metric == "components/scoreline_logloss"
    assert first.stage2_skip_reason is not None
    assert set(first.arm_metrics["stage"].unique().to_list()) == {"components"}
    results = experiment_dir(data_dir, first.experiment_id) / "results"

    resumed = _run(data_dir, str(path))  # results already on disk
    assert resumed.resumed is True
    assert resumed.screen_metric == "components/scoreline_logloss"

    (results / "screen.parquet").unlink()  # rebuild the screen on resume
    rebuilt = _run(data_dir, str(path))
    assert rebuilt.screen_metric == "components/scoreline_logloss"
    assert (results / "screen.parquet").is_file()

    (results / "arm_metrics.parquet").unlink()  # resume from per-arm markers
    (results / "screen.parquet").unlink()
    markers = _run(data_dir, str(path))
    assert markers.screen_metric == "components/scoreline_logloss"
    TwoStageScreenSchema.validate(markers.screen)


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_missing_declared_metric_raises_including_on_resume(tmp_path: Path) -> None:
    """A minutes gate on a metric the run never emits fails loudly (#601)."""
    data_dir = stage1_cache_copy(tmp_path / "data", "minutes_blend")
    gates = {
        "type": "superiority",
        "primary": _SEASON_PRIMARY,
        "gates": [{"stage": "component:minutes", "metric": "not_a_metric"}],
    }
    path = _write(tmp_path / "props", _payload(gates=gates), "missing")
    with pytest.raises(ValueError, match="declared stage-1 screen metric"):
        _run(data_dir, str(path))
    # Arm markers are on disk now: the resume path raises too.
    with pytest.raises(ValueError, match="components/not_a_metric"):
        _run(data_dir, str(path))
    (exp_id,) = list_experiment_ids(data_dir)
    results = experiment_dir(data_dir, exp_id) / "results"
    ok = _run_metric(data_dir, exp_id, ("components", "brier_60"))
    assert ok.screen_metric == "components/brier_60"
    assert (results / "screen.parquet").is_file()
    # Results fully on disk: the declared metric is still checked.
    with pytest.raises(ValueError, match="components/not_a_metric"):
        _run_metric(data_dir, exp_id, ("components", "not_a_metric"))


def _run_metric(
    data_dir: Path, exp_id: str, screen_metric: tuple[str, str]
) -> ExpRunResult:
    manifest = load_experiment_manifest(data_dir, exp_id)
    treatment = manifest.arms[1].arm
    return execute_stage1(
        data_dir,
        exp_id,
        base="dc_layered_v4",
        component="minutes",
        window="2024-25:1-1",
        patches=[{_BLEND: 0.8}],
        labels=[treatment],
        batch_id="b",
        stage1_n_sims=40,
        production_n_sims=None,
        n_sims_override=40,
        screen_metric=screen_metric,
    )


def test_cli_skips_stage2_without_stage2_measure_and_publish_works(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``fplt exp run`` then ``publish`` for a stage-1-only proposal (#601)."""
    data_dir = _league(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    path = _write(tmp_path / "props", _payload(), "cli-stage1")
    main(["exp", "run", str(path), "--n-sims", "40", "--stage1-n-sims", "40"])
    out = capsys.readouterr().out
    assert "stage2_skipped=proposal declares no stage-2" in out
    assert "screen_metric=components/brier_60" in out
    assert "verdict=" not in out
    (exp_id,) = list_experiment_ids(data_dir)
    results = experiment_dir(data_dir, exp_id) / "results"
    assert not (results / "verdict.json").exists()
    assert "**NO VERDICT**" in (results / "summary.md").read_text()

    pushed: list[str] = []
    monkeypatch.setattr(runner, "push", lambda _r, _src, prefix: pushed.append(prefix))
    monkeypatch.setattr(
        runner, "push_replace", lambda _r, _src, key: pushed.append(key)
    )
    monkeypatch.setattr(runner, "lsf", lambda *_a, **_k: [])

    def no_upload(*_a: Any, **_k: Any) -> str:
        raise RuntimeError("offline")

    monkeypatch.setattr(exp_delivery, "upload_report", no_upload)
    sent: list[Any] = []
    line = runner.publish_experiment(
        data_dir,
        exp_id,
        spec="cli-stage1",
        minutes=3.0,
        lab=Remote(target="fplt:fplt-lab", kind="lab", env={}),
        ntfy_url="https://ntfy.example/topic",
        post=sent.append,
    )
    assert line.endswith("NO VERDICT")
    assert pushed[0] == f"experiments/exp={exp_id}"
    assert len(sent) == 1
    body = sent[0].data.decode()
    assert body != line  # the rendered summary, not the one-line fallback


def test_validate_proposal_ref_config_only(tmp_path: Path) -> None:
    """B6d: a proposal validates without a data dir; bad ones raise."""
    path = _write(tmp_path / "props", _payload(), "ok")
    assert validate_proposal_ref(str(path)) == "minutes"
    bad = _write(
        tmp_path / "props",
        _payload(intervention={"patch": {"planner.horizon": 5}}),
        "bad",
    )
    with pytest.raises(ValueError, match="#494"):
        validate_proposal_ref(str(bad))


def test_cli_exp_run_validate_only_proposal(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = tmp_path / "never_created"
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    path = _write(tmp_path / "props", _payload(), "cli-validate")
    main(["exp", "run", str(path), "--validate-only"])
    assert "kind=proposal slot=minutes" in capsys.readouterr().out
    assert not data_dir.exists()


# --- decision-only proposals skip stage 1 ----------------------------------

_CHIPS = "policy.chips.arm"
_SEASON_MEASURE = [{"stage": "season", "metrics": ["season_points"]}]


def _chip_payload(**overrides: Any) -> dict[str, Any]:
    return _payload(
        intervention={"sweep": {_CHIPS: ["off", "rule_based"]}},
        measures=_SEASON_MEASURE,
        **overrides,
    )


def _arms(intervention: dict[str, Any]) -> tuple[Any, list[Any]]:
    from fplt.loop.proposal_submit import resolve_proposal_arms

    spec = ProposalSpec.model_validate(_payload(intervention=intervention))
    return resolve_proposal_arms(spec)


@pytest.mark.parametrize(
    ("intervention", "decision_only"),
    [
        ({"patch": {_CHIPS: "off"}}, True),
        ({"patch": {"policy.chips.force_play": False}}, True),
        ({"sweep": {_CHIPS: ["off", "rule_based"]}}, True),
        ({"patch": {_BLEND: 0.8}}, False),  # model lever: two-stage
        ({"patch": {_BLEND: 0.8, _CHIPS: "off"}}, False),  # mixed: two-stage
        ({"patch": {"policy.max_hits": 3}}, False),  # not a decision-only path
    ],
)
def test_decision_only_reason_only_for_chip_only_arms(
    intervention: dict[str, Any], decision_only: bool
) -> None:
    control, treatments = _arms(intervention)
    reason = proposal_run.decision_only_reason(control, treatments)
    assert (reason is not None) is decision_only
    if reason is not None:
        assert "policy.chips" in reason


def test_decision_only_reason_none_without_treatments() -> None:
    control, _ = _arms({"patch": {_CHIPS: "off"}})
    assert proposal_run.decision_only_reason(control, []) is None


def test_decision_only_proposal_validates_as_decision(tmp_path: Path) -> None:
    path = _write(tmp_path / "props", _chip_payload(), "chips")
    assert validate_proposal_ref(str(path)) == "decision"


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        (
            {"measures": [{"stage": "component:minutes", "metrics": ["brier_60"]}]},
            "needs a decision / season measure",
        ),
        (
            {
                "gates": {
                    "type": "superiority",
                    "primary": {"stage": "season", "metric": "season_points"},
                    "gates": [{"stage": "component:minutes", "metric": "brier_60"}],
                }
            },
            "declares a stage-1 gate",
        ),
    ],
)
def test_decision_only_proposal_stage2_cannot_judge_is_refused(
    tmp_path: Path, overrides: dict[str, Any], match: str
) -> None:
    data_dir = _league(tmp_path)
    payload = _chip_payload()
    payload.update(overrides)
    path = _write(tmp_path / "props", payload, "bad_chips")
    with pytest.raises(ValueError, match=match):
        validate_proposal_ref(str(path))
    with pytest.raises(ValueError, match=match):
        _run(data_dir, str(path))
    assert list_experiment_ids(data_dir) == []


def test_model_and_mixed_proposals_keep_the_two_stage_flow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model and mixed levers still call ``execute_stage1``, never the skip."""
    calls: list[str] = []

    def fake_execute(data_dir: Path, exp_id: str, **kwargs: Any) -> ExpRunResult:
        calls.append(kwargs["component"])
        return ExpRunResult(
            batch_id="b",
            experiment_id=exp_id,
            arm_metrics=pl.DataFrame(),
            screen=pl.DataFrame(),
            skipped_arms=(),
            cache=CacheStats(),
            stage1_n_sims=40,
            production_n_sims=None,
        )

    def no_skip(*_a: object, **_k: object) -> ExpRunResult:
        raise AssertionError("stage 1 must not be skipped")

    monkeypatch.setattr(proposal_run, "execute_stage1", fake_execute)
    monkeypatch.setattr(proposal_run, "skip_stage1", no_skip)
    data_dir = _league(tmp_path)
    for name, patch in (
        ("model", {_BLEND: 0.8}),
        ("mixed", {_BLEND: 0.8, _CHIPS: "off"}),
    ):
        path = _write(tmp_path / "props", _payload(intervention={"patch": patch}), name)
        result = _run(data_dir, str(path))
        assert result.stage1_skip_reason is None
        manifest = load_experiment_manifest(data_dir, result.experiment_id)
        assert manifest.stage1_n_sims == 40
    assert calls == ["minutes", "minutes"]


class _ChipSim:
    """Stub ``simulate_arm_gw_nets``: records each arm's chip policy."""

    def __init__(self) -> None:
        self.chips: list[str] = []

    def __call__(
        self,
        _d: Path,
        _spec: Any,
        _season: str,
        from_gw: int,
        to_gw: int,
        _h: int,
        *,
        chips: Any = None,
        **_kw: Any,
    ) -> pl.DataFrame:
        arm = "off" if chips is None else chips.arm
        self.chips.append(arm)
        bonus = {"optimised": 0, "off": 3, "rule_based": 1}[arm]
        gws = list(range(from_gw, to_gw + 1))
        return pl.DataFrame({"gw": gws, "net_points": [50 + bonus] * len(gws)}).cast(
            pl.Int64
        )


@pytest.mark.timeout(120)
def test_decision_only_proposal_skips_stage1_and_records_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every chip arm reaches stage 2 unscreened; the skip is on every record."""
    from fplt.backtest import decision_scorer
    from fplt.backtest.exp_run import decide_and_summarise

    def no_stage1(*_a: object, **_k: object) -> ExpRunResult:
        raise AssertionError("stage 1 must be skipped")

    monkeypatch.setattr(proposal_run, "execute_stage1", no_stage1)
    sim = _ChipSim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    data_dir = _league(tmp_path)
    path = _write(tmp_path / "props", _chip_payload(), "chips")

    result = _run(data_dir, str(path))
    assert result.stage1_skip_reason is not None
    assert "policy.chips.arm" in result.stage1_skip_reason
    assert result.arm_metrics.is_empty()
    assert result.arm_chips is not None
    assert result.arm_chips["control"].arm == "optimised"
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.stage1_n_sims is None
    treatments = [a.arm for a in manifest.arms if a.role == "treatment"]
    assert len(treatments) == 2
    screen = TwoStageScreenSchema.validate(result.screen)
    rows = screen.filter(pl.col("arm") != "control")
    assert sorted(rows["arm"].to_list()) == sorted(treatments)
    assert set(rows["stop_reason"]) == {"stage1_skipped"}
    assert rows["stage2_selected"].all()
    assert not rows["stage1_pass"].any()
    assert rows["stage1_q"].null_count() == rows.height

    decision = decide_and_summarise(data_dir, result)
    assert decision is not None
    # Both treatment arms and the control were simulated on selection.
    assert {"off", "rule_based", "optimised"} <= set(sim.chips)
    assert "stage 1 skipped" in decision.reason
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    verdict = json.loads((results / "verdict.json").read_text())
    assert verdict["gates"][0]["stage"] == "stage1"
    assert verdict["gates"][0]["status"] == "skipped"
    assert "stage 1 skipped" in verdict["reason"]
    summary = (results / "summary.md").read_text()
    assert "Stage 1 skipped" in summary
    assert "| arm | effect | q | pass |" not in summary

    again = _run(data_dir, str(path))  # resume reuses the stored screen
    assert again.resumed is True
    assert again.experiment_id == result.experiment_id


# --- stage-2 planning horizon ----------------------------------------------


def test_stage2_horizon_is_left_out_of_the_hash_when_unset() -> None:
    """Existing proposals (no field) keep their ``proposal_hash``."""
    from fplt.loop.proposal_submit import proposal_hash, stage2_horizon
    from fplt.store.experiments import hash_eval_spec_payload

    raw = _chip_payload()
    unset = ProposalSpec.model_validate(raw)
    assert "stage2_horizon" not in unset.model_dump(mode="json")
    assert proposal_hash(unset) == hash_eval_spec_payload(
        ProposalSpec.model_validate(raw).model_dump(mode="json")
    )
    assert stage2_horizon(unset) == 1
    set3 = ProposalSpec.model_validate({**raw, "stage2_horizon": 3})
    assert set3.model_dump(mode="json")["stage2_horizon"] == 3
    assert proposal_hash(set3) != proposal_hash(unset)
    assert stage2_horizon(set3) == 3
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        ProposalSpec.model_validate({**raw, "stage2_horizon": 0})


class _HorizonSim:
    """Stub ``simulate_arm_gw_nets``: records the horizon each arm plays."""

    def __init__(self) -> None:
        self.horizons: list[int] = []

    def __call__(
        self,
        _d: Path,
        _spec: Any,
        _season: str,
        from_gw: int,
        to_gw: int,
        horizon: int,
        **_kw: Any,
    ) -> pl.DataFrame:
        self.horizons.append(horizon)
        gws = list(range(from_gw, to_gw + 1))
        return pl.DataFrame({"gw": gws, "net_points": [50] * len(gws)}).cast(pl.Int64)


@pytest.mark.parametrize(("declared", "played"), [(3, 3), (None, 1)])
@pytest.mark.timeout(120)
def test_stage2_plays_and_records_the_declared_horizon(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    declared: int | None,
    played: int,
) -> None:
    from fplt.backtest import decision_scorer
    from fplt.backtest.exp_run import decide_and_summarise

    sim = _HorizonSim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    data_dir = _league(tmp_path)
    extra = {} if declared is None else {"stage2_horizon": declared}
    path = _write(tmp_path / "props", _chip_payload(**extra), "chips_h")
    result = _run(data_dir, str(path))
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert manifest.horizon == played
    decide_and_summarise(data_dir, result)
    assert sim.horizons
    assert set(sim.horizons) == {played}
    summary = (
        experiment_dir(data_dir, result.experiment_id) / "results" / "summary.md"
    ).read_text()
    assert f"Stage-2 planning horizon: {played} week(s)" in summary
