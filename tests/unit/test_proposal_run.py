"""``fplt exp run <proposal>``: proposal detection and stage-1 run (#502)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.loop.proposal_run import (
    component_slot,
    is_proposal_ref,
    resolve_proposal_path,
    run_proposal_experiment,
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
from tests.builders import build_league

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
    root = tmp_path / "data"
    build_league(DataStore(root))
    return root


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


def test_run_proposal_e2e_manifest_results_and_resume(tmp_path: Path) -> None:
    """Real stage 1 on the builder league: proposal manifest, results, resume."""
    data_dir = _league(tmp_path)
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
    data_dir = _league(tmp_path)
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


def test_cli_exp_run_proposal_stage1_only_then_full_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = _league(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    path = _write(tmp_path / "props", _payload(), "cli-verdict")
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
    # A one-GW stage-1 screen has no survivors: stage 1 stops, no crash.
    assert "verdict=revert stopped_at=stage1" in out
    assert "no stage-1 survivors" in (results / "summary.md").read_text()
    verdict = json.loads((results / "verdict.json").read_text())
    assert verdict["overall"] == "revert"
    assert verdict["reason"] == "no stage-1 survivors"
