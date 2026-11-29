"""``decide_and_summarise`` drives stage 2 with the simulating producer (#494)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.backtest import decision_scorer
from fplt.backtest.component_experiment import resolve_arm_models
from fplt.backtest.exp_run import ExpRunResult, decide_and_summarise, run_experiment
from fplt.models.spec import ModelSpec
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.store.experiments import experiment_dir
from tests.unit.test_exp_run import _league, _write_eval


class _Sim:
    """Stub for ``simulate_arm_gw_nets``: treatment out-scores control."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def __call__(
        self,
        data_dir: Path,
        spec: ModelSpec,
        season: str,
        from_gw: int,
        to_gw: int,
        horizon: int,
        **_kw: Any,
    ) -> pl.DataFrame:
        self.calls.append((spec.name, season))
        bonus = 5 if spec.name == "dc_layered_v2" else 0
        gws = list(range(from_gw, to_gw + 1))
        return pl.DataFrame({"gw": gws, "net_points": [50 + bonus] * len(gws)}).cast(
            pl.Int64
        )


@pytest.fixture
def stage1(tmp_path: Path) -> tuple[Path, ExpRunResult]:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    result = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        batch_id="batch_20261129T020000Z_aaaaaa",
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_decide",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    return data_dir, result


def _with_survivor(result: ExpRunResult, selected: bool = True) -> ExpRunResult:
    screen = result.screen.with_columns(
        (pl.col("arm") == "treatment").and_(selected).alias("stage2_selected")
    )
    return dataclasses.replace(result, screen=screen)


def test_resolve_arm_models_control_first_with_override() -> None:
    models = resolve_arm_models(
        "dc_layered_v4",
        component="minutes",
        arms=[{"model": "dc_layered_v2"}],
        n_sims_override=40,
        arm_labels=["treatment"],
    )
    assert list(models) == ["control", "treatment"]
    assert models["treatment"].name == "dc_layered_v2"
    assert all(m.params["n_sims"] == 40 for m in models.values())


def test_stage1_result_carries_arm_models(stage1: tuple[Path, ExpRunResult]) -> None:
    _, result = stage1
    assert set(result.arm_models) == {"control", "treatment"}


def test_decision_simulates_survivors_and_writes_per_unit_once(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, result = stage1
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    outcome = decide_and_summarise(data_dir, _with_survivor(result))
    assert outcome is not None
    # Control + treatment on the one primary season; the holdout is not played
    # because the frozen manifest has no holdout window.
    assert sorted(sim.calls) == [
        ("dc_layered_v2", "2024-25"),
        ("dc_layered_v4", "2024-25"),
    ]
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    rows = PerUnitDiffSchema.validate(pl.read_parquet(results / "per_unit.parquet"))
    assert rows["treatment_arm"].to_list() == ["treatment"]
    assert rows["window"].to_list() == ["primary"]
    assert rows["stage"].to_list() == ["decision"]
    assert rows["diff"].to_list() == [5.0]
    assert (results / "verdict.json").is_file()
    assert (results / "summary.md").is_file()


def test_decided_experiment_is_not_resimulated(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, result = stage1
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    survivor = _with_survivor(result)
    assert decide_and_summarise(data_dir, survivor) is not None
    calls = len(sim.calls)
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    before = (results / "per_unit.parquet").read_bytes()
    assert decide_and_summarise(data_dir, survivor) is None
    assert len(sim.calls) == calls
    assert (results / "per_unit.parquet").read_bytes() == before


def test_existing_per_unit_is_left_untouched(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, result = stage1
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", _Sim())
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    (results / "per_unit.parquet").write_bytes(b"sentinel")
    assert decide_and_summarise(data_dir, _with_survivor(result)) is not None
    assert (results / "per_unit.parquet").read_bytes() == b"sentinel"


def test_no_survivors_simulates_nothing_and_writes_no_per_unit(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir, result = stage1
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    outcome = decide_and_summarise(data_dir, _with_survivor(result, selected=False))
    assert outcome is not None
    assert outcome.reason == "no stage-1 survivors"
    assert sim.calls == []
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    assert not (results / "per_unit.parquet").exists()
