"""``decide_and_summarise`` drives stage 2 with the simulating producer (#494)."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.backtest import decision_scorer
from fplt.backtest.component_experiment import (
    CachedFitPredictor,
    FitCacheAddress,
    cached_fit_predictor,
    resolve_arm_models,
)
from fplt.backtest.exp_run import ExpRunResult, decide_and_summarise
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.component_cache import LAYERED_COMPONENT_SLOTS
from fplt.models.composite import CompositePredictor
from fplt.models.pipeline_spec import PolicyChips
from fplt.models.spec import ModelSpec
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.store.experiments import experiment_dir, load_experiment_manifest
from fplt.types import GWKey
from tests.unit.test_exp_run import (
    _copy_stage1,
    _minutes_stage1_template,
)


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


@pytest.fixture(scope="module")
def _stage1_template() -> tuple[Path, ExpRunResult]:
    """The minutes stage-1 experiment, once per module."""
    return _minutes_stage1_template()


@pytest.fixture
def stage1(
    tmp_path: Path, _stage1_template: tuple[Path, ExpRunResult]
) -> tuple[Path, ExpRunResult]:
    """Isolated copy of the module stage-1 directory."""
    return _copy_stage1(tmp_path, _stage1_template)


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
    # Control + treatment on the one primary season, then the selected arm and
    # control re-tested on the standing holdout (the manifest has no re-test
    # window, so the EvalSpec default applies).
    assert sorted(sim.calls) == [
        ("dc_layered_v2", "2024-25"),
        ("dc_layered_v2", "2025-26"),
        ("dc_layered_v4", "2024-25"),
        ("dc_layered_v4", "2025-26"),
    ]
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    rows = PerUnitDiffSchema.validate(pl.read_parquet(results / "per_unit.parquet"))
    # One primary GW plus the 38-GW standing holdout, all from the selected arm.
    assert set(rows["treatment_arm"].to_list()) == {"treatment"}
    assert rows["window"].value_counts().sort("window").rows() == [
        ("holdout", 38),
        ("primary", 1),
    ]
    assert set(rows["stage"].to_list()) == {"decision"}
    assert set(rows["diff"].to_list()) == {5.0}
    assert (results / "verdict.json").is_file()
    assert (results / "summary.md").is_file()


def test_model_lever_plays_stage2_chips_off(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model-only experiment keeps ``arm_chips`` unset: stage 2 chips off."""
    data_dir, result = stage1
    assert result.arm_chips is None
    seen: list[object] = []

    def sim(*args: Any, chips: object = None, **kw: Any) -> pl.DataFrame:
        seen.append(chips)
        return _Sim()(*args, **kw)

    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    decide_and_summarise(data_dir, _with_survivor(result))
    assert seen
    assert set(seen) == {None}


def test_stage2_plays_each_arm_chip_policy(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ExpRunResult.arm_chips`` reaches every simulated arm by label."""
    data_dir, result = stage1
    chips = {
        "control": PolicyChips(arm="optimised"),
        "treatment": PolicyChips(arm="off"),
    }
    seen: dict[str, str] = {}

    def sim(
        _d: Path, spec: ModelSpec, *a: Any, chips: PolicyChips, **kw: Any
    ) -> pl.DataFrame:
        seen[spec.name] = chips.arm
        return _Sim()(_d, spec, *a, **kw)

    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    decide_and_summarise(
        data_dir, dataclasses.replace(_with_survivor(result), arm_chips=chips)
    )
    assert seen == {"dc_layered_v4": "optimised", "dc_layered_v2": "off"}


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
    # The builder window is one GW, so no arm was testable: inconclusive.
    assert outcome.label == "inconclusive"
    assert "loop.stage1_min_gws" in outcome.reason
    assert sim.calls == []
    results = experiment_dir(data_dir, result.experiment_id) / "results"
    assert not (results / "per_unit.parquet").exists()


class _ModelSpy(_Sim):
    """``_Sim`` that also records the ``model`` stage 2 passes per arm."""

    def __init__(self) -> None:
        super().__init__()
        self.models: dict[str, object] = {}

    def __call__(
        self,
        data_dir: Path,
        spec: ModelSpec,
        season: str,
        from_gw: int,
        to_gw: int,
        horizon: int,
        **kw: Any,
    ) -> pl.DataFrame:
        self.models[spec.name] = kw.get("model")
        return super().__call__(data_dir, spec, season, from_gw, to_gw, horizon)


def test_stage2_passes_cached_fit_predictors(
    stage1: tuple[Path, ExpRunResult], monkeypatch: pytest.MonkeyPatch
) -> None:
    """B6c: decide_and_summarise wires the stage-1 cache address into stage 2."""
    data_dir, result = stage1
    spy = _ModelSpy()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", spy)
    assert decide_and_summarise(data_dir, _with_survivor(result)) is not None
    assert set(spy.models) == {"dc_layered_v2", "dc_layered_v4"}
    for model in spy.models.values():
        assert isinstance(model, CachedFitPredictor)


def test_stage2_fit_reuses_every_stage1_component_fit(
    stage1: tuple[Path, ExpRunResult],
) -> None:
    """B6c: fitting stage 2's control at a stage-1 deadline is all cache hits."""
    data_dir, result = stage1
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    address = FitCacheAddress.from_manifest(manifest)
    assert address == FitCacheAddress(lockfile_hash=manifest.lockfile_hash)
    control = result.arm_models["control"]
    production = control.model_copy(update={"params": {**control.params, "n_sims": 80}})
    model = cached_fit_predictor(production, data_dir=data_dir, address=address)
    assert model is not None
    view = PITData(DataStore(data_dir)).view(GWKey("2024-25", 1))
    model.fit(view)
    assert sum(model.cache.misses.values()) == 0
    assert set(model.cache.hits) == set(LAYERED_COMPONENT_SLOTS)
    # Same predictions as a fresh fit (fits are deterministic; n_sims equal).
    fresh = CompositePredictor(production)
    fresh.fit(view)
    horizon = [GWKey("2024-25", 1)]
    assert model.predict(view, horizon).equals(fresh.predict(view, horizon))


def test_cached_fit_predictor_scope_and_delegation(
    stage1: tuple[Path, ExpRunResult], tmp_path: Path
) -> None:
    data_dir, result = stage1
    address = FitCacheAddress(lockfile_hash="b" * 64)
    plain = ModelSpec(name="rm", kind="rolling_mean", params={})
    assert cached_fit_predictor(plain, data_dir=data_dir, address=address) is None
    control = result.arm_models["control"]
    partial = control.model_copy(
        update={"components": {"score": control.components["score"]}}
    )
    assert cached_fit_predictor(partial, data_dir=data_dir, address=address) is None
    model = cached_fit_predictor(control, data_dir=data_dir, address=address)
    assert model is not None
    view = PITData(DataStore(data_dir)).view(GWKey("2024-25", 1))
    model.fit(view)
    # A different address misses, fits, and is cached for the next run.
    assert sum(model.cache.misses.values()) == len(LAYERED_COMPONENT_SLOTS)
    again = cached_fit_predictor(control, data_dir=data_dir, address=address)
    assert again is not None
    again.fit(view)
    assert sum(again.cache.hits.values()) == len(LAYERED_COMPONENT_SLOTS)
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = CachedFitPredictor.load(dest, control)
    assert isinstance(loaded, CompositePredictor)


def test_fit_cache_address_ignores_build_id(
    stage1: tuple[Path, ExpRunResult],
) -> None:
    """Content-keyed cache: the manifest build never changes the address."""
    data_dir, result = stage1
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    unpinned = manifest.model_copy(update={"build_id": None})
    rebuilt = manifest.model_copy(update={"build_id": "a_newer_build"})
    assert (
        FitCacheAddress.from_manifest(unpinned)
        == FitCacheAddress.from_manifest(rebuilt)
        == FitCacheAddress(lockfile_hash=manifest.lockfile_hash)
    )
