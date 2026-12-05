"""Lazy decision-series scorer: selection first, holdout only for the winner."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.backtest import decision_scorer
from fplt.backtest.decision_scorer import (
    DecisionSeriesProducer,
    DecisionWindow,
    windows_from_manifest,
)
from fplt.backtest.exp_decide import decide_experiment
from fplt.loop.config import LoopConfig
from fplt.models.spec import ModelSpec
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest, ExperimentWindow
from fplt.schemas.two_stage_screening import (
    TWO_STAGE_SCREEN_COLUMNS,
    TwoStageScreenSchema,
)
from fplt.store.experiments import write_experiment_manifest

_TS = datetime(2026, 11, 29, 4, 0, tzinfo=UTC)
_EXP = "exp_20261129T040000Z_scr494"
_PRIMARY = ExperimentWindow(
    role="primary", seasons=["2023-24", "2024-25"], from_gw=1, to_gw=3
)
_HOLDOUT = ExperimentWindow(role="holdout", seasons=["2025-26"], from_gw=1, to_gw=3)


def _spec(name: str) -> ModelSpec:
    return ModelSpec(name=name, kind="rolling_mean", params={}, seed=1)


def _manifest(windows: list[ExperimentWindow]) -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id=_EXP,
        flavour="ab",
        question="q",
        arms=[
            ExperimentArm(
                arm="control", role="control", spec_hash="a" * 16, spec_label="c"
            ),
            ExperimentArm(
                arm="t1", role="treatment", spec_hash="b" * 16, spec_label="t"
            ),
        ],
        windows=windows,
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        gates={"min_coverage": 0.5},
        eval_spec="demo",
        eval_spec_hash="d" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
        stage1_n_sims=2000,
        production_n_sims=10000,
    )


class _Sim:
    """Stub for ``simulate_arm_gw_nets``: arm skill is its name's trailing int."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int | None]] = []

    def __call__(
        self,
        data_dir: Path,
        spec: ModelSpec,
        season: str,
        from_gw: int,
        to_gw: int,
        horizon: int,
        *,
        eval_seed: int | None = None,
        **_kw: Any,
    ) -> pl.DataFrame:
        self.calls.append((spec.name, season, eval_seed))
        skill = int(spec.name[-1])
        gws = list(range(from_gw, to_gw + 1))
        return pl.DataFrame(
            {"gw": gws, "net_points": [50 + skill * (g % 2 + 1) for g in gws]}
        ).cast(pl.Int64)


def _producer(
    tmp_path: Path, holdout: DecisionWindow | None = None
) -> DecisionSeriesProducer:
    return DecisionSeriesProducer(
        data_dir=tmp_path,
        experiment_id=_EXP,
        control=_spec("c0"),
        arms={"t1": _spec("a1"), "t2": _spec("a2")},
        selection=[DecisionWindow("2023-24", 1, 3), DecisionWindow("2024-25", 1, 3)],
        holdout=holdout,
        horizon=3,
    )


def test_windows_from_manifest_splits_selection_and_holdout() -> None:
    selection, holdout = windows_from_manifest(_manifest([_PRIMARY, _HOLDOUT]))
    assert selection == [
        DecisionWindow("2023-24", 1, 3),
        DecisionWindow("2024-25", 1, 3),
    ]
    assert holdout == DecisionWindow("2025-26", 1, 3)
    # No re-test window: the standing holdout season, full season (regression:
    # plain gated EvalSpecs ended "holdout not played" on every selection keep).
    assert windows_from_manifest(_manifest([_PRIMARY]))[1] == DecisionWindow(
        "2025-26", 1, 38
    )
    # ...unless that season is already being selected on.
    on_standing = ExperimentWindow(
        role="primary", seasons=["2025-26"], from_gw=1, to_gw=19
    )
    assert windows_from_manifest(_manifest([on_standing]))[1] is None
    # protocol: confirm (B2): the confirmation window is the re-test window.
    confirm = ExperimentWindow(
        role="confirm_retest", seasons=["2024-25"], from_gw=4, to_gw=6
    )
    selection, retest = windows_from_manifest(_manifest([_PRIMARY, confirm]))
    assert len(selection) == 2
    assert retest == DecisionWindow("2024-25", 4, 6)


def test_selection_series_pairs_each_arm_with_control_across_seasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    producer = _producer(tmp_path)
    series = producer.selection_series(["t1", "t2", "ghost"])
    assert set(series) == {"t1", "t2"}
    # skill gap g (1 or 2) times (gw % 2 + 1): gw1 -> 2, gw2 -> 1, gw3 -> 2
    assert series["t1"] == [1 * 2, 1 * 1, 1 * 2] * 2
    assert series["t2"] == [2 * 2, 2 * 1, 2 * 2] * 2
    # control simulated once per season (cached), not once per arm
    control_calls = [c for c in sim.calls if c[0] == "c0"]
    assert sorted(c[1] for c in control_calls) == ["2023-24", "2024-25"]
    # one shared CRN seed per season across all arms
    seeds: dict[str, set[int | None]] = {}
    for _, season, seed in sim.calls:
        seeds.setdefault(season, set()).add(seed)
    assert all(len(v) == 1 and None not in v for v in seeds.values())
    assert seeds["2023-24"] != seeds["2024-25"]
    # repeating the call does not re-simulate
    n_calls = len(sim.calls)
    producer.selection_series(["t1"])
    assert len(sim.calls) == n_calls


def test_holdout_is_not_simulated_until_requested(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    producer = _producer(tmp_path, DecisionWindow("2025-26", 1, 3))
    producer.selection_series(["t1", "t2"])
    assert all(season != "2025-26" for _, season, _ in sim.calls)
    assert producer.holdout_series("t2") == [4.0, 2.0, 4.0]
    holdout_calls = [c for c in sim.calls if c[1] == "2025-26"]
    assert sorted(c[0] for c in holdout_calls) == ["a2", "c0"]
    assert producer.holdout_series("ghost") == []


def test_holdout_series_empty_without_holdout_window(tmp_path: Path) -> None:
    assert _producer(tmp_path).holdout_series("t1") == []


def test_per_unit_rows_validate_and_cover_both_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", _Sim())
    producer = _producer(tmp_path, DecisionWindow("2025-26", 1, 3))
    empty = producer.per_unit_rows()
    assert empty.is_empty()
    PerUnitDiffSchema.validate(empty)
    producer.selection_series(["t1"])
    producer.holdout_series("t1")
    rows = PerUnitDiffSchema.validate(producer.per_unit_rows())
    assert set(rows["window"]) == {"primary", "holdout"}
    assert set(rows["stage"]) == {"decision"}
    assert rows.height == 9


def test_decide_experiment_touches_holdout_only_for_selected_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sim = _Sim()
    monkeypatch.setattr(decision_scorer, "simulate_arm_gw_nets", sim)
    write_experiment_manifest(tmp_path, _manifest([_PRIMARY, _HOLDOUT]))
    selection, holdout = windows_from_manifest(_manifest([_PRIMARY, _HOLDOUT]))
    producer = DecisionSeriesProducer(
        tmp_path,
        _EXP,
        _spec("c0"),
        {"t1": _spec("a1"), "t2": _spec("a2")},
        selection,
        holdout,
        3,
    )
    screen = _screen(["t1", "t2"])
    decision = decide_experiment(
        tmp_path, _EXP, screen, producer, loop=LoopConfig(max_holdout_touches=1)
    )
    assert decision.selected_arm == "t2"
    holdout_arms = {c[0] for c in sim.calls if c[1] == "2025-26"}
    assert holdout_arms == {"a2", "c0"}


def _screen(selected: list[str]) -> pl.DataFrame:
    rows = [
        {
            "arm": arm,
            "stop_stage": "stage2",
            "stop_reason": "stage2_complete",
            "stage1_effect": 0.01,
            "stage1_p": 0.01,
            "stage1_q": 0.02,
            "stage1_pass": True,
            "stage2_selected": arm in selected,
            "stage2_effect": None,
            "stage2_p": None,
            "schema_version": SCHEMA_VERSION,
        }
        for arm in ("t1", "t2")
    ]
    return TwoStageScreenSchema.validate(
        pl.DataFrame(rows, schema=TWO_STAGE_SCREEN_COLUMNS)
    )


def test_selection_series_empty_without_selection_windows(tmp_path: Path) -> None:
    producer = _producer(tmp_path)
    producer.selection = []
    assert producer.selection_series(["t1"]) == {}


class _Produced:
    def __init__(self, frame: pl.DataFrame) -> None:
        self.frame = frame


class _Ledger:
    """Stub ``produce_ledger``: xPts error is the spec name's trailing int."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, int, int | None]] = []

    def __call__(
        self,
        data_dir: Path,
        spec: ModelSpec,
        season: str,
        *,
        test_from_gw: int,
        test_to_gw: int,
        steps: int,
        eval_seed: int | None = None,
        **_kw: Any,
    ) -> _Produced:
        self.calls.append((spec.name, season, steps, eval_seed))
        err = float(spec.name[-1])
        gws = list(range(test_from_gw, test_to_gw + 1))
        n = len(gws)
        return _Produced(
            pl.DataFrame(
                {
                    "model_id": [spec.model_id] * n,
                    "horizon": [1] * n,
                    "target_season": [season] * n,
                    "target_gw": gws,
                    "player_key": [1] * n,
                    "xpts": [2.0 + err * (g % 2 + 1) for g in gws],
                    "actual_pts": [2.0] * n,
                    "actual_minutes": [90] * n,
                }
            )
        )


class _Store:
    def __init__(self, data_dir: Path) -> None:
        self.data_dir = data_dir

    def read(self, table: str) -> pl.DataFrame:
        return pl.DataFrame()


def _gate_stubs(monkeypatch: pytest.MonkeyPatch) -> _Ledger:
    ledger = _Ledger()
    monkeypatch.setattr(decision_scorer, "produce_ledger", ledger)
    monkeypatch.setattr(decision_scorer, "DataStore", _Store)
    monkeypatch.setattr(decision_scorer, "filter_decision_pool", lambda f, _s: f)
    return ledger


def test_selection_gate_series_pairs_arms_with_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _gate_stubs(monkeypatch)
    producer = _producer(tmp_path)
    producer.control = _spec("c1")
    series = producer.selection_gate_series(["t1", "t2", "ghost"], ["rmse", "mae"])
    assert set(series) == {"t1", "t2"}
    # control error 1*(g%2+1); t2 error 2*(g%2+1): d = control - treatment
    assert series["t2"]["rmse"] == pytest.approx([-2.0, -1.0, -2.0] * 2)
    assert series["t1"]["mae"] == pytest.approx([0.0] * 6)
    # one-step ledgers, control cached once per season, shared CRN seed
    assert {c[2] for c in ledger.calls} == {1}
    assert sorted(c[1] for c in ledger.calls if c[0] == "c1") == [
        "2023-24",
        "2024-25",
    ]
    seeds: dict[str, set[int | None]] = {}
    for _, season, _, seed in ledger.calls:
        seeds.setdefault(season, set()).add(seed)
    assert all(len(v) == 1 and None not in v for v in seeds.values())


def test_holdout_gate_series_only_with_holdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger = _gate_stubs(monkeypatch)
    assert _producer(tmp_path).holdout_gate_series("t1", ["rmse"]) == {}
    producer = _producer(tmp_path, DecisionWindow("2025-26", 1, 3))
    producer.selection_gate_series(["t1"], ["rmse"])
    assert all(c[1] != "2025-26" for c in ledger.calls)
    held = producer.holdout_gate_series("t2", ["rmse"])
    assert held["rmse"] == pytest.approx([-4.0, -2.0, -4.0])
    assert producer.holdout_gate_series("ghost", ["rmse"]) == {}
    assert producer.holdout_gate_series("t1", []) == {}


def test_gate_series_relabels_shared_model_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gate_stubs(monkeypatch)
    producer = _producer(tmp_path)
    # identical specs (same model_id) still pair control vs treatment
    producer.arms = {"t1": _spec("c0")}
    series = producer.selection_gate_series(["t1"], ["rmse"])
    assert series["t1"]["rmse"] == pytest.approx([0.0] * 6)


def test_gate_series_omits_arm_without_paired_gws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gate_stubs(monkeypatch)
    producer = _producer(tmp_path)
    producer.selection = []
    assert producer.selection_gate_series(["t1"], ["rmse"]) == {}


def test_gated_decision_through_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _gate_stubs(monkeypatch)
    manifest = _manifest([_PRIMARY, _HOLDOUT]).model_copy(
        update={"gates": {"min_coverage": 0.5, "gate": {"metric": "rmse"}}}
    )
    write_experiment_manifest(tmp_path, manifest)
    selection, holdout = windows_from_manifest(manifest)
    producer = DecisionSeriesProducer(
        tmp_path,
        _EXP,
        _spec("c2"),
        {"t1": _spec("a1"), "t2": _spec("a2")},
        selection,
        holdout,
        3,
    )
    decision = decide_experiment(
        tmp_path,
        _EXP,
        _screen(["t1", "t2"]),
        producer,
        loop=LoopConfig(stage1_min_gws=2),
        gate_scorer=producer,
    )
    assert decision.decision_source == "gate"
    # t1 (error 1) beats control (error 2) on selection and holdout; t2 ties
    assert (decision.label, decision.selected_arm) == ("keep", "t1")
    assert decision.stopped_at == "holdout"
    assert decision.holdout_touches == 1
    gates = {(g["stage"], g["arm"]): g["status"] for g in decision.verdict.gates}
    assert gates == {
        ("gate:selection", "t1"): "keep",
        ("gate:selection", "t2"): "inconclusive",
        ("gate:holdout", "t1"): "keep",
    }
    # the simulation path was never used
    assert producer.per_unit_rows().is_empty()
