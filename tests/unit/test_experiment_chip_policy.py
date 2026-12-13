"""Experiment arms' ``policy.chips`` reach the stage-2 decision simulation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import polars as pl
import pytest

from fplt.backtest import decision_series
from fplt.backtest.component_experiment import CONTROL_ARM, resolve_arm_pipelines
from fplt.backtest.decision_engine import DecisionSpec, PrimaryMetric
from fplt.backtest.decision_scorer import DecisionSeriesProducer, DecisionWindow
from fplt.backtest.decision_series import (
    UnhonouredPipelineFieldError,
    decision_chip_policies,
    simulate_arm_gw_nets,
)
from fplt.backtest.exp_decide import decide_experiment
from fplt.backtest.ledger import ledger_path
from fplt.loop.config import LoopConfig
from fplt.models.pipeline_patch import apply_patch
from fplt.models.pipeline_spec import PipelineSpec, PolicyChips, pipeline_hash
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.optimise.chip_gate import chip_hold_gate_config_path
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest, ExperimentWindow
from fplt.schemas.two_stage_screening import (
    TWO_STAGE_SCREEN_COLUMNS,
    TwoStageScreenSchema,
)
from fplt.store.experiments import write_experiment_manifest
from tests.builders import (
    CHIP_WORLD_SEASON,
    stage_chip_world,
    write_chip_world_predictions,
)

_MODEL = "rolling_mean_v1"
_EXP = "exp_20261213T000000Z_chip01"
_DECISION = DecisionSpec(
    type="superiority",
    primary=PrimaryMetric(stage="decision", metric="season_points"),
)


def _base(arm: str = "optimised") -> PipelineSpec:
    spec = ModelSpec(name="m", kind="rolling_mean", params={}, seed=1)
    return PipelineSpec(model=spec, policy={"chips": {"arm": arm}})  # type: ignore[arg-type]


def _arm(base: PipelineSpec, patch: dict[str, Any]) -> PipelineSpec:
    specs = {"m": base.model} if isinstance(base.model, ModelSpec) else None
    return apply_patch(base, patch, specs=specs).pipeline


# --- decision_chip_policies -------------------------------------------------


def test_shared_chip_policy_plays_every_arm_chips_off() -> None:
    """A model-only lever keeps stage 2 chips off (identical to before)."""
    base = _base()
    arm = _arm(base, {"model.seed": 2})
    assert decision_chip_policies({"control": base, "t": arm}, control="control") is (
        None
    )


def test_chip_lever_plays_each_arm_own_policy() -> None:
    base = _base("optimised")
    off = _arm(base, {"policy.chips.arm": "off"})
    # ``policy.chips.hold_gate`` alone is not patchable on a base that leaves
    # it unset (the hash omits it), so the arm patches the whole mapping.
    gated = _arm(
        base,
        {
            "policy.chips": {
                "scheduler": "season_v1",
                "arm": "gated",
                "force_play": True,
                "hold_gate": "x.yaml",
            }
        },
    )
    chips = decision_chip_policies(
        {"control": base, "off": off, "gated": gated}, control="control"
    )
    assert chips is not None
    assert chips["control"].arm == "optimised"
    assert chips["off"].arm == "off"
    assert (chips["gated"].arm, chips["gated"].hold_gate) == ("gated", "x.yaml")


def test_force_play_alone_is_a_chip_lever() -> None:
    base = _base()
    arm = _arm(base, {"policy.chips.force_play": False})
    chips = decision_chip_policies({"control": base, "t": arm}, control="control")
    assert chips is not None
    assert chips["t"].force_play is False
    assert chips["control"].force_play is True


def test_mc_backend_is_read_through_the_model() -> None:
    base = _base()
    arm = _arm(base, {"env.mc_backend": "python"})
    assert decision_chip_policies({"control": base, "t": arm}, control="control") is (
        None
    )


@pytest.mark.parametrize(
    ("patch", "path"),
    [
        ({"policy.max_hits": 3}, "policy.max_hits"),
        ({"planner.horizon": 5}, "planner.horizon"),
        ({"policy.price_forecast": "flat"}, "policy.price_forecast"),
        ({"data.sources.fplcache": True}, "data.sources.fplcache"),
    ],
)
def test_unread_pipeline_field_raises_naming_it(
    patch: dict[str, Any], path: str
) -> None:
    base = _base()
    arm = _arm(base, {**patch, "policy.chips.arm": "off"})
    with pytest.raises(UnhonouredPipelineFieldError, match=rf"'t' sets {path}"):
        decision_chip_policies({"control": base, "t": arm}, control="control")


def test_chip_arm_the_simulator_lacks_raises_naming_the_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``ChipArmName`` that ``simulate_decisions`` does not implement fails loud."""
    monkeypatch.setattr(decision_series, "ChipArm", Literal["off", "optimised"])
    base = _base("optimised")
    arm = _arm(base, {"policy.chips.arm": "rule_based"})
    with pytest.raises(
        UnhonouredPipelineFieldError, match=r"policy.chips.arm='rule_based'"
    ):
        decision_chip_policies({"control": base, "t": arm}, control="control")


def test_resolve_arm_pipelines_matches_patched_arms_and_hashes() -> None:
    """Production + a model-only arm: hashes unchanged, stage 2 stays chips off."""
    from fplt.automation.production import load_production_pipeline

    production = load_production_pipeline()
    pipes = resolve_arm_pipelines(
        production,
        component="minutes",
        arms=[{"policy.chips.arm": "off"}],
        arm_labels=["t"],
    )
    assert list(pipes) == [CONTROL_ARM, "t"]
    assert pipeline_hash(pipes[CONTROL_ARM]) == pipeline_hash(production)
    assert pipes["t"].policy.chips.arm == "off"
    # Regression (bug:workflow): the live base names a hold-gate file, which
    # only a gate arm may carry; an arm-only patch must clear it, not fail.
    assert production.policy.chips.hold_gate is not None
    assert pipes["t"].policy.chips.hold_gate is None
    chips = decision_chip_policies(pipes, control=CONTROL_ARM)
    assert chips is not None
    assert chips[CONTROL_ARM] == production.policy.chips


# --- simulate_arm_gw_nets chip arguments ------------------------------------


def _ledger(root: Path) -> pl.DataFrame:
    """The chip world's forecasts with realised points (actual = rounded xpts)."""
    frame = pl.read_parquet(ledger_path(root))
    return frame.with_columns(
        pl.col("xpts").round(0).cast(pl.Int64).alias("actual_pts"),
        pl.lit(90, dtype=pl.Int64).alias("actual_minutes"),
    )


@pytest.fixture
def chip_world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    stage_chip_world(tmp_path)
    write_chip_world_predictions(tmp_path, _MODEL)
    ledger = _ledger(tmp_path)

    def fake_produce(*_a: object, **_k: object) -> SimpleNamespace:
        return SimpleNamespace(frame=ledger)

    monkeypatch.setattr(decision_series, "produce_ledger", fake_produce)
    return tmp_path


class _Spy:
    """Wrap ``simulate_decisions``: record kwargs and the decision frames."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.frames: list[pl.DataFrame] = []
        self._real = decision_series.simulate_decisions

    def __call__(self, *args: Any, **kwargs: Any) -> pl.DataFrame:
        self.calls.append(kwargs)
        frame = self._real(*args, **kwargs)
        self.frames.append(frame)
        return frame


def _spy(monkeypatch: pytest.MonkeyPatch) -> _Spy:
    spy = _Spy()
    monkeypatch.setattr(decision_series, "simulate_decisions", spy)
    return spy


def test_default_chips_give_the_pre_chip_policy_inputs(
    chip_world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``chips=None`` and an ``off`` policy pass exactly the legacy arguments."""
    spy = _spy(monkeypatch)
    spec = load_model_specs()[_MODEL]
    legacy = simulate_arm_gw_nets(chip_world, spec, CHIP_WORLD_SEASON, 1, 2, 1)
    off = simulate_arm_gw_nets(
        chip_world, spec, CHIP_WORLD_SEASON, 1, 2, 1, chips=PolicyChips(arm="off")
    )
    assert spy.calls[0].keys() == spy.calls[1].keys()
    assert "chip_arm" not in spy.calls[0]
    assert spy.frames[0].equals(spy.frames[1])
    assert legacy.equals(off)


def test_gated_policy_loads_its_hold_gate_file(
    chip_world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    gate = object()

    def fake_load(path: Path) -> object:
        seen.append(path)
        return gate

    monkeypatch.setattr(decision_series, "load_chip_hold_gate", fake_load)
    calls: list[dict[str, Any]] = []

    def fake_sim(*_a: Any, **kwargs: Any) -> pl.DataFrame:
        calls.append(kwargs)
        return pl.DataFrame()

    monkeypatch.setattr(decision_series, "simulate_decisions", fake_sim)
    spec = load_model_specs()[_MODEL]
    for arm, hold_gate in (
        ("gated", "chip_hold_gate_squad.yaml"),
        ("gated", None),
        ("valued", "chip_hold_gate_squad.yaml"),
    ):
        simulate_arm_gw_nets(
            chip_world,
            spec,
            CHIP_WORLD_SEASON,
            1,
            2,
            1,
            chips=PolicyChips.model_validate(
                {"arm": arm, "hold_gate": hold_gate, "force_play": False}
            ),
        )
    assert seen == [
        chip_hold_gate_config_path("chip_hold_gate_squad.yaml"),
        chip_hold_gate_config_path(None),
        chip_hold_gate_config_path("chip_hold_gate_squad.yaml"),
    ]
    assert calls[2]["chip_arm"] == "valued"
    assert calls[2]["chip_hold_gate"] is gate
    first = calls[0]
    assert first["chip_arm"] == "gated"
    assert first["chip_hold_gate"] is gate
    assert first["force_play"] is False
    assert set(first["fixtures"]["season"].to_list()) == {CHIP_WORLD_SEASON}
    assert sorted(first["fixture_cutoffs"]) == [1, 2]


# --- tiny world: off vs optimised end to end through stage 2 ---------------


def _manifest() -> ExperimentManifest:
    window = ExperimentWindow(
        role="primary", seasons=[CHIP_WORLD_SEASON], from_gw=1, to_gw=6
    )
    return ExperimentManifest(
        experiment_id=_EXP,
        flavour="proposal",
        question="chips",
        arms=[
            ExperimentArm(
                arm="control", role="control", spec_hash="a" * 64, spec_label="c"
            ),
            ExperimentArm(
                arm="t1", role="treatment", spec_hash="b" * 64, spec_label="t1"
            ),
        ],
        windows=[window],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        gates={"decision": _DECISION.model_dump(mode="json")},
        submitted_by="test",
        host="test",
        submitted_at=datetime(2026, 12, 13, tzinfo=UTC),
        proposal_spec="chip_arm_ab",
        proposal_hash="e" * 64,
        stage1_n_sims=2000,
        production_n_sims=10000,
    )


def _screen() -> pl.DataFrame:
    row = {
        "arm": "t1",
        "stop_stage": "stage2",
        "stop_reason": "stage2_complete",
        "stage1_effect": 0.0,
        "stage1_p": 0.01,
        "stage1_q": 0.02,
        "stage1_pass": True,
        "stage2_selected": True,
        "stage2_effect": None,
        "stage2_p": None,
        "schema_version": SCHEMA_VERSION,
    }
    return TwoStageScreenSchema.validate(
        pl.DataFrame([row], schema=TWO_STAGE_SCREEN_COLUMNS)
    )


@pytest.mark.slow
@pytest.mark.timeout(240)
def test_off_vs_optimised_arms_play_different_chips_and_reach_a_verdict(
    chip_world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two arms that differ only in ``policy.chips.arm``: chips differ per arm."""
    spy = _spy(monkeypatch)
    spec = load_model_specs()[_MODEL]
    control = PipelineSpec(model=_MODEL, policy={"chips": {"arm": "optimised"}})  # type: ignore[arg-type]
    treatment = apply_patch(control, {"policy.chips.arm": "off"}).pipeline
    chips = decision_chip_policies(
        {"control": control, "t1": treatment}, control="control"
    )
    assert chips is not None
    write_experiment_manifest(chip_world, _manifest())
    producer = DecisionSeriesProducer(
        data_dir=chip_world,
        experiment_id=_EXP,
        control=spec,
        arms={"t1": spec},
        selection=[DecisionWindow(CHIP_WORLD_SEASON, 1, 6)],
        holdout=None,
        horizon=1,
        chips=chips,
    )
    decision = decide_experiment(
        chip_world, _EXP, _screen(), producer, loop=LoopConfig(max_holdout_touches=1)
    )
    by_arm = {
        call.get("chip_arm", "off"): frame
        for call, frame in zip(spy.calls, spy.frames, strict=True)
    }
    assert set(by_arm) == {"optimised", "off"}
    played = {arm: set(frame["chip"].drop_nulls()) for arm, frame in by_arm.items()}
    assert played["off"] == set()
    assert played["optimised"]
    assert decision.verdict.overall in {"keep", "revert", "inconclusive"}
    # Selection ran on both arms' chip policies; the verdict stops at the
    # holdout because this tiny world has no holdout season.
    assert decision.stopped_at == "holdout"
    assert producer.per_unit_rows().height == 6


# --- stage-2 horizon must be reachable by the forecasts ---------------------


def _pred(pairs: list[tuple[int, int]]) -> pl.DataFrame:
    return pl.DataFrame(
        {"as_of_gw": [a for a, _ in pairs], "target_gw": [t for _, t in pairs]}
    )


def _fixtures(gws: list[int]) -> pl.DataFrame:
    return pl.DataFrame({"season": ["2024-25"] * len(gws), "gw": gws})


def test_require_horizon_forecasts_accepts_full_and_blank_targets() -> None:
    from fplt.backtest.decision_series import require_horizon_forecasts

    full = _pred([(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4)])
    require_horizon_forecasts(
        full,
        _fixtures([1, 2, 3, 4]),
        model_id="m",
        season="2024-25",
        gameweeks=[1, 2],
        horizon=3,
    )
    # GW3 is blank (no fixture): no rows needed for it.
    blank = _pred([(1, 1), (1, 2), (2, 2), (2, 4)])
    require_horizon_forecasts(
        blank,
        _fixtures([1, 2, 4]),
        model_id="m",
        season="2024-25",
        gameweeks=[1, 2],
        horizon=3,
    )
    # A deadline with no forecasts at all is left to require_forecasts.
    require_horizon_forecasts(
        _pred([(2, 2), (2, 3)]),
        _fixtures([1, 2, 3]),
        model_id="m",
        season="2024-25",
        gameweeks=[1, 2],
        horizon=2,
    )


def test_require_horizon_forecasts_names_the_missing_week() -> None:
    from fplt.backtest.decision_series import (
        HorizonNotHonouredError,
        require_horizon_forecasts,
    )

    short = _pred([(1, 1), (1, 2), (2, 2), (2, 3)])
    with pytest.raises(
        HorizonNotHonouredError,
        match=r"'m' has no 2024-25 GW3 forecasts made at the GW1",
    ):
        require_horizon_forecasts(
            short,
            _fixtures([1, 2, 3, 4]),
            model_id="m",
            season="2024-25",
            gameweeks=[1, 2],
            horizon=3,
        )


def test_chip_world_forecasts_honour_h2_and_refuse_h3(
    chip_world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The chip world forecasts one week ahead: H=2 plays, H=3 fails loudly."""
    from fplt.backtest.decision_series import HorizonNotHonouredError

    spy = _spy(monkeypatch)
    spec = load_model_specs()[_MODEL]
    simulate_arm_gw_nets(chip_world, spec, CHIP_WORLD_SEASON, 1, 2, 2)
    assert spy.calls[-1]["horizon"] == 2
    with pytest.raises(HorizonNotHonouredError, match="lower stage2_horizon"):
        simulate_arm_gw_nets(chip_world, spec, CHIP_WORLD_SEASON, 1, 2, 3)
    assert len(spy.calls) == 1  # refused before any solve
