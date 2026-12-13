"""The opt-in ``forecast_valued`` chip arm: ``forecast``'s scheduler plus ``valued``'s
MILP chip terminal values, and the arm dispatch it shares with both."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.backtest.simulated_season import chip_arm_policies, run_chip_arm_sim_season
from fplt.cli import main
from fplt.models.pipeline_spec import PolicyChips
from fplt.optimise.chip_gate import ChipHoldGate, write_chip_hold_gate
from fplt.optimise.chip_windows import (
    FORECAST_SCORE_ARMS,
    HOLD_GATE_ARMS,
    TERMINAL_VALUE_ARMS,
    ChipArm,
    ChipUseWindows,
    chip_arm_model_id,
    parse_chip_arm_model_id,
)
from fplt.optimise.decisions import (
    DEFAULT_CHIP_ARMS,
    gated_arm_gate,
    live_chip_hold_gate_path,
    read_chip_windows,
    run_chip_decision_board,
    run_decisions,
    run_plan,
    simulate_decisions,
)
from fplt.optimise.state import SquadState
from fplt.scoring.chips import ChipGrant
from fplt.settings import get_settings
from tests.builders import CHIP_WORLD_SEASON
from tests.squad_builder import copy_chip_world, memo_plan_squad

_MODEL = "rolling_mean_v1"
_GATED = ("bboost", "3xc", "freehit")
# A legal fifteen of the chip world (club * 10 + slot), as in the gated tests.
_OWNED_KEYS = (10, 20, 11, 21, 31, 61, 62, 13, 23, 33, 43, 53, 44, 54, 64)
_SCHEDULER_ARMS: tuple[ChipArm, ...] = (
    "optimised",
    "gated",
    "valued",
    "forecast",
    "forecast_valued",
)


def _gate(value: float) -> ChipHoldGate:
    pair = {"normal": [value] * 3, "landmark": [value] * 3}
    return ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {
                chip: {w: pair for w in ("first", "second")} for chip in _GATED
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


def _owned_state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 100,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "hit_cost": 4,
            "decay": 0.9,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "selling_price": 40 + key // 10}
                for key in _OWNED_KEYS
            ],
        }
    )


class _Stop(Exception):
    """Ends a dispatch probe before any solve."""


# --- wiring ------------------------------------------------------------------------


def test_forecast_valued_arm_is_opt_in_with_its_own_ledger_id() -> None:
    assert "forecast_valued" not in DEFAULT_CHIP_ARMS
    assert HOLD_GATE_ARMS == ("gated", "valued", "forecast_valued")
    assert TERMINAL_VALUE_ARMS == ("valued", "forecast_valued")
    assert FORECAST_SCORE_ARMS == ("forecast", "forecast_valued")
    model_id = chip_arm_model_id("abc", "forecast_valued")
    assert model_id == "abc::chip_forecast_valued"
    assert parse_chip_arm_model_id(model_id) == ("abc", "forecast_valued")
    assert parse_chip_arm_model_id("abc::chip_forecast") == ("abc", "forecast")


def test_policy_chips_takes_a_hold_gate_for_forecast_valued() -> None:
    chips = PolicyChips(arm="forecast_valued", hold_gate="chip_hold_gate.yaml")
    assert (chips.arm, chips.hold_gate) == ("forecast_valued", "chip_hold_gate.yaml")
    assert PolicyChips(arm="forecast_valued").hold_gate is None
    with pytest.raises(ValidationError, match="'forecast_valued'"):
        PolicyChips(arm="forecast", hold_gate="chip_hold_gate.yaml")


def test_gate_is_required_before_planning(tmp_path: Path) -> None:
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    assert gated_arm_gate(["forecast_valued"], "2025-26", path) == _gate(5.0)
    with pytest.raises(FileNotFoundError):
        gated_arm_gate(["forecast_valued"], "2025-26", tmp_path / "missing.yaml")
    with patch("fplt.optimise.decisions.DataStore") as store:
        with pytest.raises(FileNotFoundError):
            run_plan(
                tmp_path,
                _MODEL,
                "2025-26",
                1,
                1,
                chip_arm="forecast_valued",
                chip_hold_gate_path=tmp_path / "missing.yaml",
            )
        with pytest.raises(ValueError, match="'forecast_valued'"):
            run_plan(
                tmp_path,
                _MODEL,
                "2025-26",
                1,
                1,
                chip_arm="forecast",
                chip_hold_gate_path=path,
            )
    store.assert_not_called()
    with pytest.raises(ValueError, match="needs chip_hold_gate"):
        simulate_decisions(
            pl.DataFrame(),
            pl.DataFrame(),
            pl.DataFrame(),
            _owned_state(),
            model_id="m",
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            chip_arm="forecast_valued",
        )
    with pytest.raises(ValueError, match="no precomputed"):
        simulate_decisions(
            pl.DataFrame(),
            pl.DataFrame(),
            pl.DataFrame(),
            _owned_state(),
            model_id="m",
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            chip_arm="forecast_valued",
            chip_hold_gate=_gate(5.0),
            chip_windows=ChipUseWindows(),
        )


def test_plan_reads_the_loader_default_gate_for_forecast_valued(
    tmp_path: Path,
) -> None:
    """Only the live arm defaults to the live gate file; this arm is opt-in."""
    assert live_chip_hold_gate_path("forecast_valued", None) is None
    path = tmp_path / "gate.yaml"
    assert live_chip_hold_gate_path("forecast_valued", path) == path


def test_sim_season_policies_give_the_gate_to_forecast_valued(tmp_path: Path) -> None:
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    gate = _gate(5.0)
    policies = chip_arm_policies(
        preds,
        base_model_id="m",
        arms=["forecast", "forecast_valued"],
        chip_hold_gate=gate,
    )
    assert [(p.policy_id, p.chip_hold_gate) for p in policies] == [
        ("m::chip_forecast", None),
        ("m::chip_forecast_valued", gate),
    ]
    with pytest.raises(ValueError, match="'forecast_valued' needs chip_hold_gate"):
        chip_arm_policies(preds, base_model_id="m", arms=["forecast_valued"])
    with pytest.raises(FileNotFoundError):
        run_chip_arm_sim_season(
            tmp_path,
            _MODEL,
            "2025-26",
            1,
            2,
            1,
            arms=["forecast_valued"],
            chip_hold_gate_path=tmp_path / "missing.yaml",
        )


def test_board_passes_the_gate_to_forecast_valued(tmp_path: Path) -> None:
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    seen: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> Path:
        seen[str(kwargs["chip_arm"])] = kwargs["chip_hold_gate"]
        return tmp_path

    with (
        patch("fplt.optimise.decisions.run_decisions", side_effect=fake_run),
        patch(
            "fplt.optimise.decisions.read_decisions",
            return_value=pl.DataFrame(
                schema={"model_id": pl.Utf8, "season": pl.Utf8, "gw": pl.Int64}
            ),
        ),
        patch(
            "fplt.optimise.decisions.summarise_chip_decisions",
            return_value=pl.DataFrame(),
        ),
    ):
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            "2025-26",
            1,
            2,
            1,
            arms=["forecast", "valued", "forecast_valued"],
            chip_hold_gate_path=path,
        )
    assert seen == {
        "forecast": None,
        "valued": _gate(5.0),
        "forecast_valued": _gate(5.0),
    }


# --- arm dispatch pin (existing arms unchanged) -----------------------------------

# (scheduler gets the gate, forecast_scores, MILP terminal values) per arm.
_DISPATCH: dict[ChipArm, tuple[bool, bool, bool]] = {
    "optimised": (False, False, False),
    "gated": (True, False, False),
    "valued": (False, False, True),
    "forecast": (False, True, False),
    "forecast_valued": (False, True, True),
}


def _probe(arm: ChipArm, call: Any) -> tuple[bool, bool, bool]:
    """Run ``call`` up to the first solve and report how ``arm`` was dispatched."""
    seen: dict[str, object] = {}

    def windows(**kwargs: Any) -> ChipUseWindows:
        seen["gate"] = kwargs["hold_gate"] is not None
        seen["forecast"] = kwargs["forecast_scores"]
        return ChipUseWindows()

    def terminal(**kwargs: Any) -> dict[ChipGrant, float]:
        assert kwargs["hold_gate"] is not None
        seen["terminal"] = True
        raise _Stop

    with (
        patch("fplt.optimise.decisions._scheduled_windows", side_effect=windows),
        patch("fplt.optimise.decisions._valued_terminal_values", side_effect=terminal),
        patch("fplt.optimise.decisions.plan_squad", side_effect=_Stop),
        pytest.raises(_Stop),
    ):
        call()
    return (
        bool(seen["gate"]),
        bool(seen["forecast"]),
        bool(seen.get("terminal", False)),
    )


@pytest.mark.parametrize("arm", _SCHEDULER_ARMS)
def test_simulate_decisions_arm_dispatch(tmp_path: Path, arm: ChipArm) -> None:
    copy_chip_world(tmp_path)
    gate = _gate(5.0) if arm in HOLD_GATE_ARMS else None
    got = _probe(
        arm,
        lambda: run_decisions(
            tmp_path,
            _MODEL,
            CHIP_WORLD_SEASON,
            5,
            5,
            2,
            chip_arm=arm,
            chip_rules_season="2025-26",
            chip_hold_gate=gate,
        ),
    )
    assert got == _DISPATCH[arm]


@pytest.mark.parametrize("arm", _SCHEDULER_ARMS)
def test_run_plan_arm_dispatch(tmp_path: Path, arm: ChipArm) -> None:
    copy_chip_world(tmp_path)
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    got = _probe(
        arm,
        lambda: run_plan(
            tmp_path,
            _MODEL,
            CHIP_WORLD_SEASON,
            5,
            2,
            squad=_owned_state(),
            chip_arm=arm,
            chip_rules_season="2025-26",
            chip_hold_gate_path=path if arm in HOLD_GATE_ARMS else None,
            price_forecast_method=None,
        ),
    )
    assert got == _DISPATCH[arm]


# --- tiny chip world ---------------------------------------------------------------


@pytest.mark.slow
def test_run_plan_forecast_valued_is_forecast_windows_plus_valued_values(
    tmp_path: Path,
) -> None:
    """Scheduler windows equal ``forecast``'s; MILP terminal values ``valued``'s."""
    copy_chip_world(tmp_path)
    path = write_chip_hold_gate(_gate(1000.0), tmp_path / "gate.yaml")
    terminal: dict[str, object] = {}

    def plan(arm: ChipArm) -> Any:
        def spy(*args: Any, **kwargs: Any) -> Any:
            terminal[arm] = kwargs["chip_terminal_values"]
            return memo_plan_squad(*args, **kwargs)

        with patch("fplt.optimise.decisions.plan_squad", side_effect=spy):
            return run_plan(
                tmp_path,
                _MODEL,
                CHIP_WORLD_SEASON,
                5,
                2,
                squad=_owned_state(),
                chip_arm=arm,
                chip_rules_season="2025-26",
                chip_hold_gate_path=path if arm in HOLD_GATE_ARMS else None,
                price_forecast_method=None,
            )

    for arm in ("forecast", "valued", "forecast_valued"):
        plan(arm)
    logged = read_chip_windows(tmp_path)
    windows = {
        (arm, column): json.loads(
            logged.filter(pl.col("model_id").str.ends_with(f"::chip_{arm}"))[
                column
            ].item()
        )
        for arm in ("forecast", "forecast_valued")
        for column in ("allowed", "forced", "no_chip")
    }
    for column in ("allowed", "forced", "no_chip"):
        assert windows["forecast_valued", column] == windows["forecast", column]
    assert terminal["forecast"] is None
    assert terminal["forecast_valued"] == terminal["valued"]
    assert terminal["valued"] == {
        ChipGrant(name=chip, window="first"): 1000.0 for chip in _GATED
    }


# --- CLI ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "target", "formatter"),
    [
        (
            [
                "decisions",
                "--chip-board",
                "--season",
                "2025-26",
                "--models",
                _MODEL,
                "--summarise-only",
            ],
            "fplt.cli.run_chip_decision_board",
            "fplt.cli.format_chip_decision_scoreboard",
        ),
        (
            ["sim-season", "--season", "2025-26"],
            "fplt.cli.run_chip_arm_sim_season",
            "fplt.cli.format_simulated_season_report",
        ),
    ],
)
def test_cli_chip_arms_accept_forecast_valued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    target: str,
    formatter: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    gate_path = tmp_path / "gate.yaml"
    extra = [
        "--chip-arms",
        "valued",
        "forecast_valued",
        "--chip-hold-gate",
        str(gate_path),
    ]
    with patch(target) as run_mock, patch(formatter, return_value="board"):
        try:
            main([*argv, *extra])
        finally:
            get_settings.cache_clear()
    assert list(run_mock.call_args.kwargs["arms"]) == ["valued", "forecast_valued"]
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] == gate_path


def test_cli_plan_forwards_forecast_valued(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    get_settings.cache_clear()
    gate_path = tmp_path / "gate.yaml"
    argv = ["plan", "--model", _MODEL, "--season", "2025-26", "--gw", "3"]
    with patch(
        "fplt.cli.run_plan", return_value=(None, tmp_path, "report", "run")
    ) as run_mock:
        try:
            main(
                [
                    *argv,
                    "--chip-arm",
                    "forecast_valued",
                    "--chip-hold-gate",
                    str(gate_path),
                ]
            )
        finally:
            get_settings.cache_clear()
    assert run_mock.call_args.kwargs["chip_arm"] == "forecast_valued"
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] == gate_path
