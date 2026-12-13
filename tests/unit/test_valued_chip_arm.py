"""The ``valued`` chip arm: optimised scheduler plus gate-valued terminal values."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest

from fplt.backtest.simulated_season import chip_arm_policies, run_chip_arm_sim_season
from fplt.cli import main
from fplt.optimise.chip_gate import ChipHoldGate, write_chip_hold_gate
from fplt.optimise.chip_windows import HOLD_GATE_ARMS, chip_arm_model_id
from fplt.optimise.decisions import (
    DEFAULT_CHIP_ARMS,
    DEFAULT_LIVE_CHIP_ARM,
    gated_arm_gate,
    read_chip_windows,
    run_chip_decision_board,
    run_plan,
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


def test_valued_arm_is_the_live_default_and_needs_the_gate() -> None:
    assert chip_arm_model_id("abc", "valued") == "abc::chip_valued"
    assert "valued" not in DEFAULT_CHIP_ARMS
    assert DEFAULT_LIVE_CHIP_ARM == "valued"
    assert {"gated", "valued"} <= set(HOLD_GATE_ARMS)


def test_gated_arm_gate_loads_for_valued(tmp_path: Path) -> None:
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    assert gated_arm_gate(["off", "valued"], "2025-26", path) == _gate(5.0)
    with pytest.raises(FileNotFoundError):
        gated_arm_gate(["valued"], "2025-26", tmp_path / "missing.yaml")


def test_run_plan_valued_gate_errors_fail_before_planning(tmp_path: Path) -> None:
    with patch("fplt.optimise.decisions.DataStore") as store:
        with pytest.raises(ValueError, match="needs chip_arm='gated', 'valued'"):
            run_plan(
                tmp_path,
                _MODEL,
                "2025-26",
                1,
                1,
                chip_arm="optimised",
                chip_hold_gate_path=tmp_path,
            )
        with pytest.raises(FileNotFoundError):
            run_plan(
                tmp_path,
                _MODEL,
                "2025-26",
                1,
                1,
                chip_arm="valued",
                chip_hold_gate_path=tmp_path / "missing.yaml",
            )
    store.assert_not_called()


@pytest.mark.slow
def test_run_plan_valued_arm_keeps_optimised_windows_and_adds_values(
    tmp_path: Path,
) -> None:
    """Same scheduler windows as ``optimised``; the MILP gets the gate values."""
    copy_chip_world(tmp_path)
    path = write_chip_hold_gate(_gate(1000.0), tmp_path / "gate.yaml")
    seen: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["chip_terminal_values"])
        return memo_plan_squad(*args, **kwargs)

    def plan(arm: str, **kwargs: Any) -> Any:
        return run_plan(
            tmp_path,
            _MODEL,
            CHIP_WORLD_SEASON,
            5,
            2,
            squad=_owned_state(),
            chip_arm=arm,  # type: ignore[arg-type]
            chip_rules_season="2025-26",
            price_forecast_method=None,
            **kwargs,
        )

    with patch("fplt.optimise.decisions.plan_squad", side_effect=spy):
        optimised, *_ = plan("optimised")
        valued, _path, report, _run = plan("valued", chip_hold_gate_path=path)
    logged = read_chip_windows(tmp_path)
    windows = {
        (arm, column): json.loads(
            logged.filter(pl.col("model_id").str.ends_with(f"::chip_{arm}"))[
                column
            ].item()
        )
        for arm in ("optimised", "valued")
        for column in ("allowed", "forced")
    }
    for column in ("allowed", "forced"):
        assert windows["valued", column] == windows["optimised", column]
    forced = {chip for chip, weeks in windows["valued", "forced"].items() if weeks}
    assert seen == [
        None,
        {ChipGrant(name=chip, window="first"): 1000.0 for chip in _GATED},
    ]
    # The optimised arm plays allowed chips; valued plays only what the shared
    # scheduler forces, since no gain beats 0.9 * 1000 held.
    assert set(optimised.chips) & set(_GATED) - forced
    assert set(valued.chips) & set(_GATED) <= forced
    assert "## Chip outlook" in report


def test_cli_plan_forwards_valued_arm_and_gate_path(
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
            main([*argv, "--chip-arm", "valued", "--chip-hold-gate", str(gate_path)])
        finally:
            get_settings.cache_clear()
    assert run_mock.call_args.kwargs["chip_arm"] == "valued"
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] == gate_path


def test_board_passes_gate_to_gate_arms_only(tmp_path: Path) -> None:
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
            arms=["optimised", "gated", "valued"],
            chip_hold_gate_path=path,
        )
    assert seen == {"optimised": None, "gated": _gate(5.0), "valued": _gate(5.0)}


def test_chip_arm_policies_give_gate_to_valued() -> None:
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    gate = _gate(5.0)
    policies = chip_arm_policies(
        preds, base_model_id="m", arms=["optimised", "valued"], chip_hold_gate=gate
    )
    assert [(p.policy_id, p.chip_hold_gate) for p in policies] == [
        ("m::chip_optimised", None),
        ("m::chip_valued", gate),
    ]
    with pytest.raises(ValueError, match="'valued' needs chip_hold_gate"):
        chip_arm_policies(preds, base_model_id="m", arms=["valued"])


def test_sim_season_valued_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_chip_arm_sim_season(
            tmp_path,
            _MODEL,
            "2025-26",
            1,
            2,
            1,
            arms=["valued"],
            chip_hold_gate_path=tmp_path / "missing.yaml",
        )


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
def test_cli_chip_arms_accept_valued(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    target: str,
    formatter: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    gate_path = tmp_path / "gate.yaml"
    extra = ["--chip-arms", "optimised", "valued", "--chip-hold-gate", str(gate_path)]
    with patch(target) as run_mock, patch(formatter, return_value="board"):
        try:
            main([*argv, *extra])
        finally:
            get_settings.cache_clear()
    assert list(run_mock.call_args.kwargs["arms"]) == ["optimised", "valued"]
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] == gate_path
