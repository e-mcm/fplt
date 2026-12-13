"""The hold gate names its Free Hit measure; every consumer uses that measure."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest

from fplt.data.store import DataStore
from fplt.optimise import chip_gate
from fplt.optimise.chip_gate import (
    ChipHoldGate,
    chip_hold_gate_config_path,
    load_chip_hold_gate,
    write_chip_hold_gate,
)
from fplt.optimise.chip_outlook import build_chip_outlook
from fplt.optimise.chip_scheduler import schedule_chip_windows
from fplt.optimise.chip_terminal import chip_terminal_values
from fplt.optimise.chip_windows import ChipUseWindows, format_chip_use_windows
from fplt.optimise.decisions import (
    _free_hit_market_for,  # pyright: ignore[reportPrivateUsage]
    run_plan,
)
from fplt.optimise.free_hit_gain import (
    FreeHitMarket,
    FreeHitMarketError,
    free_hit_market,
)
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipGrant, ChipRules
from tests.builders import CHIP_WORLD_SEASON, stage_chip_world
from tests.squad_builder import copy_chip_world, memo_plan_squad

_RULES = ChipRules.for_season("2025-26")
_INVENTORY = ChipInventory(
    remaining={"wildcard": 2, "freehit": 2, "bboost": 2, "3xc": 2}
)
# A legal fifteen of the chip world (club * 10 + slot): 2 GK, 5 DEF, 5 MID,
# 3 FWD, at most three per club.
_OWNED = [10, 11, 13, 20, 21, 23, 31, 33, 34, 41, 43, 44, 51, 53, 54]
_HORIZON = [3, 4, 5]
_FH1 = ChipGrant(name="freehit", window="first")


def _pool() -> list[dict[str, Any]]:
    return [
        {
            "player_key": club * 10 + slot,
            "position": position,
            "team_key": club,
            "price": 40 + club,
            "xpts": float(club + (1 if position == "DEF" else 0)),
        }
        for club in range(1, 7)
        for slot, position in enumerate(("GK", "DEF", "DEF", "MID", "FWD"))
    ]


def _candidates() -> pl.DataFrame:
    return pl.DataFrame(_pool()).drop("xpts")


def _forecasts() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "player_key": row["player_key"],
                "gw": gw,
                "xpts": row["xpts"] * (1 + 0.1 * gw),
            }
            for row in _pool()
            for gw in range(3, 10)
        ]
    )


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> pl.DataFrame:
    root = tmp_path_factory.mktemp("chip_world")
    stage_chip_world(root)
    return DataStore(root).read("fixtures")


def _market(bank: int = 0) -> FreeHitMarket:
    return free_hit_market(
        _candidates(), selling={key: 40 + key // 10 for key in _OWNED}, bank=bank
    )


def _gate(value: float, *, measure: str, centre: str = "calibrated") -> ChipHoldGate:
    pair = {"normal": [value] * 3, "landmark": [value] * 3}
    return ChipHoldGate.model_validate(
        {
            "centre": centre,
            "provenance": {"placeholder": False, "free_hit_gain": measure},
            "quantiles": {
                chip: {w: pair for w in ("first", "second")}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


def _shipped(name: str) -> ChipHoldGate:
    return load_chip_hold_gate(chip_hold_gate_config_path(name))


# Values recorded on main before the measure existed (chip world, GW3).
_PINNED_TERMINAL = {
    "chip_hold_gate.yaml": {"3xc": 10.734621, "bboost": 7.836121, "freehit": 13.416228},
    "chip_hold_gate_squad.yaml": {
        "3xc": 14.456921,
        "bboost": 13.156021,
        "freehit": 33.979428,
    },
}
_PINNED_FH_THRESHOLD_GW3 = {
    "chip_hold_gate.yaml": 13.654054373463644,
    "chip_hold_gate_squad.yaml": 34.21725437346359,
}
_PINNED_WINDOWS = {
    "chip_hold_gate.yaml": "allowed=bboost:[4,5] freehit:[3,4,5] wildcard:[",
    "chip_hold_gate_squad.yaml": "allowed=wildcard:[",
}
_PINNED_NO_CHIP = {
    "chip_hold_gate.yaml": "no_chip=-",
    "chip_hold_gate_squad.yaml": "no_chip=3,4,5",
}


@pytest.mark.parametrize("name", ["chip_hold_gate.yaml", "chip_hold_gate_squad.yaml"])
def test_shipped_gates_keep_the_unconstrained_measure_and_values(
    name: str, fixtures: pl.DataFrame
) -> None:
    gate = _shipped(name)
    assert gate.free_hit_gain == "unconstrained"
    values = chip_terminal_values(
        gate,
        season=CHIP_WORLD_SEASON,
        rules=_RULES,
        inventory=_INVENTORY,
        horizon=_HORIZON,
        fixtures=fixtures,
        forecasts=_forecasts(),
        candidates=_candidates(),
        owned_player_keys=_OWNED,
    )
    assert {grant.name: value for grant, value in values.items()} == pytest.approx(
        _PINNED_TERMINAL[name], abs=1e-6
    )
    outlook = build_chip_outlook(
        season=CHIP_WORLD_SEASON,
        as_of_gw=3,
        rules=_RULES,
        inventory=_INVENTORY,
        forecasts=_forecasts(),
        candidates=_candidates(),
        owned_player_keys=_OWNED,
        fixtures=fixtures,
        windows=ChipUseWindows(),
        horizon=_HORIZON,
        plan_chips=[None] * 3,
        hold_gate=gate,
    )
    fh = outlook.filter((pl.col("chip") == "freehit") & (pl.col("gw") == 3))
    assert fh["gain"].item() == pytest.approx(24.7)
    assert fh["threshold"].item() == pytest.approx(_PINNED_FH_THRESHOLD_GW3[name])
    windows = schedule_chip_windows(
        fixtures,
        season=CHIP_WORLD_SEASON,
        rules=_RULES,
        as_of_gw=3,
        short_horizon=3,
        predictions=_forecasts(),
        player_teams=_candidates(),
        owned_player_keys=_OWNED,
        inventory=_INVENTORY,
        hold_gate=gate,
    )
    line = format_chip_use_windows(windows)
    assert line.startswith(_PINNED_WINDOWS[name])
    assert line.endswith(_PINNED_NO_CHIP[name])


def test_measure_round_trips_and_defaults(tmp_path: Path) -> None:
    gate = _gate(5.0, measure="feasible")
    assert gate.free_hit_gain == "feasible"
    path = write_chip_hold_gate(gate, tmp_path / "gate.yaml")
    assert "free_hit_gain: feasible" in path.read_text(encoding="utf-8")
    assert load_chip_hold_gate(path) == gate
    with pytest.raises(ValueError, match="free_hit_gain"):
        _gate(5.0, measure="optimistic")


def test_gated_scheduler_uses_the_gate_measure(fixtures: pl.DataFrame) -> None:
    """FH gains 24.7 (bound) vs 1.3 (feasible, no bank) against a gate of 10."""

    def schedule(gate: ChipHoldGate, market: FreeHitMarket | None) -> ChipUseWindows:
        return schedule_chip_windows(
            fixtures,
            season=CHIP_WORLD_SEASON,
            rules=_RULES,
            as_of_gw=3,
            short_horizon=3,
            predictions=_forecasts(),
            player_teams=_candidates(),
            owned_player_keys=_OWNED,
            inventory=_INVENTORY,
            hold_gate=gate,
            free_hit_market=market,
        )

    loose = schedule(_gate(10.0, measure="unconstrained"), None)
    assert loose.allowed["freehit"] == frozenset({3, 4, 5})
    feasible = schedule(_gate(10.0, measure="feasible"), _market())
    assert not feasible.allowed.get("freehit")
    with pytest.raises(FreeHitMarketError):
        schedule(_gate(10.0, measure="feasible"), None)


def test_terminal_values_use_the_gate_measure(fixtures: pl.DataFrame) -> None:
    def value(gate: ChipHoldGate, market: FreeHitMarket | None) -> float:
        return chip_terminal_values(
            gate,
            season=CHIP_WORLD_SEASON,
            rules=_RULES,
            inventory=_INVENTORY,
            horizon=_HORIZON,
            fixtures=fixtures,
            forecasts=_forecasts(),
            candidates=_candidates(),
            owned_player_keys=_OWNED,
            free_hit_market=market,
        )[_FH1]

    loose = value(_gate(10.0, measure="unconstrained", centre="squad"), None)
    feasible = value(_gate(10.0, measure="feasible", centre="squad"), _market())
    assert feasible < loose
    with pytest.raises(FreeHitMarketError):
        value(_gate(10.0, measure="feasible", centre="squad"), None)
    # ``calibrated`` reads no squad gains, so it needs no market.
    assert value(_gate(10.0, measure="feasible"), None) == value(
        _gate(10.0, measure="unconstrained"), None
    )


def test_outlook_uses_the_named_measure(fixtures: pl.DataFrame) -> None:
    def gain(**kwargs: Any) -> float:
        outlook = build_chip_outlook(
            season=CHIP_WORLD_SEASON,
            as_of_gw=3,
            rules=_RULES,
            inventory=_INVENTORY,
            forecasts=_forecasts(),
            candidates=_candidates(),
            owned_player_keys=_OWNED,
            fixtures=fixtures,
            windows=ChipUseWindows(),
            horizon=_HORIZON,
            plan_chips=[None] * 3,
            **kwargs,
        )
        row = outlook.filter((pl.col("chip") == "freehit") & (pl.col("gw") == 3))
        return float(row["gain"].item())

    assert gain() == pytest.approx(24.7)
    assert gain(free_hit_gain="feasible", free_hit_market=_market()) == (
        pytest.approx(1.3)
    )
    gate = _gate(10.0, measure="feasible")
    assert gain(hold_gate=gate, free_hit_market=_market()) == pytest.approx(1.3)
    with pytest.raises(ValueError, match="hold gate was fitted on 'feasible'"):
        gain(hold_gate=gate, free_hit_gain="unconstrained")


def test_market_for_deadline_only_when_feasible() -> None:
    state = SquadState.model_validate(
        {
            "bank": 7,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "hit_cost": 4,
            "decay": 0.9,
            "bench_weight": 0.0,
            "owned": [{"player_key": 10, "selling_price": 39}],
        }
    )
    assert _free_hit_market_for(None, _candidates(), state) is None
    unconstrained = _gate(1.0, measure="unconstrained")
    assert _free_hit_market_for(unconstrained, _candidates(), state) is None
    market = _free_hit_market_for(_gate(1.0, measure="feasible"), _candidates(), state)
    assert market is not None
    assert (market.bank, market.selling, market.prices[10]) == (7, {10: 39}, 41)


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
                {"player_key": key, "selling_price": 40 + key // 10} for key in _OWNED
            ],
        }
    )


@pytest.mark.slow
@pytest.mark.parametrize("arm", ["gated", "valued", "forecast_valued"])
def test_run_plan_feasible_gate_prices_the_free_hit(arm: str, tmp_path: Path) -> None:
    """The plan's scheduler, terminal values and outlook all get the squad market."""
    copy_chip_world(tmp_path)
    gate = _gate(10.0, measure="feasible", centre="squad")
    path = write_chip_hold_gate(gate, tmp_path / "gate.yaml")
    markets: list[FreeHitMarket] = []
    real = chip_gate.feasible_free_hit_points

    def spy(*args: Any, **kwargs: Any) -> float:
        markets.append(kwargs["market"])
        return real(*args, **kwargs)

    with (
        patch("fplt.optimise.chip_gate.feasible_free_hit_points", side_effect=spy),
        patch("fplt.optimise.decisions.plan_squad", side_effect=memo_plan_squad),
    ):
        *_, report, _run = run_plan(
            tmp_path,
            "rolling_mean_v1",
            CHIP_WORLD_SEASON,
            3,
            2,
            squad=_owned_state(),
            chip_arm=arm,  # type: ignore[arg-type]
            chip_rules_season="2025-26",
            chip_hold_gate_path=path,
            price_forecast_method=None,
        )
    assert "## Chip outlook" in report
    assert markets
    assert {market.bank for market in markets} == {100}
    assert all(
        market.selling == {k: 40 + k // 10 for k in _OWNED} for market in markets
    )
