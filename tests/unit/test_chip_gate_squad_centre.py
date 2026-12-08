"""Squad-centred chip hold gate (``ChipHoldGate.centre == "squad"``).

The fitted gain quantiles come from backtest squads, so their location does
not fit a real squad: a strong bench sits far above the fitted Bench Boost
median and a weak Free Hit pool far below it. ``centre: squad`` keeps the
fitted spread and moves the location to the squad's own forecast median.
The live sanity cases use the shipped calibration and the GW14 example
(BB bench 13-14 every week; FH gains 5.8, 5.8, 8.1, 3.8, 5.5 for GW15-19).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.optimise.chip_gate import (
    ChipGateConfigError,
    ChipHoldGate,
    GatedChip,
    load_chip_hold_gate,
    quantile_at,
    write_chip_hold_gate,
)
from fplt.optimise.chip_scheduler import schedule_chip_windows
from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.state import ChipInventory
from fplt.scoring.chips import ChipRules
from tests.builders import staged_fixtures

_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI = 51 (two 3-xPts starters are the weakest); bench = 8.
_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0, 7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))
_POOL_MID = 101  # Free Hit target: xPts 3 + g replaces a 3-xPts starter.
_FH_GAINS = (5.8, 5.8, 8.1, 3.8, 5.5)  # GW15-19, the live example
_BB_GAINS = (13.2, 13.8, 12.9, 14.1, 13.5)  # GW15-19, bench ~13-14
_BB_ONLY = {"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0}
_FH_ONLY = {"wildcard": 0, "freehit": 1, "bboost": 0, "3xc": 0}

_QUANTILES = st.lists(st.floats(0, 10), min_size=3, max_size=3).map(
    lambda steps: [float(v) for v in np.cumsum(steps)]
)


def _gate_body(
    normal: list[float] | None = None,
    landmark: list[float] | None = None,
    *,
    centre: str = "squad",
    p: float = 0.0,
    windows: tuple[str, ...] = ("first", "second"),
) -> dict[str, object]:
    pair = {
        "normal": normal if normal is not None else [4.0, 4.0, 4.0],
        "landmark": landmark if landmark is not None else [10.0, 10.0, 10.0],
    }
    return {
        "centre": centre,
        "provenance": {"placeholder": True},
        "quantiles": {
            chip: {window: pair for window in windows}
            for chip in ("bboost", "3xc", "freehit")
        },
        "p_landmark": {"double": [p] * 38, "blank": [p] * 38},
    }


def _gate(*args: list[float], **kwargs: object) -> ChipHoldGate:
    return ChipHoldGate.model_validate(_gate_body(*args, **kwargs))  # type: ignore[arg-type]


def _shipped(centre: str) -> ChipHoldGate:
    body = load_chip_hold_gate().model_dump()
    return ChipHoldGate.model_validate(body | {"centre": centre})


# --- quantile_at ---------------------------------------------------------------


def test_quantile_at_interpolates_linearly() -> None:
    assert quantile_at([0.0, 10.0], 0.5) == pytest.approx(5.0)
    assert quantile_at([0.0, 2.0, 10.0], 0.5) == 2.0
    assert quantile_at([0.0, 2.0, 10.0], 0.75) == pytest.approx(6.0)
    assert quantile_at([0.0, 2.0, 10.0], 0.0) == 0.0
    assert quantile_at([0.0, 2.0, 10.0], 1.0) == 10.0
    # The shipped 21-knot quantiles: the median is the 11th knot.
    normal = load_chip_hold_gate().quantiles["bboost"]["first"].normal
    assert quantile_at(normal, 0.5) == normal[10]


def test_quantile_at_errors() -> None:
    with pytest.raises(ValueError, match="two quantiles"):
        quantile_at([1.0], 0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        quantile_at([1.0, 2.0], 1.5)


# --- shifted hold value ------------------------------------------------------


@settings(max_examples=60, deadline=None)
@given(
    normal=_QUANTILES,
    landmark=_QUANTILES,
    p=st.floats(0, 1),
    gameweek=st.integers(2, 19),
    visible=st.sets(st.integers(2, 19), max_size=3),
)
def test_zero_shift_is_identity(
    normal: list[float],
    landmark: list[float],
    p: float,
    gameweek: int,
    visible: set[int],
) -> None:
    """``shift=0`` reproduces today's value exactly, in either centre mode."""
    calibrated = _gate(normal, landmark, centre="calibrated", p=p)
    squad = _gate(normal, landmark, centre="squad", p=p)
    kwargs = {"gameweek": gameweek, "stop": 19, "visible_landmarks": visible}
    base = calibrated.hold_value("bboost", "first", **kwargs)  # type: ignore[arg-type]
    assert calibrated.hold_value("bboost", "first", shift=0.0, **kwargs) == base  # type: ignore[arg-type]
    assert squad.hold_value("bboost", "first", shift=0.0, **kwargs) == base  # type: ignore[arg-type]


@settings(max_examples=60, deadline=None)
@given(
    normal=_QUANTILES,
    landmark=_QUANTILES,
    p=st.floats(0, 1),
    gameweek=st.integers(2, 19),
    low=st.floats(-20, 20),
    raise_by=st.floats(0, 20),
)
def test_threshold_rises_with_shift(
    normal: list[float],
    landmark: list[float],
    p: float,
    gameweek: int,
    low: float,
    raise_by: float,
) -> None:
    gate = _gate(normal, landmark, p=p)

    def threshold(shift: float) -> float:
        return gate.threshold(
            "bboost", "first", gameweek=gameweek, stop=19, shift=shift
        )

    assert threshold(low) <= threshold(low + raise_by) + 1e-9
    assert threshold(low) >= 0.0


@pytest.mark.parametrize("shift", [-50.0, -3.0, 0.0, 2.5, 40.0])
def test_last_week_hold_value_is_zero_for_any_shift(shift: float) -> None:
    gate = _gate([0.0, 6.0, 20.0], [5.0, 15.0, 40.0], p=0.3)
    assert gate.hold_value("bboost", "first", gameweek=19, stop=19, shift=shift) == 0.0


def test_shift_moves_point_masses_exactly() -> None:
    """Normal 4 / landmark 10 shifted by 3 behave as normal 7 / landmark 13."""
    shifted = _gate(p=0.5).hold_value(
        "bboost", "first", gameweek=17, stop=19, shift=3.0
    )
    moved = _gate([7.0] * 3, [13.0] * 3, p=0.5).hold_value(
        "bboost", "first", gameweek=17, stop=19
    )
    # V(18) = .5*13 + .5*7 = 10; V(17) = .5*13 + .5*max(7, 10) = 11.5.
    assert shifted == pytest.approx(moved) == pytest.approx(11.5)


def test_shifted_quantiles_floor_at_zero() -> None:
    """G = max(U(0, 10) - 5, 0): E = .5 * 0 + .5 * 2.5 = 1.25."""
    gate = _gate([0.0, 5.0, 10.0], [0.0, 5.0, 10.0])
    assert gate.hold_value(
        "bboost", "first", gameweek=18, stop=19, shift=-5.0
    ) == pytest.approx(1.25)
    # Every quantile below zero: the chip is worth nothing later.
    assert gate.hold_value("bboost", "first", gameweek=2, stop=19, shift=-11.0) == 0.0


# --- squad_shift ---------------------------------------------------------------


def test_squad_shift_is_median_gap() -> None:
    gate = _gate([0.0, 2.0, 10.0])
    assert gate.squad_shift("bboost", "first", [9.0, 1.0, 5.0]) == pytest.approx(3.0)
    assert gate.squad_shift("bboost", "first", [6.0]) == pytest.approx(4.0)
    assert gate.squad_shift("bboost", "first", [1.0, 2.0]) == pytest.approx(-0.5)


def test_calibrated_centre_never_shifts() -> None:
    gate = _gate([0.0, 2.0, 10.0], centre="calibrated", windows=("first",))
    assert gate.squad_shift("bboost", "first", [9.0, 9.0]) == 0.0
    assert gate.squad_shift("bboost", "first", []) == 0.0
    assert gate.squad_shift("bboost", "second", [9.0]) == 0.0


def test_squad_shift_errors() -> None:
    gate = _gate(windows=("first",))
    with pytest.raises(ValueError, match="forecast gains for freehit/first"):
        gate.squad_shift("freehit", "first", [])
    with pytest.raises(ChipGateConfigError, match="window 'second'"):
        gate.squad_shift("freehit", "second", [3.0])


# --- config ----------------------------------------------------------------------


def test_shipped_config_stays_calibrated() -> None:
    assert load_chip_hold_gate().centre == "calibrated"
    assert ChipHoldGate.model_validate(_gate_body() | {"centre": "calibrated"})
    body = _gate_body()
    del body["centre"]
    assert ChipHoldGate.model_validate(body).centre == "calibrated"


def test_yaml_round_trip_keeps_centre(tmp_path: Path) -> None:
    gate = _shipped("squad")
    path = write_chip_hold_gate(gate, tmp_path / "gate.yaml")
    assert "centre: squad" in path.read_text(encoding="utf-8")
    assert load_chip_hold_gate(path) == gate


def test_unknown_centre_rejected(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text(yaml.safe_dump(_gate_body(centre="mean")), encoding="utf-8")
    with pytest.raises(ValidationError, match="centre"):
        load_chip_hold_gate(path)


# --- scheduler: the live sanity cases -----------------------------------------


def _players() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [*_OWNED, _POOL_MID],
            "team_key": [1 + i // 3 for i in range(15)] + [9],
            "position": [*_POSITIONS, "MID"],
        }
    )


def _bb_predictions(gains: dict[int, float]) -> pl.DataFrame:
    """Scale the squad so its bench (8 at scale 1) is ``gains[gw]``."""
    return pl.DataFrame(
        [
            {"gw": gw, "player_key": key, "xpts": xpts * gain / 8.0}
            for gw, gain in gains.items()
            for key, xpts in zip(_OWNED, _XPTS, strict=True)
        ]
    )


def _fh_predictions(gains: dict[int, float]) -> pl.DataFrame:
    """Pool MID at ``3 + gain`` lifts the best XI by exactly ``gain``."""
    rows = [
        {"gw": gw, "player_key": key, "xpts": xpts}
        for gw in gains
        for key, xpts in zip(_OWNED, _XPTS, strict=True)
    ]
    rows += [
        {"gw": gw, "player_key": _POOL_MID, "xpts": 3.0 + gain}
        for gw, gain in gains.items()
    ]
    return pl.DataFrame(rows)


def _weeks(gains: tuple[float, ...], first_gw: int) -> dict[int, float]:
    return {15 + i: g for i, g in enumerate(gains) if 15 + i >= first_gw}


def _schedule(
    gate: ChipHoldGate,
    predictions: pl.DataFrame,
    *,
    as_of_gw: int,
    remaining: dict[str, int],
    short_horizon: int = 3,
    force_play: bool = False,
    owned: list[int] | None = None,
) -> ChipUseWindows:
    return schedule_chip_windows(
        staged_fixtures(
            [
                {"season": "2025-26", "gw": gw, "team_h_key": 1, "team_a_key": 2}
                for gw in range(1, 39)
            ]
        ),
        season="2025-26",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=as_of_gw,
        short_horizon=short_horizon,
        predictions=predictions,
        player_teams=_players(),
        owned_player_keys=_OWNED if owned is None else owned,
        inventory=ChipInventory.model_validate({"remaining": remaining, "played": []}),
        force_play=force_play,
        hold_gate=gate,
    )


def _allowed(
    chip: GatedChip, centre: str, as_of_gw: int, **kwargs: object
) -> frozenset[int]:
    if chip == "freehit":
        predictions = _fh_predictions(_weeks(_FH_GAINS, as_of_gw))
        remaining = _FH_ONLY
    else:
        predictions = _bb_predictions(_weeks(_BB_GAINS, as_of_gw))
        remaining = _BB_ONLY
    windows = _schedule(
        _shipped(centre),
        predictions,
        as_of_gw=as_of_gw,
        remaining=remaining,
        **kwargs,  # type: ignore[arg-type]
    )
    return windows.allowed[chip]


def test_live_bench_boost_calibrated_plays_at_once() -> None:
    """Regression (bug:meaning): fitted BB median 4.3 vs bench 13-14.

    The calibrated thresholds (6.4 / 6.1 / 5.5 at GW15-17) sit far below
    this squad's bench, so the gate allows BB in every near week.
    """
    assert _allowed("bboost", "calibrated", 15) == frozenset({15, 16, 17})


def test_live_bench_boost_squad_centre_waits_for_late_half() -> None:
    """Squad thresholds GW15-17 = 15.7 / 15.3 / 14.7 hold BB; GW18 14.1 >= 13.8."""
    assert _allowed("bboost", "squad", 15) == frozenset()
    assert _allowed("bboost", "squad", 17) == frozenset({18, 19})
    assert _allowed("bboost", "squad", 19, short_horizon=1) == frozenset({19})


def test_live_free_hit_calibrated_holds_to_last_week() -> None:
    """Regression (bug:meaning): fitted FH median 9.8 vs squad gains 4-8.

    Calibrated thresholds 11.6 / 11.2 / 10.6 (GW15-17) exceed every forecast
    gain, so FH waits for the force-played last week.
    """
    assert _allowed("freehit", "calibrated", 15) == frozenset()
    assert _allowed("freehit", "calibrated", 17) == frozenset({19})


def test_live_free_hit_squad_centre_takes_above_median_week() -> None:
    """Squad median 5.8: GW15 (5.8 < 7.55) held; GW17 (8.1 >= 6.6) allowed."""
    assert _allowed("freehit", "squad", 15) == frozenset({17})
    assert _allowed("freehit", "squad", 17) == frozenset({17, 19})
    assert not _allowed("freehit", "squad", 15, short_horizon=1)


def test_squad_shift_reads_far_weeks() -> None:
    """Same near GW15-16 (H=2); weak far GW17-19 lower the median to 6."""
    gate = _shipped("squad")
    near = {15: 13.2, 16: 13.8}
    strong = _bb_predictions(near | {17: 12.9, 18: 14.1, 19: 13.5})
    weak = _bb_predictions(near | {17: 6.0, 18: 6.0, 19: 6.0})

    def allowed(predictions: pl.DataFrame) -> frozenset[int]:
        windows = _schedule(
            gate, predictions, as_of_gw=15, short_horizon=2, remaining=_BB_ONLY
        )
        return windows.allowed["bboost"]

    assert allowed(strong) == frozenset()
    assert allowed(weak) == frozenset({15, 16})


def test_single_forecast_week_counts_as_typical_week() -> None:
    """One forecast week is the squad median; BB's mean > median, so it holds.

    On the window's last week the hold value is 0 and it plays.
    """
    gate = _shipped("squad")
    only_now = _bb_predictions({15: 13.2})
    held = _schedule(gate, only_now, as_of_gw=15, short_horizon=1, remaining=_BB_ONLY)
    assert held.allowed["bboost"] == frozenset()
    last = _schedule(
        gate,
        _bb_predictions({19: 2.0}),
        as_of_gw=19,
        short_horizon=1,
        remaining=_BB_ONLY,
    )
    assert last.allowed["bboost"] == frozenset({19})


def test_second_half_grant_without_near_weeks_needs_no_shift() -> None:
    """At GW17 the second-half BB has no forecasts; it is held, not an error."""
    remaining = {"wildcard": 0, "freehit": 0, "bboost": 2, "3xc": 0}
    windows = _schedule(
        _shipped("squad"),
        _bb_predictions(_weeks(_BB_GAINS, 17)),
        as_of_gw=17,
        remaining=remaining,
    )
    assert windows.allowed["bboost"] == frozenset({18, 19})


def test_squad_centre_error_paths() -> None:
    gate = _gate(windows=("second",))
    with pytest.raises(ChipGateConfigError, match="window 'first'"):
        _schedule(
            gate,
            _bb_predictions(_weeks(_BB_GAINS, 15)),
            as_of_gw=15,
            remaining=_BB_ONLY,
        )
    with pytest.raises(ValueError, match="no forecasts for GW17"):
        _schedule(
            _shipped("squad"),
            _bb_predictions({15: 13.0, 16: 13.0}),
            as_of_gw=15,
            remaining=_BB_ONLY,
        )


def test_squad_centre_draft_holds() -> None:
    windows = _schedule(
        _shipped("squad"),
        _bb_predictions(_weeks(_BB_GAINS, 15)),
        as_of_gw=15,
        remaining=_BB_ONLY,
        owned=[],
    )
    assert windows.allowed["bboost"] == frozenset()
