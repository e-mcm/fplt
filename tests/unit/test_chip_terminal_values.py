"""Chip terminal values from the hold gate, and the ``valued`` chip arm."""

from __future__ import annotations

import polars as pl
import pytest

from fplt.optimise.chip_gate import ChipGateConfigError, ChipHoldGate
from fplt.optimise.chip_terminal import ChipTerminalValueError, chip_terminal_values
from fplt.optimise.decisions import simulate_decisions
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipGrant, ChipRules
from tests.builders import staged_fixtures

_SEASON = "2025-26"
_RULES = ChipRules.for_season(_SEASON)
_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI 51, bench (Bench Boost gain) 8, best player (Triple Captain gain) 7.
_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0, 7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))
_BENCH_GAIN = 8.0
_BB_ONLY = {"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0}
_ALL = {"wildcard": 2, "freehit": 2, "bboost": 2, "3xc": 2}
_BB1 = ChipGrant(name="bboost", window="first")
_BB2 = ChipGrant(name="bboost", window="second")


def _gate(
    *,
    bb: list[float] | None = None,
    bb_landmark: list[float] | None = None,
    margin: float = 1.0,
    centre: str = "calibrated",
) -> ChipHoldGate:
    normal = bb if bb is not None else [14.0] * 3
    landmark = bb_landmark if bb_landmark is not None else normal

    def pair(value: float) -> dict[str, list[float]]:
        return {"normal": [value] * 3, "landmark": [value] * 3}

    windows = ("first", "second")
    return ChipHoldGate.model_validate(
        {
            "margin": margin,
            "centre": centre,
            "provenance": {"placeholder": False},
            "quantiles": {
                "bboost": {
                    w: {"normal": normal, "landmark": landmark} for w in windows
                },
                "3xc": {w: pair(11.0) for w in windows},
                "freehit": {w: pair(35.0) for w in windows},
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


def _fixtures(doubles: tuple[int, ...] = ()) -> pl.DataFrame:
    """Every club plays once a week (no blanks); ``doubles`` add a 1 v 3."""
    rows = [
        {"season": _SEASON, "gw": gw, "team_h_key": home, "team_a_key": away}
        for gw in range(1, 39)
        for home, away in ((1, 2), (3, 4), (5, 6))
    ]
    rows += [
        {"season": _SEASON, "gw": gw, "team_h_key": 1, "team_a_key": 3}
        for gw in doubles
    ]
    return staged_fixtures(rows)


def _candidates() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": _OWNED,
            "team_key": [1 + i // 3 for i in range(15)],
            "position": _POSITIONS,
            "price": [50] * 15,
        }
    )


def _forecasts(gws: list[int]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"player_key": key, "gw": gw, "xpts": xpts}
            for gw in gws
            for key, xpts in zip(_OWNED, _XPTS, strict=True)
        ]
    )


def _inventory(
    remaining: dict[str, int], played: list[dict[str, object]] | None = None
):
    return ChipInventory.model_validate(
        {"remaining": remaining, "played": played or []}
    )


def _values(
    gate: ChipHoldGate | None,
    horizon: list[int],
    *,
    remaining: dict[str, int] = _BB_ONLY,
    played: list[dict[str, object]] | None = None,
    forecasts: pl.DataFrame | None = None,
    owned: list[int] = _OWNED,
    doubles: tuple[int, ...] = (),
) -> dict[ChipGrant, float]:
    return chip_terminal_values(
        gate,
        season=_SEASON,
        rules=_RULES,
        inventory=_inventory(remaining, played),
        horizon=horizon,
        fixtures=_fixtures(doubles),
        forecasts=forecasts if forecasts is not None else _forecasts(horizon),
        candidates=_candidates(),
        owned_player_keys=owned,
    )


# --- the value function ---------------------------------------------------------


def test_value_is_the_margin_times_hold_value_past_the_horizon() -> None:
    assert _values(_gate(), [5, 6, 7]) == {_BB1: pytest.approx(14.0)}
    assert _values(_gate(margin=0.5), [5, 6, 7]) == {_BB1: pytest.approx(7.0)}


def test_value_is_zero_when_the_window_ends_inside_the_horizon() -> None:
    assert _values(_gate(), [17, 18, 19]) == {_BB1: 0.0}
    # The window's last week alone: the chip cannot be held past it either.
    assert _values(_gate(), [19]) == {_BB1: 0.0}
    # A zero value needs no forecasts (nothing to centre on).
    empty = _forecasts([]).clear()
    assert _values(_gate(), [18, 19], forecasts=empty) == {_BB1: 0.0}


def test_value_never_falls_with_more_weeks_left() -> None:
    gate = _gate(bb=[0.0, 10.0, 20.0])
    values = [_values(gate, [gw, gw + 1, gw + 2])[_BB1] for gw in range(5, 18)]
    assert values[-1] == 0.0  # GW17-19: the window ends in the horizon
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))
    assert values[0] > values[-2] > 0.0  # spread quantiles: strictly more


def test_visible_double_past_the_horizon_raises_the_value() -> None:
    gate = _gate(bb=[14.0] * 3, bb_landmark=[20.0] * 3)
    assert _values(gate, [5, 6, 7])[_BB1] == pytest.approx(14.0)
    assert _values(gate, [5, 6, 7], doubles=(12,))[_BB1] == pytest.approx(20.0)
    # A double inside the horizon is the MILP's to use, not a held value.
    assert _values(gate, [5, 6, 7], doubles=(6,))[_BB1] == pytest.approx(14.0)


def test_squad_centre_shifts_the_quantiles_to_the_squad_gain() -> None:
    """The fitted median 14 moves to the squad's bench gain 8."""
    squad = _gate(centre="squad")
    assert _values(squad, [5, 6, 7])[_BB1] == pytest.approx(_BENCH_GAIN)
    # Gains over every forecast week left in the window, as the scheduler.
    later = _forecasts([5, 6, 7]).vstack(
        _forecasts(list(range(8, 20))).with_columns(pl.col("xpts") * 3.0)
    )
    assert _values(squad, [5, 6, 7], forecasts=later)[_BB1] == pytest.approx(
        3.0 * _BENCH_GAIN
    )
    # A draft (no owned squad) has no gains: the fitted quantiles, unshifted.
    assert _values(squad, [5, 6, 7], owned=[])[_BB1] == pytest.approx(14.0)


def test_only_gated_grants_with_a_use_left_and_an_open_window() -> None:
    values = _values(_gate(), [5, 6, 7], remaining=_ALL)
    assert set(values) == {
        ChipGrant(name=chip, window="first") for chip in ("bboost", "3xc", "freehit")
    }
    assert values[ChipGrant(name="3xc", window="first")] == pytest.approx(11.0)
    assert values[ChipGrant(name="freehit", window="first")] == pytest.approx(35.0)
    spent = _values(
        _gate(),
        [5, 6, 7],
        remaining={**_ALL, "bboost": 1},
        played=[{"name": "bboost", "gw": 3}],
    )
    assert _BB1 not in spent
    assert ChipGrant(name="3xc", window="first") in spent


def test_horizon_straddling_the_halves_values_each_window() -> None:
    values = _values(_gate(), [18, 19, 20], remaining={**_BB_ONLY, "bboost": 2})
    assert values == {_BB1: 0.0, _BB2: pytest.approx(14.0)}
    # A finished window is absent; the second half is open in the horizon.
    later = _values(_gate(), [21, 22, 23], remaining={**_BB_ONLY, "bboost": 2})
    assert later == {_BB2: pytest.approx(14.0)}


def test_value_errors_are_named() -> None:
    with pytest.raises(ChipTerminalValueError, match="needs a chip hold gate"):
        _values(None, [5, 6, 7])
    with pytest.raises(ChipTerminalValueError, match="no forecasts for GW7"):
        _values(_gate(), [5, 6, 7], forecasts=_forecasts([5, 6]))
    with pytest.raises(ValueError, match="non-empty horizon"):
        _values(_gate(), [])
    body = _gate().model_dump()
    body["quantiles"]["bboost"] = {"second": body["quantiles"]["bboost"]["second"]}
    with pytest.raises(ChipGateConfigError, match="window 'first'"):
        _values(ChipHoldGate.model_validate(body), [5, 6, 7])


def test_no_gated_chip_left_returns_empty() -> None:
    wildcard_only = {"wildcard": 2, "freehit": 0, "bboost": 0, "3xc": 0}
    assert _values(_gate(), [5, 6, 7], remaining=wildcard_only) == {}


# --- tiny world: optimised plays at step 0, valued holds -------------------------


def _state(decay: float = 0.9) -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": decay,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "purchase_price": 50, "selling_price": 50}
                for key in _OWNED
            ],
            "chips": {"remaining": _BB_ONLY, "played": []},
        }
    )


def _simulate(
    arm: str,
    *,
    gate: ChipHoldGate | None,
    force_play: bool = True,
    first_gw: int = 5,
    last_gw: int = 19,
) -> dict[int, str | None]:
    """Play GW``first_gw``–``last_gw`` at horizon 3; chip played per GW."""
    weeks = list(range(first_gw, last_gw + 1))
    frame = simulate_decisions(
        pl.concat(_candidates().with_columns(pl.lit(gw).alias("gw")) for gw in weeks),
        pl.concat(
            _forecasts([gw, gw + 1, gw + 2])
            .rename({"gw": "target_gw"})
            .with_columns(pl.lit(gw).alias("as_of_gw"))
            for gw in weeks
        ),
        pl.DataFrame(
            {
                "gw": [gw for gw in weeks for _ in _OWNED],
                "player_key": _OWNED * len(weeks),
                "actual_pts": [2] * (15 * len(weeks)),
            }
        ),
        _state(),
        model_id="m",
        season=_SEASON,
        gameweeks=weeks,
        horizon=3,
        chip_arm=arm,  # type: ignore[arg-type]
        fixtures=_fixtures(),
        force_play=force_play,
        chip_hold_gate=gate,
    )
    chips = frame.group_by("gw").agg(pl.col("chip").first()).sort("gw")
    return dict(zip(chips["gw"].to_list(), chips["chip"].to_list(), strict=True))


def _played(chips: dict[int, str | None]) -> list[tuple[int, str]]:
    return [(gw, chip) for gw, chip in chips.items() if chip is not None]


@pytest.mark.slow
def test_valued_arm_holds_bench_boost_until_the_window_last_weeks() -> None:
    """Flat weeks: the optimised arm plays at the first step; valued holds.

    Each deadline compares the bench gain 8 now with ``0.81 * 14`` held
    (decay 0.9, H=3), so valued holds while the half still extends past the
    horizon and plays at GW17, whose horizon ends the half (held value 0).
    Force-play no longer pins the half's last week there (every remaining
    week is in the horizon, so it is ``must_use``): the MILP keeps GW17,
    where flat gains weigh most under decay. The slice is
    those decision weeks: held value only falls as the window runs out
    (``test_value_never_falls_with_more_weeks_left``), so an earlier deadline
    holds at least as hard.
    """
    assert _played(_simulate("optimised", gate=None, last_gw=7)) == [(5, "bboost")]
    assert _played(
        _simulate("valued", gate=_gate(), force_play=False, first_gw=16)
    ) == [(17, "bboost")]
    assert _played(_simulate("valued", gate=_gate(), first_gw=16)) == [(17, "bboost")]


def test_valued_arm_needs_a_gate_and_weekly_windows() -> None:
    with pytest.raises(ValueError, match="'valued' needs chip_hold_gate"):
        _simulate("valued", gate=None, first_gw=19)
    with pytest.raises(ValueError, match="chip_hold_gate needs chip_arm='gated'"):
        _simulate("optimised", gate=_gate(), first_gw=19)
