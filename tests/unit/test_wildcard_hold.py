"""Wildcard hold value: calibration model, fit, gain series and terminal values."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.optimise import wildcard_hold as wh
from fplt.optimise.chip_gate import expected_max
from fplt.optimise.state import ChipInventory, SquadState
from fplt.optimise.wildcard_hold import (
    WildcardHold,
    WildcardHoldError,
    fit_wildcard_hold,
    load_wildcard_hold,
    wildcard_gain_series,
    wildcard_hold_config_path,
    wildcard_terminal_values,
    write_wildcard_hold,
)
from fplt.optimise.wildcard_value import WildcardValue
from fplt.schemas.wildcard_hold import WildcardGainSchema
from fplt.scoring.chips import ChipGrant, ChipRules

_RULES = ChipRules.for_season("2025-26")
_FIRST = ChipGrant(name="wildcard", window="first")
_SECOND = ChipGrant(name="wildcard", window="second")


def _hold(
    first: tuple[float, ...] = (0.0, 10.0),
    second: tuple[float, ...] = (0.0, 10.0),
    *,
    horizon: int = 3,
    margin: float = 1.0,
    placeholder: bool = False,
) -> WildcardHold:
    return WildcardHold.model_validate(
        {
            "margin": margin,
            "horizon": horizon,
            "provenance": {"placeholder": placeholder},
            "quantiles": {"first": first, "second": second},
        }
    )


def _inventory(played: list[dict[str, object]] | None = None) -> ChipInventory:
    return ChipInventory.model_validate(
        {
            "remaining": {"wildcard": 2, "freehit": 2, "bboost": 2, "3xc": 2},
            "played": played or [],
        }
    )


# --- model -----------------------------------------------------------------


def test_hold_value_is_zero_on_the_last_week_and_grows_with_weeks_left() -> None:
    hold = _hold()
    assert hold.hold_value("second", gameweek=38, stop=38) == 0.0
    # One week left: E[max(U(0, 10), 0)] = 5.
    assert hold.hold_value("second", gameweek=37, stop=38) == pytest.approx(5.0)
    # Two weeks: E[max(U(0, 10), 5)] = 0.5 * 5 + 0.5 * 7.5.
    assert hold.hold_value("second", gameweek=36, stop=38) == pytest.approx(6.25)
    assert hold.hold_value("second", gameweek=21, stop=38) > 9.0


@settings(max_examples=30)
@given(
    knots=st.lists(
        st.floats(min_value=-3.0, max_value=20.0), min_size=2, max_size=8
    ).map(sorted),
    gameweek=st.integers(min_value=20, max_value=38),
)
def test_hold_value_never_falls_as_weeks_remain(
    knots: list[float], gameweek: int
) -> None:
    hold = _hold(first=tuple(knots), second=tuple(knots))
    value = hold.hold_value("second", gameweek=gameweek, stop=38)
    earlier = hold.hold_value("second", gameweek=max(20, gameweek - 1), stop=38)
    assert value >= 0.0
    assert earlier >= value - 1e-12
    assert value <= max(max(knots), 0.0) + 1e-12


def test_threshold_applies_margin() -> None:
    hold = _hold(margin=0.5)
    assert hold.threshold("second", gameweek=37, stop=38) == pytest.approx(2.5)


def test_hold_value_refuses_unknown_window_and_bad_weeks() -> None:
    hold = _hold()
    with pytest.raises(WildcardHoldError, match="'third'"):
        hold.hold_value("third", gameweek=20, stop=38)
    with pytest.raises(ValueError, match="gameweek"):
        hold.hold_value("second", gameweek=39, stop=38)
    with pytest.raises(ValueError, match="gameweek"):
        hold.hold_value("second", gameweek=30, stop=29)


@pytest.mark.parametrize(
    ("first", "second", "match"),
    [
        ((0.0, 1.0), (0.0, 1.0, 2.0), "one length"),
        ((0.0,), (0.0,), "one length"),
        ((1.0, 0.0), (0.0, 1.0), "non-decreasing"),
        ((0.0, float("inf")), (0.0, 1.0), "finite"),
    ],
)
def test_quantiles_are_validated(
    first: tuple[float, ...], second: tuple[float, ...], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _hold(first, second)


def test_placeholder_warns(caplog: pytest.LogCaptureFixture) -> None:
    _hold(placeholder=True)
    assert "placeholder" in caplog.text


def test_yaml_round_trip(tmp_path: Path) -> None:
    hold = _hold((1.0, 2.0, 3.0), (0.5, 1.5, 9.0), margin=1.2)
    path = write_wildcard_hold(hold, tmp_path / "sub" / "wc.yaml")
    assert path.read_text(encoding="utf-8").startswith("# Wildcard hold")
    assert load_wildcard_hold(path) == hold


def test_load_refuses_a_non_mapping(tmp_path: Path) -> None:
    path = tmp_path / "wc.yaml"
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_wildcard_hold(path)


def test_config_path_is_under_configs_optimise() -> None:
    path = wildcard_hold_config_path("wildcard_hold_h3.yaml")
    assert path.parent.name == "optimise"
    assert path.parent.parent.name == "configs"


def test_shipped_calibration_loads_and_holds_past_gw21() -> None:
    hold = load_wildcard_hold(wildcard_hold_config_path("wildcard_hold_h3.yaml"))
    assert hold.horizon == 3
    assert not hold.provenance.placeholder
    assert set(hold.quantiles) == {"first", "second"}
    # Holding past GW21 is worth more than a typical (median) rebuild.
    median = hold.quantiles["second"][len(hold.quantiles["second"]) // 2]
    assert hold.hold_value("second", gameweek=21, stop=38) > median


# --- fit -------------------------------------------------------------------


def _gains(rows: list[tuple[str, int, str, int, float]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": season,
                "gw": gw,
                "window": window,
                "horizon": horizon,
                "gain": gain,
            }
            for season, gw, window, horizon, gain in rows
        ]
    )


def test_fit_takes_quantiles_of_full_horizon_gains_per_window() -> None:
    gains = _gains(
        [
            ("2024-25", 5, "first", 3, 2.0),
            ("2025-26", 6, "first", 3, 4.0),
            ("2025-26", 25, "second", 3, 1.0),
            ("2025-26", 26, "second", 3, 3.0),
            ("2025-26", 37, "second", 2, 50.0),  # short horizon: dropped
        ]
    )
    stamp = datetime(2027, 1, 1, tzinfo=UTC)
    hold = fit_wildcard_hold(
        gains,
        rules=_RULES,
        chip_rules_season="2025-26",
        horizon=3,
        margin=1.1,
        n_quantiles=3,
        created_at=stamp,
    )
    assert hold.quantiles == {"first": (2.0, 3.0, 4.0), "second": (1.0, 2.0, 3.0)}
    assert hold.margin == 1.1
    assert hold.horizon == 3
    assert hold.provenance.seasons == ("2024-25", "2025-26")
    assert hold.provenance.model_id == "m"
    assert hold.provenance.created_at == stamp


def test_fit_refuses_mixed_models_and_empty_windows() -> None:
    mixed = _gains([("2025-26", 5, "first", 3, 1.0)]).vstack(
        _gains([("2025-26", 25, "second", 3, 1.0)]).with_columns(
            pl.lit("other").alias("model_id")
        )
    )
    with pytest.raises(WildcardHoldError, match="one model id"):
        fit_wildcard_hold(mixed, rules=_RULES, chip_rules_season="2025-26", horizon=3)
    only_first = _gains([("2025-26", 5, "first", 3, 1.0)])
    with pytest.raises(WildcardHoldError, match="'second'"):
        fit_wildcard_hold(
            only_first, rules=_RULES, chip_rules_season="2025-26", horizon=3
        )


# --- gain series -----------------------------------------------------------


def _squad(owned: bool = True, played: list[dict[str, object]] | None = None):
    payload: dict[str, object] = {
        "bank": 0,
        "free_transfers": 1,
        "ft_bank_cap": 5,
        "owned": [{"player_key": k, "selling_price": 45} for k in range(15)]
        if owned
        else [],
        "chips": _inventory(played).model_dump(),
    }
    return SquadState.model_validate(payload)


def test_gain_series_measures_each_window_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[int, int, list[int]]] = []

    def fake(players, points, state, *, season, gameweeks, horizon, **kwargs):
        calls.append((int(gameweeks[0]), horizon, list(gameweeks)))
        assert "gw" not in players.columns
        return WildcardValue(
            gameweek=gameweeks[0],
            horizon=horizon,
            gain=float(gameweeks[0]) / 10,
            objective_wildcard=0.0,
            objective_no_wildcard=0.0,
            status_wildcard=None,
            status_no_wildcard=None,
            gap_wildcard=None,
            gap_no_wildcard=None,
        )

    monkeypatch.setattr(wh, "measure_wildcard_value", fake)
    candidates = pl.DataFrame({"gw": [1, 2, 19, 20, 38], "player_key": [1] * 5})
    points = pl.DataFrame({"player_key": [1], "step": [0], "xpts": [1.0]})
    states = {
        1: _squad(owned=False),  # draft: skipped
        2: _squad(),
        19: _squad(),
        20: _squad(),
        38: _squad(),
    }
    points_for = {
        2: (points, [2, 3, 4]),
        19: (points, [19, 20, 21]),
        20: (points, [20, 21, 22]),
        38: (points, [38]),
    }
    frame = wildcard_gain_series(
        states,
        candidates,
        points_for,
        model_id="m",
        season="2025-26",
        rules=_RULES,
        chip_rules_season="2025-26",
        horizon=3,
    )
    WildcardGainSchema.validate(frame)
    assert frame.select("gw", "window", "horizon").rows() == [
        (2, "first", 3),
        (19, "first", 3),
        (20, "second", 3),
        (38, "second", 1),
    ]
    assert frame["gain"].to_list() == pytest.approx([0.2, 1.9, 2.0, 3.8])
    assert [call[1] for call in calls] == [3, 3, 3, 1]


def test_gain_series_refuses_a_played_wildcard_and_missing_forecasts() -> None:
    played = [{"name": "wildcard", "gw": 3}]
    candidates = pl.DataFrame({"gw": [5], "player_key": [1]})
    kwargs: dict[str, object] = {
        "model_id": "m",
        "season": "2025-26",
        "rules": _RULES,
        "chip_rules_season": "2025-26",
        "horizon": 3,
    }
    with pytest.raises(WildcardHoldError, match="chips-off"):
        wildcard_gain_series({5: _squad(played=played)}, candidates, {}, **kwargs)  # type: ignore[arg-type]
    with pytest.raises(WildcardHoldError, match="no forecasts"):
        wildcard_gain_series({5: _squad()}, candidates, {}, **kwargs)  # type: ignore[arg-type]


def test_gain_series_empty_path_is_an_empty_valid_frame() -> None:
    frame = wildcard_gain_series(
        {1: _squad(owned=False)},
        pl.DataFrame({"gw": [1], "player_key": [1]}),
        {},
        model_id="m",
        season="2025-26",
        rules=_RULES,
        chip_rules_season="2025-26",
        horizon=3,
    )
    assert frame.is_empty()
    WildcardGainSchema.validate(frame)


# --- terminal values -------------------------------------------------------


def test_terminal_value_prices_the_open_window_at_the_horizon_end() -> None:
    hold = _hold(margin=2.0)
    values = wildcard_terminal_values(
        hold, rules=_RULES, inventory=_inventory(), horizon=[19, 20, 21]
    )
    # First window ends inside the horizon: an expiring Wildcard is played.
    assert values[_FIRST] == 0.0
    assert values[_SECOND] == pytest.approx(
        2.0 * hold.hold_value("second", gameweek=21, stop=38)
    )


def test_terminal_value_skips_spent_and_closed_windows() -> None:
    hold = _hold()
    played = [{"name": "wildcard", "gw": 21}]
    assert (
        wildcard_terminal_values(
            hold, rules=_RULES, inventory=_inventory(played), horizon=[25, 26, 27]
        )
        == {}
    )
    assert set(
        wildcard_terminal_values(
            hold, rules=_RULES, inventory=_inventory(), horizon=[5, 6, 7]
        )
    ) == {_FIRST}


def test_terminal_value_hand_check_one_week_left() -> None:
    hold = _hold(second=(0.0, 10.0))
    values = wildcard_terminal_values(
        hold, rules=_RULES, inventory=_inventory(), horizon=[35, 36, 37]
    )
    assert values[_SECOND] == pytest.approx(expected_max((0.0, 10.0), 0.0))


def test_terminal_value_refuses_a_longer_horizon_and_an_empty_one() -> None:
    hold = _hold(horizon=3)
    with pytest.raises(WildcardHoldError, match="3 steps"):
        wildcard_terminal_values(
            hold, rules=_RULES, inventory=_inventory(), horizon=[20, 21, 22, 23]
        )
    with pytest.raises(ValueError, match="non-empty"):
        wildcard_terminal_values(hold, rules=_RULES, inventory=_inventory(), horizon=[])
