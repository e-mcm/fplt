"""Points-based chip hold gate: gains, thresholds, config, scheduler mode."""

from __future__ import annotations

from itertools import combinations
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
    best_xi_points,
    chip_hold_gate_config_path,
    chip_points_gain,
    expected_max,
    load_chip_hold_gate,
    write_chip_hold_gate,
)
from fplt.optimise.chip_scheduler import (
    ChipOpportunity,
    schedule_chip_windows,
    windows_from_opportunities,
)
from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.decisions import _scheduled_windows, simulate_decisions
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipGrant, ChipRules
from tests.builders import staged_fixtures

_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI = 51 (GK 4; DEF 5,4,4,3; MID 6,5,5,3; FWD 7,5); bench = 8; captain 7.
_OWNED_XPTS = [4.0, 2.0]  # GK
_OWNED_XPTS += [5.0, 4.0, 4.0, 3.0, 2.0]  # DEF
_OWNED_XPTS += [6.0, 5.0, 5.0, 3.0, 2.0]  # MID
_OWNED_XPTS += [7.0, 5.0, 2.0]  # FWD
_OWNED = list(range(1, 16))
_BB_ONLY = {"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0}


def _pair(normal: float, landmark: float) -> dict[str, list[float]]:
    """Point-mass gains: E[max(G, v)] = max(constant, v)."""
    return {"normal": [normal] * 3, "landmark": [landmark] * 3}


def _gate_body(
    *,
    bb: float = 14.0,
    bb_landmark: float = 20.0,
    p_double: float = 0.0,
    margin: float = 1.0,
    windows: tuple[str, ...] = ("first", "second"),
) -> dict[str, object]:
    def by_window(normal: float, landmark: float) -> dict[str, object]:
        return {window: _pair(normal, landmark) for window in windows}

    return {
        "margin": margin,
        "provenance": {"placeholder": True},
        "quantiles": {
            "bboost": by_window(bb, bb_landmark),
            "3xc": by_window(11.0, 14.0),
            "freehit": by_window(35.0, 43.0),
        },
        "p_landmark": {"double": [p_double] * 38, "blank": [0.0] * 38},
    }


def _gate(**kwargs: object) -> ChipHoldGate:
    """Gate whose BB hold value is ``bb`` whenever a later week is left."""
    return ChipHoldGate.model_validate(_gate_body(**kwargs))  # type: ignore[arg-type]


def _positions() -> dict[int, str]:
    return dict(zip(_OWNED, _POSITIONS, strict=True))


def _valid_owned_xis() -> tuple[tuple[int, ...], ...]:
    """Every 11 of the owned 15 that meets the XI position floors.

    The squad's positions do not depend on the sampled xPts, so the
    brute-force oracle filters ``C(15, 11)`` once.
    """
    positions = _positions()
    valid: list[tuple[int, ...]] = []
    for xi in combinations(_OWNED, 11):
        counts = {"GK": 0, "DEF": 0, "MID": 0, "FWD": 0}
        for key in xi:
            counts[positions[key]] += 1
        if (
            counts["GK"] == 1
            and counts["DEF"] >= 3
            and counts["MID"] >= 2
            and counts["FWD"] >= 1
        ):
            valid.append(xi)
    return tuple(valid)


_VALID_OWNED_XIS = _valid_owned_xis()


def _owned_xpts() -> dict[int, float]:
    return dict(zip(_OWNED, _OWNED_XPTS, strict=True))


def _players() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": _OWNED,
            "team_key": [1 + i // 3 for i in range(15)],
            "position": _POSITIONS,
        }
    )


def _predictions(gws: range, overrides: dict[tuple[int, int], float] | None = None):
    rows = [
        {"gw": gw, "player_key": key, "xpts": (overrides or {}).get((gw, key), xpts)}
        for gw in gws
        for key, xpts in _owned_xpts().items()
    ]
    return pl.DataFrame(rows)


def _ordinary_fixtures(last_gw: int = 19, doubles: tuple[int, ...] = ()):
    rows = [
        {"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2}
        for gw in range(2, last_gw + 1)
    ]
    rows += [
        {"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 3}
        for gw in doubles
    ]
    return staged_fixtures(rows)


def _schedule(
    *,
    as_of_gw: int = 5,
    short_horizon: int = 3,
    predictions: pl.DataFrame | None = None,
    hold_gate: ChipHoldGate | None = None,
    remaining: dict[str, int] | None = None,
    fixtures: pl.DataFrame | None = None,
    force_play: bool = True,
    owned: list[int] | None = None,
    players: pl.DataFrame | None = None,
):
    near = range(as_of_gw, as_of_gw + short_horizon)
    return schedule_chip_windows(
        fixtures if fixtures is not None else _ordinary_fixtures(),
        season="2024-25",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=as_of_gw,
        short_horizon=short_horizon,
        predictions=predictions if predictions is not None else _predictions(near),
        player_teams=players if players is not None else _players(),
        owned_player_keys=_OWNED if owned is None else owned,
        inventory=ChipInventory.model_validate(
            {"remaining": remaining or _BB_ONLY, "played": []}
        ),
        force_play=force_play,
        hold_gate=hold_gate,
    )


# --- gains ----------------------------------------------------------------


def test_best_xi_and_bench_boost_gain_exact() -> None:
    xpts = _owned_xpts()
    assert best_xi_points(xpts, _positions(), _OWNED) == pytest.approx(51.0)
    gain = chip_points_gain(
        "bboost", xpts=xpts, positions=_positions(), owned=_OWNED, pool=[]
    )
    assert gain == pytest.approx(8.0)


def test_blank_owned_player_counts_zero() -> None:
    """A blanking starter (no forecast row) drops to the bench at 0 xPts."""
    xpts = _owned_xpts()
    del xpts[13]  # 7-xPts forward blanks: a 2-xPts bench player starts.
    positions = _positions()
    assert best_xi_points(xpts, positions, _OWNED) == pytest.approx(46.0)
    assert chip_points_gain(
        "bboost", xpts=xpts, positions=positions, owned=_OWNED, pool=[]
    ) == pytest.approx(6.0)
    assert chip_points_gain(
        "3xc", xpts=xpts, positions=positions, owned=_OWNED, pool=[]
    ) == pytest.approx(6.0)


def test_double_fixture_row_counts_in_full() -> None:
    """Player × GW rows already sum both fixtures of a double."""
    xpts = _owned_xpts() | {14: 12.0}  # second FWD doubles (6 + 6)
    gain = chip_points_gain(
        "3xc", xpts=xpts, positions=_positions(), owned=_OWNED, pool=[]
    )
    assert gain == pytest.approx(12.0)


def test_free_hit_gain_is_best_pool_xi_minus_owned_xi() -> None:
    positions = _positions() | {101: "FWD", 102: "MID"}
    xpts = _owned_xpts() | {101: 10.0, 102: 9.0}
    gain = chip_points_gain(
        "freehit", xpts=xpts, positions=positions, owned=_OWNED, pool=[101, 102]
    )
    # 101 and 102 replace the two 3-xPts starters (+7, +6).
    assert gain == pytest.approx(13.0)
    assert chip_points_gain(
        "freehit", xpts=xpts, positions=positions, owned=_OWNED, pool=[]
    ) == pytest.approx(0.0)


def test_best_xi_errors() -> None:
    with pytest.raises(ValueError, match="no GK/DEF/MID/FWD position"):
        best_xi_points({}, {}, [1])
    with pytest.raises(ValueError, match="no valid XI"):
        best_xi_points({}, _positions(), _OWNED[:10])
    only_gk_def = {key: "GK" if key < 3 else "DEF" for key in _OWNED}
    with pytest.raises(ValueError, match="no valid XI"):
        best_xi_points({}, only_gk_def, _OWNED)


def test_valid_owned_xis_match_the_position_filter() -> None:
    """The cached XI list is the filter the property test used to rerun."""
    positions = _positions()
    brute: list[tuple[int, ...]] = []
    for xi in combinations(_OWNED, 11):
        counts = {
            pos: sum(positions[key] == pos for key in xi)
            for pos in ("GK", "DEF", "MID", "FWD")
        }
        if (
            counts["GK"] == 1
            and counts["DEF"] >= 3
            and counts["MID"] >= 2
            and counts["FWD"] >= 1
        ):
            brute.append(xi)
    assert _VALID_OWNED_XIS == tuple(brute)
    assert _VALID_OWNED_XIS


@settings(max_examples=40, deadline=None)
@given(st.lists(st.integers(-2, 15), min_size=15, max_size=15))
def test_greedy_best_xi_matches_brute_force(values: list[int]) -> None:
    """Greedy XI equals exhaustive search over every valid 11 of the 15."""
    xpts = {key: float(v) for key, v in zip(_OWNED, values, strict=True)}
    best = max(sum(xpts[key] for key in xi) for xi in _VALID_OWNED_XIS)
    assert best_xi_points(xpts, _positions(), _OWNED) == pytest.approx(best)


# --- hold values (optimal stopping) --------------------------------------------


def test_expected_max_exact_on_small_cases() -> None:
    uniform = [0.0, 10.0]  # G ~ U(0, 10)
    assert expected_max(uniform, -1.0) == pytest.approx(5.0)  # the mean
    assert expected_max(uniform, 5.0) == pytest.approx(6.25)  # .5*5 + .5*7.5
    assert expected_max(uniform, 10.0) == pytest.approx(10.0)
    assert expected_max(uniform, 20.0) == pytest.approx(20.0)
    # Half the mass at 0, half U(0, 10): .5*5 + .5*(.5*5 + .5*7.5) = 5.625.
    assert expected_max([0.0, 0.0, 10.0], 5.0) == pytest.approx(5.625)
    assert expected_max([3.0, 3.0, 3.0], 1.0) == pytest.approx(3.0)
    with pytest.raises(ValueError, match="two quantiles"):
        expected_max([1.0], 0.0)


@settings(max_examples=40, deadline=None)
@given(
    steps=st.lists(st.floats(0, 5), min_size=2, max_size=8),
    floor=st.floats(-5, 40),
)
def test_expected_max_matches_numeric_integral(
    steps: list[float], floor: float
) -> None:
    quantiles = list(np.cumsum(steps))
    levels = np.linspace(0.0, 1.0, len(quantiles))
    grid = (np.arange(200_000) + 0.5) / 200_000
    numeric = np.maximum(np.interp(grid, levels, quantiles), floor).mean()
    assert expected_max(quantiles, floor) == pytest.approx(numeric, abs=1e-3)


def test_hold_value_recursion_exact() -> None:
    """Normal 4, landmark 10, p = .5 in GW18-19: V(19)=0, V(18)=7, V(17)=8.5."""
    body = _gate_body(bb=4.0, bb_landmark=10.0)
    body["p_landmark"] = {"double": [0.0] * 17 + [0.5] * 21, "blank": [0.0] * 38}
    gate = ChipHoldGate.model_validate(body)

    def value(gw: int) -> float:
        return gate.hold_value("bboost", "first", gameweek=gw, stop=19)

    assert value(19) == 0.0
    assert value(18) == pytest.approx(7.0)
    assert value(17) == pytest.approx(8.5)  # .5*max(10, 7) + .5*max(4, 7)
    assert value(10) == pytest.approx(8.5)  # p = 0 weeks: max(4, 8.5)


def test_hold_value_falls_to_zero_and_rises_with_weeks_left() -> None:
    spread = {"normal": [0.0, 6.0, 20.0], "landmark": [5.0, 15.0, 40.0]}
    body = _gate_body(p_double=0.1)
    body["quantiles"]["bboost"] = {"first": spread, "second": spread}  # type: ignore[index]
    gate = ChipHoldGate.model_validate(body)
    values = [
        gate.hold_value("bboost", "first", gameweek=gw, stop=19) for gw in range(2, 20)
    ]
    assert values[-1] == 0.0
    assert all(a > b for a, b in zip(values, values[1:], strict=False))
    assert values[0] <= 40.0
    assert gate.threshold("bboost", "first", gameweek=2, stop=19) == values[0]


def test_visible_later_landmark_raises_hold_value() -> None:
    gate = _gate(bb=6.0, bb_landmark=16.0)
    plain = gate.hold_value("bboost", "first", gameweek=5, stop=19)
    seen = gate.hold_value(
        "bboost", "first", gameweek=5, stop=19, visible_landmarks=[12]
    )
    past = gate.hold_value(
        "bboost", "first", gameweek=13, stop=19, visible_landmarks=[12]
    )
    assert (plain, seen, past) == (6.0, 16.0, 6.0)
    # Free Hit reads blanks, not doubles.
    assert gate.hold_value("freehit", "first", gameweek=5, stop=19) == 35.0


def test_margin_scales_threshold() -> None:
    gate = _gate(margin=1.5)
    assert gate.threshold("bboost", "first", gameweek=5, stop=19) == 21.0


def test_hold_value_errors() -> None:
    gate = _gate(windows=("first",))
    with pytest.raises(ChipGateConfigError, match="window 'season'"):
        gate.hold_value("bboost", "season", gameweek=5, stop=38)
    with pytest.raises(ValueError, match="gameweek"):
        gate.hold_value("bboost", "first", gameweek=20, stop=19)
    with pytest.raises(ValueError, match="gameweek"):
        gate.hold_value("bboost", "first", gameweek=0, stop=19)


_QUANTILES = st.lists(st.floats(0, 10), min_size=2, max_size=6).map(
    lambda steps: list(np.cumsum(steps))
)


@settings(max_examples=60, deadline=None)
@given(
    normal=_QUANTILES,
    landmark=_QUANTILES,
    p=st.floats(0, 1),
    gameweek=st.integers(2, 19),
    visible=st.sets(st.integers(2, 19), max_size=4),
)
def test_hold_value_bounded(
    normal: list[float],
    landmark: list[float],
    p: float,
    gameweek: int,
    visible: set[int],
) -> None:
    """0 <= V <= the largest quantile, whatever the mixture and landmarks."""
    n = min(len(normal), len(landmark))
    pair = {"normal": normal[:n], "landmark": landmark[:n]}
    body = _gate_body(p_double=p)
    body["quantiles"] = {chip: {"first": pair} for chip in ("bboost", "3xc", "freehit")}
    gate = ChipHoldGate.model_validate(body)
    value = gate.hold_value(
        "bboost", "first", gameweek=gameweek, stop=19, visible_landmarks=visible
    )
    assert 0.0 <= value <= max(normal[n - 1], landmark[n - 1]) + 1e-9


# --- config ------------------------------------------------------------------------


def test_default_config_loads(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("WARNING", logger="fplt.optimise.chip_gate"):
        gate = load_chip_hold_gate()
    assert "placeholder" not in caplog.text
    assert gate.provenance.placeholder is False
    assert gate.provenance.seasons == ("2024-25", "2025-26")
    assert gate.provenance.chip_rules_season == "2025-26"
    assert set(gate.quantiles) == {"bboost", "3xc", "freehit"}
    assert gate.margin == 1.0
    gate.require_windows(ChipRules.for_season("2025-26"))


def test_default_config_refuses_one_window_rules() -> None:
    gate = load_chip_hold_gate()
    with pytest.raises(ChipGateConfigError, match="season"):
        gate.require_windows(ChipRules.for_season("2024-25"))


def test_placeholder_logs_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = write_chip_hold_gate(_gate(), tmp_path / "gate.yaml")
    with caplog.at_level("WARNING", logger="fplt.optimise.chip_gate"):
        load_chip_hold_gate(path)
    assert "placeholder" in caplog.text


def test_yaml_round_trip(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    body = _gate_body(p_double=0.25, margin=1.2)
    body["provenance"] = {
        "placeholder": False,
        "seasons": ["2024-25", "2025-26"],
        "model_id": "abc123",
        "chip_rules_season": "2025-26",
        "created_at": "2026-12-07T10:00:00Z",
        "pooled_landmark": ["bboost/first"],
    }
    gate = ChipHoldGate.model_validate(body)
    path = write_chip_hold_gate(gate, tmp_path / "nested" / "gate.yaml")
    with caplog.at_level("WARNING", logger="fplt.optimise.chip_gate"):
        assert load_chip_hold_gate(path) == gate
    assert "placeholder" not in caplog.text
    assert path.read_text(encoding="utf-8").startswith("# Chip hold-gate")


def _invalid(**changes: object) -> dict[str, object]:
    body = _gate_body()
    body.update(changes)
    return body


@pytest.mark.parametrize(
    ("body", "match"),
    [
        (_invalid(quantiles={"bboost": {"first": _pair(1, 2)}}), "missing quantiles"),
        (
            _invalid(
                quantiles={
                    "bboost": {"first": _pair(1, 2)},
                    "3xc": {},
                    "freehit": {"first": _pair(1, 2)},
                }
            ),
            r"missing quantiles for \['3xc'\]",
        ),
        (
            _invalid(
                quantiles={
                    "bboost": {"first": {"normal": [3, 2], "landmark": [1, 2]}},
                    "3xc": {"first": _pair(1, 2)},
                    "freehit": {"first": _pair(1, 2)},
                }
            ),
            "non-decreasing",
        ),
        (
            _invalid(
                quantiles={
                    "bboost": {"first": {"normal": [1, 2], "landmark": [1, 2]}},
                    "3xc": {"first": _pair(1, 2)},
                    "freehit": {"first": _pair(1, 2)},
                }
            ),
            "one length",
        ),
        (
            _invalid(
                quantiles={
                    "bboost": {
                        "first": {"normal": [1, 1, float("inf")], "landmark": [1, 2, 3]}
                    },
                    "3xc": {"first": _pair(1, 2)},
                    "freehit": {"first": _pair(1, 2)},
                }
            ),
            "finite",
        ),
        (_invalid(p_landmark={"double": [0.0] * 38}), "p_landmark.blank"),
        (
            _invalid(p_landmark={"double": [0.0] * 37, "blank": [0.0] * 38}),
            "38 values",
        ),
        (
            _invalid(p_landmark={"double": [1.5] * 38, "blank": [0.0] * 38}),
            r"\[0, 1\]",
        ),
        (_invalid(margin=-0.5), "margin"),
        (_invalid(decay_weeks=3), "decay_weeks"),
        (_invalid(provenance={}), "placeholder"),
    ],
)
def test_config_validation_errors(
    tmp_path: Path, body: dict[str, object], match: str
) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    with pytest.raises(ValidationError, match=match):
        load_chip_hold_gate(path)


def test_config_must_be_mapping(tmp_path: Path) -> None:
    path = tmp_path / "gate.yaml"
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_chip_hold_gate(path)


# --- scheduler mode ------------------------------------------------------------


def test_default_mode_unchanged_allows_bench_boost_every_week() -> None:
    """Pins the heuristic: no doubles → BB ties at 0 and is allowed everywhere.

    This is problem 1 the gate fixes; ``hold_gate=None`` must keep it.
    """
    windows = _schedule()
    assert windows == _schedule(hold_gate=None)
    # Both halves' grants tie at 0, so every remaining week is allowed.
    assert windows.allowed["bboost"] == frozenset(range(5, 39))
    assert windows.forced == {}
    assert windows.no_chip == frozenset()


def test_gate_holds_bench_boost_in_no_double_half() -> None:
    """Regression (problem 1): BB is NOT allowed in every week without doubles."""
    windows = _schedule(hold_gate=_gate())
    assert windows.allowed["bboost"] == frozenset()  # key kept: empty forbids
    assert not any(windows.allows("bboost", gw) for gw in range(5, 8))
    assert windows.no_chip == frozenset({5, 6, 7})


def test_gate_allows_week_whose_gain_clears_threshold() -> None:
    """Everyone at 5 xPts in GW6 (bench 20 >= 14) opens GW6 only."""
    flat = {(6, key): 5.0 for key in _OWNED}
    windows = _schedule(predictions=_predictions(range(5, 8), flat), hold_gate=_gate())
    assert windows.allowed["bboost"] == frozenset({6})
    assert windows.forced == {}
    assert windows.no_chip == frozenset({5, 7})


def test_wildcard_keeps_option_value_cut_under_gate() -> None:
    remaining = {"wildcard": 1, "freehit": 1, "bboost": 1, "3xc": 1}
    windows = _schedule(hold_gate=_gate(), remaining=remaining)
    assert (
        windows.allowed["wildcard"]
        == _schedule(remaining=remaining).allowed["wildcard"]
    )
    for chip in ("bboost", "3xc", "freehit"):
        assert windows.allowed[chip] == frozenset()


def test_no_double_half_holds_until_last_week_and_force_play_packs() -> None:
    """GW17-19 with H=3: V = 14 / 14 / 0 vs bench 8 -> only GW19, the last week.

    A no-double half holds BB while a later week is left; on the window's
    last gameweek the hold value is 0, so any gain is allowed there.
    """
    loose = _schedule(as_of_gw=17, hold_gate=_gate(), force_play=False)
    assert loose.allowed["bboost"] == frozenset({19})
    assert loose.forced == {}
    assert loose.no_chip == frozenset({17, 18})
    # One chip for three weeks: the gate decides, packing waits (not scarce).
    assert _schedule(as_of_gw=17, hold_gate=_gate()) == loose
    # On the last week the chip matches the weeks left and is packed.
    packed = _schedule(as_of_gw=19, hold_gate=_gate())
    assert packed.forced == {"bboost": frozenset({19})}


def test_gain_must_reach_hold_value() -> None:
    """GW6 gain 20 vs V: allowed at V = 19.5 and 20, held at V = 20.5."""
    flat = {(6, key): 5.0 for key in _OWNED}
    for bb, allowed in ((19.5, {6}), (20.0, {6}), (20.5, set())):
        windows = _schedule(
            predictions=_predictions(range(5, 8), flat), hold_gate=_gate(bb=bb)
        )
        assert windows.allowed["bboost"] == frozenset(allowed)


def test_gate_without_window_calibration_raises() -> None:
    with pytest.raises(ChipGateConfigError, match="window 'first'"):
        _schedule(hold_gate=_gate(windows=("season",)))


@settings(max_examples=30, deadline=None)
@given(
    scales=st.lists(st.floats(0.2, 3.0), min_size=3, max_size=3),
    margin=st.floats(0.0, 2.0),
    extra=st.floats(0.0, 2.0),
)
def test_raising_margin_never_enlarges_allowed_set(
    scales: list[float], margin: float, extra: float
) -> None:
    overrides = {
        (gw, key): xpts * scale
        for gw, scale in zip(range(17, 20), scales, strict=True)
        for key, xpts in _owned_xpts().items()
    }
    predictions = _predictions(range(17, 20), overrides)

    def allowed(m: float) -> frozenset[int]:
        windows = _schedule(
            as_of_gw=17,
            predictions=predictions,
            hold_gate=_gate(bb=10.0, margin=m),
            force_play=False,
        )
        return windows.allowed["bboost"]

    assert allowed(margin + extra) <= allowed(margin)


def test_force_play_packs_all_remaining_chips_under_gate() -> None:
    remaining = {"wildcard": 0, "freehit": 1, "bboost": 1, "3xc": 1}
    windows = _schedule(as_of_gw=17, hold_gate=_gate(), remaining=remaining)
    assert sorted(gw for weeks in windows.forced.values() for gw in weeks) == [
        17,
        18,
        19,
    ]


def test_visible_later_double_raises_threshold() -> None:
    """Bench 8 clears V = 6, but not V = 16 once a GW12 double is visible."""
    gate = _gate(bb=6.0, bb_landmark=16.0)
    plain = _schedule(hold_gate=gate)
    assert plain.allowed["bboost"] == frozenset({5, 6, 7})
    with_double = _schedule(hold_gate=gate, fixtures=_ordinary_fixtures(doubles=(12,)))
    assert with_double.allowed["bboost"] == frozenset()


def test_draft_deadline_holds_gated_chips() -> None:
    """Regression (bug:workflow): a GW1 draft has no squad; the gate raised.

    The gated chip arm starts every board from a draft, so the first
    deadline must hold BB / TC / FH instead of failing; Wildcard keeps the
    option-value cut.
    """
    remaining = {"wildcard": 1, "freehit": 1, "bboost": 1, "3xc": 1}
    windows = _schedule(hold_gate=_gate(), owned=[], remaining=remaining)
    for chip in ("bboost", "3xc", "freehit"):
        assert windows.allowed[chip] == frozenset()
    assert (
        windows.allowed["wildcard"]
        == _schedule(remaining=remaining, owned=[]).allowed["wildcard"]
    )


def test_gate_fail_loud_inputs() -> None:
    with pytest.raises(ValueError, match="positions"):
        _schedule(hold_gate=_gate(), players=_players().drop("position"))
    with pytest.raises(ValueError, match="no forecasts for GW7"):
        _schedule(hold_gate=_gate(), predictions=_predictions(range(5, 7)))
    doubled = pl.concat([_predictions(range(5, 8)), _predictions(range(5, 6))])
    with pytest.raises(ValueError, match=r"one row per \(gw, player_key\)"):
        _schedule(hold_gate=_gate(), predictions=doubled)


def test_far_week_forecasts_rank_scarce_packing() -> None:
    """GW18, H=1, three chips for two weeks: far GW19 gains steer the pack.

    BB (8) outranks TC (7) and FH (0). With a GW19 forecast BB ties there and
    takes the later week; without one GW19 scores 0 and BB stays on GW18.
    """
    remaining = {"wildcard": 0, "freehit": 1, "bboost": 1, "3xc": 1}
    seen = _schedule(
        as_of_gw=18,
        short_horizon=1,
        remaining=remaining,
        predictions=_predictions(range(18, 20)),
        hold_gate=_gate(),
    )
    assert seen.forced == {"bboost": frozenset({19}), "3xc": frozenset({18})}
    blind = _schedule(
        as_of_gw=18,
        short_horizon=1,
        remaining=remaining,
        predictions=_predictions(range(18, 19)),
        hold_gate=_gate(),
    )
    assert blind.forced == {"bboost": frozenset({18}), "3xc": frozenset({19})}


def test_empty_threshold_map_forbids_grant() -> None:
    grant_rows = (
        ChipOpportunity(chip="bboost", window="first", gameweek=5, score=99.0),
    )
    windows = windows_from_opportunities(
        grant_rows,
        as_of_gw=5,
        short_horizon=3,
        thresholds={ChipGrant(name="bboost", window="first"): {}},
    )
    assert windows.allowed == {"bboost": frozenset()}
    assert not windows.allows("bboost", 5)


@settings(max_examples=60, deadline=None)
@given(
    scores=st.lists(st.floats(0, 30), min_size=5, max_size=5),
    limits=st.lists(st.floats(0, 30), min_size=5, max_size=5),
    raise_by=st.lists(st.floats(0, 10), min_size=5, max_size=5),
)
def test_raising_threshold_never_enlarges_allowed_set(
    scores: list[float], limits: list[float], raise_by: list[float]
) -> None:
    grant = ChipGrant(name="bboost", window="first")
    rows = tuple(
        ChipOpportunity(chip="bboost", window="first", gameweek=5 + i, score=s)
        for i, s in enumerate(scores)
    )

    def allowed(extra: list[float]) -> frozenset[int]:
        gate = {5 + i: limit + extra[i] for i, limit in enumerate(limits)}
        windows = windows_from_opportunities(
            rows, as_of_gw=5, short_horizon=5, thresholds={grant: gate}
        )
        return windows.allowed["bboost"]

    assert allowed(raise_by) <= allowed([0.0] * 5)


# --- decisions plumbing ---------------------------------------------------------


def _state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "purchase_price": 50, "selling_price": 50}
                for key in _OWNED
            ],
            "chips": {"remaining": _BB_ONLY, "played": []},
        }
    )


def test_scheduled_windows_forward_hold_gate() -> None:
    predictions = _predictions(range(5, 8)).rename({"gw": "target_gw"})
    predictions = predictions.with_columns(pl.lit(5).alias("as_of_gw"))
    kwargs = {
        "fixtures": _ordinary_fixtures(),
        "season": "2024-25",
        "rules": ChipRules.for_season("2025-26"),
        "as_of_gw": 5,
        "short_horizon": 3,
        "predictions": predictions,
        "pool": _players().with_columns(pl.lit(50).alias("price")),
        "state": _state(),
        "gameweeks": list(range(5, 20)),
    }
    assert _scheduled_windows(**kwargs).allows("bboost", 5)
    gated = _scheduled_windows(**kwargs, hold_gate=_gate())
    assert gated.allowed["bboost"] == frozenset()


@pytest.mark.parametrize("arm", ["off", "rule_based", "optimised"])
def test_simulate_decisions_refuses_gate_on_other_arms(arm: str) -> None:
    with pytest.raises(ValueError, match="chip_hold_gate needs chip_arm='gated'"):
        _simulate(arm, gate=_gate())


def test_gated_arm_needs_gate_and_weekly_scheduler() -> None:
    with pytest.raises(ValueError, match="'gated' needs chip_hold_gate"):
        _simulate("gated", gate=None)
    with pytest.raises(ValueError, match="no precomputed chip_windows"):
        _simulate("gated", gate=_gate(), chip_windows=ChipUseWindows())


def _simulate(
    arm: str, *, gate: ChipHoldGate | None, chip_windows: ChipUseWindows | None = None
) -> pl.DataFrame:
    return simulate_decisions(
        pl.DataFrame(),
        pl.DataFrame(),
        pl.DataFrame(),
        _state(),
        model_id="m",
        season="2024-25",
        gameweeks=[5],
        horizon=3,
        chip_arm=arm,  # type: ignore[arg-type]
        chip_rules_season="2025-26",
        chip_windows=chip_windows,
        fixtures=_ordinary_fixtures(),
        chip_hold_gate=gate,
    )


def test_chip_hold_gate_config_path_names_files_under_configs_optimise() -> None:
    default = chip_hold_gate_config_path()
    assert default.name == "chip_hold_gate.yaml"
    assert default.parent.parts[-2:] == ("configs", "optimise")
    assert default.is_file()
    assert chip_hold_gate_config_path("other.yaml") == default.with_name("other.yaml")


def test_squad_gate_file_is_the_fitted_gate_with_squad_centre() -> None:
    """Guard: a refit of the default file must be copied to the squad file."""
    fitted = load_chip_hold_gate()
    squad = load_chip_hold_gate(chip_hold_gate_config_path("chip_hold_gate_squad.yaml"))
    assert fitted.centre == "calibrated"
    assert squad.centre == "squad"
    assert squad.model_copy(update={"centre": "calibrated"}) == fitted
    squad.require_windows(ChipRules.for_season("2026-27"))
