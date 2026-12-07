"""Points-based chip hold gate: gains, thresholds, config."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.optimise.chip_gate import (
    ChipGateConfigError,
    ChipHoldGate,
    best_xi_points,
    chip_points_gain,
    expected_max,
    load_chip_hold_gate,
    write_chip_hold_gate,
)

_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI = 51 (GK 4; DEF 5,4,4,3; MID 6,5,5,3; FWD 7,5); bench = 8; captain 7.
_OWNED_XPTS = [4.0, 2.0]  # GK
_OWNED_XPTS += [5.0, 4.0, 4.0, 3.0, 2.0]  # DEF
_OWNED_XPTS += [6.0, 5.0, 5.0, 3.0, 2.0]  # MID
_OWNED_XPTS += [7.0, 5.0, 2.0]  # FWD
_OWNED = list(range(1, 16))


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


def _owned_xpts() -> dict[int, float]:
    return dict(zip(_OWNED, _OWNED_XPTS, strict=True))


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


@settings(max_examples=40, deadline=None)
@given(st.lists(st.integers(-2, 15), min_size=15, max_size=15))
def test_greedy_best_xi_matches_brute_force(values: list[int]) -> None:
    """Greedy XI equals exhaustive search over every valid 11 of the 15."""
    xpts = {key: float(v) for key, v in zip(_OWNED, values, strict=True)}
    positions = _positions()
    best = float("-inf")
    for xi in combinations(_OWNED, 11):
        counts = {pos: sum(positions[k] == pos for k in xi) for pos in _POSITIONS}
        if counts["GK"] != 1 or counts["DEF"] < 3 or counts["MID"] < 2:
            continue
        if counts["FWD"] < 1:
            continue
        best = max(best, sum(xpts[k] for k in xi))
    assert best_xi_points(xpts, positions, _OWNED) == pytest.approx(best)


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


def test_default_config_loads() -> None:
    gate = load_chip_hold_gate()
    assert set(gate.quantiles) == {"bboost", "3xc", "freehit"}
    assert gate.margin > 0.0
    assert {"first", "second", "season"} <= set(gate.quantiles["bboost"])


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
