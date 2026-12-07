"""Direct tests of the chip hold gate's helpers (windows, landmarks, gains)."""

from __future__ import annotations

import pytest

from fplt.optimise.chip_gate import (
    ChipGateConfigError,
    ChipHoldGate,
    chip_points_gain,
    deadline_chip_gain,
    landmark_gameweeks,
)
from fplt.scoring.chips import ChipRules
from tests.builders import staged_fixtures

_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Owned best XI = 51; bench = 8; best owned xPts (captain) = 7.
_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0, 7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))


def _gate(windows: tuple[str, ...]) -> ChipHoldGate:
    pair = {"normal": [1.0, 2.0, 3.0], "landmark": [2.0, 3.0, 4.0]}
    return ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {
                chip: {w: pair for w in windows}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


def test_require_windows_accepts_covered_rules() -> None:
    _gate(("first", "second")).require_windows(ChipRules.for_season("2025-26"))
    _gate(("season",)).require_windows(ChipRules.for_season("2024-25"))


def test_require_windows_names_missing_chip_windows() -> None:
    with pytest.raises(ChipGateConfigError, match=r"bboost/first.*freehit/second"):
        _gate(("season",)).require_windows(ChipRules.for_season("2025-26"))
    with pytest.raises(ChipGateConfigError, match=r"3xc/season"):
        _gate(("first", "second")).require_windows(ChipRules.for_season("2024-25"))


def test_landmark_gameweeks_league_level() -> None:
    rows = [
        {"season": "2024-25", "gw": 1, "team_h_key": 1, "team_a_key": 2},
        {"season": "2024-25", "gw": 1, "team_h_key": 3, "team_a_key": 4},
        # GW2: teams 1 and 3 play twice -> double.
        {"season": "2024-25", "gw": 2, "team_h_key": 1, "team_a_key": 2},
        {"season": "2024-25", "gw": 2, "team_h_key": 3, "team_a_key": 4},
        {"season": "2024-25", "gw": 2, "team_h_key": 1, "team_a_key": 3},
        # GW3: teams 3 and 4 have no fixture -> blank.
        {"season": "2024-25", "gw": 3, "team_h_key": 1, "team_a_key": 2},
        # Unscheduled (postponed) fixtures carry no gameweek.
        {"season": "2024-25", "gw": None, "team_h_key": 3, "team_a_key": 4},
        # Another season never counts.
        {"season": "2023-24", "gw": 1, "team_h_key": 1, "team_a_key": 3},
    ]
    marks = landmark_gameweeks(staged_fixtures(rows), season="2024-25")
    assert marks == {"double": frozenset({2}), "blank": frozenset({3})}


def test_landmark_gameweeks_empty_season() -> None:
    rows = [{"season": "2023-24", "gw": 1, "team_h_key": 1, "team_a_key": 2}]
    marks = landmark_gameweeks(staged_fixtures(rows), season="2024-25")
    assert marks == {"double": frozenset(), "blank": frozenset()}


def test_deadline_chip_gain_pool_is_forecast_players_with_positions() -> None:
    positions = dict(zip(_OWNED, _POSITIONS, strict=True)) | {99: "FWD"}
    # 100 has a forecast but no position (not a candidate): never in the pool.
    week = dict(zip(_OWNED, _XPTS, strict=True)) | {99: 20.0, 100: 50.0}
    # FH: GK 4; DEF 5,4,4; MID 6,5,5; FWD 20,7,5; plus a 3 = 68, minus 51.
    assert deadline_chip_gain(
        "freehit", week=week, positions=positions, owned=_OWNED
    ) == pytest.approx(17.0)
    assert deadline_chip_gain(
        "freehit", week=week, positions=positions, owned=_OWNED
    ) == pytest.approx(
        chip_points_gain(
            "freehit",
            xpts=week,
            positions=positions,
            owned=_OWNED,
            pool=[*_OWNED, 99],
        )
    )
    assert deadline_chip_gain(
        "bboost", week=week, positions=positions, owned=_OWNED
    ) == pytest.approx(8.0)
    assert deadline_chip_gain(
        "3xc", week=week, positions=positions, owned=_OWNED
    ) == pytest.approx(7.0)
