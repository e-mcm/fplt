"""Double gameweeks: each staged fixture row carries that fixture's stats."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.data.staging import (
    EventLiveExplainError,
    MissingPlayerCodeError,
    _split_by_minutes,
    stage_event_live,
)
from fplt.schemas.staged import POLARS_SCHEMAS, PlayerFixtureStatsSchema

_WHEN = datetime(2026, 4, 20, 12, 0, tzinfo=UTC)
_SUMMED = [
    name
    for name, dtype in POLARS_SCHEMAS["player_fixture_stats"].items()
    if dtype.is_numeric() and name not in ("gw", "player_key", "fixture_id")
]


def _entry(identifier: str, value: int, points: int) -> dict[str, Any]:
    return {
        "identifier": identifier,
        "value": value,
        "points": points,
        "points_modification": 0,
    }


def _explain(fixture: int, *entries: dict[str, Any]) -> dict[str, Any]:
    return {"fixture": fixture, "stats": list(entries)}


def test_unmapped_live_element_is_not_used_as_player_key() -> None:
    """Regression: a live element missing from the code map used to keep its id."""
    payload = {
        "elements": [{"id": 10, "stats": {"minutes": 1}, "explain": [{"fixture": 1}]}]
    }
    with pytest.raises(
        MissingPlayerCodeError,
        match=r"player_fixture_stats 2024-25 GW3: element=10 has no player_key",
    ):
        stage_event_live(payload, "2024-25", 3, _WHEN, {11: 110})


def _stage(stats: dict[str, Any], explain: list[dict[str, Any]]) -> pl.DataFrame:
    payload = {"elements": [{"id": 7, "stats": stats, "explain": explain}]}
    frame = stage_event_live(payload, "2026-27", 33, _WHEN, {7: 700})
    PlayerFixtureStatsSchema.validate(frame)
    return frame.sort("fixture_id")


# Shaped like a real ``event/{gw}/live`` element: ``stats`` is the gameweek
# total, ``explain`` lists per fixture only the stats that scored points.
_DGW_STATS: dict[str, Any] = {
    "minutes": 150,
    "total_points": 14,
    "goals_scored": 1,
    "assists": 1,
    "clean_sheets": 1,
    "goals_conceded": 1,
    "saves": 0,
    "bonus": 2,
    "yellow_cards": 1,
    "red_cards": 0,
    "own_goals": 0,
    "penalties_saved": 0,
    "penalties_missed": 0,
    "starts": 1,
    "influence": "30.0",
    "creativity": "15.0",
    "threat": "45.0",
    "bps": 40,
    "clearances_blocks_interceptions": 3,
    "tackles": 2,
    "recoveries": 5,
    "defensive_contribution": 10,
    "expected_goals": "0.60",
    "expected_assists": "0.30",
    "expected_goal_involvements": "0.90",
    "expected_goals_conceded": "1.50",
}
_DGW_EXPLAIN = [
    _explain(
        301,
        _entry("minutes", 90, 2),
        _entry("goals_scored", 1, 5),
        _entry("clean_sheets", 1, 1),
        _entry("bonus", 2, 2),
    ),
    _explain(
        302,
        _entry("minutes", 60, 2),
        _entry("assists", 1, 3),
        _entry("yellow_cards", 1, -1),
    ),
]


def test_double_gameweek_rows_carry_their_own_fixture() -> None:
    """Regression: both rows used to carry the whole-gameweek ``stats``."""
    frame = _stage(_DGW_STATS, _DGW_EXPLAIN)
    first, second = frame.to_dicts()
    assert (first["fixture_id"], second["fixture_id"]) == (301, 302)
    assert (first["minutes"], second["minutes"]) == (90, 60)
    assert (first["total_points"], second["total_points"]) == (10, 4)
    assert (first["goals_scored"], second["goals_scored"]) == (1, 0)
    assert (first["assists"], second["assists"]) == (0, 1)
    assert (first["bonus"], second["bonus"]) == (2, 0)
    assert (first["yellow_cards"], second["yellow_cards"]) == (0, 1)
    assert (first["clean_sheets"], second["clean_sheets"]) == (1, 0)
    # Not in explain: the one start goes to the fixture played longest, counts
    # and floats go by minutes share (90 : 60).
    assert (first["starts"], second["starts"]) == (1, 0)
    assert (first["bps"], second["bps"]) == (24, 16)
    assert (first["recoveries"], second["recoveries"]) == (3, 2)
    assert (first["goals_conceded"], second["goals_conceded"]) == (1, 0)
    assert first["threat"] == pytest.approx(27.0)
    assert second["expected_goals"] == pytest.approx(0.24)


def test_double_gameweek_rows_sum_to_the_gameweek_total() -> None:
    frame = _stage(_DGW_STATS, _DGW_EXPLAIN)
    for name in _SUMMED:
        assert frame[name].sum() == pytest.approx(float(_DGW_STATS[name])), name


def test_unplayed_fixture_gets_nothing() -> None:
    """One fixture has all the minutes, so the split is exact."""
    stats = {**_DGW_STATS, "minutes": 90, "total_points": 10, "assists": 0}
    stats["yellow_cards"] = 0
    explain = [_DGW_EXPLAIN[0], _explain(302, _entry("minutes", 0, 0))]
    played, unplayed = _stage(stats, explain).to_dicts()
    assert unplayed["fixture_id"] == 302
    for name in _SUMMED:
        assert unplayed[name] == 0, name
        assert played[name] == pytest.approx(float(stats[name])), name


def test_two_starts_are_one_per_fixture() -> None:
    stats = {"minutes": 100, "total_points": 3, "starts": 2, "clean_sheets": 2}
    explain = [
        _explain(1, _entry("minutes", 90, 2), _entry("clean_sheets", 1, 0)),
        _explain(2, _entry("minutes", 10, 1)),
    ]
    frame = _stage(stats, explain)
    assert frame["starts"].to_list() == [1, 1]
    # Fixture 1 already holds its clean sheet, so the other one goes to 2.
    assert frame["clean_sheets"].to_list() == [1, 1]


def test_negative_bps_and_absent_expected_stats() -> None:
    stats = {"minutes": 30, "total_points": 2, "bps": -3}
    explain = [
        _explain(1, _entry("minutes", 20, 1)),
        _explain(2, _entry("minutes", 10, 1)),
    ]
    frame = _stage(stats, explain)
    assert frame["bps"].to_list() == [-2, -1]
    assert frame["expected_goals"].to_list() == [None, None]


def test_unused_in_both_fixtures_keeps_a_bench_card() -> None:
    """No minutes to weigh by: an unlisted leftover still conserves."""
    stats = {"minutes": 0, "total_points": -1, "yellow_cards": 1, "tackles": 1}
    stats["influence"] = "1.0"
    explain = [
        _explain(1, _entry("minutes", 0, 0)),
        _explain(2, _entry("minutes", 0, 0), _entry("yellow_cards", 1, -1)),
    ]
    frame = _stage(stats, explain)
    assert frame["yellow_cards"].to_list() == [0, 1]
    assert frame["total_points"].to_list() == [0, -1]
    assert frame["tackles"].to_list() == [1, 0]
    assert frame["influence"].to_list() == [1.0, 0.0]


@pytest.mark.parametrize(
    ("stats", "explain", "message"),
    [
        (
            {"minutes": 90, "total_points": 2},
            [_explain(1, _entry("minutes", 90, 2)), {"fixture": 2}],
            "explain for fixture 2 has no minutes",
        ),
        (
            {"minutes": 180, "total_points": 4},
            [
                _explain(1, _entry("minutes", 90, 2)),
                _explain(2, _entry("minutes", 60, 2)),
            ],
            "explain minutes {1: 90, 2: 60} do not sum to 180",
        ),
        (
            {"minutes": 150, "total_points": 9},
            [
                _explain(1, _entry("minutes", 90, 2)),
                _explain(2, _entry("minutes", 60, 2)),
            ],
            "explain total_points {1: 2, 2: 2} do not sum to 9",
        ),
        (
            {"minutes": 150, "total_points": 9, "goals_scored": 0},
            [
                _explain(1, _entry("minutes", 90, 2), _entry("goals_scored", 1, 5)),
                _explain(2, _entry("minutes", 60, 2)),
            ],
            "explain goals_scored {1: 1, 2: 0} exceed the total 0",
        ),
    ],
)
def test_inconsistent_explain_names_the_table_season_and_gw(
    stats: dict[str, Any], explain: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(EventLiveExplainError) as caught:
        _stage(stats, explain)
    text = str(caught.value)
    assert text.startswith("player_fixture_stats 2026-27 gw=33 element=7: ")
    assert message in text


@given(
    left=st.integers(-40, 400),
    minutes=st.lists(st.integers(0, 120), min_size=2, max_size=3),
    flag=st.booleans(),
)
def test_split_by_minutes_conserves_the_leftover(
    left: int, minutes: list[int], flag: bool
) -> None:
    by_fixture = dict(enumerate(minutes, start=1))
    extra = _split_by_minutes(left, by_fixture, dict.fromkeys(by_fixture, 0), flag=flag)
    assert sum(extra.values()) == left
    assert all(value * left >= 0 for value in extra.values())
    if sum(minutes) and not flag:
        assert all(extra[f] == 0 for f in by_fixture if not by_fixture[f])
