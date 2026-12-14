"""Staging conservation invariants: rows sum to the total, minutes bound."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import polars as pl
import pytest

from fplt.data.invariants import (
    MAX_FIXTURE_MINUTES,
    StagingInvariantError,
    check_fixture_minutes,
    check_rows_sum_to_total,
)
from fplt.data.staging import EventLiveExplainError, stage_event_live

_WHEN = datetime(2026, 8, 20, 12, 0, tzinfo=UTC)


def _rows(*minutes: int, season: str = "2026-27", gw: int = 3) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [season] * len(minutes),
            "gw": [gw] * len(minutes),
            "player_key": list(range(100, 100 + len(minutes))),
            "fixture_id": list(range(1, 1 + len(minutes))),
            "minutes": list(minutes),
        }
    )


def test_minutes_at_the_bound_pass() -> None:
    check_fixture_minutes(_rows(0, 45, MAX_FIXTURE_MINUTES), "player_fixture_stats")
    check_fixture_minutes(_rows(), "player_fixture_stats")


def test_minutes_above_the_bound_name_table_season_and_gameweek() -> None:
    frame = pl.concat(
        [_rows(90, 180, 91), _rows(120, season="2025-26", gw=26), _rows(10)]
    )
    with pytest.raises(StagingInvariantError) as caught:
        check_fixture_minutes(frame, "player_fixture_outcomes")
    assert str(caught.value) == (
        "player_fixture_outcomes: 3 rows have more than 90 minutes in one "
        "fixture; 2025-26 GW[26] (1 rows); 2026-27 GW[3] (2 rows); first: "
        "2025-26 GW26 player_key 100 fixture 1 minutes 120"
    )


def test_rows_that_sum_to_the_total_pass() -> None:
    rows = {
        1: {"minutes": 90, "threat": 0.1, "expected_goals": None},
        2: {"minutes": 60, "threat": 0.2, "expected_goals": None},
    }
    total = {"minutes": 150, "threat": 0.1 + 0.2, "expected_goals": None}
    check_rows_sum_to_total(rows, total, "t s gw=1 element=1")


@pytest.mark.parametrize(
    ("rows", "total", "message"),
    [
        (
            {1: {"minutes": 90}, 2: {"minutes": 90}},
            {"minutes": 90},
            "fixture rows minutes {1: 90, 2: 90} do not sum to the gameweek total 90",
        ),
        (
            {1: {"threat": 1.0}, 2: {"threat": None}},
            {"threat": 1.0},
            "fixture rows threat {1: 1.0, 2: None} do not sum to the gameweek "
            "total 1.0",
        ),
        (
            {1: {"expected_goals": 0.5}},
            {"expected_goals": None},
            "fixture rows expected_goals {1: 0.5} do not sum to the gameweek "
            "total None",
        ),
    ],
)
def test_rows_that_do_not_sum_raise(
    rows: dict[int, dict[str, Any]], total: dict[str, Any], message: str
) -> None:
    with pytest.raises(StagingInvariantError) as caught:
        check_rows_sum_to_total(rows, total, "player_fixture_stats 2026-27 gw=3")
    assert str(caught.value) == f"player_fixture_stats 2026-27 gw=3: {message}"


def _element(stats: dict[str, Any], *entries: tuple[str, int, int]) -> dict[str, Any]:
    explain = [
        {
            "fixture": 5,
            "stats": [
                {"identifier": name, "value": value, "points": points}
                for name, value, points in entries
            ],
        }
    ]
    return {"elements": [{"id": 7, "stats": stats, "explain": explain}]}


def _stage(payload: dict[str, Any]) -> pl.DataFrame:
    return stage_event_live(payload, "2026-27", 3, _WHEN, {7: 700})


def test_one_fixture_explain_that_agrees_stages_the_stats() -> None:
    stats = {"minutes": 90, "total_points": 7, "goals_scored": 1}
    frame = _stage(_element(stats, ("minutes", 90, 2), ("goals_scored", 1, 5)))
    assert frame.select("fixture_id", "minutes", "total_points").row(0) == (5, 90, 7)


@pytest.mark.parametrize(
    ("stats", "message"),
    [
        (
            {"minutes": 90, "total_points": 12},
            "explain total_points 7 for fixture 5 is not the stats total_points 12",
        ),
        (
            {"minutes": 180, "total_points": 7},
            "explain minutes 90 for fixture 5 is not the stats minutes 180",
        ),
    ],
)
def test_one_fixture_explain_that_disagrees_raises(
    stats: dict[str, Any], message: str
) -> None:
    """A gameweek total on a one-fixture row: explain is the independent check."""
    payload = _element(stats, ("minutes", 90, 2), ("goals_scored", 1, 5))
    with pytest.raises(EventLiveExplainError) as caught:
        _stage(payload)
    assert str(caught.value) == (
        f"player_fixture_stats 2026-27 gw=3 element=7: {message}"
    )


def test_staged_minutes_above_the_bound_raise() -> None:
    payload = {
        "elements": [{"id": 7, "stats": {"minutes": 180}, "explain": [{"fixture": 5}]}]
    }
    with pytest.raises(StagingInvariantError, match="player_fixture_stats: 1 rows"):
        _stage(payload)
