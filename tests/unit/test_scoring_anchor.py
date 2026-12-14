"""Scoring anchor: rescored real-team points against FPL's official points."""

from __future__ import annotations

from typing import Any

import polars as pl
import pytest

from fplt.automation.post_gw_actual import ActualLineError, actual_decisions
from fplt.automation.scoring_anchor import (
    EntryPayloads,
    ScoringAnchorError,
    reconcile_scoring,
)
from fplt.schemas.scoring_anchor import ScoringAnchorSchema
from tests.unit.test_post_gw_actual import _outcomes, _picks, _players

_SEASON = "2026-27"


def _history(*events: tuple[int, int | None, int]) -> dict[str, Any]:
    return {
        "current": [
            {"event": gw, "points": points, "event_transfers_cost": cost}
            for gw, points, cost in events
        ]
    }


def _entry(entry_id: int = 7, **kw: Any) -> EntryPayloads:
    return EntryPayloads(
        entry_id=entry_id,
        picks_by_gw=kw.get("picks", {13: _picks()}),
        transfers=kw.get("transfers", []),
        history=kw.get("history", _history((13, 38, 4))),
    )


def _reconcile(*entries: EntryPayloads, gws: tuple[int, ...] = (13,)) -> pl.DataFrame:
    return reconcile_scoring(
        season=_SEASON,
        gws=gws,
        entries=entries,
        players=_players(),
        outcomes=_outcomes(),
    )


def test_matching_entries_return_a_validated_table() -> None:
    """XI 25 + captain 8 + autosub 5 = 38 gross; 34 net of the 4 hit."""
    boosted = _entry(
        8,
        picks={13: _picks(chip="bboost", points=44)},
        # A wildcard-style log selling one player twice still scores.
        transfers=[
            {"event": 13, "element_in": 115, "element_out": 120},
            {"event": 13, "element_in": 120, "element_out": 114},
            {"event": 13, "element_in": 114, "element_out": 120},
        ],
        history=_history((13, 44, 4)),
    )
    table = _reconcile(_entry(), boosted)
    ScoringAnchorSchema.validate(table)
    assert table.to_dicts() == [
        {
            "season": _SEASON,
            "gw": 13,
            "entry_id": 7,
            "chip": None,
            "official_points": 34,
            "rescored_points": 34,
            "diff": 0,
            "status": "match",
            "reason": None,
        },
        {
            "season": _SEASON,
            "gw": 13,
            "entry_id": 8,
            "chip": "bboost",
            "official_points": 40,
            "rescored_points": 40,
            "diff": 0,
            "status": "match",
            "reason": None,
        },
    ]


def test_a_mismatch_raises_naming_season_gameweek_and_entry() -> None:
    with pytest.raises(ScoringAnchorError) as err:
        _reconcile(_entry(), _entry(9, history=_history((13, 41, 4))))
    message = str(err.value)
    assert "scoring anchor 2026-27: 1 of 2 team-gameweeks" in message
    assert "gw=13 entry=9 mismatch: rescored 34 != official 37" in message
    table = err.value.table
    assert table["status"].to_list() == ["match", "mismatch"]
    assert table["diff"].to_list() == [0, -3]


def test_every_unscored_team_gameweek_is_a_row_with_its_reason() -> None:
    unknown = _picks()
    unknown["picks"][0]["element"] = 999
    benched = _picks()
    for pick in benched["picks"]:
        pick["position"] = 12
    entries = [
        _entry(1, history={"current": "bad"}),
        _entry(2, history=_history((13, None, 0))),
        _entry(3, history={"current": ["bad", {"event": 12, "points": 5}]}),
        _entry(4, picks={}),
        # Points without a transfer cost: unscored, never read as "no hit".
        _entry(8, history={"current": [{"event": 13, "points": 38}]}),
        _entry(5, picks={13: unknown}),
        _entry(6, picks={13: benched}),
        _entry(7, picks={13: _picks(), 14: _picks()}, history=_history((14, 38, 4))),
    ]
    with pytest.raises(ScoringAnchorError) as err:
        reconcile_scoring(
            season=_SEASON,
            gws=[13, 14],
            entries=entries,
            players=_players(),
            outcomes=_outcomes(),
        )
    table = err.value.table
    assert table.height == 16  # nothing skipped
    assert set(table["status"]) == {"unscored"}
    assert table["rescored_points"].null_count() == 16
    reasons = {
        (row["entry_id"], row["gw"]): row["reason"]
        for row in table.iter_rows(named=True)
    }
    no_history = "entry history has no points and transfer cost for the gameweek"
    assert reasons[(1, 13)] == reasons[(2, 13)] == reasons[(3, 13)] == no_history
    assert reasons[(7, 13)] == no_history
    assert reasons[(8, 13)] == no_history
    assert reasons[(4, 13)] == "no picks payload for the gameweek"
    assert "gw=13" in reasons[(5, 13)]
    assert "element 999 not in staged players" in reasons[(5, 13)]
    assert reasons[(6, 13)]  # score_gameweek refuses a squad with no XI
    assert reasons[(7, 14)] == "no staged outcomes for the gameweek"
    assert "16 of 16 team-gameweeks" in str(err.value)
    assert "gw=13 entry=1 unscored: entry history has no points" in str(err.value)


@pytest.mark.parametrize("empty", ["entries", "gws"])
def test_nothing_to_reconcile_raises(empty: str) -> None:
    with pytest.raises(ScoringAnchorError, match="no entry × gameweek") as err:
        reconcile_scoring(
            season=_SEASON,
            gws=[] if empty == "gws" else [13],
            entries=[] if empty == "entries" else [_entry()],
            players=_players(),
            outcomes=_outcomes(),
        )
    assert err.value.table.is_empty()


def test_strict_actual_decisions_raise_instead_of_skipping() -> None:
    with pytest.raises(ActualLineError, match=r"2026-27 gw=11: KeyError"):
        actual_decisions(
            season=_SEASON,
            picks_by_gw={11: {"active_chip": None}},
            transfers=None,
            players=_players(),
            outcomes=_outcomes(),
            strict=True,
        )
