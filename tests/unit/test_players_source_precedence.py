"""``players``: live FPL API rows win from a player's first capture (meaning).

vaastav backfills the live season after the fact, stamping a club spell at a
deadline it published weeks later; the FPL API captures are what a live run
saw. From a player's first capture onward only the captures stay. The vaastav
spells before it stay too: they are the only record of his club for the
gameweeks played before captures began (outcome clubs, design §7.2).
"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.data.outcomes import build_player_fixture_outcomes
from fplt.data.pit import PITView
from fplt.data.store import DataStore, prefer_sources
from fplt.schemas.staged import (
    SOURCE_PRECEDENCE,
    SOURCE_PRECEDENCE_KEEPS_EARLIER,
    entity_key,
)
from fplt.types import GWKey
from tests.builders import _DEADLINE_GW2, _START, build_league

_SEASON = "2024-25"
_FIRST_CAPTURE = _START + timedelta(days=100)
_KEYS = ["season", "player_key"]


def _rows(rows: list[tuple[int, int, datetime, str]]) -> pl.DataFrame:
    """Build ``players`` rows from (player_key, team_key, available_at, source)."""
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "player_key": [r[0] for r in rows],
            "element_id": [r[0] for r in rows],
            "team_key": [r[1] for r in rows],
            "position": ["MID"] * len(rows),
            "web_name": [f"p{r[0]}" for r in rows],
            "available_at": [r[2] for r in rows],
            "source": [r[3] for r in rows],
        }
    ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC")))


def _kept(frame: pl.DataFrame) -> list[tuple[int, int, str]]:
    ordered = frame.sort("player_key", "available_at")
    return ordered.select("player_key", "team_key", "source").rows()


# Player 100: two vaastav spells before his first capture, one stamped after.
# Player 200: vaastav only. Player 300: captures only.
_BATCHES = [
    _rows([(100, 3, _START, "vaastav"), (200, 5, _START, "vaastav")]),
    _rows([(100, 4, _START + timedelta(days=30), "vaastav")]),
    _rows(
        [
            (100, 4, _FIRST_CAPTURE, "fpl_api"),
            (100, 6, _FIRST_CAPTURE + timedelta(days=20), "fpl_api"),
            (300, 8, _FIRST_CAPTURE, "fpl_api"),
        ]
    ),
    # vaastav catches up later, with spells stamped after captures began.
    _rows(
        [
            (100, 9, _FIRST_CAPTURE + timedelta(days=10), "vaastav"),
            (200, 7, _FIRST_CAPTURE + timedelta(days=10), "vaastav"),
        ]
    ),
]
_EXPECTED = [
    (100, 3, "vaastav"),
    (100, 4, "vaastav"),
    (100, 4, "fpl_api"),
    (100, 6, "fpl_api"),
    (200, 5, "vaastav"),
    (200, 7, "vaastav"),
    (300, 8, "fpl_api"),
]


def test_players_declare_fpl_api_first_and_keep_earlier_history() -> None:
    assert SOURCE_PRECEDENCE["players"] == ("fpl_api", "vaastav")
    assert "players" in SOURCE_PRECEDENCE_KEEPS_EARLIER
    assert SOURCE_PRECEDENCE_KEEPS_EARLIER <= set(SOURCE_PRECEDENCE)
    # ``gw`` is in the crowd-count entity, so it has no earlier history to keep.
    assert "player_transfers" not in SOURCE_PRECEDENCE_KEEPS_EARLIER
    assert entity_key("players") == _KEYS


def test_live_rows_win_from_the_first_capture_and_earlier_spells_stay() -> None:
    stacked = pl.concat(_BATCHES)
    kept = prefer_sources(
        stacked, _KEYS, ("fpl_api", "vaastav"), table="players", keep_earlier=True
    )
    assert _kept(kept) == _EXPECTED
    assert kept.columns == stacked.columns


def test_plain_precedence_would_drop_the_history_before_the_first_capture() -> None:
    # Why ``players`` needs ``keep_earlier``: the per-entity rule used for
    # ``player_transfers`` deletes every vaastav spell of a captured player.
    kept = prefer_sources(
        pl.concat(_BATCHES), _KEYS, ("fpl_api", "vaastav"), table="players"
    )
    assert _kept(kept.filter(pl.col("player_key") == 100)) == [
        (100, 4, "fpl_api"),
        (100, 6, "fpl_api"),
    ]


def test_a_spell_stamped_at_the_instant_of_the_first_capture_is_dropped() -> None:
    frame = _rows(
        [(100, 9, _FIRST_CAPTURE, "vaastav"), (100, 4, _FIRST_CAPTURE, "fpl_api")]
    )
    kept = prefer_sources(
        frame, _KEYS, ("fpl_api", "vaastav"), table="players", keep_earlier=True
    )
    assert _kept(kept) == [(100, 4, "fpl_api")]


def test_each_source_yields_only_to_the_sources_preferred_to_it() -> None:
    day = timedelta(days=1)
    frame = _rows(
        [
            (1, 1, _START, "c"),
            (1, 2, _START + 1 * day, "b"),
            (1, 3, _START + 2 * day, "c"),  # after b's first row: dropped
            (1, 4, _START + 3 * day, "a"),
            (1, 5, _START + 4 * day, "b"),  # after a's first row: dropped
            (1, 6, _START + 5 * day, "c"),  # dropped
            (2, 7, _START, "c"),
            (2, 8, _START + 1 * day, "a"),
            (2, 9, _START + 2 * day, "c"),  # no b rows, but a is preferred too
        ]
    )
    kept = prefer_sources(frame, _KEYS, ("a", "b", "c"), table="t", keep_earlier=True)
    assert _kept(kept) == [
        (1, 1, "c"),
        (1, 2, "b"),
        (1, 4, "a"),
        (2, 7, "c"),
        (2, 8, "a"),
    ]


def test_keep_earlier_handles_an_empty_frame() -> None:
    empty = _rows([(100, 3, _START, "vaastav")]).clear()
    kept = prefer_sources(
        empty, _KEYS, ("fpl_api", "vaastav"), table="players", keep_earlier=True
    )
    assert kept.is_empty()
    assert kept.columns == empty.columns


def test_players_source_without_precedence_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"players: source\(s\) \['scrape'\]"):
        DataStore(tmp_path).write("players", _rows([(100, 3, _START, "scrape")]))


@settings(max_examples=30, deadline=None)
@given(order=st.permutations(list(range(len(_BATCHES)))))
def test_store_result_ignores_the_staging_order(
    tmp_path_factory: pytest.TempPathFactory, order: list[int]
) -> None:
    # Incremental and full curate stage the sources in different orders.
    store = DataStore(tmp_path_factory.mktemp("store"))
    for index in order:
        store.write("players", _BATCHES[index])
    assert _kept(store.read("players")) == _EXPECTED


def test_deadline_views_read_vaastav_before_and_live_after(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    for batch in _BATCHES:
        store.write("players", batch)

    def club(cutoff: datetime, player_key: int) -> list[tuple[int, str]]:
        view = PITView(GWKey(_SEASON, 1), cutoff, store)
        latest = view.latest("players", _KEYS).collect()
        mine = latest.filter(pl.col("player_key") == player_key)
        return mine.select("team_key", "source").rows()

    # No hole before the first capture: the vaastav spell in force is served.
    assert club(_START, 100) == [(3, "vaastav")]
    assert club(_FIRST_CAPTURE - timedelta(seconds=1), 100) == [(4, "vaastav")]
    # From the first capture the live club is served, never the vaastav spell
    # stamped ten days later (club 9), which a live run at that time never had.
    assert club(_FIRST_CAPTURE, 100) == [(4, "fpl_api")]
    assert club(_FIRST_CAPTURE + timedelta(days=15), 100) == [(4, "fpl_api")]
    assert club(_FIRST_CAPTURE + timedelta(days=25), 100) == [(6, "fpl_api")]
    # Never captured: vaastav keeps serving him.
    assert club(_FIRST_CAPTURE + timedelta(days=15), 200) == [(7, "vaastav")]


def test_outcome_before_the_first_capture_keeps_its_vaastav_club(
    tmp_path: Path,
) -> None:
    # build_league: fixture 1 is club 3 v club 7 in checked GW1. Player 300 is
    # known only to vaastav then (club 3); his first live capture is after the
    # match, at a club that is not in that fixture. Dropping every vaastav row
    # of a captured player would raise OutcomeClubError here.
    store = build_league(DataStore(tmp_path))
    store.write("players", _rows([(300, 3, _START, "vaastav")]))
    stats = store.read("player_fixture_stats").filter(pl.col("player_key") == 200)
    store.write(
        "player_fixture_stats", stats.with_columns(pl.lit(300).alias("player_key"))
    )
    store.write("players", _rows([(300, 9, _DEADLINE_GW2, "fpl_api")]))
    frame = build_player_fixture_outcomes(store)
    assert frame.filter(pl.col("player_key") == 300)["team_key"].to_list() == [3]
