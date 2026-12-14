"""Outcome rows carry the player's club in that fixture (bug kind: grain)."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fplt.data.outcomes import (
    OutcomeClubError,
    build_player_fixture_outcomes,
    check_clubs_are_fixture_sides,
    stage_outcomes,
)
from fplt.data.store import DataStore
from tests.builders import _DEADLINE_GW2, _KICKOFF_GW1, _START, build_league

_SEASON = "2024-25"
# build_league: fixture 1 is club 3 (home) v club 7 (away) in checked GW1;
# player 100 is at club 3 and player 200 at club 7 from season start.


def _add_spell(store: DataStore, player_key: int, team_key: int, at: datetime) -> None:
    row = (
        store.read("players")
        .head(1)
        .with_columns(
            pl.lit(player_key).alias("player_key"),
            pl.lit(player_key).alias("element_id"),
            pl.lit(team_key).alias("team_key"),
            pl.lit(at).cast(pl.Datetime("us", "UTC")).alias("available_at"),
        )
    )
    store.write("players", row)


def _add_gw1_stats(store: DataStore, player_key: int) -> None:
    row = (
        store.read("player_fixture_stats")
        .filter(pl.col("player_key") == 200)
        .with_columns(pl.lit(player_key).alias("player_key"))
    )
    store.write("player_fixture_stats", row)


def _club(frame: pl.DataFrame, player_key: int) -> list[int]:
    return frame.filter(pl.col("player_key") == player_key)["team_key"].to_list()


def test_mover_keeps_the_club_he_played_for(tmp_path: Path) -> None:
    # Regression: the latest players row (club 9, after the GW1 match) used to
    # label the GW1 outcome, a club that is not even in that fixture.
    store = build_league(DataStore(tmp_path))
    _add_spell(store, 100, 9, _DEADLINE_GW2)
    frame = build_player_fixture_outcomes(store)
    assert _club(frame, 100) == [3]
    assert _club(frame, 200) == [7]


def test_mover_between_the_two_sides_uses_the_spell_at_kickoff(
    tmp_path: Path,
) -> None:
    # Both of his season clubs are in the fixture, so only the as-of row tells.
    store = build_league(DataStore(tmp_path))
    _add_spell(store, 100, 7, _DEADLINE_GW2)
    assert _club(build_player_fixture_outcomes(store), 100) == [3]


def test_club_first_seen_after_kickoff_is_derived_from_the_fixture_sides(
    tmp_path: Path,
) -> None:
    store = build_league(DataStore(tmp_path))
    _add_gw1_stats(store, 300)
    _add_spell(store, 300, 7, _KICKOFF_GW1 + timedelta(days=30))
    assert _club(build_player_fixture_outcomes(store), 300) == [7]


def test_later_club_overrides_a_stale_row_that_is_not_in_the_fixture(
    tmp_path: Path,
) -> None:
    # At kickoff the only row says club 9 (not playing); the season's other
    # club is the home side, which is therefore the club he played for.
    store = build_league(DataStore(tmp_path))
    _add_gw1_stats(store, 300)
    _add_spell(store, 300, 9, _START)
    _add_spell(store, 300, 3, _DEADLINE_GW2)
    assert _club(build_player_fixture_outcomes(store), 300) == [3]


def test_player_without_a_players_row_raises_instead_of_club_zero(
    tmp_path: Path,
) -> None:
    store = build_league(DataStore(tmp_path))
    _add_gw1_stats(store, 300)
    with pytest.raises(OutcomeClubError) as raised:
        build_player_fixture_outcomes(store)
    message = str(raised.value)
    assert "player_fixture_outcomes: 1 rows for 1 players" in message
    assert "2024-25 GW[1]" in message
    assert "player_keys: [300]" in message
    assert "club None fixture 1 (3 v 7)" in message
    with pytest.raises(OutcomeClubError):
        stage_outcomes(store)
    assert store.read("player_fixture_outcomes").is_empty()


def test_club_that_never_matches_a_side_raises(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    _add_gw1_stats(store, 300)
    _add_spell(store, 300, 9, _START)
    with pytest.raises(OutcomeClubError, match=r"player_keys: \[300\]"):
        build_player_fixture_outcomes(store)


def test_both_sides_known_only_after_kickoff_is_ambiguous(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    _add_gw1_stats(store, 300)
    _add_spell(store, 300, 3, _KICKOFF_GW1 + timedelta(days=1))
    _add_spell(store, 300, 7, _KICKOFF_GW1 + timedelta(days=30))
    with pytest.raises(OutcomeClubError, match=r"player_keys: \[300\]"):
        build_player_fixture_outcomes(store)


def _outcome_keys(clubs: dict[int, int | None], fixture_id: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(clubs),
            "gw": [1] * len(clubs),
            "fixture_id": [fixture_id] * len(clubs),
            "player_key": list(clubs),
            "team_key": list(clubs.values()),
        },
        schema_overrides={"team_key": pl.Int64},
    )


def test_guard_accepts_home_and_away_clubs(tmp_path: Path) -> None:
    fixtures = build_league(DataStore(tmp_path)).read("fixtures")
    check_clubs_are_fixture_sides(_outcome_keys({100: 3, 200: 7}), fixtures)
    check_clubs_are_fixture_sides(_outcome_keys({100: 3}).clear(), fixtures)


def test_guard_rejects_a_club_outside_the_fixture(tmp_path: Path) -> None:
    fixtures = build_league(DataStore(tmp_path)).read("fixtures")
    with pytest.raises(OutcomeClubError, match=r"club 9 fixture 1 \(3 v 7\)"):
        check_clubs_are_fixture_sides(_outcome_keys({100: 3, 200: 9}), fixtures)


def test_guard_rejects_a_fixture_that_is_not_staged(tmp_path: Path) -> None:
    fixtures = build_league(DataStore(tmp_path)).read("fixtures")
    with pytest.raises(OutcomeClubError, match=r"fixture 99 \(None v None\)"):
        check_clubs_are_fixture_sides(_outcome_keys({100: 3}, 99), fixtures)


def test_guard_names_at_most_twenty_players(tmp_path: Path) -> None:
    fixtures = build_league(DataStore(tmp_path)).read("fixtures")
    clubs: dict[int, int | None] = {key: None for key in range(500, 523)}
    with pytest.raises(OutcomeClubError) as raised:
        check_clubs_are_fixture_sides(_outcome_keys(clubs), fixtures)
    message = str(raised.value)
    assert "23 rows for 23 players" in message
    assert "519] and 3 more" in message
    assert "520" not in message
