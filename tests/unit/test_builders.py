"""Synthetic builders mimic FPL's id quirks so tests see them (bug kind: grain)."""

from pathlib import Path

import polars as pl

from fplt.data.store import DataStore
from tests.builders import add_declared_sources, build_league, build_promoted_league


def _fixture_ids(tmp_path: Path, **kwargs: bool) -> dict[str, set[int]]:
    store = build_promoted_league(DataStore(tmp_path), **kwargs)
    fixtures = store.read("fixtures")
    return {
        season: set(fixtures.filter(pl.col("season") == season)["fixture_id"])
        for season in ("2023-24", "2024-25")
    }


def test_promoted_league_restarts_fixture_ids_each_season(tmp_path: Path) -> None:
    """FPL fixture ids restart every season; the default builder does too."""
    ids = _fixture_ids(tmp_path)
    # 10 teams, double round robin: 90 fixtures per season, ids 1..90 in both.
    assert ids["2023-24"] == set(range(1, 91))
    assert ids["2024-25"] == set(range(1, 91))


def test_promoted_league_can_keep_counting_fixture_ids(tmp_path: Path) -> None:
    ids = _fixture_ids(tmp_path, fixture_ids_per_season=False)
    assert ids["2023-24"] == set(range(1, 91))
    assert ids["2024-25"] == set(range(91, 181))


_SIDE_TABLES = (
    "competition_fixtures",
    "understat_team_matches",
    "understat_player_matches",
    "match_odds",
    "player_injuries",
    "predicted_lineups",
    "player_transfers",
)


def test_add_declared_sources_stages_every_side_table(tmp_path: Path) -> None:
    store = add_declared_sources(build_league(DataStore(tmp_path)))
    tables = {name: store.read(name) for name in _SIDE_TABLES}
    clubs = {3, 7}
    assert set(tables["understat_team_matches"]["team_key"]) == clubs
    assert set(tables["understat_player_matches"]["team_key"]) == clubs
    assert set(tables["predicted_lineups"]["team_key"]) == clubs
    assert set(tables["match_odds"]["fixture_id"]) == {1, 2}
    assert set(tables["match_odds"]["odds_kind"]) == {"prematch_scheduled"}
    assert set(tables["player_transfers"]["player_key"]) == {100, 200}
    cup = tables["competition_fixtures"]
    assert cup.height == 1
    assert cup["team_h_key"].is_null().all()
    assert cup["team_a_key"].is_null().all()
    # Injuries carry the FPL fixture id, as staging maps it: a fixture the
    # injured player's club plays (step 30 follow-up).
    injury = tables["player_injuries"].row(0, named=True)
    game = store.read("fixtures").filter(pl.col("fixture_id") == injury["fixture_id"])
    assert injury["team_key"] in {game["team_h_key"][0], game["team_a_key"][0]}
    stats = store.read("player_fixture_stats")
    assert stats["expected_assists"].null_count() == 0


def test_add_declared_sources_completes_existing_tables(tmp_path: Path) -> None:
    """A test's own rows stay; only fixtures or clubs with none get a row."""
    store = build_league(DataStore(tmp_path))
    fixture = store.read("fixtures").filter(pl.col("fixture_id") == 1).tail(1)
    own = fixture.select(
        "season", "fixture_id", "team_h_key", "team_a_key", "kickoff_time"
    ).with_columns(
        pl.lit(1.5).alias("home_odds"),
        pl.lit(4.0).alias("draw_odds"),
        pl.lit(6.0).alias("away_odds"),
        pl.lit("closing_proxy").alias("odds_kind"),
        pl.col("kickoff_time").alias("available_at"),
        pl.lit("football_data").alias("source"),
    )
    store.write("match_odds", own)
    add_declared_sources(store)
    odds = store.read("match_odds")
    assert odds.select("fixture_id", "odds_kind").sort("fixture_id").rows() == [
        (1, "closing_proxy"),
        (2, "prematch_scheduled"),
    ]
    # A club added after the first call is covered by the second.
    added = (
        store.read("fixtures")
        .filter(pl.col("fixture_id") == 2)
        .with_columns(pl.lit(3).alias("fixture_id"), pl.lit(11).alias("team_h_key"))
    )
    store.write("fixtures", added)
    add_declared_sources(store)
    understat = store.read("understat_team_matches")
    assert sorted(understat["team_key"]) == [3, 7, 11]
    assert understat["match_id"].n_unique() == understat.height
    assert sorted(store.read("match_odds")["fixture_id"]) == [1, 2, 3]
    assert store.read("competition_fixtures").height == 1
