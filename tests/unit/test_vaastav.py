"""Vaastav seasons land in the same staged tables, with degraded availability."""

import hashlib
import logging
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from pandera.errors import SchemaError

from fplt.data.outcomes import stage_outcomes
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.data.vaastav import (
    AmbiguousFixtureError,
    ClubChangeDeadlineError,
    ClubNotInFixtureError,
    MissingElementCodeError,
    PlayerBeforeDebutError,
    _players,  # pyright: ignore[reportPrivateUsage]
    _status,  # pyright: ignore[reportPrivateUsage]
    _transfers,  # pyright: ignore[reportPrivateUsage]
    check_clubs_in_fixtures,
    check_players_not_before_debut,
    import_available,
    import_season,
    is_complete_vaastav_capture,
    latest_season_dirs,
    remap_gameweek,
)
from fplt.models.universe import player_fixtures
from fplt.schemas.vaastav_source import VaastavSourceFile, VaastavSourceManifest
from fplt.types import GWKey

_KICKOFF = datetime(2021, 8, 14, 14, 0, tzinfo=UTC)
_KICKOFF_GW2 = datetime(2021, 8, 21, 14, 0, tzinfo=UTC)


def _write_complete_source(capture_dir: Path, *, seasons: list[str]) -> None:
    """Write a verified ``_source.json`` covering every file under ``data/``."""
    data = capture_dir / "data"
    entries: list[VaastavSourceFile] = []
    for path in sorted(data.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(capture_dir).as_posix()
        payload = path.read_bytes()
        entries.append(
            VaastavSourceFile(
                path=rel,
                bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        )
    stamp = capture_dir.name.removeprefix("captured_at=")
    captured_at = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=UTC)
    manifest = VaastavSourceManifest(
        repo="https://example.test/vaastav.git",
        commit_sha="a" * 40,
        captured_at=captured_at,
        seasons=seasons,
        files=entries,
    )
    (capture_dir / "_source.json").write_text(
        manifest.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )


def _write_season(
    root: Path,
    *,
    starts: list[int] | None = None,
    team: list[object] | None = None,
) -> Path:
    season = root / "2021-22"
    (season / "gws").mkdir(parents=True)
    pl.DataFrame(
        {
            "id": [1, 2],
            "code": [100, 200],
            "element_type": [3, 3],
            "web_name": ["A", "B"],
            "team": [1, 2],
        }
    ).write_csv(season / "players_raw.csv")
    pl.DataFrame(
        {"id": [1, 2], "code": [3, 7], "name": ["A", "B"], "short_name": ["A", "B"]}
    ).write_csv(season / "teams.csv")
    pl.DataFrame(
        {
            "id": [50, 51],
            "event": [1, 2],
            "team_h": [1, 2],
            "team_a": [2, 1],
            "kickoff_time": [
                _KICKOFF.strftime("%Y-%m-%dT%H:%M:%SZ"),
                _KICKOFF_GW2.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ],
            "finished": [True, False],
            "team_h_score": [2, None],
            "team_a_score": [0, None],
        }
    ).write_csv(season / "fixtures.csv")
    gw_starts = [1, 1] if starts is None else starts
    gw_team = [1, 2] if team is None else team
    pl.DataFrame(
        {
            "name": ["A", "B"],
            "element": [1, 2],
            "fixture": [50, 51],
            "GW": [1, 2],
            # A is home for club 1 in fixture 50; B home for club 2 in 51.
            "was_home": [True, True],
            "team": gw_team,
            "opponent_team": [2, 1],
            "minutes": [90, 10],
            "total_points": [8, 1],
            "goals_scored": [1, 0],
            "assists": [0, 0],
            "clean_sheets": [1, 0],
            "goals_conceded": [0, 0],
            "saves": [0, 0],
            "bonus": [0, 0],
            "yellow_cards": [0, 0],
            "red_cards": [0, 0],
            "own_goals": [0, 0],
            "penalties_saved": [0, 0],
            "penalties_missed": [0, 0],
            "starts": gw_starts,
            "value": [45, 51],
            "kickoff_time": [
                _KICKOFF.strftime("%Y-%m-%dT%H:%M:%SZ"),
                _KICKOFF_GW2.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ],
            "position": ["MID", "NOPE"],
        }
    ).write_csv(season / "gws" / "merged_gw.csv")
    return season


def test_results_stay_hidden_until_after_kickoff(tmp_path: Path) -> None:
    season = _write_season(tmp_path)
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    view = PITData(store).view(GWKey("2021-22", 1))
    assert view.table("player_fixture_stats").collect().is_empty()
    fixtures = view.latest("fixtures", by=["fixture_id"]).collect().sort("fixture_id")
    assert fixtures["team_h_score"].to_list() == [None, None]
    assert store.read("players")["player_key"].sort().to_list() == [100, 200]
    assert store.read("players")["source"].to_list() == ["vaastav", "vaastav"]
    assert store.read("players")["team_key"].sort().to_list() == [3, 7]
    assert store.read("teams")["team_key"].sort().to_list() == [3, 7]
    later = PITData(store).view(GWKey("2021-22", 2))
    visible = later.table("player_fixture_stats").collect()
    assert visible["total_points"].to_list() == [8]
    assert visible["player_key"].to_list() == [100]
    deadline = store.read("gameweeks").sort("gw")
    assert deadline["data_checked"].to_list() == [True, False]
    assert deadline["deadline_time"][0] == _KICKOFF - timedelta(hours=2)


def test_named_club_uses_the_team_code(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path, team=["A", "B"]), "2021-22")
    assert store.read("players")["team_key"].sort().to_list() == [3, 7]


def test_status_stages_per_gw_value_as_price(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path), "2021-22")
    status = store.read("player_status").sort("player_key")
    assert status["status"].to_list() == ["a", "a"]
    assert status["ep_next"].to_list() == [None, None]
    assert status["chance_of_playing"].to_list() == [None, None]
    assert status["chance_of_playing_this_round"].to_list() == [None, None]
    assert status["news_added"].to_list() == [None, None]
    assert status["penalties_order"].to_list() == [None, None]
    assert status["corners_and_indirect_freekicks_order"].to_list() == [None, None]
    assert status["direct_freekicks_order"].to_list() == [None, None]
    assert status["price"].to_list() == [45, 51]
    assert status["available_at"].to_list() == [
        _KICKOFF - timedelta(hours=2),
        _KICKOFF_GW2 - timedelta(hours=2),
    ]
    players = store.read("players").sort("element_id")
    assert players["position"].to_list() == ["MID", "MID"]
    gw1 = PITData(store).view(GWKey("2021-22", 1))
    prices = (
        gw1.latest("player_status", ["season", "player_key"])
        .collect()
        .sort("player_key")
    )
    assert prices["price"].to_list() == [45]
    assert prices["player_key"].to_list() == [100]
    gw2 = PITData(store).view(GWKey("2021-22", 2))
    later = (
        gw2.latest("player_status", ["season", "player_key"])
        .collect()
        .sort("player_key")
    )
    assert later["player_key"].to_list() == [100, 200]
    assert later["price"].to_list() == [45, 51]


def _with_transfers(season: Path, *, double: bool = False) -> None:
    gw = pl.read_csv(season / "gws" / "merged_gw.csv").with_columns(
        pl.Series("transfers_in", [500, 20]),
        pl.Series("transfers_out", [100, 80]),
        pl.Series("transfers_balance", [400, -60]),
        pl.Series("selected", [9000, 300]),
    )
    if double:
        # A double gameweek repeats the same counts on a second fixture row
        # (another fixture: one player-fixture row is unique on the grain).
        second = gw.head(1).with_columns(
            pl.lit(52, dtype=pl.Int64).alias("fixture"),
            pl.lit(False).alias("was_home"),
        )
        gw = pl.concat([gw, second])
    gw.write_csv(season / "gws" / "merged_gw.csv")


def test_transfers_staged_at_each_gw_deadline(tmp_path: Path) -> None:
    season = _write_season(tmp_path)
    _with_transfers(season, double=True)
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    rows = store.read("player_transfers").sort("gw")
    assert rows.height == 2  # the repeated DGW row collapses
    assert rows["player_key"].to_list() == [100, 200]
    assert rows["transfers_in"].to_list() == [500, 20]
    assert rows["transfers_out"].to_list() == [100, 80]
    assert rows["transfers_balance"].to_list() == [400, -60]
    assert rows["selected"].to_list() == [9000, 300]
    assert rows["source"].to_list() == ["vaastav", "vaastav"]
    assert rows["available_at"].to_list() == [
        _KICKOFF - timedelta(hours=2),
        _KICKOFF_GW2 - timedelta(hours=2),
    ]
    # PIT: GW2's transfers are hidden at the GW1 deadline, visible at GW2's.
    gw1 = PITData(store).view(GWKey("2021-22", 1)).table("player_transfers")
    assert gw1.collect()["gw"].to_list() == [1]
    gw2 = PITData(store).view(GWKey("2021-22", 2)).table("player_transfers")
    assert sorted(gw2.collect()["gw"].to_list()) == [1, 2]


def _double_home_gameweek(tmp_path: Path, *, row_fixture: int = 52) -> Path:
    """Team 1 plays two home fixtures (50 and 52) in GW1; player A plays both.

    A's second ``merged_gw`` row names ``row_fixture`` (52, or an id that is
    missing from ``fixtures.csv``).
    """
    season = _write_season(tmp_path)
    fixtures = pl.read_csv(season / "fixtures.csv")
    second_kickoff = (_KICKOFF + timedelta(days=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
    extra = fixtures.head(1).with_columns(
        pl.lit(52, dtype=pl.Int64).alias("id"),
        pl.lit(second_kickoff).alias("kickoff_time"),
    )
    pl.concat([fixtures, extra]).write_csv(season / "fixtures.csv")
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    again = gw.head(1).with_columns(
        pl.lit(row_fixture, dtype=pl.Int64).alias("fixture")
    )
    pl.concat([gw, again]).write_csv(season / "gws" / "merged_gw.csv")
    return season


def test_double_home_gameweek_keeps_both_fixtures(tmp_path: Path) -> None:
    """Regression (grain): the (team, GW, was_home) lookup gave both rows 52.

    The duplicate player-fixture row used to be dropped silently by
    ``DataStore.write``; since A2 it fails the staged grain instead.
    """
    season = _double_home_gameweek(tmp_path)
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    stats = store.read("player_fixture_stats").filter(pl.col("player_key") == 100)
    assert sorted(stats["fixture_id"].to_list()) == [50, 52]
    second = _KICKOFF + timedelta(days=3, hours=3)  # kickoff + result lag
    assert stats.sort("fixture_id")["available_at"][1] == second


def test_unknown_row_fixture_falls_back_to_the_team_key(tmp_path: Path) -> None:
    """A row id missing from fixtures.csv uses the one (team, GW, home) match."""
    season = _write_season(tmp_path)
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    gw.with_columns(pl.Series("fixture", [99, 51])).write_csv(
        season / "gws" / "merged_gw.csv"
    )
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    stats = store.read("player_fixture_stats").sort("gw")
    assert stats["fixture_id"].to_list() == [50, 51]


def test_ambiguous_team_lookup_raises(tmp_path: Path) -> None:
    """A row whose id is unknown cannot pick between two home fixtures."""
    season = _double_home_gameweek(tmp_path, row_fixture=99)
    store = DataStore(tmp_path / "store")
    with pytest.raises(AmbiguousFixtureError, match=r"2021-22 GW1.*\[50, 52\]"):
        import_season(store, season, "2021-22")


def test_transfers_empty_without_columns_or_deadline(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path), "2021-22")
    assert store.read("player_transfers").is_empty()
    gw = pl.DataFrame(
        {
            "element": [1],
            "GW": [5],
            "transfers_in": [1],
            "transfers_out": [0],
            "transfers_balance": [1],
            "selected": [1],
        }
    )
    assert _transfers(gw, {1: 100}, "2021-22", {}).is_empty()
    assert _transfers(gw.head(0), {}, "2021-22", {}).is_empty()


def test_zero_starts_are_kept(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path, starts=[0, 0]), "2021-22")
    stats = store.read("player_fixture_stats").sort("gw")
    assert stats["starts"].to_list() == [0, 0]
    assert stats["minutes"].to_list() == [90, 10]


def test_defensive_contribution_defaults_to_zero_when_absent(
    tmp_path: Path,
) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path), "2021-22")
    stats = store.read("player_fixture_stats")
    assert stats["defensive_contribution"].to_list() == [0, 0]


def test_defensive_contribution_staged_when_present(tmp_path: Path) -> None:
    season = _write_season(tmp_path)
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    gw = gw.with_columns(pl.Series("defensive_contribution", [2, 0]))
    gw.write_csv(season / "gws" / "merged_gw.csv")
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    stats = store.read("player_fixture_stats").sort("gw")
    assert stats["defensive_contribution"].to_list() == [2, 0]


def test_expected_xg_null_when_vaastav_columns_absent(tmp_path: Path) -> None:
    store = DataStore(tmp_path / "store")
    import_season(store, _write_season(tmp_path), "2021-22")
    stats = store.read("player_fixture_stats")
    assert stats["expected_goals"].to_list() == [None, None]
    assert stats["expected_assists"].to_list() == [None, None]
    assert stats["expected_goal_involvements"].to_list() == [None, None]
    assert stats["expected_goals_conceded"].to_list() == [None, None]


def test_expected_xg_staged_from_vaastav_when_present(tmp_path: Path) -> None:
    season = _write_season(tmp_path)
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    gw = gw.with_columns(
        pl.Series("expected_goals", [0.55, 0.0]),
        pl.Series("expected_assists", [0.12, 0.3]),
        pl.Series("expected_goal_involvements", [0.67, 0.3]),
        pl.Series("expected_goals_conceded", [1.1, 0.8]),
    )
    gw.write_csv(season / "gws" / "merged_gw.csv")
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    stats = store.read("player_fixture_stats").sort("gw")
    assert stats["expected_goals"].to_list() == [0.55, 0.0]
    assert stats["expected_assists"].to_list() == [0.12, 0.3]
    assert stats["expected_goal_involvements"].to_list() == [0.67, 0.3]
    assert stats["expected_goals_conceded"].to_list() == [1.1, 0.8]
    assert stats["available_at"].to_list() == [
        _KICKOFF + timedelta(hours=3),
        _KICKOFF_GW2 + timedelta(hours=3),
    ]


def test_seasons_before_results_min_and_missing_files_are_skipped(
    tmp_path: Path,
) -> None:
    store = DataStore(tmp_path / "store")
    too_early = tmp_path / "2015-16"
    (too_early / "gws").mkdir(parents=True)
    (too_early / "gws" / "merged_gw.csv").write_text(
        "element,GW\n1,1\n", encoding="utf-8"
    )
    pl.DataFrame(
        {
            "id": [1],
            "event": [1],
            "team_h": [1],
            "team_a": [2],
            "kickoff_time": [_KICKOFF.strftime("%Y-%m-%dT%H:%M:%SZ")],
            "finished": [True],
            "team_h_score": [1],
            "team_a_score": [0],
        }
    ).write_csv(too_early / "fixtures.csv")
    import_season(store, too_early, "2015-16")
    import_season(store, tmp_path / "absent", "2024-25")
    assert not store.path("fixtures").exists()
    assert not store.path("players").exists()


def test_latin1_gameweek_file_and_missing_starts(tmp_path: Path) -> None:
    season = tmp_path / "2022-23"
    (season / "gws").mkdir(parents=True)
    text = (
        "name,element,GW,was_home,team,minutes,total_points,position,kickoff_time\n"
        "Caf\xe9,1,1,True,1,70,5,FWD,2022-08-06T14:00:00Z\n"
    )
    (season / "gws" / "merged_gw.csv").write_bytes(text.encode("latin1"))
    pl.DataFrame({"id": [1], "code": [900]}).write_csv(season / "players_raw.csv")
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2022-23")
    players = store.read("players")
    assert players["web_name"].to_list() == ["Café"]
    assert players["player_key"].to_list() == [900]
    stats = store.read("player_fixture_stats")
    assert stats["starts"].to_list() == [1]
    assert stats["fixture_id"].to_list() == [0]
    assert stats["available_at"][0] == datetime(2022, 8, 6, 17, 0, tzinfo=UTC)


def test_blank_team_uses_the_row_kickoff(tmp_path: Path) -> None:
    season = tmp_path / "2023-24"
    (season / "gws").mkdir(parents=True)
    pl.DataFrame(
        {
            "name": ["A"],
            "element": [4],
            "fixture": [9],
            "GW": [1],
            "was_home": [True],
            "team": ["n/a"],
            "minutes": [0],
            "position": ["GK"],
            "kickoff_time": ["2023-08-12 11:30:00"],
        }
    ).write_csv(season / "gws" / "merged_gw.csv")
    pl.DataFrame({"id": [4], "code": [400]}).write_csv(season / "players_raw.csv")
    pl.DataFrame(
        {
            "id": [None],
            "code": [None],
            "name": ["Unused"],
            "short_name": [None],
        }
    ).write_csv(season / "teams.csv")
    pl.DataFrame(
        {
            "id": [9],
            "event": [None],
            "team_h": [1],
            "team_a": [2],
            "kickoff_time": [None],
            "finished": [False],
            "team_h_score": [None],
            "team_a_score": [None],
        }
    ).write_csv(season / "fixtures.csv")
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2023-24")
    assert store.read("teams").is_empty()
    assert store.read("fixtures").is_empty()
    assert store.read("gameweeks").is_empty()
    stats = store.read("player_fixture_stats")
    assert stats["fixture_id"].to_list() == [9]
    assert stats["available_at"][0] == datetime(2023, 8, 12, 14, 30, tzinfo=UTC)
    assert stats["starts"].to_list() == [0]


def test_header_only_gameweek_writes_empty_tables(tmp_path: Path) -> None:
    season = tmp_path / "2024-25"
    (season / "gws").mkdir(parents=True)
    (season / "gws" / "merged_gw.csv").write_text("element,GW\n", encoding="utf-8")
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2024-25")
    assert store.read("players").is_empty()
    assert store.read("player_status").is_empty()
    assert store.read("player_fixture_stats").is_empty()


def _raw_season(
    data_dir: Path,
    season: str,
    *,
    stamp: str = "2026-11-27T12-00-00Z",
    finalize: bool = True,
) -> Path:
    """Place a minimal season under ``raw/vaastav/captured_at=…/data/<season>``."""
    capture = data_dir / "raw" / "vaastav" / f"captured_at={stamp}"
    root = capture / "data" / season
    (root / "gws").mkdir(parents=True)
    (root / "gws" / "merged_gw.csv").write_text("element,GW\n", encoding="utf-8")
    if finalize:
        # Merge seasons already present under this capture into the manifest.
        seasons = sorted(
            p.name for p in (capture / "data").iterdir() if p.is_dir() and "-" in p.name
        )
        _write_complete_source(capture, seasons=seasons)
    return root


def test_import_available_includes_results_only_seasons(tmp_path: Path) -> None:
    early = _raw_season(tmp_path, "2020-21", finalize=False)
    pl.DataFrame(
        {"id": [1, 2], "code": [3, 7], "name": ["A", "B"], "short_name": ["A", "B"]}
    ).write_csv(early / "teams.csv")
    pl.DataFrame(
        {
            "id": [50],
            "event": [1],
            "team_h": [1],
            "team_a": [2],
            "kickoff_time": [_KICKOFF.strftime("%Y-%m-%dT%H:%M:%SZ")],
            "finished": [True],
            "team_h_score": [2],
            "team_a_score": [0],
        }
    ).write_csv(early / "fixtures.csv")
    _raw_season(tmp_path, "2024-25")
    # Legacy data/<season>/ must be ignored.
    legacy = tmp_path / "2023-24" / "gws"
    legacy.mkdir(parents=True)
    (legacy / "merged_gw.csv").write_text("element,GW\n1,1\n", encoding="utf-8")
    store = DataStore(tmp_path / "store")
    assert import_available(store, tmp_path) == ["2020-21", "2024-25"]
    fixtures = store.read("fixtures")
    assert fixtures["season"].unique().to_list() == ["2020-21"]
    assert fixtures.height == 2  # schedule + result
    assert store.read("teams")["season"].to_list() == ["2020-21", "2020-21"]
    assert store.read("players").is_empty()


def test_import_available_uses_latest_capture_per_season(tmp_path: Path) -> None:
    first = _raw_season(
        tmp_path, "2022-23", stamp="2025-01-01T00-00-00Z", finalize=False
    )
    (first / "marker.txt").write_text("old", encoding="utf-8")
    _write_complete_source(first.parents[1], seasons=["2022-23"])
    second = _raw_season(
        tmp_path, "2022-23", stamp="2026-06-01T00-00-00Z", finalize=False
    )
    (second / "marker.txt").write_text("new", encoding="utf-8")
    _write_complete_source(second.parents[1], seasons=["2022-23"])
    dirs = latest_season_dirs(tmp_path)
    assert dirs["2022-23"] == second


def test_raw_and_legacy_layout_stage_equivalently(tmp_path: Path) -> None:
    """Same season files → same staged tables from legacy vs raw/vaastav."""
    legacy_root = tmp_path / "legacy"
    raw_root = tmp_path / "raw_layout"
    legacy_season = _write_season(legacy_root)
    capture = raw_root / "raw" / "vaastav" / "captured_at=2026-11-01T00-00-00Z"
    raw_season = capture / "data" / "2021-22"
    raw_season.parent.mkdir(parents=True)
    shutil.copytree(legacy_season, raw_season)
    _write_complete_source(capture, seasons=["2021-22"])

    legacy_store = DataStore(tmp_path / "legacy_store")
    import_season(legacy_store, legacy_season, "2021-22")
    raw_store = DataStore(tmp_path / "raw_store")
    assert import_available(raw_store, raw_root) == ["2021-22"]

    for table in (
        "players",
        "teams",
        "fixtures",
        "gameweeks",
        "player_status",
        "player_fixture_stats",
    ):
        left = legacy_store.read(table).sort(legacy_store.read(table).columns)
        right = raw_store.read(table).sort(raw_store.read(table).columns)
        assert left.equals(right), table


def test_pit_ignores_capture_stamp_for_history(tmp_path: Path) -> None:
    """A late captured_at still exposes 2021-22 rows by row-level available_at."""
    season = _write_season(tmp_path / "src")
    capture = tmp_path / "raw" / "vaastav" / "captured_at=2026-11-27T12-00-00Z"
    dest = capture / "data" / "2021-22"
    dest.parent.mkdir(parents=True)
    shutil.copytree(season, dest)
    _write_complete_source(capture, seasons=["2021-22"])
    store = DataStore(tmp_path / "store")
    assert import_available(store, tmp_path) == ["2021-22"]
    # Before kickoff+3h: results hidden; schedule visible at season_start.
    early = PITData(store).view(GWKey("2021-22", 1))
    assert early.table("player_fixture_stats").collect().is_empty()
    assert not early.latest("fixtures", by=["fixture_id"]).collect().is_empty()
    later = PITData(store).view(GWKey("2021-22", 2))
    assert later.table("player_fixture_stats").collect()["total_points"].to_list() == [
        8
    ]


def test_incomplete_capture_ignored_by_import_and_latest(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Altered payload with ``_source.json`` present is skipped (#353)."""
    good = _raw_season(tmp_path, "2021-22", stamp="2026-01-01T00-00-00Z")
    bad_root = _raw_season(
        tmp_path, "2024-25", stamp="2026-02-01T00-00-00Z", finalize=False
    )
    capture = bad_root.parents[1]
    _write_complete_source(capture, seasons=["2024-25"])
    # Corrupt a listed file after the manifest was written.
    (bad_root / "gws" / "merged_gw.csv").write_text("tampered\n", encoding="utf-8")
    assert is_complete_vaastav_capture(good.parents[1])
    assert not is_complete_vaastav_capture(capture)
    with caplog.at_level(logging.WARNING):
        dirs = latest_season_dirs(tmp_path)
    assert dirs == {"2021-22": good}
    assert "sha256 mismatch" in caplog.text
    store = DataStore(tmp_path / "store")
    assert import_available(store, tmp_path) == ["2021-22"]


def test_missing_listed_file_skips_capture(tmp_path: Path) -> None:
    """``_source.json`` listing a missing file → incomplete (#353)."""
    root = _raw_season(
        tmp_path, "2021-22", stamp="2026-03-01T00-00-00Z", finalize=False
    )
    capture = root.parents[1]
    _write_complete_source(capture, seasons=["2021-22"])
    (root / "gws" / "merged_gw.csv").unlink()
    assert not is_complete_vaastav_capture(capture)
    assert latest_season_dirs(tmp_path) == {}


def test_missing_source_json_skips_capture(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Capture dir without ``_source.json`` is incomplete (#353)."""
    _raw_season(tmp_path, "2021-22", stamp="2026-04-01T00-00-00Z", finalize=False)
    with caplog.at_level(logging.WARNING):
        assert latest_season_dirs(tmp_path) == {}
    assert "missing _source.json" in caplog.text


def test_invalid_source_json_skips_capture(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Corrupt ``_source.json`` is incomplete (#353)."""
    root = _raw_season(
        tmp_path, "2021-22", stamp="2026-05-01T00-00-00Z", finalize=False
    )
    capture = root.parents[1]
    (capture / "_source.json").write_text("{not-json\n", encoding="utf-8")
    with caplog.at_level(logging.WARNING):
        assert not is_complete_vaastav_capture(capture)
    assert "invalid _source.json" in caplog.text
    assert latest_season_dirs(tmp_path) == {}


def _write_results_season(
    root: Path,
    season: str,
    *,
    events: list[int],
    finished: list[bool] | None = None,
) -> Path:
    """Minimal results-only season (teams + fixtures, no player tables)."""
    season_dir = root / season
    season_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        {"id": [1, 2], "code": [3, 7], "name": ["A", "B"], "short_name": ["A", "B"]}
    ).write_csv(season_dir / "teams.csv")
    n = len(events)
    done = [True] * n if finished is None else finished
    kickoffs = [
        datetime(int(season.split("-")[0]), 8, 10 + i, 14, 0, tzinfo=UTC)
        for i in range(n)
    ]
    pl.DataFrame(
        {
            "id": list(range(50, 50 + n)),
            "event": events,
            "team_h": [1] * n,
            "team_a": [2] * n,
            "kickoff_time": [k.strftime("%Y-%m-%dT%H:%M:%SZ") for k in kickoffs],
            "finished": done,
            "team_h_score": [2 if d else None for d in done],
            "team_a_score": [0 if d else None for d in done],
        }
    ).write_csv(season_dir / "fixtures.csv")
    return season_dir


def test_remap_gameweek_only_shifts_2019_20_restart() -> None:
    assert remap_gameweek("2019-20", 29) == 29
    assert remap_gameweek("2019-20", 39) == 30
    assert remap_gameweek("2019-20", 47) == 38
    assert remap_gameweek("2020-21", 39) == 39
    assert remap_gameweek("2021-22", 1) == 1


def test_results_only_season_stages_fixtures_not_players(tmp_path: Path) -> None:
    season = _write_results_season(tmp_path, "2020-21", events=[1, 2])
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2020-21")
    fixtures = store.read("fixtures").sort("gw", "available_at")
    assert fixtures["gw"].to_list() == [1, 1, 2, 2]
    assert fixtures["source"].to_list() == ["vaastav"] * 4
    assert store.read("teams")["team_key"].sort().to_list() == [3, 7]
    assert store.read("gameweeks")["gw"].sort().to_list() == [1, 2]
    assert not store.path("players").exists()
    assert not store.path("player_status").exists()
    assert not store.path("player_fixture_stats").exists()
    assert not store.path("player_transfers").exists()


def test_2019_20_restart_gameweeks_remap_to_30_38(tmp_path: Path) -> None:
    season = _write_results_season(
        tmp_path, "2019-20", events=[29, 39, 47], finished=[True, True, True]
    )
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2019-20")
    gws = store.read("gameweeks").sort("gw")["gw"].to_list()
    assert gws == [29, 30, 38]
    fixture_gws = (
        store.read("fixtures").filter(pl.col("finished")).sort("gw")["gw"].to_list()
    )
    assert fixture_gws == [29, 30, 38]
    assert max(fixture_gws) <= 38


def test_results_only_consumers_tolerate_missing_players(tmp_path: Path) -> None:
    """player_fixtures / outcomes must not assume every staged season has players."""
    season = _write_results_season(
        tmp_path, "2018-19", events=[1, 2], finished=[True, False]
    )
    store = DataStore(tmp_path / "store")
    import_season(store, season, "2018-19")
    stage_outcomes(store)
    assert store.read("fixture_outcomes").height == 1
    assert not store.path("player_fixture_outcomes").exists()
    # At GW2 the GW1 result is visible, but there are still no players to join.
    view = PITData(store).view(GWKey("2018-19", 2))
    assert player_fixtures(view, [GWKey("2018-19", 2)]).is_empty()
    finished = (
        view.latest("fixtures", by=["fixture_id"]).filter(pl.col("finished")).collect()
    )
    assert finished["team_h_score"].to_list() == [2]
    assert finished["gw"].to_list() == [1]


def test_verbatim_duplicate_merged_gw_rows_are_dropped_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Upstream 2025-26 merged_gw.csv repeats 10 rows verbatim.
    season = _write_season(tmp_path)
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    pl.concat([gw, gw.head(1)]).write_csv(season / "gws" / "merged_gw.csv")
    store = DataStore(tmp_path / "store")
    with caplog.at_level(logging.WARNING, logger="fplt.data.vaastav"):
        import_season(store, season, "2021-22")
    stats = store.read("player_fixture_stats")
    assert stats.height == gw.height
    assert "dropped 1 verbatim duplicate rows" in caplog.text
    assert "2021-22" in caplog.text


def test_conflicting_duplicate_merged_gw_rows_fail_the_grain(tmp_path: Path) -> None:
    season = _write_season(tmp_path)
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    conflicting = gw.head(1).with_columns(pl.col("minutes") + 1)
    pl.concat([gw, conflicting]).write_csv(season / "gws" / "merged_gw.csv")
    with pytest.raises(SchemaError, match="not unique"):
        import_season(DataStore(tmp_path / "store"), season, "2021-22")


def _mover_season(root: Path) -> Path:
    """Four clubs, two GWs; player 5 moves from club 1 to club 2 after GW1.

    His ``team`` label is the end-of-season club (2) on both rows, as in
    vaastav; only the fixture and ``was_home`` say where he played in GW1.
    """
    season = root / "2025-26"
    (season / "gws").mkdir(parents=True)
    pl.DataFrame({"id": [5], "code": [500]}).write_csv(season / "players_raw.csv")
    pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "code": [31, 43, 8, 14],
            "name": ["P", "Q", "R", "S"],
            "short_name": ["P", "Q", "R", "S"],
        }
    ).write_csv(season / "teams.csv")
    kick1 = datetime(2025, 8, 16, 14, 0, tzinfo=UTC)
    kick2 = datetime(2025, 8, 23, 14, 0, tzinfo=UTC)
    stamp = "%Y-%m-%dT%H:%M:%SZ"
    pl.DataFrame(
        {
            "id": [60, 63, 61, 62],
            "event": [1, 1, 2, 2],
            "team_h": [1, 2, 2, 1],
            "team_a": [3, 4, 3, 4],
            "kickoff_time": [kick1.strftime(stamp)] * 2 + [kick2.strftime(stamp)] * 2,
            "finished": [True] * 4,
            "team_h_score": [1, 0, 2, 1],
            "team_a_score": [0, 0, 1, 1],
        }
    ).write_csv(season / "fixtures.csv")
    pl.DataFrame(
        {
            "name": ["Mover", "Mover"],
            "element": [5, 5],
            "fixture": [60, 61],
            "GW": [1, 2],
            "was_home": [True, True],
            "team": ["Q", "Q"],
            "minutes": [90, 90],
            "total_points": [6, 2],
            "position": ["DEF", "DEF"],
            "kickoff_time": [kick1.strftime(stamp), kick2.strftime(stamp)],
        }
    ).write_csv(season / "gws" / "merged_gw.csv")
    return season


def test_mid_season_mover_keeps_his_club_as_of_each_gameweek(tmp_path: Path) -> None:
    """Regression (grain): every GW was mapped onto the end-of-season club.

    Before the fix the GW1 forecast row was fixture 63 (club 2's), while he
    played fixture 60 for club 1, so realised points never attached.
    """
    store = DataStore(tmp_path / "store")
    import_season(store, _mover_season(tmp_path), "2025-26")
    players = store.read("players").sort("available_at")
    assert players["team_key"].to_list() == [31, 43]
    gw2_deadline = datetime(2025, 8, 23, 12, 0, tzinfo=UTC)
    assert players["available_at"].to_list() == [
        datetime(2025, 7, 1, tzinfo=UTC),
        gw2_deadline,
    ]
    data = PITData(store)
    gw1, gw2 = GWKey("2025-26", 1), GWKey("2025-26", 2)
    # At the GW1 deadline the move is unknown: both GWs use the old club.
    early = player_fixtures(data.view(gw1), [gw1, gw2]).sort("gw")
    assert early["fixture_id"].to_list() == [60, 62]
    # Each GW's own deadline maps him onto the fixture he really played.
    forecast = pl.concat(
        [player_fixtures(data.view(key), [key]) for key in (gw1, gw2)]
    ).select("gw", "player_key", "fixture_id")
    stage_outcomes(store)
    outcomes = store.read("player_fixture_outcomes")
    attached = forecast.join(
        outcomes.select("player_key", "fixture_id", "pts"),
        on=["player_key", "fixture_id"],
        how="left",
        validate="1:1",
    ).sort("gw")
    assert attached["fixture_id"].to_list() == [60, 61]
    assert attached["pts"].to_list() == [6, 2]


def test_club_outside_the_fixture_fails_staging(tmp_path: Path) -> None:
    """Kind guard: the end-of-season club at GW1 is not a side of fixture 60."""
    store = DataStore(tmp_path / "store")
    import_season(store, _mover_season(tmp_path), "2025-26")
    stale = store.read("players").sort("available_at").tail(1)
    stale = stale.with_columns(
        pl.lit(datetime(2025, 7, 1, tzinfo=UTC)).alias("available_at")
    )
    deadlines = {
        int(row["gw"]): row["deadline_time"]
        for row in store.read("gameweeks").iter_rows(named=True)
    }
    with pytest.raises(
        ClubNotInFixtureError, match=r"2025-26 GW1 player_key 500 club 43 fixture 60"
    ):
        check_clubs_in_fixtures(
            stale, store.read("player_fixture_stats"), store.read("fixtures"), deadlines
        )


def test_club_change_without_a_deadline_raises() -> None:
    """A move needs a deadline (or kickoff) to stamp; never fall back to 1 July."""
    gw = pl.DataFrame({"element": [5, 5], "GW": [1, 2], "position": ["DEF", "DEF"]})
    with pytest.raises(ClubChangeDeadlineError, match="player 5 changes club in GW2"):
        _players(
            gw, {5: 500}, [31, 43], "2025-26", datetime(2025, 7, 1, tzinfo=UTC), {}
        )


def test_club_change_without_a_deadline_uses_the_row_kickoff() -> None:
    gw = pl.DataFrame(
        {
            "element": [5, 5],
            "GW": [1, 2],
            "kickoff_time": ["2025-08-16T14:00:00Z", "2025-08-23T14:00:00Z"],
        }
    )
    staged = _players(
        gw, {5: 500}, [31, 43], "2025-26", datetime(2025, 7, 1, tzinfo=UTC), {}
    )
    assert staged.sort("available_at")["available_at"][1] == datetime(
        2025, 8, 23, 12, 0, tzinfo=UTC
    )


def _late_joiner_season(root: Path) -> Path:
    """The mover season plus player 6, who joins club 2 after GW1.

    Player 5 is in the game from GW1. Player 6 has no GW1 row, as vaastav
    gives a player rows only from the gameweek he was added to the game; his
    GW2 row has zero minutes.
    """
    season = _mover_season(root)
    pl.DataFrame({"id": [5, 6], "code": [500, 600]}).write_csv(
        season / "players_raw.csv"
    )
    gw = pl.read_csv(season / "gws" / "merged_gw.csv")
    joiner = gw.filter(pl.col("GW") == 2).with_columns(
        pl.lit("Joiner").alias("name"),
        pl.lit(6, dtype=pl.Int64).alias("element"),
        pl.lit(0, dtype=pl.Int64).alias("minutes"),
        pl.lit(0, dtype=pl.Int64).alias("total_points"),
    )
    pl.concat([gw, joiner]).write_csv(season / "gws" / "merged_gw.csv")
    return season


def _deadlines(store: DataStore) -> dict[int, datetime]:
    return {
        int(row["gw"]): row["deadline_time"]
        for row in store.read("gameweeks").iter_rows(named=True)
    }


def test_late_joiner_is_not_visible_before_his_first_gameweek(tmp_path: Path) -> None:
    """Regression (grain / PIT leak): every player was stamped at 1 July.

    Before the fix player 6 was in the GW1 view, so GW1 and GW2 were forecast
    for a player who was not in the game until GW2.
    """
    store = DataStore(tmp_path / "store")
    import_season(store, _late_joiner_season(tmp_path), "2025-26")
    first = (
        store.read("players").group_by("player_key").agg(pl.col("available_at").min())
    )
    stamps = dict(zip(first["player_key"], first["available_at"], strict=True))
    assert stamps == {
        500: datetime(2025, 7, 1, tzinfo=UTC),
        600: datetime(2025, 8, 23, 12, 0, tzinfo=UTC),
    }
    data = PITData(store)
    gw1, gw2 = GWKey("2025-26", 1), GWKey("2025-26", 2)
    early = player_fixtures(data.view(gw1), [gw1, gw2])
    assert set(early["player_key"]) == {500}
    # At his first gameweek's deadline he is forecast for the fixture he is in.
    at_debut = player_fixtures(data.view(gw2), [gw2]).sort("player_key")
    assert at_debut.select("player_key", "fixture_id").rows() == [(500, 61), (600, 61)]


def test_player_before_debut_fails_staging(tmp_path: Path) -> None:
    """Kind guard: a GW2 joiner stamped at 1 July is visible at the GW1 deadline."""
    store = DataStore(tmp_path / "store")
    import_season(store, _late_joiner_season(tmp_path), "2025-26")
    stats, deadlines = store.read("player_fixture_stats"), _deadlines(store)
    players = store.read("players")
    check_players_not_before_debut(players, stats, deadlines)
    leaked = players.with_columns(
        pl.lit(datetime(2025, 7, 1, tzinfo=UTC)).alias("available_at")
    )
    with pytest.raises(
        PlayerBeforeDebutError,
        match=r"1 staged players .* season 2025-26 player_key 600 first in GW2 "
        r"\(deadline 2025-08-23T12:00Z\) but available at 2025-07-01T00:00Z",
    ):
        check_players_not_before_debut(leaked, stats, deadlines)
    # Nothing to compare, or no deadline for the debut gameweek: not checked.
    check_players_not_before_debut(leaked.clear(), stats, deadlines)
    check_players_not_before_debut(leaked, stats.clear(), deadlines)
    check_players_not_before_debut(leaked, stats, {})
    check_players_not_before_debut(leaked, stats, {1: deadlines[1]})


def test_missing_element_code_is_not_used_as_player_key(tmp_path: Path) -> None:
    """Regression: an element absent from players_raw used to keep its id."""
    season = _write_season(tmp_path)
    pl.DataFrame({"id": [1], "code": [100]}).write_csv(season / "players_raw.csv")
    with pytest.raises(
        MissingElementCodeError,
        match=r"vaastav players 2021-22 GW2: element=2 has no code in players_raw",
    ):
        import_season(DataStore(tmp_path / "store"), season, "2021-22")


def test_unparsed_gameweek_still_requires_a_player_code() -> None:
    """A GW below 1 still refuses an element id standing in for ``player_key``."""
    moment = datetime(2021, 7, 1, tzinfo=UTC)
    gw = pl.DataFrame({"element": [9], "GW": [0], "value": [40]})
    with pytest.raises(
        MissingElementCodeError,
        match=r"vaastav player_status 2021-22 GW0: element=9 has no code",
    ):
        _status(gw, {1: 100}, "2021-22", moment, {})
    staged = _status(gw, {9: 900}, "2021-22", moment, {})
    assert staged["player_key"].to_list() == [900]
    assert staged["price"].to_list() == [0]


def test_late_joiner_without_a_deadline_raises() -> None:
    """A debut needs a deadline (or kickoff) to stamp; never fall back to 1 July."""
    gw = pl.DataFrame({"element": [5, 6], "GW": [1, 2], "position": ["DEF", "DEF"]})
    with pytest.raises(ClubChangeDeadlineError, match="player 6 joins the game in GW2"):
        _players(
            gw,
            {5: 500, 6: 600},
            [31, 43],
            "2025-26",
            datetime(2025, 7, 1, tzinfo=UTC),
            {},
        )
