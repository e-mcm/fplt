"""Tests for the tiny-world scenario builder (``tests/tiny_world.py``)."""

from __future__ import annotations

from pathlib import Path

import pandera.errors as pa_errors
import polars as pl
import pytest

from fplt.data.raw import ingest_raw, iter_event_live, iter_snapshots
from fplt.data.store import DataStore
from fplt.schemas.staged import STAGED_SCHEMAS
from tests.tiny_world import (
    BLANK_GW,
    DEADLINES,
    DOUBLE_GW,
    DOUBLE_GW_TEAM_KEYS,
    POSTPONED_FIXTURE_ID,
    POSTPONED_FROM_GW,
    POSTPONED_TO_GW,
    TINY_NOW_T90M,
    TINY_SEASON,
    TRANSFER_FROM_TEAM_KEY,
    TRANSFER_PLAYER_KEY,
    TRANSFER_TO_TEAM_KEY,
    UNCHECKED_GW,
    TinyWorld,
    build_tiny_world,
    seed_tiny_world_bucket,
    write_tiny_world_staged,
)

_TABLES = {
    "players",
    "teams",
    "gameweeks",
    "fixtures",
    "player_status",
    "player_fixture_stats",
}


@pytest.fixture(scope="module")
def world() -> TinyWorld:
    return build_tiny_world()


def _latest(frame: pl.DataFrame, keys: list[str]) -> pl.DataFrame:
    return frame.sort("available_at").unique(subset=keys, keep="last")


def test_every_staged_table_validates(world: TinyWorld) -> None:
    assert set(world.staged) == _TABLES
    for name, frame in world.staged.items():
        assert not frame.is_empty(), name
        STAGED_SCHEMAS[name].validate(frame)
        assert frame.schema["available_at"] == pl.Datetime("us", "UTC")


def test_snapshot_tables_stamped_at_capture_time(world: TinyWorld) -> None:
    stamps = {capture.captured_at for capture in world.captures}
    assert len(stamps) == 4
    for name in ("players", "teams", "gameweeks", "fixtures", "player_status"):
        assert set(world.staged[name]["available_at"].to_list()) == stamps, name
    live_stamps = {live.captured_at for live in world.event_live}
    stats = world.staged["player_fixture_stats"]
    assert set(stats["available_at"].to_list()) == live_stamps
    assert stats["gw"].unique().to_list() == [1]
    # Every capture is published before the tick it feeds.
    assert max(stamps) < TINY_NOW_T90M


def test_double_gameweek_gives_two_fixtures_for_affected_teams(
    world: TinyWorld,
) -> None:
    fixtures = _latest(world.staged["fixtures"], ["fixture_id"])
    dgw = fixtures.filter(pl.col("gw") == DOUBLE_GW)
    per_team = (
        pl.concat([dgw["team_h_key"], dgw["team_a_key"]])
        .value_counts(name="n")
        .rename({"team_h_key": "team_key"})
    )
    counts = dict(zip(per_team["team_key"], per_team["n"], strict=True))
    assert len(counts) == 6
    for team_key, n in counts.items():
        assert n == (2 if team_key in DOUBLE_GW_TEAM_KEYS else 1), team_key


def test_blank_gameweek_has_no_gameweeks_row_or_fixtures(world: TinyWorld) -> None:
    gameweeks = world.staged["gameweeks"]
    assert BLANK_GW not in gameweeks["gw"].to_list()
    assert sorted(gameweeks["gw"].unique().to_list()) == sorted(DEADLINES)
    assert world.staged["fixtures"].filter(pl.col("gw") == BLANK_GW).is_empty()


def test_postponed_fixture_moves_in_a_later_snapshot(world: TinyWorld) -> None:
    rows = (
        world.staged["fixtures"]
        .filter(pl.col("fixture_id") == POSTPONED_FIXTURE_ID)
        .sort("available_at")
    )
    gws = rows["gw"].to_list()
    assert gws == [POSTPONED_FROM_GW] * 3 + [POSTPONED_TO_GW]
    moved = rows.row(-1, named=True)
    assert moved["kickoff_time"] > DEADLINES[POSTPONED_TO_GW]
    # Teams 4 and 6 then blank in the original GW.
    latest = _latest(world.staged["fixtures"], ["fixture_id"])
    gw3 = latest.filter(pl.col("gw") == POSTPONED_FROM_GW)
    teams = set(gw3["team_h_key"].to_list()) | set(gw3["team_a_key"].to_list())
    assert teams.isdisjoint(DOUBLE_GW_TEAM_KEYS)


def test_transferred_player_has_two_team_keys(world: TinyWorld) -> None:
    rows = (
        world.staged["players"]
        .filter(pl.col("player_key") == TRANSFER_PLAYER_KEY)
        .sort("available_at")
    )
    assert rows["team_key"].unique(maintain_order=True).to_list() == [
        TRANSFER_FROM_TEAM_KEY,
        TRANSFER_TO_TEAM_KEY,
    ]
    assert rows["element_id"].n_unique() == 1
    # Only that player changes club.
    others = world.staged["players"].filter(pl.col("player_key") != TRANSFER_PLAYER_KEY)
    assert (
        (others.group_by("player_key").agg(pl.col("team_key").n_unique()))
        .filter(pl.col("team_key") > 1)
        .is_empty()
    )


def test_unchecked_gameweek_finished_but_results_hidden(world: TinyWorld) -> None:
    gameweeks = world.staged["gameweeks"]
    unchecked = gameweeks.filter(pl.col("gw") == UNCHECKED_GW)
    assert not unchecked["data_checked"].any()
    latest = _latest(gameweeks, ["gw"]).sort("gw")
    assert latest.filter(pl.col("gw") == UNCHECKED_GW)["finished"].to_list() == [True]
    assert latest.filter(pl.col("gw") == 1)["data_checked"].to_list() == [True]
    fixtures = _latest(world.staged["fixtures"], ["fixture_id"])
    gw2 = fixtures.filter(pl.col("gw") == UNCHECKED_GW)
    assert gw2.height == 3
    assert gw2["team_h_score"].is_null().all()
    assert not gw2["finished"].any()
    gw1 = fixtures.filter(pl.col("gw") == 1)
    assert gw1["team_h_score"].is_not_null().all()


def test_build_is_deterministic() -> None:
    first = build_tiny_world()
    second = build_tiny_world()
    assert first.captures == second.captures
    for name, frame in first.staged.items():
        assert frame.equals(second.staged[name]), name


def test_omit_table_variant_drops_only_that_table() -> None:
    world = build_tiny_world(omit_table="player_status")
    assert set(world.staged) == _TABLES - {"player_status"}
    # Raw captures are untouched by staged variants.
    assert world.captures == build_tiny_world().captures


def test_null_column_variant_nulls_only_that_column(world: TinyWorld) -> None:
    variant = build_tiny_world(null_column=("player_status", "price"))
    status = variant.staged["player_status"]
    assert status["price"].is_null().all()
    assert status.schema["price"] == pl.Int64
    assert status.drop("price").equals(world.staged["player_status"].drop("price"))
    with pytest.raises(pa_errors.SchemaError):
        STAGED_SCHEMAS["player_status"].validate(status)


def test_null_column_on_nullable_column_still_validates() -> None:
    variant = build_tiny_world(null_column=("player_status", "ep_next"))
    status = variant.staged["player_status"]
    assert status["ep_next"].is_null().all()
    STAGED_SCHEMAS["player_status"].validate(status)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"omit_table": "nope"}, "unknown staged table"),
        ({"null_column": ("nope", "price")}, "unknown staged column"),
        ({"null_column": ("player_status", "nope")}, "unknown staged column"),
    ],
)
def test_unknown_variant_names_raise(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(KeyError, match=match):
        build_tiny_world(**kwargs)  # type: ignore[arg-type]


def test_seeded_bucket_ingests_to_the_same_staged_tables(
    tmp_path: Path, world: TinyWorld
) -> None:
    bucket = seed_tiny_world_bucket(tmp_path / "bucket", world)
    raw = bucket / "raw"
    assert (raw / "vaastav").is_dir()
    snaps = iter_snapshots(raw)
    assert [s.captured_at for s in snaps] == [c.captured_at for c in world.captures]
    assert all(s.season == TINY_SEASON for s in snaps)
    assert [(e.gw, e.captured_at) for e in iter_event_live(raw)] == [
        (live.gw, live.captured_at) for live in world.event_live
    ]
    store = DataStore(tmp_path / "data")
    ingest_raw(store, raw)
    for name, frame in world.staged.items():
        keys = [c for c in frame.columns if c != "source"]
        ingested = store.read(name).select(frame.columns).sort(keys)
        assert ingested.equals(frame.sort(keys)), name


def test_write_staged_lands_variants_unvalidated(tmp_path: Path) -> None:
    variant = build_tiny_world(omit_table="teams", null_column=("players", "team_key"))
    store = DataStore(tmp_path)
    write_tiny_world_staged(store, variant)
    assert not store.path("teams").exists()
    players = pl.read_parquet(store.path("players"))
    assert players["team_key"].is_null().all()
    for name in _TABLES - {"teams", "players"}:
        written = pl.read_parquet(store.path(name))
        assert written.equals(variant.staged[name]), name
