"""Latest-per-key snapshot reads and ``fplt sql`` staged views."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.store.builds import build_from_staged
from fplt.store.snapshot_views import (
    SNAPSHOT_TABLES,
    entity_keys,
    latest_rows,
    parse_as_of,
    resolve_cutoff,
    snapshot_source,
)
from fplt.store.sql import open_sql, run_sql
from fplt.types import GWKey
from tests.builders import build_league

# build_league: fixture 1 is staged unfinished at season start and finished
# (2-0) at kickoff + 3h, after the GW1 deadline and before the GW2 deadline.
_BETWEEN = datetime(2024, 8, 20, tzinfo=UTC)


def _fixture_one(frame: pl.DataFrame) -> dict[str, object]:
    rows = frame.filter(pl.col("fixture_id") == 1)
    assert rows.height == 1
    return rows.row(0, named=True)


def test_entity_keys_drop_available_at() -> None:
    assert entity_keys("fixtures") == ["season", "fixture_id"]
    assert entity_keys("player_fixture_stats") == [
        "season",
        "player_key",
        "fixture_id",
    ]
    assert entity_keys("match_odds") == [
        "season",
        "team_h_key",
        "team_a_key",
        "kickoff_time",
        "odds_kind",
    ]
    with pytest.raises(KeyError, match="unknown staged table"):
        entity_keys("nope")


def test_latest_rows_cutoffs_match_pit_view(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    assert store.read("fixtures").filter(pl.col("fixture_id") == 1).height == 2

    newest = latest_rows("fixtures", tmp_path)
    assert newest.height == 2
    assert _fixture_one(newest)["finished"] is True

    at_gw1 = latest_rows("fixtures", tmp_path, as_of=GWKey("2024-25", 1))
    assert _fixture_one(at_gw1)["finished"] is False
    assert _fixture_one(latest_rows("fixtures", tmp_path, at=_BETWEEN))["finished"]

    # Same rows a model's PITView.latest sees at each deadline.
    pit = PITData(store)
    for gw in (1, 2):
        ours = latest_rows("fixtures", tmp_path, as_of=GWKey("2024-25", gw))
        theirs = (
            pit.view(GWKey("2024-25", gw))
            .latest("fixtures", entity_keys("fixtures"))
            .collect()
        )
        assert ours.sort("fixture_id").equals(theirs.sort("fixture_id"))


def test_resolve_cutoff_rules(tmp_path: Path) -> None:
    build_league(DataStore(tmp_path))
    source = snapshot_source(tmp_path)
    assert source.build_id is None
    assert source.label == "staged"
    assert resolve_cutoff(source) is None
    naive = datetime(2024, 8, 20, 12)
    assert resolve_cutoff(source, at=naive) == naive.replace(tzinfo=UTC)
    assert resolve_cutoff(source, at=_BETWEEN) == _BETWEEN
    deadline = resolve_cutoff(source, as_of=GWKey("2024-25", 1))
    assert deadline == datetime(2024, 8, 16, 17, tzinfo=UTC)
    with pytest.raises(ValueError, match="at most one"):
        resolve_cutoff(source, as_of=GWKey("2024-25", 1), at=_BETWEEN)
    with pytest.raises(KeyError):
        resolve_cutoff(source, as_of=GWKey("2024-25", 9))


def test_source_prefers_latest_curated_build(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    manifest = build_from_staged(tmp_path, code_sha="test", push=False)
    # A later staged snapshot is not in the build.
    renamed = store.read("players").filter(pl.col("player_key") == 100)
    store.write(
        "players",
        renamed.with_columns(
            pl.lit("Renamed").alias("web_name"),
            pl.lit(_BETWEEN).cast(pl.Datetime("us", "UTC")).alias("available_at"),
        ),
    )
    source = snapshot_source(tmp_path)
    assert source.build_id == manifest.build_id
    assert source.label == f"build={manifest.build_id[:12]}"
    from_build = latest_rows("players", tmp_path)
    assert "Renamed" not in from_build["web_name"].to_list()
    assert source.deadline(GWKey("2024-25", 2)) == datetime(2024, 8, 23, 17, tzinfo=UTC)
    path = source.path("players")
    assert path is not None
    assert path.is_file()
    assert source.path("match_odds") is None  # empty staged tables are skipped


def test_source_path_missing_staged_table(tmp_path: Path) -> None:
    build_league(DataStore(tmp_path))
    source = snapshot_source(tmp_path)
    assert source.path("match_odds") is None
    staged = source.path("players")
    assert staged == DataStore(tmp_path).path("players")


def test_sql_registers_latest_and_history_views(tmp_path: Path) -> None:
    build_league(DataStore(tmp_path))
    con = open_sql(tmp_path)
    try:
        latest = con.sql("select finished from fixtures where fixture_id = 1").pl()
        assert latest["finished"].to_list() == [True]
        history = con.sql(
            "select count(*) as n from fixtures_history where fixture_id = 1"
        ).pl()
        assert history["n"].to_list() == [2]
        for table in SNAPSHOT_TABLES:
            con.sql(f"select * from {table} limit 0")  # noqa: S608 — fixed names
            con.sql(f"select * from {table}_history limit 0")  # noqa: S608
        empty = con.sql("select * from match_odds").pl()
        assert empty.is_empty()
        assert "odds_kind" in empty.columns
    finally:
        con.close()


def test_sql_views_respect_cutoff(tmp_path: Path) -> None:
    build_league(DataStore(tmp_path))
    query = "select finished from fixtures where fixture_id = 1"
    at_gw1 = run_sql(query, tmp_path, as_of=GWKey("2024-25", 1))
    assert at_gw1["finished"].to_list() == [False]
    assert run_sql(query, tmp_path, at=_BETWEEN)["finished"].to_list() == [True]
    history = run_sql(
        "select count(*) as n from fixtures_history where fixture_id = 1",
        tmp_path,
        as_of=GWKey("2024-25", 1),
    )
    assert history["n"].to_list() == [1]
    with pytest.raises(ValueError, match="at most one"):
        run_sql(query, tmp_path, as_of=GWKey("2024-25", 1), at=_BETWEEN)


def test_sql_views_read_curated_build(tmp_path: Path) -> None:
    build_league(DataStore(tmp_path))
    build_from_staged(tmp_path, code_sha="test", push=False)
    frame = run_sql(
        "select count(*) as n from fixtures_history",
        tmp_path,
        as_of=GWKey("2024-25", 2),
    )
    assert frame["n"].to_list() == [3]


def test_parse_as_of() -> None:
    assert parse_as_of("2026-27:13") == GWKey("2026-27", 13)
    for bad in ("2026-27", "2026-27:", ":13", "2026-27:x"):
        with pytest.raises(ValueError, match="SEASON:GW"):
            parse_as_of(bad)
    with pytest.raises(ValueError, match="gameweek"):
        parse_as_of("2026-27:40")


def test_cli_sql_as_of_and_at(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from fplt.cli import main

    build_league(DataStore(tmp_path))
    query = "select finished from fixtures where fixture_id = 1"
    main(["sql", "--data-dir", str(tmp_path), "--as-of", "2024-25:1", "-c", query])
    assert "false" in capsys.readouterr().out
    main(["sql", "--data-dir", str(tmp_path), "--at", "2024-08-20", "-c", query])
    assert "true" in capsys.readouterr().out
