"""Staged snapshots hide rows that were not available at the deadline."""

import gzip
import json
import logging
import traceback
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fplt.data import pit as pit_module
from fplt.data.pit import PITData, gameweek_window, horizon_gameweeks, staged_as_ofs
from fplt.data.raw import ingest_raw
from fplt.data.staging import stage_bootstrap
from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS
from fplt.types import GWKey
from tests.builders import build_league

_EARLY = datetime(2024, 8, 10, tzinfo=UTC)
_LATE = datetime(2024, 8, 18, tzinfo=UTC)
_BOOTSTRAP = {
    "teams": [
        {"id": 1, "code": 3, "name": "Arsenal", "short_name": "ARS"},
        {"id": 2, "code": 7, "name": "Spurs", "short_name": "TOT"},
    ],
    "elements": [
        {
            "id": 10,
            "code": 100,
            "team": 1,
            "element_type": 3,
            "web_name": "Saka",
            "status": "a",
            "news": "",
            "now_cost": 100,
            "ep_next": "6.0",
            "chance_of_playing_next_round": 100,
        }
    ],
    "events": [
        {
            "id": 1,
            "deadline_time": "2024-08-16T17:30:00Z",
            "finished": False,
            "data_checked": False,
        }
    ],
}
_FIXTURES = [
    {
        "id": 50,
        "event": 1,
        "team_h": 1,
        "team_a": 2,
        "kickoff_time": "2024-08-17T14:00:00Z",
        "finished": False,
        "team_h_score": None,
        "team_a_score": None,
    }
]


def test_view_hides_a_later_price_change(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    early = stage_bootstrap(_BOOTSTRAP, _FIXTURES, _EARLY, "2024-25")
    later_payload = {
        **_BOOTSTRAP,
        "elements": [{**_BOOTSTRAP["elements"][0], "now_cost": 105, "ep_next": "9.0"}],
    }
    late = stage_bootstrap(later_payload, _FIXTURES, _LATE, "2024-25")
    for frames in (early, late):
        for name, frame in frames.items():
            store.write(name, frame)
    view = PITData(store).view(GWKey("2024-25", 1))
    status = view.latest("player_status", by=["player_key"]).collect()
    assert status["price"].to_list() == [100]
    assert status["player_key"].to_list() == [100]
    assert view.cutoff < _LATE


def test_future_stats_stay_hidden(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    view = PITData(store).view(GWKey("2024-25", 2))
    visible = view.table("player_fixture_stats").collect()
    assert visible["total_points"].sort().to_list() == [2, 8]
    assert 40 not in visible["total_points"].to_list()


def test_rewind_hides_rows_after_the_earlier_cutoff(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    view = pit.view(GWKey("2024-25", 2)).within_seasons({"2024-25"})
    earlier = pit.view(GWKey("2024-25", 1))
    rewound = view.rewind(GWKey("2024-25", 1), earlier.cutoff)
    assert rewound.as_of == GWKey("2024-25", 1)
    assert rewound.cutoff == earlier.cutoff
    expected = earlier.table("player_fixture_stats").collect()
    got = rewound.table("player_fixture_stats").collect()
    assert got.height == expected.height
    assert got.height < view.table("player_fixture_stats").collect().height
    # The season window survives the rewind.
    assert rewound.cache_identity == view.cache_identity


def test_rewind_refuses_a_later_cutoff(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    view = pit.view(GWKey("2024-25", 1))
    later = pit.view(GWKey("2024-25", 2)).cutoff
    with pytest.raises(ValueError, match="cannot rewind forward"):
        view.rewind(GWKey("2024-25", 2), later)


def test_cache_identity_matches_equal_sources(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    a = pit.view(GWKey("2024-25", 1)).within_seasons({"2024-25"})
    b = pit.view(GWKey("2024-25", 2)).within_seasons({"2024-25"})
    assert a.cache_identity == b.cache_identity
    assert hash(a.cache_identity) == hash(b.cache_identity)
    other_store = build_league(DataStore(tmp_path / "other"))
    other = PITData(other_store).view(GWKey("2024-25", 1))
    assert other.cache_identity != a.cache_identity
    assert pit.view(GWKey("2024-25", 1)).cache_identity != a.cache_identity


def test_ingest_raw_writes_staged_parquet(tmp_path: Path) -> None:
    captured = (
        tmp_path
        / "raw"
        / "fpl_api"
        / "season=2024-25"
        / "captured_at=2024-08-10T00-00-00Z"
    )
    captured.mkdir(parents=True)
    for name, payload in (("bootstrap_static", _BOOTSTRAP), ("fixtures", _FIXTURES)):
        with gzip.open(captured / f"{name}.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)
    store = DataStore(tmp_path / "store")
    count = ingest_raw(store, tmp_path / "raw")
    assert count == 1
    players = store.read("players")
    assert players["player_key"].to_list() == [100]
    assert players["source"].to_list() == ["fpl_api"]
    assert store.read("fixtures")["team_h_score"].to_list() == [None]


def test_append_aligns_columns_before_concat(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    when = datetime(2024, 8, 1, tzinfo=UTC)
    frame = pl.DataFrame(
        {
            "season": ["2024-25"],
            "team_key": [1],
            "team_id": [1],
            "name": ["A"],
            "short_name": ["A"],
            "available_at": [when],
            "source": ["fpl_api"],
        }
    ).with_columns(pl.col("available_at").cast(pl.Datetime("us", "UTC")))
    store.write("teams", frame)
    flipped = frame.select(list(reversed(frame.columns))).with_columns(
        pl.lit(2).alias("team_key")
    )
    store.write("teams", flipped)
    saved = store.read("teams").sort("team_key")
    assert saved["team_key"].to_list() == [1, 2]


def test_write_normalizes_utc_without_a_second_collect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Validate and append the eager batch.

    ``write`` used to ``collect`` the same rows before pandera and again
    after it. A naive ``available_at`` is stamped UTC, an aware one is left
    alone, and appending keeps every schema column.
    """
    from_store: list[str] = []
    real = pl.LazyFrame.collect

    def spy(self: pl.LazyFrame, *args: object, **kwargs: object) -> pl.DataFrame:
        caller = traceback.extract_stack()[-2]
        if caller.filename.endswith("src/fplt/data/store.py"):
            from_store.append(caller.name)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    store = DataStore(tmp_path)
    naive = datetime(2024, 8, 1)
    frame = pl.DataFrame(
        {
            "season": ["2024-25"],
            "team_key": [1],
            "team_id": [1],
            "name": ["A"],
            "short_name": ["ARS"],
            "available_at": [naive],
            "source": ["fpl_api"],
        }
    )
    first = store.write("teams", frame)
    assert from_store == []
    assert first.columns == list(POLARS_SCHEMAS["teams"])
    assert first.schema["available_at"].time_zone == "UTC"
    assert first["available_at"][0] == datetime(2024, 8, 1, tzinfo=UTC)
    aware = frame.with_columns(
        pl.lit(2).alias("team_key"),
        pl.lit("B").alias("name"),
        pl.lit(datetime(2024, 8, 2, tzinfo=UTC)).alias("available_at"),
    )
    store.write("teams", aware)
    assert from_store == []
    saved = store.read("teams").sort("team_key")
    assert from_store == ["read"]
    assert saved.columns == list(POLARS_SCHEMAS["teams"])
    assert saved["name"].to_list() == ["A", "B"]
    assert saved["short_name"].to_list() == ["ARS", "ARS"]
    assert saved.schema["available_at"].time_zone == "UTC"


def test_rewind_moves_the_cutoff_back_and_keeps_the_season_window(
    tmp_path: Path,
) -> None:
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    later = pit.view(GWKey("2024-25", 2)).within_seasons({"2024-25"})
    earlier = later.rewind(GWKey("2024-25", 1))
    assert earlier.as_of == GWKey("2024-25", 1)
    assert earlier.cutoff == pit.deadline(GWKey("2024-25", 1))
    assert earlier.table("player_fixture_stats").collect().is_empty()
    assert later.table("player_fixture_stats").collect().height == 2
    windowed = pit.view(GWKey("2024-25", 2)).within_seasons({"2023-24"})
    assert windowed.rewind(GWKey("2024-25", 1)).table("players").collect().is_empty()
    with pytest.raises(ValueError, match="cannot rewind"):
        pit.view(GWKey("2024-25", 1)).rewind(GWKey("2024-25", 2))


def test_window_skips_blank_gameweeks_with_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: a GW with no staged row (2022-23 GW7) must not crash a window."""
    pit = PITData(build_league(DataStore(tmp_path)))
    with caplog.at_level(logging.WARNING, logger="fplt.data.pit"):
        keys = pit.window("2024-25", 1, 4)
    assert keys == [GWKey("2024-25", 1), GWKey("2024-25", 2)]
    assert "skipping 2 deadline(s) with no staged gameweek" in caplog.text
    assert "2024-25 gw3, 2024-25 gw4" in caplog.text


def test_window_expands_seasons_in_order(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    with pytest.raises(KeyError, match="2030-31"):
        gameweek_window(store, ["2024-25", "2030-31"], 2, 2)
    assert gameweek_window(store, "2024-25", 1, 2) == [
        GWKey("2024-25", 1),
        GWKey("2024-25", 2),
    ]


def test_horizon_gameweeks_counts_calendar_targets() -> None:
    """Horizons are calendar targets: a blank GW stays, GW 38 caps the list."""
    assert horizon_gameweeks(3, 3) == [3, 4, 5]
    assert horizon_gameweeks(37, 5) == [37, 38]
    assert horizon_gameweeks(38, 1) == [38]
    assert horizon_gameweeks(39, 2) == []
    assert horizon_gameweeks(5, 0) == []
    assert horizon_gameweeks(5, -1) == []


def test_staged_keeps_order_and_is_silent_when_all_staged(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    keys = [GWKey("2024-25", 2), GWKey("2024-25", 1)]
    with caplog.at_level(logging.WARNING, logger="fplt.data.pit"):
        assert pit.staged(keys) == keys
    assert caplog.text == ""
    assert staged_as_ofs(store, []) == []
    assert pit.window("2024-25", 3, 2) == []


def _uncached(store: DataStore, name: str, cutoff: datetime) -> pl.LazyFrame:
    """The PIT filter as written before the cutoff literal was cached."""
    return store.table(name).filter(pl.col("available_at") <= cutoff)


def test_table_matches_the_uncached_filter_rows_and_plan(tmp_path: Path) -> None:
    """Caching the cutoff literal leaves rows and query plan unchanged."""
    store = build_league(DataStore(tmp_path))
    pit = PITData(store)
    view = pit.view(GWKey("2024-25", 2))
    earlier_cutoff = pit.deadline(GWKey("2024-25", 1))
    # Read the later view first, so its literal is cached before the rewind.
    got = view.table("fixtures")
    want = _uncached(store, "fixtures", view.cutoff)
    assert got.explain() == want.explain()
    assert_frame_equal(got.collect(), want.collect())
    rewound = view.rewind(GWKey("2024-25", 1), earlier_cutoff)
    got_rewound = rewound.table("fixtures")
    want_rewound = _uncached(store, "fixtures", earlier_cutoff)
    assert got_rewound.explain() == want_rewound.explain()
    rows = got_rewound.collect()
    assert_frame_equal(rows, want_rewound.collect())
    # The rewound view sees a strict, non-empty subset: no row after its cutoff.
    assert 0 < rows.height < got.collect().height
    assert rows["available_at"].max() <= earlier_cutoff  # type: ignore[operator]
    # And the later view still sees its own rows after the rewind was read.
    assert_frame_equal(view.table("fixtures").collect(), want.collect())


def test_table_reuses_the_cutoff_literal_across_calls(tmp_path: Path) -> None:
    """Guard: repeated ``table()`` calls on one view must not rebuild the literal."""
    view = PITData(build_league(DataStore(tmp_path))).view(GWKey("2024-25", 2))
    view.table("fixtures")
    before = pit_module._literal.cache_info()
    for name in ("fixtures", "players", "player_fixture_stats"):
        view.table(name)
    after = pit_module._literal.cache_info()
    assert after.misses == before.misses
    assert after.hits == before.hits + 3


def test_cutoff_literal_keeps_zone_and_fold_apart() -> None:
    """Equal datetimes that build different literals never share a cache entry.

    The same instant in another zone gives another dtype, and ``fold`` picks
    another instant in a repeated hour; both compare (and hash) equal.
    """
    london = ZoneInfo("Europe/London")
    utc = datetime(2024, 8, 16, 17, 30, tzinfo=UTC)
    local = utc.astimezone(london)
    assert local == utc
    utc_dtype = pl.select(pit_module._cutoff_literal(utc)).schema["literal"]
    local_dtype = pl.select(pit_module._cutoff_literal(local)).schema["literal"]
    assert utc_dtype == pl.Datetime("us", "UTC")
    assert local_dtype == pl.Datetime("us", "Europe/London")
    first = datetime(2024, 10, 27, 1, 30, tzinfo=london)
    second = first.replace(fold=1)
    assert first == second
    instants = [
        pl.select(pit_module._cutoff_literal(when).dt.convert_time_zone("UTC")).item()
        for when in (first, second)
    ]
    assert instants == [
        datetime(2024, 10, 27, 0, 30, tzinfo=UTC),
        datetime(2024, 10, 27, 1, 30, tzinfo=UTC),
    ]
