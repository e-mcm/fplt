"""Stage The Odds API captures into ``match_odds`` (recorded live capture)."""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.automation import curate as curate_mod
from fplt.automation.curate import _side_ingest, live_raw_prefixes
from fplt.data.remote import Remote
from fplt.data.store import DataStore
from fplt.data.the_odds_api import (
    OddsApiUnknownTeamError,
    default_team_map_path,
    ingest_the_odds_api,
    iter_raw_captures,
    load_odds_api_team_names,
    parse_capture,
    read_capture,
)
from fplt.schemas.staged import MatchOddsSchema

pytestmark = pytest.mark.usefixtures("degraded_input_gate")

_STAMP = "2026-12-27T19-31-29Z"
_CAPTURED = datetime(2026, 12, 27, 19, 31, 29, tzinfo=UTC)
# Trimmed real capture: Palace v Arsenal (kicked off before the capture),
# Hull v Leeds (two books on a 2.5 totals line), Ipswich v Chelsea.
_FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / f"the_odds_api_epl_odds_{_STAMP}.json.gz"
)
_TEAMS = load_odds_api_team_names()


def _events() -> list[dict[str, Any]]:
    return read_capture(_FIXTURE)


def _raw_capture(raw: Path, stamp: str = _STAMP, season: str = "2026-27") -> Path:
    dest = raw / "the_odds_api" / f"season={season}" / f"captured_at={stamp}"
    dest.mkdir(parents=True)
    shutil.copyfile(_FIXTURE, dest / "odds.json.gz")
    return dest / "odds.json.gz"


def _fixtures_table(store: DataStore) -> None:
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": ["2026-27"],
                "fixture_id": [181],
                "gw": [18],
                "team_h_key": [88],
                "team_a_key": [2],
                "kickoff_time": [datetime(2026, 12, 29, 19, 30, tzinfo=UTC)],
                "team_h_score": [None],
                "team_a_score": [None],
                "finished": [False],
                "available_at": [datetime(2026, 12, 27, tzinfo=UTC)],
                "source": ["fpl_api"],
            }
        ),
    )


def test_team_map_covers_every_club_in_the_live_capture() -> None:
    assert default_team_map_path().is_file()
    names = {e[side] for e in _events() for side in ("home_team", "away_team")}
    assert names <= set(_TEAMS)
    assert _TEAMS["Brighton and Hove Albion"] == 36
    assert _TEAMS["Nottingham Forest"] == 17


def test_parse_capture_means_books_and_keeps_only_upcoming() -> None:
    frame = parse_capture(_events(), "2026-27", _TEAMS, _CAPTURED)
    MatchOddsSchema.validate(frame)
    # Palace v Arsenal kicked off at 19:00, before the 19:31 capture.
    assert frame.height == 2
    hull = frame.filter(pl.col("team_h_key") == 88).row(0, named=True)
    assert hull["team_a_key"] == 2
    assert hull["home_odds"] == pytest.approx((4.33 + 4.75 + 4.5 + 4.33 + 4.5) / 5)
    assert hull["draw_odds"] == pytest.approx((3.4 + 3.6 + 3.6 + 3.55 + 3.7) / 5)
    assert hull["away_odds"] == pytest.approx((1.75 + 1.75 + 1.8 + 1.77 + 1.77) / 5)
    # Only the two 2.5 lines count; casumo's 2.25 line is left out.
    assert hull["over_25_odds"] == pytest.approx(2.02)
    assert hull["under_25_odds"] == pytest.approx((1.75 + 1.76) / 2)
    assert hull["kickoff_time"] == datetime(2026, 12, 29, 19, 30, tzinfo=UTC)
    assert hull["available_at"] == _CAPTURED
    assert hull["odds_kind"] == "prematch_captured"
    assert hull["source"] == "the_odds_api"
    assert hull["fixture_id"] is None


def test_parse_capture_empty_and_unpriced_events() -> None:
    assert parse_capture([], "2026-27", _TEAMS, _CAPTURED).is_empty()
    event = {
        "id": "x",
        "commence_time": "2026-12-30T19:30:00Z",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "bookmakers": [
            # Missing draw, and a non-1X2 market: no complete triple.
            {
                "markets": [
                    {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 2}]}
                ]
            },
            {"markets": [{"key": "h2h_lay", "outcomes": []}]},
        ],
    }
    assert parse_capture([event], "2026-27", _TEAMS, _CAPTURED).is_empty()


def test_parse_capture_null_totals_without_a_25_line() -> None:
    frame = parse_capture(_events(), "2026-27", _TEAMS, _CAPTURED)
    ipswich = frame.filter(pl.col("team_h_key") == 40).row(0, named=True)
    # grosvenor's 2.5 line only.
    assert ipswich["over_25_odds"] == pytest.approx(1.54)
    events = _events()
    for book in events[2]["bookmakers"]:
        book["markets"] = [m for m in book["markets"] if m["key"] != "totals"]
    frame = parse_capture(events, "2026-27", _TEAMS, _CAPTURED)
    row = frame.filter(pl.col("team_h_key") == 40).row(0, named=True)
    assert row["over_25_odds"] is None
    assert row["under_25_odds"] is None


def test_parse_capture_unknown_team_raises() -> None:
    events = _events()
    events[1]["home_team"] = "Wrexham"
    with pytest.raises(OddsApiUnknownTeamError, match="Wrexham") as info:
        parse_capture(events, "2026-27", _TEAMS, _CAPTURED)
    assert info.value.team == "Wrexham"


def test_parse_capture_missing_team_raises() -> None:
    events = _events()
    del events[1]["away_team"]
    with pytest.raises(ValueError, match="has no teams"):
        parse_capture(events, "2026-27", _TEAMS, _CAPTURED)


def test_parse_capture_missing_kickoff_raises() -> None:
    events = _events()
    del events[1]["commence_time"]
    with pytest.raises(ValueError, match="no kickoff"):
        parse_capture(events, "2026-27", _TEAMS, _CAPTURED)


@given(
    prices=st.lists(
        st.tuples(*(st.floats(min_value=1.01, max_value=50.0) for _ in range(3))),
        min_size=1,
        max_size=8,
    )
)
def test_mean_odds_lie_between_book_min_and_max(
    prices: list[tuple[float, float, float]],
) -> None:
    books = [
        {
            "markets": [
                {
                    "key": "h2h",
                    "outcomes": [
                        {"name": "Arsenal", "price": h},
                        {"name": "Draw", "price": d},
                        {"name": "Chelsea", "price": a},
                    ],
                }
            ]
        }
        for h, d, a in prices
    ]
    event = {
        "commence_time": "2026-12-30T19:30:00Z",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "bookmakers": books,
    }
    row = parse_capture([event], "2026-27", _TEAMS, _CAPTURED).row(0, named=True)
    for i, col in enumerate(("home_odds", "draw_odds", "away_odds")):
        side = [p[i] for p in prices]
        assert min(side) - 1e-4 <= row[col] <= max(side) + 1e-4


def test_read_capture_rejects_non_list(tmp_path: Path) -> None:
    path = tmp_path / "odds.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"message": "x"}).encode()))
    with pytest.raises(ValueError, match="not a JSON list"):
        read_capture(path)


def test_iter_raw_captures_orders_and_handles_missing(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    assert iter_raw_captures(raw) == []
    late = _raw_capture(raw, "2026-12-28T01-00-00Z")
    early = _raw_capture(raw)
    found = iter_raw_captures(raw)
    assert [p for p, _, _ in found] == [early, late]
    assert found[0][1:] == ("2026-27", _CAPTURED)


def test_ingest_joins_fixture_ids_and_bounds_by_until(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _raw_capture(raw)
    store = DataStore(tmp_path / "data")
    _fixtures_table(store)
    assert ingest_the_odds_api(store, raw, _TEAMS) == 1
    odds = store.read("match_odds")
    assert odds.height == 2
    hull = odds.filter(pl.col("team_h_key") == 88)
    assert hull["fixture_id"].to_list() == [181]
    bounded = DataStore(tmp_path / "bounded")
    assert (
        ingest_the_odds_api(
            bounded, raw, _TEAMS, until=datetime(2026, 12, 27, tzinfo=UTC)
        )
        == 0
    )
    assert bounded.read("match_odds").is_empty()


def test_ingest_unchanged_recapture_collapses(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _raw_capture(raw)
    _raw_capture(raw, "2026-12-27T20-00-00Z")
    store = DataStore(tmp_path / "data")
    assert ingest_the_odds_api(store, raw, _TEAMS) == 2
    # Identical lines: one row per match, at the earliest capture.
    odds = store.read("match_odds")
    assert odds.height == 2
    assert set(odds["available_at"].to_list()) == {_CAPTURED}


def test_ingest_skips_unmapped_capture_when_collecting(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    bad = _raw_capture(raw)
    store = DataStore(tmp_path / "data")
    teams = {k: v for k, v in _TEAMS.items() if k != "Hull City"}
    with pytest.raises(OddsApiUnknownTeamError):
        ingest_the_odds_api(store, raw, teams)
    skipped: list[tuple[Path, str]] = []
    assert ingest_the_odds_api(store, raw, teams, skipped=skipped) == 0
    assert skipped == [(bad, "Hull City")]


def test_side_ingest_stages_the_odds_api(tmp_path: Path) -> None:
    """Curate stages raw/the_odds_api into match_odds (none did before v15)."""
    raw = tmp_path / "raw"
    _raw_capture(raw)
    store = DataStore(tmp_path)
    assert _side_ingest(store, raw) == ()
    odds = store.read("match_odds")
    assert set(odds["source"].unique()) == {"the_odds_api"}
    assert odds.height == 2


def test_side_ingest_degrades_on_unmapped_odds_api_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    _raw_capture(raw)
    teams = {k: v for k, v in _TEAMS.items() if k != "Hull City"}
    monkeypatch.setattr(curate_mod, "load_odds_api_team_names", lambda: teams)
    degraded = _side_ingest(DataStore(tmp_path), raw)
    assert degraded == (
        "the_odds_api: unmapped team 'Hull City' in "
        f"the_odds_api/season=2026-27/captured_at={_STAMP}/odds.json.gz",
    )


def test_incremental_curate_lists_the_odds_api_current_season(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: a raw source incremental curate never lists is never staged."""
    monkeypatch.setattr(
        curate_mod, "lsf", lambda *_a, **_k: ["season=2025-26/", "season=2026-27/"]
    )
    prefixes = live_raw_prefixes(Remote(target="x", kind="data", env={}))
    assert "the_odds_api/season=2026-27" in prefixes
