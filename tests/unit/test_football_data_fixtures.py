"""football-data fixtures.csv captures stage as ``prematch_captured`` odds.

E0 lists a match only after it is played, so before this the upcoming
gameweek had no ``match_odds`` and the market clean-sheet prior was dead
live. ``fixtures.csv`` rows are available at their capture time, never
earlier.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.curate import capture_dirs_after
from fplt.data.football_data import (
    fixtures_raw_path,
    ingest_football_data,
    iter_raw_fixtures,
    parse_fixtures_csv,
)
from fplt.data.store import DataStore
from fplt.schemas.staged import TABLE_KEYS, MatchOddsSchema

_CSV = (
    Path(__file__).resolve().parents[1] / "fixtures" / "football_data" / "fixtures.csv"
)
_TEAMS = {
    "Arsenal": 3,
    "Tottenham": 6,
    "Man United": 1,
    "Fulham": 54,
    "Liverpool": 14,
    "Ipswich": 40,
}
_SEASON = "2026-27"
_TUE = datetime(2026, 12, 1, 18, 20, tzinfo=UTC)
_FRI = datetime(2026, 12, 4, 18, 20, tzinfo=UTC)
_SAT = datetime(2026, 12, 5, 9, 20, tzinfo=UTC)
# Arsenal v Tottenham, 6 Dec 2026 15:00 London (GMT).
_KICKOFF = datetime(2026, 12, 6, 15, 0, tzinfo=UTC)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H-%M-%SZ")


def _capture(raw: Path, moment: datetime, body: str | None = None) -> Path:
    dest = fixtures_raw_path(raw, _SEASON, _stamp(moment))
    dest.parent.mkdir(parents=True, exist_ok=True)
    if body is None:
        shutil.copyfile(_CSV, dest)
    else:
        dest.write_text(body, encoding="utf-8")
    return dest


def test_parse_keeps_upcoming_e0_rows_with_odds_at_capture_time() -> None:
    frame = parse_fixtures_csv(_CSV, _SEASON, _TEAMS, _TUE)
    MatchOddsSchema.validate(frame)
    # E1 row filtered, no-odds row skipped; Liverpool v Ipswich (1 Dec 20:00)
    # kicks off after the Tuesday 18:20 capture, so it stays.
    assert frame.select("team_h_key", "team_a_key").rows() == [(3, 6), (14, 40)]
    row = frame.row(0, named=True)
    assert row["kickoff_time"] == _KICKOFF
    assert row["odds_kind"] == "prematch_captured"
    assert row["available_at"] == _TUE  # capture time, never earlier
    assert (row["home_odds"], row["draw_odds"], row["away_odds"]) == (1.55, 4.2, 6.0)
    assert (row["over_25_odds"], row["under_25_odds"]) == (1.7, 2.2)
    assert row["fixture_id"] is None


def test_parse_drops_matches_kicked_off_by_the_capture() -> None:
    frame = parse_fixtures_csv(_CSV, _SEASON, _TEAMS, _FRI)
    assert frame.select("team_h_key").to_series().to_list() == [3]


def test_parse_unknown_e0_team_raises_and_no_div_is_empty(tmp_path: Path) -> None:
    with pytest.raises(KeyError, match="Arsenal"):
        parse_fixtures_csv(_CSV, _SEASON, {"Tottenham": 6}, _TUE)
    bare = tmp_path / "fixtures.csv"
    bare.write_text("Date,HomeTeam\n06/12/2026,Arsenal\n", encoding="utf-8")
    assert parse_fixtures_csv(bare, _SEASON, _TEAMS, _TUE).is_empty()
    only_e1 = tmp_path / "e1.csv"
    only_e1.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n"
        "E1,06/12/2026,15:00,Leeds,Hull,2.0,3.4,3.8\n",
        encoding="utf-8",
    )
    assert parse_fixtures_csv(only_e1, _SEASON, _TEAMS, _TUE).is_empty()


def test_iter_raw_fixtures_orders_by_capture(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    assert iter_raw_fixtures(raw) == []
    late = _capture(raw, _FRI)
    early = _capture(raw, _TUE)
    assert iter_raw_fixtures(raw) == [
        (early, _SEASON, _TUE),
        (late, _SEASON, _FRI),
    ]
    assert late.parts[-4:] == (
        f"season={_SEASON}",
        "fixtures",
        f"captured_at={_stamp(_FRI)}",
        "fixtures.csv",
    )


def _latest_line(odds: pl.DataFrame, as_of: datetime) -> float | None:
    visible = odds.filter(
        (pl.col("available_at") <= as_of) & (pl.col("team_h_key") == 3)
    ).sort("available_at")
    return None if visible.is_empty() else float(visible["home_odds"][-1])


def test_ingest_keeps_each_changed_line_and_collapses_recaptures(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    _capture(raw, _TUE)
    moved = _CSV.read_text(encoding="utf-8-sig").replace("1.55,4.20,6.00", "1.45")
    moved = moved.replace("1.45,1.70", "1.45,4.60,7.00,1.70")
    _capture(raw, _FRI, moved)
    _capture(raw, _SAT, moved)  # unchanged recapture
    store = DataStore(tmp_path)
    assert ingest_football_data(store, raw, _TEAMS) == 3
    odds = store.read("match_odds").filter(pl.col("team_h_key") == 3)
    assert odds["available_at"].to_list() == [_TUE, _FRI]
    assert odds["home_odds"].to_list() == [1.55, 1.45]
    # PIT: nothing before the first capture, then the line seen at each time.
    assert _latest_line(odds, datetime(2026, 12, 1, 12, 0, tzinfo=UTC)) is None
    assert _latest_line(odds, datetime(2026, 12, 3, 12, 0, tzinfo=UTC)) == 1.55
    assert _latest_line(odds, datetime(2026, 12, 5, 11, 0, tzinfo=UTC)) == 1.45


def test_ingest_respects_until_and_season_filters(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _capture(raw, _TUE)
    _capture(raw, _FRI)
    store = DataStore(tmp_path)
    assert ingest_football_data(store, raw, _TEAMS, seasons=["2025-26"]) == 0
    assert ingest_football_data(store, raw, _TEAMS, until=_TUE) == 1
    assert set(store.read("match_odds")["available_at"].to_list()) == {_TUE}


def test_match_odds_key_carries_available_at() -> None:
    """Without it each capture would overwrite the previous one (lost PIT)."""
    assert TABLE_KEYS["match_odds"][-1] == "available_at"


def test_incremental_curate_pulls_fixtures_capture_dirs() -> None:
    path = f"football_data/season={_SEASON}/fixtures/captured_at={_stamp(_FRI)}"
    dirs = capture_dirs_after([f"{path}/fixtures.csv"], _TUE)
    assert dirs == [path]
    assert capture_dirs_after([f"{path}/fixtures.csv"], _FRI) == []


def test_ingest_counts_a_capture_with_no_e0_odds(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _capture(raw, _TUE, "Div,Date,Time,HomeTeam,AwayTeam\n")
    store = DataStore(tmp_path)
    assert ingest_football_data(store, raw, _TEAMS) == 1
    assert not store.path("match_odds").exists()
