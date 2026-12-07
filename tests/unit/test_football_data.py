"""football-data E0 odds stage into match_odds without network."""

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import polars as pl
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from fplt.data.football_data import (
    PrematchCoverageError,
    attach_fixture_ids,
    check_prematch_deadline_coverage,
    default_team_map_path,
    e0_raw_path,
    estimated_prematch_available_at,
    ingest_football_data,
    iter_raw_e0,
    load_team_names,
    parse_e0_csv,
    parse_kickoff,
    prematch_board_odds,
    require_prematch_deadline_coverage,
    season_label_from_token,
    season_token,
    stage_match_odds,
)
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.schemas.staged import MatchOddsSchema
from fplt.types import GWKey

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "football_data"
_CSV = _FIXTURES / "E0.csv"
_MAP = _FIXTURES / "team_names.yaml"
_LONDON = ZoneInfo("Europe/London")
_TEAMS = {
    "Arsenal": 3,
    "Tottenham": 6,
    "Man United": 1,
    "Fulham": 54,
    "Liverpool": 14,
    "Ipswich": 40,
}


def test_season_token_helpers() -> None:
    assert season_token("2024-25") == "2425"
    assert season_label_from_token("2425") == "2024-25"
    with pytest.raises(ValueError, match="four digits"):
        season_label_from_token("24")


def test_load_team_names_reads_yaml() -> None:
    assert load_team_names(_MAP) == _TEAMS
    assert "Arsenal" in load_team_names(default_team_map_path())


def test_parse_kickoff_london_to_utc() -> None:
    # 15:00 BST on 17 Aug 2024 → 14:00 UTC
    assert parse_kickoff("17/08/2024", "15:00") == datetime(
        2024, 8, 17, 14, 0, tzinfo=UTC
    )
    # Missing time → 15:00 local default
    assert parse_kickoff("18/08/2024", None) == datetime(2024, 8, 18, 14, 0, tzinfo=UTC)


def test_estimated_prematch_available_at_weekend_and_midweek() -> None:
    # Saturday kickoff → preceding Friday 17:00 BST = 16:00 UTC
    saturday = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)
    assert estimated_prematch_available_at(saturday) == datetime(
        2024, 8, 16, 16, 0, tzinfo=UTC
    )
    # Wednesday kickoff → Tuesday 17:00 BST = 16:00 UTC
    wednesday = datetime(2024, 8, 21, 18, 30, tzinfo=UTC)
    assert estimated_prematch_available_at(wednesday) == datetime(
        2024, 8, 20, 16, 0, tzinfo=UTC
    )
    # Monday kickoff → preceding Friday 17:00 BST = 16:00 UTC
    monday = datetime(2024, 8, 19, 19, 0, tzinfo=UTC)
    assert estimated_prematch_available_at(monday) == datetime(
        2024, 8, 16, 16, 0, tzinfo=UTC
    )


def test_monday_stamp_is_preceding_friday_across_dst_change() -> None:
    # Clocks go back on Sun 27 Oct 2024: Mon 28 Oct 20:00 GMT kickoff takes the
    # Friday 25 Oct 17:00 BST collection = 16:00 UTC.
    monday = datetime(2024, 10, 28, 20, 0, tzinfo=UTC)
    assert estimated_prematch_available_at(monday) == datetime(
        2024, 10, 25, 16, 0, tzinfo=UTC
    )


def test_monday_fixture_is_visible_before_its_deadline(tmp_path: Path) -> None:
    """Regression (bug:calc): a Monday kickoff stamped after kickoff.

    The rule mapped Monday to the following Tuesday 17:00, so no Monday fixture
    ever had ``prematch_scheduled`` odds at its FPL deadline (0/19 in 2024-25).
    """
    csv = tmp_path / "E0.csv"
    csv.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n"
        "E0,02/12/2024,20:00,Arsenal,Tottenham,1.55,4.20,6.00\n"
    )
    odds = parse_e0_csv(csv, "2024-25", _TEAMS).with_columns(
        pl.lit(201, dtype=pl.Int64).alias("fixture_id")
    )
    fixtures = pl.DataFrame(
        {
            "season": ["2024-25"],
            "fixture_id": [201],
            # GW deadline: Friday 29 Nov 2024 18:30 GMT, before the Monday game.
            "deadline_time": [datetime(2024, 11, 29, 18, 30, tzinfo=UTC)],
        }
    )
    board = prematch_board_odds(odds, fixtures)
    assert board.height == 1
    assert board["available_at"][0] == datetime(2024, 11, 29, 17, 0, tzinfo=UTC)
    result = require_prematch_deadline_coverage(fixtures, odds, min_coverage=1.0)
    assert result.dropped_fixture_ids == ()


def test_new_years_day_2027_friday_lunchtime_kickoff(tmp_path: Path) -> None:
    """Regression (bug:calc): an early Friday kickoff stamped after kickoff.

    Fri 1 Jan 2027 15:00 GMT used to take that Friday's 17:00 collection, two
    hours after kickoff, so the fixture dropped out of every prematch board.
    It now takes the previous collection, Tue 29 Dec 2026 17:00 GMT.
    """
    kickoff = datetime(2027, 1, 1, 15, 0, tzinfo=UTC)
    assert estimated_prematch_available_at(kickoff) == datetime(
        2026, 12, 29, 17, 0, tzinfo=UTC
    )
    csv = tmp_path / "E0.csv"
    csv.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n"
        "E0,01/01/2027,15:00,Arsenal,Tottenham,1.55,4.20,6.00\n"
    )
    odds = parse_e0_csv(csv, "2026-27", _TEAMS).with_columns(
        pl.lit(301, dtype=pl.Int64).alias("fixture_id")
    )
    fixtures = pl.DataFrame(
        {
            "season": ["2026-27"],
            "fixture_id": [301],
            # GW deadline 90 minutes before a 12:30 opener that day.
            "deadline_time": [datetime(2027, 1, 1, 11, 0, tzinfo=UTC)],
        }
    )
    assert prematch_board_odds(odds, fixtures).height == 1
    result = require_prematch_deadline_coverage(fixtures, odds, min_coverage=1.0)
    assert result.dropped_fixture_ids == ()


@pytest.mark.parametrize(
    ("kickoff", "stamp"),
    [
        # Tue 26 Dec 2023 12:30 GMT (Boxing Day) → preceding Fri 22 Dec 17:00.
        (
            datetime(2023, 12, 26, 12, 30, tzinfo=UTC),
            datetime(2023, 12, 22, 17, 0, tzinfo=UTC),
        ),
        # Exactly 17:00 London on a Tuesday is not after the collection.
        (
            datetime(2024, 12, 3, 17, 0, tzinfo=UTC),
            datetime(2024, 11, 29, 17, 0, tzinfo=UTC),
        ),
        # Tue 19:45 and Fri 20:00 keep their own day's collection.
        (
            datetime(2024, 12, 3, 19, 45, tzinfo=UTC),
            datetime(2024, 12, 3, 17, 0, tzinfo=UTC),
        ),
        (
            datetime(2024, 12, 6, 20, 0, tzinfo=UTC),
            datetime(2024, 12, 6, 17, 0, tzinfo=UTC),
        ),
        # Good Friday 18 Apr 2025 15:00 BST → Tue 15 Apr 17:00 BST.
        (
            datetime(2025, 4, 18, 14, 0, tzinfo=UTC),
            datetime(2025, 4, 15, 16, 0, tzinfo=UTC),
        ),
    ],
)
def test_early_collection_day_kickoff_takes_previous_collection(
    kickoff: datetime, stamp: datetime
) -> None:
    assert estimated_prematch_available_at(kickoff) == stamp


def _latest_collection_before(kickoff: datetime) -> datetime:
    """Brute force: the newest Tue / Fri 17:00 London strictly before kickoff."""
    day = kickoff.astimezone(_LONDON).date()
    while True:
        if day.weekday() in (1, 4):
            candidate = datetime.combine(day, time(17, 0), tzinfo=_LONDON)
            if candidate < kickoff:
                return candidate
        day -= timedelta(days=1)


@settings(max_examples=500)
@given(
    day=st.dates(min_value=date(2016, 7, 1), max_value=date(2030, 6, 30)),
    minute=st.integers(min_value=0, max_value=24 * 60 - 1),
)
# Tue 16:01 GMT two days after the clocks go back: the Fri 17:00 BST stamp is
# 4 days + 1 minute earlier in elapsed time but under 4 days of London clock.
@example(day=date(2021, 11, 2), minute=961)
def test_estimated_stamp_precedes_kickoff_on_every_weekday(
    day: date, minute: int
) -> None:
    """Kind guard: every stamp is strictly before kickoff, any weekday, any time.

    Identity: the stamp is the newest Tuesday / Friday 17:00 London collection
    strictly before kickoff, so it is never after kickoff and never skips a
    collection that could have carried the line.
    """
    kickoff = datetime.combine(day, time(minute // 60, minute % 60), tzinfo=_LONDON)
    stamp = estimated_prematch_available_at(kickoff)
    assert stamp < kickoff
    # Collections are on the London clock, so bound the gap in wall-clock time:
    # elapsed time gains an hour across the October DST change.
    wall_gap = kickoff.replace(tzinfo=None) - stamp.astimezone(_LONDON).replace(
        tzinfo=None
    )
    assert wall_gap <= timedelta(days=4)
    assert stamp == _latest_collection_before(kickoff)


def test_parse_e0_csv_emits_closing_and_prematch() -> None:
    frame = parse_e0_csv(_CSV, "2024-25", _TEAMS)
    assert frame.height == 6
    MatchOddsSchema.validate(frame)
    kinds = set(frame["odds_kind"].unique())
    assert kinds == {"closing_proxy", "prematch_scheduled"}

    closing = frame.filter(
        (pl.col("team_h_key") == 3) & (pl.col("odds_kind") == "closing_proxy")
    ).row(0, named=True)
    assert closing["home_odds"] == pytest.approx(1.60)
    assert closing["draw_odds"] == pytest.approx(4.10)
    assert closing["away_odds"] == pytest.approx(5.50)
    assert closing["over_25_odds"] == pytest.approx(1.65)
    assert closing["under_25_odds"] == pytest.approx(2.30)
    assert closing["source"] == "football_data"
    assert closing["available_at"] == closing["kickoff_time"]
    assert closing["available_at"] == datetime(2024, 8, 17, 14, 0, tzinfo=UTC)

    prematch = frame.filter(
        (pl.col("team_h_key") == 3) & (pl.col("odds_kind") == "prematch_scheduled")
    ).row(0, named=True)
    # Non-closing AvgH/D/A — not the closing AvgCH values.
    assert prematch["home_odds"] == pytest.approx(1.55)
    assert prematch["draw_odds"] == pytest.approx(4.20)
    assert prematch["away_odds"] == pytest.approx(6.00)
    assert prematch["over_25_odds"] == pytest.approx(1.70)
    assert prematch["under_25_odds"] == pytest.approx(2.20)
    assert prematch["available_at"] == estimated_prematch_available_at(
        prematch["kickoff_time"]
    )
    assert prematch["available_at"] == datetime(2024, 8, 16, 16, 0, tzinfo=UTC)

    liverpool_closing = frame.filter(
        (pl.col("team_h_key") == 14) & (pl.col("odds_kind") == "closing_proxy")
    ).row(0, named=True)
    assert liverpool_closing["over_25_odds"] is None
    assert liverpool_closing["under_25_odds"] is None
    liverpool_prematch = frame.filter(
        (pl.col("team_h_key") == 14) & (pl.col("odds_kind") == "prematch_scheduled")
    ).row(0, named=True)
    assert liverpool_prematch["over_25_odds"] == pytest.approx(1.40)
    assert liverpool_prematch["under_25_odds"] == pytest.approx(3.00)


def test_unknown_team_is_rejected() -> None:
    with pytest.raises(KeyError, match="Arsenal"):
        parse_e0_csv(_CSV, "2024-25", {"Tottenham": 6})


def test_stage_and_pit_separates_kinds_by_available_at(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _seed_deadlines(store)
    staged = stage_match_odds(store, _CSV, "2024-25", _TEAMS, join_fixtures=False)
    assert staged.height == 6
    assert store.read("match_odds").height == 6
    # GW1 deadline 16 Aug 17:00 UTC is after Fri 16:00 UTC collection →
    # prematch visible; closing still stamped at kickoff → hidden.
    early = PITData(store).view(GWKey("2024-25", 1)).table("match_odds").collect()
    assert early.height == 3
    assert set(early["odds_kind"].unique()) == {"prematch_scheduled"}
    late = PITData(store).view(GWKey("2024-25", 2)).table("match_odds").collect()
    assert late.height == 6
    assert set(late["odds_kind"].unique()) == {
        "closing_proxy",
        "prematch_scheduled",
    }


def test_attach_fixture_ids_on_date_and_teams(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    kickoff = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "fixture_id": [99],
                "gw": [1],
                "team_h_key": [3],
                "team_a_key": [6],
                "kickoff_time": [kickoff],
                "team_h_score": [None],
                "team_a_score": [None],
                "finished": [False],
                "available_at": [datetime(2024, 8, 1, tzinfo=UTC)],
                "source": ["fpl_api"],
            }
        ),
    )
    odds = parse_e0_csv(_CSV, "2024-25", _TEAMS)
    joined = attach_fixture_ids(odds, store.read("fixtures"))
    arsenal = joined.filter(pl.col("team_h_key") == 3)
    assert arsenal.height == 2
    assert set(arsenal["fixture_id"].to_list()) == {99}
    others = joined.filter(pl.col("team_h_key") != 3)
    assert others["fixture_id"].null_count() == others.height


def test_ingest_keeps_both_kinds_on_unique_key(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    dest = e0_raw_path(raw, "2024-25")
    dest.parent.mkdir(parents=True)
    dest.write_text(_CSV.read_text(encoding="utf-8"), encoding="utf-8")
    store = DataStore(tmp_path / "data")
    assert ingest_football_data(store, raw, _TEAMS, join_fixtures=False) == 1
    first = store.read("match_odds")
    assert first.height == 6
    assert set(first["odds_kind"].unique()) == {
        "closing_proxy",
        "prematch_scheduled",
    }
    assert ingest_football_data(store, raw, _TEAMS, join_fixtures=False) == 1
    assert store.read("match_odds").height == 6
    assert ingest_football_data(store, raw, _TEAMS, seasons=["2023-24"]) == 0


def test_iter_raw_e0_orders_captured_at_after_legacy(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    legacy = e0_raw_path(raw, "2024-25")
    early = e0_raw_path(raw, "2024-25", captured_at="2025-10-01")
    late = e0_raw_path(raw, "2024-25", captured_at="2025-11-01")
    for path in (legacy, early, late):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Div,Date\n", encoding="utf-8")
    paths = [path for path, season in iter_raw_e0(raw)]
    assert paths == [legacy, early, late]
    assert iter_raw_e0(raw, seasons=["2023-24"]) == []


def test_prematch_deadline_coverage_drops_early_deadlines() -> None:
    odds = parse_e0_csv(_CSV, "2024-25", _TEAMS)
    id_map = pl.DataFrame(
        {
            "team_h_key": [3, 1, 14],
            "fixture_id": [101, 102, 103],
        }
    )
    odds = (
        odds.drop("fixture_id")
        .join(id_map, on="team_h_key", how="left")
        .select(list(odds.columns))
    )
    kickoffs = {
        3: datetime(2024, 8, 17, 14, 0, tzinfo=UTC),
        1: datetime(2024, 8, 17, 16, 30, tzinfo=UTC),
        14: datetime(2024, 8, 18, 14, 0, tzinfo=UTC),
    }

    # Deadline before Friday collection → all weekend fixtures drop.
    early_deadline = datetime(2024, 8, 16, 10, 0, tzinfo=UTC)
    fixtures = pl.DataFrame(
        {
            "season": ["2024-25"] * 3,
            "fixture_id": [101, 102, 103],
            "team_h_key": [3, 1, 14],
            "kickoff_time": [kickoffs[3], kickoffs[1], kickoffs[14]],
            "deadline_time": [early_deadline] * 3,
        }
    )
    board = prematch_board_odds(odds, fixtures)
    assert board.height == 0
    result = check_prematch_deadline_coverage(fixtures, odds, min_coverage=1.0)
    assert result.passed is False
    assert result.numerator == 0
    assert result.denominator == 3
    assert set(result.dropped_fixture_ids) == {101, 102, 103}
    assert "prematch_scheduled deadline coverage failed" in result.message
    with pytest.raises(PrematchCoverageError, match="dropped"):
        require_prematch_deadline_coverage(fixtures, odds, min_coverage=1.0)

    # Deadline after Friday collection → all three pass.
    late_deadline = datetime(2024, 8, 16, 18, 0, tzinfo=UTC)
    fixtures_ok = fixtures.with_columns(pl.lit(late_deadline).alias("deadline_time"))
    board_ok = prematch_board_odds(odds, fixtures_ok)
    assert board_ok.height == 3
    assert set(board_ok["odds_kind"].unique()) == {"prematch_scheduled"}
    ok = require_prematch_deadline_coverage(fixtures_ok, odds, min_coverage=1.0)
    assert ok.passed is True
    assert ok.numerator == 3


def test_repo_team_map_covers_fixture_names() -> None:
    repo = load_team_names(default_team_map_path())
    for name in _TEAMS:
        assert name in repo


def test_repo_team_map_covers_2026_27_clubs() -> None:
    """Regression: the 2026-27 E0 CSV raised KeyError on Coventry / Hull.

    Spellings are the 20 ``HomeTeam`` names in the 2026-12-02 E0 capture;
    codes are the 2026-27 FPL team ``code`` values.
    """
    repo = load_team_names(default_team_map_path())
    assert repo["Coventry"] == 9
    assert repo["Hull"] == 88
    e0_2026_27 = {
        "Arsenal",
        "Aston Villa",
        "Bournemouth",
        "Brentford",
        "Brighton",
        "Chelsea",
        "Coventry",
        "Crystal Palace",
        "Everton",
        "Fulham",
        "Hull",
        "Ipswich",
        "Leeds",
        "Liverpool",
        "Man City",
        "Man United",
        "Newcastle",
        "Nott'm Forest",
        "Sunderland",
        "Tottenham",
    }
    assert e0_2026_27 <= set(repo)
    assert len({repo[name] for name in e0_2026_27}) == 20


def _seed_deadlines(store: DataStore) -> None:
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": ["2024-25", "2024-25"],
                "gw": [1, 2],
                "deadline_time": [
                    datetime(2024, 8, 16, 17, 0, tzinfo=UTC),
                    datetime(2024, 8, 20, 17, 0, tzinfo=UTC),
                ],
                "finished": [False, False],
                "data_checked": [False, False],
                "available_at": [
                    datetime(2024, 8, 1, tzinfo=UTC),
                    datetime(2024, 8, 1, tzinfo=UTC),
                ],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
