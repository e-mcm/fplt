"""API-Football injuries reach the fixture-scoped overlay (regression).

Bug kind ``meaning``, found in step 30 (F4 coverage universe). Every
``/injuries`` entry names its upstream fixture (``api_fixture_id``, with the
kickoff date and team), but ``rows_from_injuries_payload`` wrote
``fixture_id = None`` on every row. So ``fixture_injuries`` in
``fplt.models.components.minutes.common`` returned nothing on real data, and
``injuries`` read every row as a player-level tag (``fixture_id`` null) with
the recovery curve, though each one is scoped to a fixture.

Owner decision 2026-12-07: fixed in staging with ``STAGING_VERSION`` 11,
specs unchanged. Staging maps ``fixture_id`` from staged FPL fixtures on
season + ``team_key`` + UTC match date. A row it cannot map keeps a null
``fixture_id``, which is missing data (``tests/unit/test_null_is_value.py``),
so the F4 coverage check measures it: the guard for this bug kind.
"""

from __future__ import annotations

import gzip
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.data.api_football import (
    ingest_api_football,
    injuries_raw_path,
    load_id_maps,
    stage_player_injuries,
)
from fplt.data.coverage import MissingDataError, check_coverage
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.components.minutes.common import fixture_injuries, injuries
from fplt.models.data_sources import resolved_data_sources
from fplt.models.spec import ModelSpec, TrainWindow, load_model_specs
from fplt.types import GWKey

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "api_football"
_CAPTURE = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
_DEADLINE = datetime(2024, 8, 16, 10, 0, tzinfo=UTC)
_KICKOFF = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)
_FPL_FIXTURE = 7
_SEASON = "2024-25"
_PLAYERS = {276: 100, 277: 200, 278: 300}
_TEAMS = {34: 4, 42: 3, 40: 14}
_INJURY_SPECS = ("dc_layered_injuries_v1", "empirical_minutes_v2_injuries")


def _fixture(
    fixture_id: int,
    home: int,
    away: int,
    kickoff: datetime,
    *,
    available_at: datetime = _CAPTURE,
) -> dict[str, Any]:
    return {
        "season": _SEASON,
        "fixture_id": fixture_id,
        "gw": 1,
        "team_h_key": home,
        "team_a_key": away,
        "kickoff_time": kickoff,
        "team_h_score": None,
        "team_a_score": None,
        "finished": False,
        "available_at": available_at,
        "source": "fpl_api",
    }


def _stage_schedule(store: DataStore) -> None:
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON],
                "gw": [1],
                "deadline_time": [_DEADLINE],
                "finished": [False],
                "data_checked": [False],
                "available_at": [_CAPTURE],
                "source": ["fpl_api"],
            }
        ),
    )
    # Newcastle (API team 34 -> team_key 4) plays FPL fixture 7 at the kickoff
    # the recorded payload gives its API fixture 1208000; the opponent is
    # arbitrary.
    _write_fixtures(store, [_fixture(_FPL_FIXTURE, 4, 3, _KICKOFF)])


def _write_fixtures(store: DataStore, rows: list[dict[str, Any]]) -> None:
    store.write("fixtures", pl.DataFrame(rows, schema=store.read("fixtures").schema))


def _entry(
    player: int, team: int, api_fixture: int, kickoff: str | None
) -> dict[str, Any]:
    fixture: dict[str, Any] = {"id": api_fixture}
    if kickoff is not None:
        fixture["date"] = kickoff
    return {
        "player": {"id": player},
        "team": {"id": team},
        "fixture": fixture,
        "type": "Injury",
        "reason": "Knock",
    }


def _stage(
    store: DataStore, entries: list[dict[str, Any]]
) -> tuple[dict[int, int | None], set[int]]:
    """Stage ``entries``; return api_fixture_id -> fixture_id and unmapped ids."""
    staged, _, _, unmapped = stage_player_injuries(
        store, {"response": entries}, _SEASON, _CAPTURE, _PLAYERS, _TEAMS
    )
    by_api = dict(zip(staged["api_fixture_id"], staged["fixture_id"], strict=True))
    return by_api, unmapped


def _probe(spec_name: str) -> ModelSpec:
    """A spec reading only ``player_injuries``, as ``spec_name`` declares it."""
    source = resolved_data_sources(load_model_specs()[spec_name])["player_injuries"]
    return ModelSpec(
        name=f"{spec_name}_injuries_probe",
        kind="rolling_mean",
        params={},
        train_window=TrainWindow(seasons_back=1),
        data_sources={"player_injuries": source},
    )


def test_staged_injury_reaches_the_fixture_scoped_overlay(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _stage_schedule(store)
    payload = json.loads((_FIXTURES / "injuries.json").read_text(encoding="utf-8"))
    players, teams = load_id_maps(_FIXTURES / "id_maps.yaml")
    stage_player_injuries(store, payload, _SEASON, _CAPTURE, players, teams)
    view = PITData(store).view(GWKey(_SEASON, 1))

    staged = view.table("player_injuries").filter(pl.col("player_key") == 100)
    assert staged.select("api_fixture_id").collect().to_series().to_list() == [1208000]
    assert (100, _FPL_FIXTURE) in fixture_injuries(view)


def test_double_gameweek_rows_map_by_date(tmp_path: Path) -> None:
    """A club playing twice in one GW: each row's date picks its own fixture."""
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _write_fixtures(store, [_fixture(8, 14, 4, datetime(2024, 8, 20, 19, tzinfo=UTC))])
    by_api, unmapped = _stage(
        store,
        [
            _entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00"),
            # A +01:00 offset on the same UTC day still maps (dates are UTC).
            _entry(278, 34, 1208050, "2024-08-20T20:00:00+01:00"),
        ],
    )
    assert by_api == {1208000: _FPL_FIXTURE, 1208050: 8}
    assert unmapped == set()


def test_blank_gameweek_row_stays_null_and_is_counted(tmp_path: Path) -> None:
    """No FPL fixture for the club that day (blank / moved): null, not guessed.

    The club's only FPL fixture is on another day, so the row is not pinned to
    it; it keeps a null ``fixture_id`` and its API id is reported.
    """
    store = DataStore(tmp_path)
    _stage_schedule(store)
    by_api, unmapped = _stage(
        store, [_entry(276, 34, 1208077, "2024-08-24T14:00:00+00:00")]
    )
    assert by_api == {1208077: None}
    assert unmapped == {1208077}


def test_empty_payload_stages_an_empty_table_without_reading_fixtures(
    tmp_path: Path,
) -> None:
    """An injuries capture with no rows writes an empty table and maps nothing.

    No ``fixtures`` are staged here, so this also shows the empty path never
    reads them.
    """
    store = DataStore(tmp_path)
    staged, players, teams, unmapped = stage_player_injuries(
        store, {"response": []}, _SEASON, _CAPTURE, {}, {}
    )
    assert staged.height == 0
    assert (players, teams, unmapped) == (set(), set(), set())
    assert store.read("player_injuries").height == 0


def test_rows_without_a_date_team_or_fixture_stay_null(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _stage_schedule(store)
    no_fixture = _entry(277, 42, 0, None)
    no_fixture["fixture"] = {}
    by_api, unmapped = _stage(
        store,
        [
            _entry(276, 34, 1208000, None),  # no kickoff date
            _entry(278, 99, 1208003, "2024-08-17T14:00:00+00:00"),  # unmapped team
            no_fixture,  # the payload names no fixture: api_fixture_id 0
        ],
    )
    assert by_api == {1208000: None, 1208003: None, 0: None}
    assert unmapped == {1208000, 1208003, 0}


def test_no_staged_fixtures_leaves_every_row_null(tmp_path: Path) -> None:
    by_api, unmapped = _stage(
        DataStore(tmp_path), [_entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00")]
    )
    assert by_api == {1208000: None}
    assert unmapped == {1208000}


def test_repeated_fixture_captures_do_not_fan_out_rows(tmp_path: Path) -> None:
    """The m:1 join: one row per injury however many captures a fixture has.

    Fixture 7 is recaptured unchanged and then rescheduled to the 18th; the
    injury maps on either day, and no staged row is duplicated.
    """
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _write_fixtures(
        store,
        [
            _fixture(
                _FPL_FIXTURE,
                4,
                3,
                _KICKOFF,
                available_at=datetime(2024, 8, 15, 18, tzinfo=UTC),
            ),
            _fixture(
                _FPL_FIXTURE,
                4,
                3,
                datetime(2024, 8, 18, 16, 30, tzinfo=UTC),
                available_at=datetime(2024, 8, 16, 9, tzinfo=UTC),
            ),
        ],
    )
    by_api, unmapped = _stage(
        store,
        [
            _entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00"),
            _entry(277, 42, 1208000, "2024-08-18T16:30:00+00:00"),
        ],
    )
    assert store.read("player_injuries").height == 2
    assert by_api == {1208000: _FPL_FIXTURE}
    assert unmapped == set()


def test_a_team_and_day_with_two_fpl_fixtures_is_not_guessed(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _write_fixtures(store, [_fixture(9, 14, 4, _KICKOFF.replace(hour=19))])
    by_api, unmapped = _stage(
        store, [_entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00")]
    )
    assert by_api == {1208000: None}
    assert unmapped == {1208000}


def test_mapped_rows_leave_the_player_level_reader(tmp_path: Path) -> None:
    """A mapped tag is fixture-scoped only; ``injuries`` no longer reads it."""
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _stage(store, [_entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00")])
    view = PITData(store).view(GWKey(_SEASON, 1))
    assert set(fixture_injuries(view)) == {(100, _FPL_FIXTURE)}
    assert injuries(view) == {}


def test_ingest_warns_with_the_unmapped_fixture_ids(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = DataStore(tmp_path / "data")
    _stage_schedule(store)
    raw = tmp_path / "raw"
    path = injuries_raw_path(raw, _SEASON, _CAPTURE)
    path.parent.mkdir(parents=True)
    payload = json.loads((_FIXTURES / "injuries.json").read_text(encoding="utf-8"))
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    players, teams = load_id_maps(_FIXTURES / "id_maps.yaml")
    with caplog.at_level(logging.WARNING, logger="fplt.data.api_football"):
        assert ingest_api_football(store, raw, players, teams) == 1
    # Liverpool (14) has no FPL fixture on the 17th in this schedule.
    warnings = [r.getMessage() for r in caplog.records if "injury fixture" in r.msg]
    assert warnings == [
        "api_football: 1 injury fixture id(s) with no FPL fixture on season + "
        "team + date; sample=[1208001] (player_injuries.fixture_id null, counted "
        "missing by the coverage check)"
    ]


@pytest.mark.parametrize("spec_name", _INJURY_SPECS)
def test_an_unmapped_row_fails_the_injury_specs_coverage(
    tmp_path: Path, spec_name: str
) -> None:
    """F4 measures the unmapped share: a null ``fixture_id`` counts as missing."""
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _stage(
        store,
        [
            _entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00"),
            _entry(277, 42, 1208099, "2024-08-24T14:00:00+00:00"),  # unmapped
        ],
    )
    view = PITData(store).view(GWKey(_SEASON, 1))
    with pytest.raises(MissingDataError) as caught:
        check_coverage(view, _probe(spec_name), "predict", [GWKey(_SEASON, 1)])
    assert (caught.value.table, caught.value.column) == (
        "player_injuries",
        "fixture_id",
    )
    assert caught.value.coverage == pytest.approx(0.5)


@pytest.mark.parametrize("spec_name", _INJURY_SPECS)
def test_mapped_injuries_pass_the_injury_specs_coverage(
    tmp_path: Path, spec_name: str
) -> None:
    store = DataStore(tmp_path)
    _stage_schedule(store)
    _stage(
        store,
        [
            _entry(276, 34, 1208000, "2024-08-17T14:00:00+00:00"),
            _entry(277, 42, 1208000, "2024-08-17T14:00:00+00:00"),
        ],
    )
    view = PITData(store).view(GWKey(_SEASON, 1))
    check_coverage(view, _probe(spec_name), "predict", [GWKey(_SEASON, 1)])
