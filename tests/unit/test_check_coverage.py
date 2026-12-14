"""F4 coverage contract: ``check_coverage`` against the declared universe.

A tiny in-memory world: four teams, two players each, season 2025-26 GW1-2
finished (GW3 is the as-of deadline, GW4 later) and 2024-25 GW38 finished.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.backtest.walk_forward import allowed_seasons
from fplt.data.coverage import (
    ROWS,
    CoverageScope,
    MissingDataError,
    _Reads,
    check_coverage,
    fit_scopes,
    load_coverage_waivers,
    match_odds_predict_skip_seasons,
    measure_coverage,
    predict_scopes,
    train_seasons,
)
from fplt.data.pit import PITView
from fplt.models.spec import DataSource, ModelSpec, TrainWindow
from fplt.schemas.staged import POLARS_SCHEMAS, coverage_universe
from fplt.types import GWKey

_SEASON = "2025-26"
_PAST = "2024-25"
_START = datetime(2025, 8, 1, tzinfo=UTC)
_CUTOFF = datetime(2025, 9, 1, tzinfo=UTC)
_TEAMS = (1, 2, 3, 4)
# fixture_id -> (gw, home, away)
_FIXTURES = {
    11: (1, 1, 2),
    12: (1, 3, 4),
    21: (2, 2, 1),
    22: (2, 4, 3),
    31: (3, 1, 3),
    32: (3, 2, 4),
    41: (4, 3, 1),
    42: (4, 4, 2),
}
_PLAYERS = {10 * team + slot: team for team in _TEAMS for slot in (1, 2)}


def _kickoff(gw: int) -> datetime:
    return _START + timedelta(days=7 * gw)


def _frame(table: str, rows: list[dict[str, Any]]) -> pl.DataFrame:
    schema = POLARS_SCHEMAS[table]
    return pl.DataFrame(
        [{name: row.get(name) for name in schema} for row in rows], schema=schema
    )


def _world() -> dict[str, list[dict[str, Any]]]:
    seen = {"available_at": _START, "source": "fpl_api"}
    gameweeks = [
        {
            "season": _SEASON,
            "gw": gw,
            "finished": gw <= 2,
            "data_checked": gw <= 2,
            **seen,
        }
        for gw in range(1, 5)
    ] + [{"season": _PAST, "gw": 38, "finished": True, "data_checked": True, **seen}]
    fixtures = [
        {
            "season": _SEASON,
            "fixture_id": fid,
            "gw": gw,
            "team_h_key": home,
            "team_a_key": away,
            "kickoff_time": _kickoff(gw),
            **seen,
        }
        for fid, (gw, home, away) in _FIXTURES.items()
    ] + [
        {
            "season": _PAST,
            "fixture_id": fid,
            "gw": 38,
            "team_h_key": home,
            "team_a_key": away,
            "kickoff_time": _START - timedelta(days=60),
            **seen,
        }
        for fid, home, away in ((1, 1, 2), (2, 3, 4))
    ]
    players = [
        {
            "season": season,
            "player_key": key,
            "team_key": team,
            "position": "MID",
            **seen,
        }
        for season in (_SEASON, _PAST)
        for key, team in _PLAYERS.items()
    ]
    status = [
        {"season": season, "player_key": key, "ep_next": 4.0, "status": "a", **seen}
        for season in (_SEASON, _PAST)
        for key in _PLAYERS
    ]
    stats = [
        {
            "season": season,
            "fixture_id": fid,
            "player_key": key,
            "minutes": 90,
            "expected_goals": 0.1,
            **seen,
        }
        for season, fid, teams in [
            (_SEASON, f, (h, a)) for f, (gw, h, a) in _FIXTURES.items() if gw <= 2
        ]
        + [(_PAST, 1, (1, 2)), (_PAST, 2, (3, 4))]
        for key, team in _PLAYERS.items()
        if team in teams
    ]
    odds = [_odds(31), _odds(32)]
    injuries = [
        {
            "season": _SEASON,
            "api_player_id": 1,
            "api_fixture_id": 9,
            "player_key": 11,
            "category": "out",
            **seen,
        }
    ]
    return {
        "gameweeks": gameweeks,
        "fixtures": fixtures,
        "players": players,
        "player_status": status,
        "player_fixture_stats": stats,
        "match_odds": odds,
        "player_injuries": injuries,
    }


def _odds(fid: int, *, fixture_id: int | None = -1) -> dict[str, Any]:
    gw, home, away = _FIXTURES[fid]
    return {
        "season": _SEASON,
        "fixture_id": fid if fixture_id == -1 else fixture_id,
        "team_h_key": home,
        "team_a_key": away,
        "kickoff_time": _kickoff(gw),
        "home_odds": 2.0,
        "draw_odds": 3.0,
        "away_odds": 4.0,
        "odds_kind": "prematch_captured",
        "available_at": _START,
        "source": "football_data",
    }


@dataclass(frozen=True)
class _Source:
    tables: dict[str, pl.DataFrame] = field(default_factory=dict)

    def table(self, name: str) -> pl.LazyFrame:
        frame = self.tables.get(name)
        return (frame if frame is not None else _frame(name, [])).lazy()

    def deadline(self, gw: GWKey) -> datetime:
        return _CUTOFF


def _view(
    world: dict[str, list[dict[str, Any]]],
    as_of_gw: int = 3,
    *,
    season: str = _SEASON,
) -> PITView:
    tables = {name: _frame(name, rows) for name, rows in world.items()}
    return PITView(
        as_of=GWKey(season, as_of_gw), cutoff=_CUTOFF, _source=_Source(tables)
    )


def _spec(seasons_back: int = 2, **sources: DataSource) -> ModelSpec:
    return ModelSpec(
        name="coverage_probe",
        kind="rolling_mean",
        params={},
        train_window=TrainWindow(seasons_back=seasons_back),
        data_sources=sources,
    )


def _both(columns: list[str], floor: float = 0.95) -> DataSource:
    return DataSource(columns=columns, train_coverage=floor, predict_coverage=floor)


_HORIZON = [GWKey(_SEASON, 3), GWKey(_SEASON, 4), GWKey(_SEASON, 5)]
_FULL = _spec(
    players=_both(["team_key", "position"]),
    player_status=_both(["status", "ep_next", "chance_of_playing"]),
    fixtures=_both(["gw", "team_h_score"]),
    gameweeks=_both(["finished"]),
    player_fixture_stats=_both(["minutes", "expected_goals"]),
    match_odds=DataSource(columns=["home_odds", "fixture_id"], predict_coverage=0.9),
    player_injuries=DataSource(columns=["category"], predict_coverage=0.95),
)


def _raises(view: PITView, spec: ModelSpec, phase: str) -> MissingDataError:
    with pytest.raises(MissingDataError) as caught:
        check_coverage(view, spec, phase, _HORIZON)  # type: ignore[arg-type]
    return caught.value


def test_a_covered_world_passes_fit_and_predict() -> None:
    view = _view(_world())
    check_coverage(view, _FULL, "fit")
    check_coverage(view, _FULL, "predict", _HORIZON)


def test_a_player_without_status_lowers_row_coverage_at_predict() -> None:
    world = _world()
    world["player_status"] = [
        r
        for r in world["player_status"]
        if (r["season"], r["player_key"]) != (_SEASON, 11)
    ]
    err = _raises(_view(world), _spec(player_status=_both(["status"])), "predict")
    assert (err.table, err.column, err.season, err.gw) == (
        "player_status",
        ROWS,
        _SEASON,
        3,
    )
    assert err.coverage == pytest.approx(7 / 8)
    assert err.required == 0.95


def test_null_is_value_columns_do_not_count_but_missing_ones_do() -> None:
    world = _world()
    for row in world["player_status"]:
        row["chance_of_playing"] = None  # null = fully available
    check_coverage(
        _view(world),
        _spec(player_status=_both(["chance_of_playing"])),
        "predict",
        _HORIZON,
    )
    world["player_status"][0]["ep_next"] = None
    err = _raises(_view(world), _spec(player_status=_both(["ep_next"])), "predict")
    assert (err.column, err.coverage) == ("ep_next", pytest.approx(7 / 8))


def test_vaastav_placeholder_status_rows_count_as_covered() -> None:
    """Owner decision 2026-12-07: F4 measures presence, not quality."""
    world = _world()
    for row in world["player_status"]:
        row.update(source="vaastav", status="a", news="", chance_of_playing=None)
    spec = _spec(player_status=_both(["status", "news", "chance_of_playing"]))
    check_coverage(_view(world), spec, "fit")


def test_an_absent_table_covers_nothing() -> None:
    world = _world()
    del world["player_status"]
    err = _raises(_view(world), _spec(player_status=_both(["status"])), "predict")
    assert (err.column, err.coverage) == (ROWS, 0.0)


def test_a_blank_target_gw_is_skipped() -> None:
    world = _world()
    world["gameweeks"] = [r for r in world["gameweeks"] if r["gw"] != 4]
    world["fixtures"] = [r for r in world["fixtures"] if r["gw"] != 4]
    view = _view(world)
    universe = coverage_universe("player_status")
    assert [s.gws for s in predict_scopes(view, _HORIZON, universe)] == [(3,)]
    check_coverage(view, _spec(fixtures=_both(["gw"])), "predict", _HORIZON)


def test_a_gameweek_with_a_row_but_no_fixtures_fails_fixtures() -> None:
    world = _world()
    world["fixtures"] = [r for r in world["fixtures"] if r["gw"] != 4]
    err = _raises(_view(world), _spec(fixtures=_both(["gw"])), "predict")
    assert (err.table, err.gw, err.coverage) == ("fixtures", 4, 0.0)


def test_a_target_without_fixtures_expects_no_one_and_measures_zero() -> None:
    world = _world()
    world["fixtures"] = [r for r in world["fixtures"] if r["gw"] != 4]
    err = _raises(_view(world), _spec(players=_both(["team_key"])), "predict")
    assert (err.table, err.column, err.gw, err.coverage) == ("players", ROWS, 4, 0.0)


def test_result_tables_at_predict_use_the_finished_gws() -> None:
    world = _world()
    world["player_fixture_stats"] = [
        r for r in world["player_fixture_stats"] if r["fixture_id"] != 22
    ]
    err = _raises(
        _view(world), _spec(player_fixture_stats=_both(["minutes"])), "predict"
    )
    assert (err.season, err.gw, err.coverage) == (_SEASON, 3, pytest.approx(3 / 4))


def test_a_played_but_unchecked_gw_is_not_in_the_scope() -> None:
    """Results are final only at data_checked (AGENTS.md §6)."""
    world = _world()
    for row in world["gameweeks"]:
        if row["gw"] == 2:
            row["data_checked"] = False
    world["player_fixture_stats"] = [
        r for r in world["player_fixture_stats"] if r["fixture_id"] not in (21, 22)
    ]
    check_coverage(_view(world), _spec(player_fixture_stats=_both(["minutes"])), "fit")


def _replayed_season() -> dict[str, list[dict[str, Any]]]:
    """The as-of season staged as a past season: every GW already checked."""
    world = _world()
    for row in world["gameweeks"]:
        row["data_checked"] = True
    return world


def test_a_replayed_season_measures_only_gws_before_the_as_of_gw() -> None:
    """Past-season staging marks all GWs checked; GW3+ had no results at GW3."""
    world = _replayed_season()
    world["player_fixture_stats"] = [
        r for r in world["player_fixture_stats"] if r["fixture_id"] not in (31, 32)
    ]
    view = _view(world, as_of_gw=3)
    spec = _spec(player_fixture_stats=_both(["minutes"]))
    scopes = fit_scopes(view, [_SEASON])
    assert [(s.season, s.gws) for s in scopes] == [(_SEASON, (1, 2))]
    check_coverage(view, spec, "fit")
    check_coverage(view, spec, "predict", _HORIZON)


def test_a_replayed_season_still_fails_on_a_missing_earlier_gw() -> None:
    """Kind guard: the as-of cut must not hide a gap in an earlier GW."""
    world = _replayed_season()
    world["player_fixture_stats"] = [
        r for r in world["player_fixture_stats"] if r["fixture_id"] not in (21, 22)
    ]
    err = _raises(
        _view(world, as_of_gw=3), _spec(player_fixture_stats=_both(["minutes"])), "fit"
    )
    assert (err.season, err.coverage) == (_SEASON, pytest.approx(1 / 2))


def test_result_tables_are_skipped_before_any_finished_gw() -> None:
    world = _world()
    for row in world["gameweeks"]:
        row["data_checked"] = row["season"] == _PAST
    universe = coverage_universe("player_fixture_stats")
    assert predict_scopes(_view(world, as_of_gw=1), _HORIZON, universe) == []


def test_the_as_of_season_without_a_finished_gw_is_skipped_at_fit() -> None:
    world = _world()
    for row in world["gameweeks"]:
        row["data_checked"] = row["season"] == _PAST
    check_coverage(
        _view(world, as_of_gw=1), _spec(player_fixture_stats=_both(["minutes"])), "fit"
    )


def test_a_training_season_absent_from_the_build_is_skipped_at_fit() -> None:
    """Design §5.2: a season with no finished GW is skipped (2023-24 here)."""
    check_coverage(
        _view(_world()), _spec(seasons_back=3, players=_both(["team_key"])), "fit"
    )


def test_a_training_season_with_a_schedule_but_no_source_raises() -> None:
    world = _world()
    world["players"] = [r for r in world["players"] if r["season"] != _PAST]
    err = _raises(_view(world), _spec(players=_both(["team_key"])), "fit")
    assert (err.table, err.season, err.gw, err.coverage) == (
        "players",
        _PAST,
        None,
        0.0,
    )


def test_entities_are_strict_every_row_non_null() -> None:
    world = _world()
    world["player_fixture_stats"][0]["expected_goals"] = None  # one row of fixture 11
    err = _raises(
        _view(world), _spec(player_fixture_stats=_both(["expected_goals"])), "fit"
    )
    assert (err.column, err.season) == ("expected_goals", _SEASON)
    assert err.coverage == pytest.approx(3 / 4)


def test_match_odds_h3_passes_with_odds_for_the_first_target_only() -> None:
    """Owner decision 2026-12-07: only the first target GW is measured."""
    world = _world()
    assert {r["fixture_id"] for r in world["match_odds"]} == {31, 32}  # GW3 only
    spec = _spec(match_odds=DataSource(columns=["home_odds"], predict_coverage=0.9))
    check_coverage(_view(world), spec, "predict", _HORIZON)


def test_match_odds_missing_on_the_first_target_fails() -> None:
    world = _world()
    world["match_odds"] = [_odds(31), _odds(41), _odds(42)]
    spec = _spec(match_odds=DataSource(columns=["home_odds"], predict_coverage=0.9))
    err = _raises(_view(world), spec, "predict")
    assert (err.table, err.gw, err.coverage) == ("match_odds", 3, 0.5)


def test_match_odds_without_fixture_id_match_on_teams_and_date() -> None:
    world = _world()
    world["match_odds"] = [_odds(31, fixture_id=None), _odds(32)]
    spec = _spec(
        match_odds=DataSource(columns=["home_odds", "fixture_id"], predict_coverage=1.0)
    )
    check_coverage(_view(world), spec, "predict", _HORIZON)
    world["match_odds"] = [
        _odds(31, fixture_id=None) | {"kickoff_time": _kickoff(5)},
        _odds(32),
    ]
    assert _raises(_view(world), spec, "predict").coverage == 0.5


def test_any_odds_kind_counts_at_fit() -> None:
    world = _world()
    world["match_odds"] = [
        _odds(fid) | {"odds_kind": "closing_proxy"} for fid in (11, 12, 21, 22)
    ]
    spec = _spec(
        seasons_back=1,
        match_odds=DataSource(columns=["home_odds"], train_coverage=0.95),
    )
    check_coverage(_view(world), spec, "fit")


def test_sparse_tables_measure_the_season_rows() -> None:
    world = _world()
    spec = _spec(
        player_injuries=DataSource(
            columns=["category", "fixture_id"], predict_coverage=0.95
        )
    )
    err = _raises(_view(world), spec, "predict")
    assert (err.table, err.column, err.coverage) == (
        "player_injuries",
        "fixture_id",
        0.0,
    )
    del world["player_injuries"]
    err = _raises(_view(world), spec, "predict")
    assert (err.column, err.coverage) == (ROWS, 0.0)


def test_a_phase_without_a_floor_is_not_checked() -> None:
    world = _world()
    del world["player_status"]
    spec = _spec(player_status=DataSource(columns=["status"], predict_coverage=1.0))
    check_coverage(_view(world), spec, "fit")


def test_unknown_phase_raises() -> None:
    with pytest.raises(ValueError, match="phase must be"):
        check_coverage(_view(_world()), _FULL, "train")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("season", "back"), [("2025-26", 4), ("2025-26", 1), ("2021-22", 0)]
)
def test_train_seasons_match_the_walk_forward_window(season: str, back: int) -> None:
    seasons = train_seasons(GWKey(season, 5), back)
    assert set(seasons) == allowed_seasons(GWKey(season, 5), back)
    assert seasons == sorted(seasons)


@given(
    have=st.sets(st.sampled_from(sorted(_PLAYERS)), max_size=len(_PLAYERS)),
    extra=st.sampled_from(sorted(_PLAYERS)),
)
def test_coverage_is_a_share_and_adding_a_row_never_lowers_it(
    have: set[int], extra: int
) -> None:
    world = _world()
    rows = [r for r in world["player_status"] if r["season"] == _SEASON]
    scope = CoverageScope(_SEASON, (3,), 3)

    def measured(keys: set[int]) -> float:
        world["player_status"] = [r for r in rows if r["player_key"] in keys]
        return measure_coverage(_view(world), "player_status", ["status"], scope)[ROWS]

    before = measured(have)
    assert 0.0 <= before <= 1.0
    assert before == pytest.approx(len(have) / len(_PLAYERS))
    assert measured(have | {extra}) >= before


def _several_failures() -> dict[str, list[dict[str, Any]]]:
    """Failing measures in four tables, two scopes each, rows and columns."""
    world = _world()
    for row in world["match_odds"]:
        row["home_odds"] = None  # rows cover GW3, the column does not
    world["player_status"] = [
        r | {"ep_next": None} if r["player_key"] == 12 else r
        for r in world["player_status"]
        if (r["season"], r["player_key"]) != (_SEASON, 11)
    ]
    world["players"] = [
        r for r in world["players"] if (r["season"], r["team_key"]) != (_SEASON, 4)
    ]
    world["player_fixture_stats"] = [
        r
        for r in world["player_fixture_stats"]
        if (r["season"], r["fixture_id"]) not in ((_PAST, 1), (_SEASON, 11))
    ]
    for row in world["player_fixture_stats"]:
        row["minutes"] = None
    return world


@pytest.mark.parametrize(
    ("phase", "tables", "named"),
    [
        (
            "predict",
            ["match_odds", "player_status", "players"],
            ("match_odds", "home_odds", _SEASON, 3, 0.0),
        ),
        (
            "predict",
            ["player_status", "players"],
            # team 4's players are gone from the schedule: 5 of 6 expected
            ("player_status", ROWS, _SEASON, 3, 5 / 6),
        ),
        ("predict", ["players"], ("players", ROWS, _SEASON, 3, 3 / 4)),
        (
            "fit",
            ["player_fixture_stats", "player_status", "players"],
            ("player_fixture_stats", ROWS, _PAST, None, 1 / 2),
        ),
    ],
)
def test_the_first_failing_measure_is_named(
    phase: str, tables: list[str], named: tuple[object, ...]
) -> None:
    """Table order, then scope (season, target GW), then rows before columns."""
    sources = {
        "match_odds": DataSource(columns=["home_odds"], predict_coverage=0.9),
        "player_status": _both(["status", "ep_next"]),
        "players": _both(["team_key"]),
        "player_fixture_stats": _both(["minutes"]),
    }
    spec = _spec(**{table: sources[table] for table in tables})
    err = _raises(_view(_several_failures()), spec, phase)
    table, column, season, gw, coverage = named
    assert (err.table, err.column, err.season, err.gw) == (table, column, season, gw)
    assert err.coverage == pytest.approx(coverage)


@pytest.mark.parametrize("phase", ["fit", "predict"])
@pytest.mark.parametrize("horizon", [_HORIZON[:1], _HORIZON])
def test_one_check_reads_each_table_once(
    monkeypatch: pytest.MonkeyPatch, phase: str, horizon: list[GWKey]
) -> None:
    """Kind guard (performance): one ``latest()`` per table, whatever the horizon.

    The check used to re-read the schedule and each source once per scope, so
    its reads grew with the horizon and with the number of declared tables.
    """
    calls: list[str] = []
    latest = PITView.latest

    def counted(self: PITView, name: str, by: list[str]) -> pl.LazyFrame:
        calls.append(name)
        return latest(self, name, by)

    monkeypatch.setattr(PITView, "latest", counted)
    check_coverage(_view(_world()), _FULL, phase, horizon)  # type: ignore[arg-type]
    assert set(calls) <= {*_FULL.data_sources, "gameweeks", "fixtures", "players"}
    assert sorted(calls) == sorted(set(calls))


def test_reads_collect_a_column_subset_from_the_cached_frame(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second read whose columns are already collected must not collect again.

    Asking for a column the cache does not have collects the union once.
    Returning the narrower frame would drop that column. A different season
    is not that cache.
    """
    collects: list[tuple[str, ...]] = []
    real = pl.LazyFrame.collect

    def spy(self: pl.LazyFrame, *args: object, **kwargs: object) -> pl.DataFrame:
        collects.append(tuple(self.collect_schema().names()))
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pl.LazyFrame, "collect", spy)
    reads = _Reads(_view(_world()))

    gameweeks = reads.gameweeks()
    assert len(collects) == 1
    assert reads.gameweeks().columns == ["season", "gw", "data_checked"]
    assert len(collects) == 1
    assert gameweeks["season"].to_list().count(_SEASON) == 4

    wide = reads.season("players", _SEASON, ["player_key", "team_key", "position"])
    assert len(collects) == 2
    narrow = reads.season("players", _SEASON, ["team_key", "player_key"])
    assert len(collects) == 2
    assert narrow.columns == ["team_key", "player_key"]
    assert narrow.height == wide.height

    past = reads.season("players", _PAST, ["season", "player_key"])
    assert len(collects) == 3
    assert past["season"].unique().to_list() == [_PAST]

    with_position = reads.season("players", _PAST, ["player_key", "position"])
    assert len(collects) == 4
    assert collects[-1] == ("season", "player_key", "position")
    assert with_position.columns == ["player_key", "position"]
    assert set(with_position["position"].to_list()) == {"MID"}
    just_position = reads.season("players", _PAST, ["position"])
    assert len(collects) == 4
    assert just_position["position"].to_list() == with_position["position"].to_list()


def _as_season(
    world: dict[str, list[dict[str, Any]]], season: str
) -> dict[str, list[dict[str, Any]]]:
    """Copy ``world`` with ``_SEASON`` rows relabelled to ``season``."""
    return {
        name: [
            {**row, "season": season} if row.get("season") == _SEASON else dict(row)
            for row in rows
        ]
        for name, rows in world.items()
    }


def test_match_odds_predict_floor_is_waived_for_2026_27(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Owner decision 2026-12-14: 2026-27 has no deadline-visible odds."""
    assert "2026-27" in match_odds_predict_skip_seasons()
    world = _as_season(_world(), "2026-27")
    world["match_odds"] = []
    spec = _spec(match_odds=DataSource(columns=["home_odds"], predict_coverage=0.9))
    with caplog.at_level("WARNING"):
        check_coverage(
            _view(world, season="2026-27"),
            spec,
            "predict",
            [GWKey("2026-27", 3)],
        )
    assert "match_odds predict floor waived" in caplog.text
    assert "2026-27" in caplog.text


def test_match_odds_predict_floor_returns_when_the_waiver_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "fplt.data.coverage.match_odds_predict_skip_seasons",
        lambda: frozenset(),
    )
    world = _as_season(_world(), "2026-27")
    world["match_odds"] = []
    spec = _spec(match_odds=DataSource(columns=["home_odds"], predict_coverage=0.9))
    with pytest.raises(MissingDataError) as caught:
        check_coverage(
            _view(world, season="2026-27"),
            spec,
            "predict",
            [GWKey("2026-27", 3)],
        )
    assert (caught.value.table, caught.value.season, caught.value.gw) == (
        "match_odds",
        "2026-27",
        3,
    )


def test_odds_waiver_does_not_cover_fit_or_other_tables() -> None:
    world = _as_season(_world(), "2026-27")
    world["match_odds"] = []
    fit_spec = _spec(
        match_odds=DataSource(
            columns=["home_odds"], train_coverage=0.9, predict_coverage=0.9
        )
    )
    err = _raises(_view(world, season="2026-27"), fit_spec, "fit")
    assert (err.table, err.season, err.gw) == ("match_odds", "2026-27", None)

    world["players"] = [row for row in world["players"] if row["season"] != "2026-27"]
    predict_spec = _spec(
        players=DataSource(columns=["team_key"], predict_coverage=0.95),
        match_odds=DataSource(columns=["home_odds"], predict_coverage=0.9),
    )
    with pytest.raises(MissingDataError) as caught:
        check_coverage(
            _view(world, season="2026-27"),
            predict_spec,
            "predict",
            [GWKey("2026-27", 3)],
        )
    assert caught.value.table == "players"


def test_coverage_waivers_reject_a_missing_or_non_mapping_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(FileNotFoundError, match="coverage waivers not found"):
        load_coverage_waivers(str(missing))
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_coverage_waivers(str(bad))
