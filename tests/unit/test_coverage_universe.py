"""Every staged table declares its F4 coverage universe (design §5.2).

The universe says which entities a declared source must cover. It is declared
on each staged schema (``_coverage_universe``, next to ``Config.unique``), and
this test pins the declaration per table, so a new staged table cannot land
without one and a change to an existing one is a reviewed decision.
"""

from __future__ import annotations

import pandera.polars as pa
import pytest

from fplt.schemas import staged
from fplt.schemas.coverage import CoverageUniverse
from fplt.schemas.staged import STAGED_SCHEMAS, coverage_universe

_ODDS_FALLBACK = ("team_h_key", "team_a_key", "kickoff_time")

# (entity, timing, fallback_key) per staged table.
_EXPECTED: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "players": ("team", "snapshot", ()),
    "teams": ("team", "snapshot", ()),
    "gameweeks": ("gameweek", "snapshot", ()),
    "fixtures": ("gameweek", "snapshot", ()),
    "player_status": ("player", "snapshot", ()),
    "player_transfers": ("player", "snapshot", ()),
    "predicted_lineups": ("team", "snapshot", ()),
    "match_odds": ("fixture", "snapshot", _ODDS_FALLBACK),
    # Sparse: a player with no row is not injured, a club with no row has no
    # cup game, so only the season's rows are measured.
    "player_injuries": ("season", "snapshot", ()),
    "competition_fixtures": ("season", "snapshot", ()),
    # Rows describe played matches; at predict they are measured over the
    # as-of season's finished GWs, since no target GW has any yet.
    "player_fixture_stats": ("fixture", "result", ()),
    "understat_player_matches": ("team", "result", ()),
    "understat_team_matches": ("team", "result", ()),
    "player_fixture_outcomes": ("fixture", "result", ()),
    "fixture_outcomes": ("fixture", "result", ()),
}


def _columns(table: str) -> dict[str, bool]:
    columns = STAGED_SCHEMAS[table].to_schema().columns
    return {name: column.nullable for name, column in columns.items()}


def test_every_staged_table_declares_the_pinned_universe() -> None:
    declared = {
        table: (u.entity, u.timing, u.fallback_key)
        for table in STAGED_SCHEMAS
        for u in [coverage_universe(table)]
    }
    assert declared == _EXPECTED


@pytest.mark.parametrize("table", sorted(STAGED_SCHEMAS))
def test_universe_keys_are_columns_that_can_match(table: str) -> None:
    """A key column exists; a nullable one needs a non-null fallback."""
    universe = coverage_universe(table)
    columns = _columns(table)
    for column in (*universe.key, *universe.fallback_key):
        assert column in columns, (table, column)
    nullable_key = [column for column in universe.key if columns[column]]
    if nullable_key:
        assert universe.fallback_key, (table, nullable_key)
    assert not [c for c in universe.fallback_key if columns[c]], table


@pytest.mark.parametrize("table", sorted(STAGED_SCHEMAS))
def test_universe_is_not_a_pandera_column(table: str) -> None:
    assert "_coverage_universe" not in _columns(table)


def test_entity_names_its_key_column() -> None:
    assert CoverageUniverse("player").key == ("player_key",)
    assert CoverageUniverse("team").key == ("team_key",)
    assert CoverageUniverse("fixture").key == ("fixture_id",)
    assert CoverageUniverse("gameweek").key == ("gw",)
    assert CoverageUniverse("season").key == ()


def test_fallback_key_only_on_a_fixture_universe() -> None:
    with pytest.raises(ValueError, match="fallback_key"):
        CoverageUniverse("team", fallback_key=_ODDS_FALLBACK)


def test_fallback_key_must_be_teams_and_kickoff() -> None:
    with pytest.raises(ValueError, match=r"got \('team_h_key',\) on fixture"):
        CoverageUniverse("fixture", fallback_key=("team_h_key",))


def test_only_match_odds_is_measured_on_the_first_target_only() -> None:
    """Owner decision 2026-12-07: odds exist for about the next round."""
    first_only = {t for t in STAGED_SCHEMAS if coverage_universe(t).first_target_only}
    assert first_only == {"match_odds"}


def test_first_target_only_rejects_a_result_table() -> None:
    with pytest.raises(ValueError, match="snapshot tables only"):
        CoverageUniverse("fixture", timing="result", first_target_only=True)


def test_unknown_table_raises_key_error() -> None:
    with pytest.raises(KeyError, match="unknown staged table 'nope'"):
        coverage_universe("nope")


def test_universe_is_read_from_the_schema_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A subclass of a staged schema does not inherit its parent's universe."""

    class Inherits(staged.PlayersSchema):
        pass

    class Undeclared(pa.DataFrameModel):
        season: str

    monkeypatch.setitem(STAGED_SCHEMAS, "inherits", Inherits)
    monkeypatch.setitem(STAGED_SCHEMAS, "undeclared", Undeclared)
    for table, name in (("inherits", "Inherits"), ("undeclared", "Undeclared")):
        with pytest.raises(KeyError, match=f"{name} declares no _coverage_universe"):
            coverage_universe(table)
