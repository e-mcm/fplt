"""Which nullable staged columns count toward coverage (F4, design §5.2).

``NULL_IS_VALUE`` lists the columns whose null carries meaning, so the
coverage check leaves them out. Every other nullable column counts null as
missing data. This test pins the split for every nullable staged column, so a
new nullable column cannot land without someone deciding which side it is on.
"""

from __future__ import annotations

from fplt.schemas.staged import NULL_IS_VALUE, STAGED_SCHEMAS

# Nullable columns where null means the value is missing (unmapped ids, no
# FPL xG in older seasons, odds or confidence the source did not give).
_NULL_IS_MISSING: dict[str, frozenset[str]] = {
    "player_status": frozenset({"ep_next"}),
    "understat_player_matches": frozenset({"player_key"}),
    "player_fixture_stats": frozenset(
        {
            "expected_goals",
            "expected_assists",
            "expected_goal_involvements",
            "expected_goals_conceded",
        }
    ),
    # fixture_id: every API-Football row names a fixture (api_fixture_id), so a
    # null FPL fixture_id is a missing mapping, not a player-level tag. Staging
    # never fills it (tests/unit/test_injury_fixture_mapping.py, known bug), so
    # a spec that declares it fails F4 coverage instead of reading a dead column.
    "player_injuries": frozenset({"player_key", "team_key", "fixture_id"}),
    "match_odds": frozenset({"fixture_id", "over_25_odds", "under_25_odds"}),
    "predicted_lineups": frozenset(
        {"fixture_id", "player_key", "element_id", "confidence"}
    ),
}


def _nullable(table: str) -> set[str]:
    columns = STAGED_SCHEMAS[table].to_schema().columns
    return {name for name, column in columns.items() if column.nullable}


def test_listed_columns_are_nullable_staged_columns() -> None:
    for table, columns in {**NULL_IS_VALUE, **_NULL_IS_MISSING}.items():
        assert table in STAGED_SCHEMAS, table
        assert sorted(columns - _nullable(table)) == [], table


def test_no_column_is_on_both_sides() -> None:
    for table, columns in NULL_IS_VALUE.items():
        assert columns.isdisjoint(_NULL_IS_MISSING.get(table, frozenset())), table


def test_every_nullable_staged_column_is_classified() -> None:
    unclassified = {
        table: sorted(
            _nullable(table)
            - NULL_IS_VALUE.get(table, frozenset())
            - _NULL_IS_MISSING.get(table, frozenset())
        )
        for table in STAGED_SCHEMAS
    }
    assert {table: cols for table, cols in unclassified.items() if cols} == {}


def test_availability_chance_null_is_a_value() -> None:
    """Null chance means fully available, so it must not lower coverage."""
    assert "chance_of_playing" in NULL_IS_VALUE["player_status"]
    assert "ep_next" not in NULL_IS_VALUE["player_status"]
