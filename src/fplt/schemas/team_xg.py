"""Pandera schemas for Opta team xG per fixture and its coverage diagnostic."""

from __future__ import annotations

from datetime import datetime

import pandera.polars as pa

from fplt.schemas.probability import probability_field


class TeamFixtureXgSchema(pa.DataFrameModel):
    """Team-fixture xG for/against summed from ``player_fixture_stats``.

    Grain: one row per ``(season, fixture_id, team_key)`` for every finished,
    visible fixture (a double gameweek gives two fixtures, a blank none).
    ``xg_for`` is null unless that side is complete (every player with
    minutes > 0 has non-null ``expected_goals``); ``xg_against`` is the
    opponent's ``xg_for``. ``complete`` means both are non-null.
    ``unmapped`` flags a fixture where a player with minutes > 0 maps to
    neither side (both sides then incomplete).
    ``available_at`` is the max over the contributing rows and the fixture
    result, so it is never earlier than the result.
    """

    season: str
    fixture_id: int
    gw: int = pa.Field(ge=1, le=38)
    team_key: int
    opponent_key: int
    is_home: bool
    xg_for: float = pa.Field(nullable=True, ge=0)
    xg_against: float = pa.Field(nullable=True, ge=0)
    goals_for: int = pa.Field(nullable=True, ge=0)
    goals_against: int = pa.Field(nullable=True, ge=0)
    unmapped: bool
    complete: bool
    available_at: datetime

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "fixture_id", "team_key"]  # noqa: RUF012


class TeamXgCoverageSchema(pa.DataFrameModel):
    """Per-season share of fixtures with complete team xG, plus sanity stats.

    ``mean_xg`` and ``mean_goals`` are per team-fixture over complete fixtures
    (null when none). ``n_unmapped`` counts ``unmapped`` fixtures.
    ``understat_status`` is ``absent`` when
    ``understat_team_matches`` has no rows for the season.
    """

    season: str
    n_fixtures: int = pa.Field(ge=0)
    n_complete: int = pa.Field(ge=0)
    share_complete: float = probability_field()
    mean_xg: float = pa.Field(nullable=True, ge=0)
    mean_goals: float = pa.Field(nullable=True, ge=0)
    n_unmapped: int = pa.Field(ge=0)
    understat_status: str
    understat_share: float = probability_field()

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season"]  # noqa: RUF012
