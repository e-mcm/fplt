"""Pandera schemas for layered sub-model tables on predict runs.

Every layered predict run writes these under
``predictions/components/{minutes,scoreline,involvement}.parquet``
(``docs/archive/proposals/weekly-ui-milestone.md`` §3.1). Opaque models write none.
``exp_goals`` / ``exp_assists`` are display-only and must never feed ``xpts``.
"""

from __future__ import annotations

from typing import Literal

import pandera.polars as pa
import polars as pl

from fplt.schemas.components import MINUTE_BUCKETS
from fplt.schemas.l2 import L2AsOfTargetKeys, L2StandardKeys, L2TeamFixtureKeys
from fplt.schemas.probability import probability_field

ExpGoalsMethod = Literal["sim_mean", "team_eg_x_weight"]
EXP_GOALS_METHODS: tuple[str, ...] = ("sim_mean", "team_eg_x_weight")


class ComponentMinutesSchema(L2StandardKeys):
    """Minutes-component summary at player–fixture grain.

    ``xmins`` is ``Σ bin · P(bin)`` from the minutes PMF;
    ``p_played`` is ``P(minutes > 0)``; ``p_60`` is ``P(minutes ≥ 60)``.
    """

    xmins: float = pa.Field(ge=0)
    p_played: float = probability_field()
    p_60: float = probability_field()

    class Config(L2StandardKeys.Config):
        unique = [  # noqa: RUF012
            "run_id",
            "as_of_season",
            "as_of_gw",
            "player_key",
            "fixture_id",
        ]  # noqa: RUF012


class ComponentScorelineSchema(L2TeamFixtureKeys):
    """Score-component summary at team–fixture grain (two rows per fixture).

    ``team_eg`` is λ for this team; ``opp_eg`` is λ against; ``p_cs`` is
    P(opponent scores 0) from the scoreline PMF.
    """

    opponent_team_key: int
    is_home: bool
    team_eg: float = pa.Field(ge=0)
    opp_eg: float = pa.Field(ge=0)
    p_cs: float = probability_field()

    class Config(L2TeamFixtureKeys.Config):
        unique = [  # noqa: RUF012
            "run_id",
            "as_of_season",
            "as_of_gw",
            "fixture_id",
            "team_key",
        ]  # noqa: RUF012


class ComponentInvolvementSchema(L2StandardKeys):
    """Involvement-component summary at player–fixture grain.

    ``goal_weight`` / ``assist_weight`` are team-relative shares.
    ``exp_goals`` / ``exp_assists`` are display-only; ``exp_goals_method``
    records whether they came from sim means or ``team_eg × weight``.
    """

    goal_weight: float = pa.Field(ge=0)
    assist_weight: float = pa.Field(ge=0)
    exp_goals: float = pa.Field(ge=0)
    exp_assists: float = pa.Field(ge=0)
    exp_goals_method: str = pa.Field(isin=list(EXP_GOALS_METHODS))

    class Config(L2StandardKeys.Config):
        unique = [  # noqa: RUF012
            "run_id",
            "as_of_season",
            "as_of_gw",
            "player_key",
            "fixture_id",
        ]  # noqa: RUF012


_PMF_UNIQUE_BASE = ["run_id", "as_of_season", "as_of_gw", "fixture_id"]


class ComponentScorelinePmfSchema(L2AsOfTargetKeys):
    """Full joint scoreline PMF at fixture grain (one row per nonzero cell).

    The distribution the simulator draws scorelines from (toolkit §2.2,
    #523): ``probability`` is ``P(home_goals, away_goals)``. Additive to
    ``ComponentScorelineSchema``, which stays the summary.
    """

    home_goals: int = pa.Field(ge=0)
    away_goals: int = pa.Field(ge=0)
    probability: float = probability_field(positive=True)

    class Config(L2AsOfTargetKeys.Config):
        unique = [*_PMF_UNIQUE_BASE, "home_goals", "away_goals"]  # noqa: RUF012


class ComponentMinutesPmfSchema(L2StandardKeys):
    """Full binned minutes PMF at player–fixture grain (nonzero bins only).

    ``probability`` is ``P(minutes == minutes_bin)`` from the minutes
    component's ``MinutesDist``.
    """

    minutes_bin: int = pa.Field(ge=0)
    probability: float = probability_field(positive=True)

    class Config(L2StandardKeys.Config):
        unique = [*_PMF_UNIQUE_BASE, "player_key", "minutes_bin"]  # noqa: RUF012


class ComponentOtherSchema(L2StandardKeys):
    """Other-points grid at player–fixture × minutes-bucket grain.

    Mirrors ``OtherPointsSchema`` (points already signed) plus ``total``, the
    sum the simulator adds for the drawn minutes bucket. The base grid only:
    match-conditioned offsets are applied per simulated scoreline.
    """

    minutes_bucket: str = pa.Field(isin=list(MINUTE_BUCKETS))
    bonus: float
    saves: float
    cards: float
    defensive_contribution: float
    other: float
    total: float

    class Config(L2StandardKeys.Config):
        unique = [*_PMF_UNIQUE_BASE, "player_key", "minutes_bucket"]  # noqa: RUF012


_KEY_COLUMNS: dict[str, pl.DataType] = {
    "run_id": pl.Utf8(),
    "as_of_season": pl.Utf8(),
    "as_of_gw": pl.Int64(),
    "deadline_utc": pl.Datetime(time_zone="UTC"),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "horizon": pl.Int64(),
    "fixture_id": pl.Int64(),
}

COMPONENT_SCORELINE_PMF_COLUMNS: dict[str, pl.DataType] = {
    **_KEY_COLUMNS,
    "schema_version": pl.Int64(),
    "home_goals": pl.Int64(),
    "away_goals": pl.Int64(),
    "probability": pl.Float64(),
}

COMPONENT_MINUTES_PMF_COLUMNS: dict[str, pl.DataType] = {
    **_KEY_COLUMNS,
    "player_key": pl.Int64(),
    "team_key": pl.Int64(),
    "schema_version": pl.Int64(),
    "minutes_bin": pl.Int64(),
    "probability": pl.Float64(),
}

COMPONENT_OTHER_COLUMNS: dict[str, pl.DataType] = {
    **_KEY_COLUMNS,
    "player_key": pl.Int64(),
    "team_key": pl.Int64(),
    "schema_version": pl.Int64(),
    "minutes_bucket": pl.Utf8(),
    "bonus": pl.Float64(),
    "saves": pl.Float64(),
    "cards": pl.Float64(),
    "defensive_contribution": pl.Float64(),
    "other": pl.Float64(),
    "total": pl.Float64(),
}

COMPONENT_MINUTES_COLUMNS: dict[str, pl.DataType] = {
    "run_id": pl.Utf8(),
    "as_of_season": pl.Utf8(),
    "as_of_gw": pl.Int64(),
    "deadline_utc": pl.Datetime(time_zone="UTC"),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "horizon": pl.Int64(),
    "fixture_id": pl.Int64(),
    "player_key": pl.Int64(),
    "team_key": pl.Int64(),
    "schema_version": pl.Int64(),
    "xmins": pl.Float64(),
    "p_played": pl.Float64(),
    "p_60": pl.Float64(),
}

COMPONENT_SCORELINE_COLUMNS: dict[str, pl.DataType] = {
    "run_id": pl.Utf8(),
    "as_of_season": pl.Utf8(),
    "as_of_gw": pl.Int64(),
    "deadline_utc": pl.Datetime(time_zone="UTC"),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "horizon": pl.Int64(),
    "fixture_id": pl.Int64(),
    "team_key": pl.Int64(),
    "schema_version": pl.Int64(),
    "opponent_team_key": pl.Int64(),
    "is_home": pl.Boolean(),
    "team_eg": pl.Float64(),
    "opp_eg": pl.Float64(),
    "p_cs": pl.Float64(),
}

COMPONENT_INVOLVEMENT_COLUMNS: dict[str, pl.DataType] = {
    "run_id": pl.Utf8(),
    "as_of_season": pl.Utf8(),
    "as_of_gw": pl.Int64(),
    "deadline_utc": pl.Datetime(time_zone="UTC"),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "horizon": pl.Int64(),
    "fixture_id": pl.Int64(),
    "player_key": pl.Int64(),
    "team_key": pl.Int64(),
    "schema_version": pl.Int64(),
    "goal_weight": pl.Float64(),
    "assist_weight": pl.Float64(),
    "exp_goals": pl.Float64(),
    "exp_assists": pl.Float64(),
    "exp_goals_method": pl.Utf8(),
}
