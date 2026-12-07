"""Pandera schemas for the Dixon-Coles promoted-team diagnostic (#593)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from fplt.schemas.probability import probability_field


class PromotedSideRowSchema(pa.DataFrameModel):
    """One team-side of a finished fixture: predicted λ versus realised goals.

    ``match_no`` counts the team's fixtures in the season by kickoff (1-based).
    ``promoted`` means the team has no fixture in any earlier season visible at
    the deadline, the same notion ``dixon_coles`` uses for its promoted prior.
    """

    season: str
    gw: int = pa.Field(ge=1)
    fixture_id: int
    team_key: int
    is_home: bool
    promoted: bool
    match_no: int = pa.Field(ge=1)
    lambda_for: float = pa.Field(ge=0)
    lambda_against: float = pa.Field(ge=0)
    goals_for: float = pa.Field(ge=0)
    goals_against: float = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "fixture_id", "team_key"]  # noqa: RUF012


class PromotedBiasSchema(pa.DataFrameModel):
    """Predicted versus realised goals for one cohort and season.

    ``bias_*`` is mean predicted λ minus mean realised goals; ``ratio_*`` is
    their quotient (null when no goals were scored or conceded).
    """

    season: str
    cohort: str
    n: int = pa.Field(ge=0)
    mean_lambda_for: float = pa.Field(nullable=True)
    mean_goals_for: float = pa.Field(nullable=True)
    bias_for: float = pa.Field(nullable=True)
    ratio_for: float = pa.Field(nullable=True)
    mean_lambda_against: float = pa.Field(nullable=True)
    mean_goals_against: float = pa.Field(nullable=True)
    bias_against: float = pa.Field(nullable=True)
    ratio_against: float = pa.Field(nullable=True)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "cohort"]  # noqa: RUF012


class PromotedMetricSchema(pa.DataFrameModel):
    """Score-slot metric over fixtures in one cohort (promoted-involved or other)."""

    season: str
    cohort: str
    metric: str
    value: float = pa.Field(nullable=True)
    n: int = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "cohort", "metric"]  # noqa: RUF012


class EffectiveCountSchema(pa.DataFrameModel):
    """Unweighted versus ξ-weighted match counts for one team at one deadline.

    ``shrink_raw`` / ``shrink_eff`` are ``k / (n + k)`` using the raw count and
    the effective count, with ``k`` the prior strength the model applies to
    that team (promoted or new-team).
    """

    season: str
    gw: int = pa.Field(ge=1)
    team_key: int
    promoted: bool
    n_matches: float = pa.Field(ge=0)
    n_effective: float = pa.Field(ge=0)
    shrink_raw: float = probability_field(nullable=True)
    shrink_eff: float = probability_field(nullable=True)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "team_key"]  # noqa: RUF012


PROMOTED_SIDE_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "fixture_id": pl.Int64(),
    "team_key": pl.Int64(),
    "is_home": pl.Boolean(),
    "promoted": pl.Boolean(),
    "match_no": pl.Int64(),
    "lambda_for": pl.Float64(),
    "lambda_against": pl.Float64(),
    "goals_for": pl.Float64(),
    "goals_against": pl.Float64(),
}

PROMOTED_METRIC_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "cohort": pl.Utf8(),
    "metric": pl.Utf8(),
    "value": pl.Float64(),
    "n": pl.Int64(),
}

EFFECTIVE_COUNT_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "team_key": pl.Int64(),
    "promoted": pl.Boolean(),
    "n_matches": pl.Float64(),
    "n_effective": pl.Float64(),
    "shrink_raw": pl.Float64(),
    "shrink_eff": pl.Float64(),
}
