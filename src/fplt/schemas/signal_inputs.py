"""Pandera schema for the PIT-safe signal-screen covariate frame (#486)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl


class SignalCovariatesSchema(pa.DataFrameModel):
    """One residual-panel row with its PIT-safe derived covariates.

    Keys match the residual panel; covariate columns are null when the
    point-in-time view holds no history for the row (thin history).
    ``rest_days`` is days since the team's previous kickoff;
    ``minutes_last_3`` is the player's minutes over their last three
    fixtures in gameweeks before the row's gameweek.
    """

    season: str
    gw: int
    player_key: int
    fixture_id: int
    rest_days: float = pa.Field(nullable=True, ge=0)
    minutes_last_3: float = pa.Field(nullable=True, ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True


SIGNAL_COVARIATE_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "rest_days": pl.Float64(),
    "minutes_last_3": pl.Float64(),
}
