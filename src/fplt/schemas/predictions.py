"""Pandera schema for player-fixture predictions."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from fplt.schemas.probability import probability_field


class PredictionSchema(pa.DataFrameModel):
    """One row per model, deadline, player, and fixture."""

    model_id: str
    as_of_season: str
    as_of_gw: int = pa.Field(ge=1, le=38)
    target_season: str
    target_gw: int = pa.Field(ge=1, le=38)
    player_key: int
    fixture_id: int
    xpts: float = pa.Field(ge=-10, le=40)
    xpts_sd: float = pa.Field(ge=0, nullable=True)
    p_played: float = probability_field(nullable=True)
    p_60: float = probability_field(nullable=True)
    p_goal: float = probability_field(nullable=True)
    p_assist: float = probability_field(nullable=True)
    p_cs: float = probability_field(nullable=True)
    p_haul: float = probability_field(nullable=True)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "model_id",
            "as_of_season",
            "as_of_gw",
            "player_key",
            "fixture_id",
        ]  # noqa: RUF012


PREDICTION_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.Utf8(),
    "as_of_season": pl.Utf8(),
    "as_of_gw": pl.Int64(),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "xpts": pl.Float64(),
    "xpts_sd": pl.Float64(),
    "p_played": pl.Float64(),
    "p_60": pl.Float64(),
    "p_goal": pl.Float64(),
    "p_assist": pl.Float64(),
    "p_cs": pl.Float64(),
    "p_haul": pl.Float64(),
}
