"""Pandera schemas for the oracle-gain driver inputs (toolkit §1.1, #487).

The driver joins stored official component tables
(``predictions/components/*.parquet``) with realised outcomes. These two
frames carry the realised side; both are non-strict so a ledger or curated
outcomes frame with extra columns validates unchanged.
"""

from __future__ import annotations

import pandera.polars as pa


class OracleOutcomesSchema(pa.DataFrameModel):
    """Realised player–fixture outcomes plus the slice columns for attribution.

    ``price_band`` is ``budget`` / ``mid`` / ``premium`` (see
    ``fplt.backtest.error_attribution.price_band``). ``position`` is the
    element type (``GK`` / ``DEF`` / ``MID`` / ``FWD``) the simulator needs.
    """

    season: str
    gw: int = pa.Field(ge=1, le=38)
    fixture_id: int
    player_key: int
    team_key: int
    position: str
    price_band: str = pa.Field(isin=["budget", "mid", "premium"])
    pts: int
    minutes: int = pa.Field(ge=0)
    goals: int = pa.Field(ge=0)
    assists: int = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = False
        coerce = True
        unique = ["season", "fixture_id", "player_key"]  # noqa: RUF012


class OracleFixtureResultsSchema(pa.DataFrameModel):
    """Final scoreline per fixture (``FixtureOutcomesSchema`` subset)."""

    season: str
    fixture_id: int
    team_h_key: int
    team_a_key: int
    team_h_score: int = pa.Field(ge=0)
    team_a_score: int = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = False
        coerce = True
        unique = ["season", "fixture_id"]  # noqa: RUF012
