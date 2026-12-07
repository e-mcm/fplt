"""Pandera schema for the PIT-safe signal-screen covariate frame (#486)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from fplt.schemas.probability import probability_field


class SignalCovariatesSchema(pa.DataFrameModel):
    """One residual-panel row with its PIT-safe derived covariates.

    Keys match the residual panel; covariate columns are null when the
    point-in-time view holds no history for the row (thin history).
    ``rest_days`` is days since the team's previous kickoff;
    ``minutes_last_3`` is the player's minutes over their last three
    fixtures in gameweeks before the row's gameweek.
    ``lineup_confidence`` is the latest visible predicted-XI confidence for
    the player in the fixture (0 for bench/out roles). ``odds_implied_goals``
    is the player's team's expected goals from de-vigged deadline-legal
    ``prematch_scheduled`` odds (1X2 split of an O/U 2.5 total; never the
    closing proxy). ``set_piece_duty`` counts set-piece orders equal to 1
    (penalties, corners, direct free kicks) and is null for vaastav-sourced
    status rows, which lack deadline snapshots. ``rotation_index`` is the
    standard deviation of the player's minutes over their last five fixtures
    (at least three required).
    """

    season: str
    gw: int
    player_key: int
    fixture_id: int
    rest_days: float = pa.Field(nullable=True, ge=0)
    minutes_last_3: float = pa.Field(nullable=True, ge=0)
    lineup_confidence: float = probability_field(nullable=True)
    odds_implied_goals: float = pa.Field(nullable=True, ge=0)
    set_piece_duty: float = pa.Field(nullable=True, ge=0, le=3)
    rotation_index: float = pa.Field(nullable=True, ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "gw", "player_key", "fixture_id"]  # noqa: RUF012


SIGNAL_COVARIATE_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "rest_days": pl.Float64(),
    "minutes_last_3": pl.Float64(),
    "lineup_confidence": pl.Float64(),
    "odds_implied_goals": pl.Float64(),
    "set_piece_duty": pl.Float64(),
    "rotation_index": pl.Float64(),
}
