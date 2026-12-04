"""Pandera schemas for the weekly xpts vs FPL ``ep_next`` divergence report."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

_POSITIONS = ["GK", "DEF", "MID", "FWD"]


class EpNextDivergenceSchema(pa.DataFrameModel):
    """One player's next-GW xpts (summed over fixtures) vs FPL ``ep_next``.

    ``n_fixtures`` is 0 when we predict no fixture for the player (blank team
    or outside our universe) while FPL still lists ``ep_next``. Breakdown
    columns are sums over the GW's fixtures and are null when the predict run
    wrote no component tables.
    """

    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    rank: int = pa.Field(ge=1)
    player_key: int
    web_name: str = pa.Field(nullable=True)
    position: str = pa.Field(nullable=True, isin=_POSITIONS)
    n_fixtures: int = pa.Field(ge=0)
    xpts: float
    ep_next: float
    diff: float
    abs_diff: float = pa.Field(ge=0)
    xmins: float = pa.Field(nullable=True, ge=0)
    exp_goals: float = pa.Field(nullable=True, ge=0)
    exp_assists: float = pa.Field(nullable=True, ge=0)
    exp_cs: float = pa.Field(nullable=True, ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw", "player_key"]  # noqa: RUF012


class EpNextDivergenceSummarySchema(pa.DataFrameModel):
    """Per-position (plus ``ALL``) sums of our xpts and FPL ``ep_next``.

    ``ratio`` is ours ÷ FPL, null when FPL's sum is not positive.
    """

    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    position: str = pa.Field(isin=[*_POSITIONS, "ALL"])
    n_players: int = pa.Field(ge=0)
    xpts_sum: float
    ep_next_sum: float
    ratio: float = pa.Field(nullable=True)
    mean_abs_diff: float = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw", "position"]  # noqa: RUF012


EP_NEXT_DIVERGENCE_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.Utf8(),
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "rank": pl.Int64(),
    "player_key": pl.Int64(),
    "web_name": pl.Utf8(),
    "position": pl.Utf8(),
    "n_fixtures": pl.Int64(),
    "xpts": pl.Float64(),
    "ep_next": pl.Float64(),
    "diff": pl.Float64(),
    "abs_diff": pl.Float64(),
    "xmins": pl.Float64(),
    "exp_goals": pl.Float64(),
    "exp_assists": pl.Float64(),
    "exp_cs": pl.Float64(),
}
