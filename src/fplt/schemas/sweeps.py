"""Pandera schemas for sweep response-curve and heatmap tables (toolkit §2.7)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from fplt.schemas.l2 import SCHEMA_VERSION

RESPONSE_CURVE_COLUMNS: dict[str, pl.DataType] = {
    "arm": pl.Utf8(),
    "param_path": pl.Utf8(),
    "param_value": pl.Float64(),
    "metric": pl.Utf8(),
    "window": pl.Utf8(),
    "value": pl.Float64(),
    "ci_lo": pl.Float64(),
    "ci_hi": pl.Float64(),
    "selected": pl.Boolean(),
    "schema_version": pl.Int64(),
}

HEATMAP_COLUMNS: dict[str, pl.DataType] = {
    "arm": pl.Utf8(),
    "param_path_x": pl.Utf8(),
    "param_value_x": pl.Float64(),
    "param_path_y": pl.Utf8(),
    "param_value_y": pl.Float64(),
    "metric": pl.Utf8(),
    "window": pl.Utf8(),
    "value": pl.Float64(),
    "ci_lo": pl.Float64(),
    "ci_hi": pl.Float64(),
    "selected": pl.Boolean(),
    "schema_version": pl.Int64(),
}


class ResponseCurveSchema(pa.DataFrameModel):
    """One row per arm for a one-parameter numeric sweep.

    Rows are ordered by ``param_value`` ascending. ``selected`` marks the
    arm chosen on the selection window for holdout re-test
    (``docs/proposals/model-improvement-toolkit.md`` §2.7).
    """

    arm: str
    param_path: str
    param_value: float
    metric: str
    window: str
    value: float = pa.Field(nullable=True)
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    selected: bool
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm"]  # noqa: RUF012


class HeatmapSchema(pa.DataFrameModel):
    """One row per arm for a two-parameter numeric sweep.

    Rows are ordered by ``param_value_x`` then ``param_value_y``. ``selected``
    marks the arm chosen on the selection window for holdout re-test.
    """

    arm: str
    param_path_x: str
    param_value_x: float
    param_path_y: str
    param_value_y: float
    metric: str
    window: str
    value: float = pa.Field(nullable=True)
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    selected: bool
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm"]  # noqa: RUF012


__all__ = [
    "HEATMAP_COLUMNS",
    "RESPONSE_CURVE_COLUMNS",
    "SCHEMA_VERSION",
    "HeatmapSchema",
    "ResponseCurveSchema",
]
