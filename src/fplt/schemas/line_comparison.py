"""Pandera schemas for shadow-line comparison (#392 / Spec §1.1 PR4)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

_GW_KINDS = ["normal", "blank", "double"]


class LineComparisonSchema(pa.DataFrameModel):
    """Per line × GW × chip_adjusted paired comparison vs the primary.

    ``chip_adjusted=False`` is with-chips realised scoring; ``True`` is the
    ex-chips counterfactual (§1.1). Cumulative sums must never mix the two.
    ``ci_*`` are stationary-bootstrap percentile intervals on the cumulative
    paired difference over GWs through this row.
    """

    line: str
    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    gw_kind: str = pa.Field(isin=_GW_KINDS)
    chip_adjusted: bool
    chip: str = pa.Field(nullable=True)
    wildcard_active: bool
    realised_points: int
    primary_points: int
    weekly_diff: int
    cumulative_diff: int
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    n_gw: int = pa.Field(ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["line", "season", "gw", "chip_adjusted"]  # noqa: RUF012


LINE_COMPARISON_COLUMNS: dict[str, pl.DataType] = {
    "line": pl.Utf8(),
    "model_id": pl.Utf8(),
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "gw_kind": pl.Utf8(),
    "chip_adjusted": pl.Boolean(),
    "chip": pl.Utf8(),
    "wildcard_active": pl.Boolean(),
    "realised_points": pl.Int64(),
    "primary_points": pl.Int64(),
    "weekly_diff": pl.Int64(),
    "cumulative_diff": pl.Int64(),
    "ci_lo": pl.Float64(),
    "ci_hi": pl.Float64(),
    "n_gw": pl.Int64(),
}

__all__ = [
    "LINE_COMPARISON_COLUMNS",
    "LineComparisonSchema",
]
