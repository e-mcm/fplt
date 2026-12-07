"""Pandera schemas for the Experiments UI page (#450)."""

from __future__ import annotations

from datetime import datetime

import pandera.polars as pa
import polars as pl

from fplt.schemas.probability import probability_field


class ExperimentsCatalogSchema(pa.DataFrameModel):
    """One analysed (or in-flight) experiment for the results list."""

    experiment_id: str
    hypothesis: str
    gap: str = pa.Field(nullable=True)
    verdict: str = pa.Field(nullable=True)
    effect: float = pa.Field(nullable=True)
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    stop_stage: str = pa.Field(nullable=True)
    cost_s: float = pa.Field(nullable=True, ge=0.0)
    submitted_at: datetime
    component: str = pa.Field(nullable=True)
    gw: int = pa.Field(nullable=True, ge=1, le=38)
    status: str

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["experiment_id"]  # noqa: RUF012


class ExperimentArmsSchema(pa.DataFrameModel):
    """Resolved arm identity rows for the experiment detail panel."""

    arm: str
    role: str
    spec_label: str
    spec_hash: str

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm"]  # noqa: RUF012


class ExperimentStage1Schema(pa.DataFrameModel):
    """Stage-1 component/forecast metrics joined with BH q-values."""

    arm: str
    window: str
    metric: str
    value: float
    se: float = pa.Field(nullable=True)
    n: int = pa.Field(ge=0)
    stage: str
    stage1_q: float = probability_field(nullable=True)
    stage1_pass: bool = pa.Field(nullable=True)
    stop_stage: str = pa.Field(nullable=True)
    stop_reason: str = pa.Field(nullable=True)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm", "window", "metric", "stage"]  # noqa: RUF012


class ExperimentCumulativeCiSchema(pa.DataFrameModel):
    """Per-gameweek cumulative paired diff with optional CI ribbon.

    One series per treatment arm, metric and season: the sum restarts each
    ``unit_season``, so the season is part of the row identity.
    """

    unit_season: str
    unit_gw: int = pa.Field(ge=1, le=38)
    cum_diff: float
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    treatment_arm: str
    metric: str

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["treatment_arm", "metric", "unit_season", "unit_gw"]  # noqa: RUF012


EXPERIMENTS_CATALOG_COLUMNS: dict[str, pl.DataType] = {
    "experiment_id": pl.Utf8(),
    "hypothesis": pl.Utf8(),
    "gap": pl.Utf8(),
    "verdict": pl.Utf8(),
    "effect": pl.Float64(),
    "ci_lo": pl.Float64(),
    "ci_hi": pl.Float64(),
    "stop_stage": pl.Utf8(),
    "cost_s": pl.Float64(),
    "submitted_at": pl.Datetime(time_zone="UTC"),
    "component": pl.Utf8(),
    "gw": pl.Int64(),
    "status": pl.Utf8(),
}

EXPERIMENT_ARMS_COLUMNS: dict[str, pl.DataType] = {
    "arm": pl.Utf8(),
    "role": pl.Utf8(),
    "spec_label": pl.Utf8(),
    "spec_hash": pl.Utf8(),
}

EXPERIMENT_STAGE1_COLUMNS: dict[str, pl.DataType] = {
    "arm": pl.Utf8(),
    "window": pl.Utf8(),
    "metric": pl.Utf8(),
    "value": pl.Float64(),
    "se": pl.Float64(),
    "n": pl.Int64(),
    "stage": pl.Utf8(),
    "stage1_q": pl.Float64(),
    "stage1_pass": pl.Boolean(),
    "stop_stage": pl.Utf8(),
    "stop_reason": pl.Utf8(),
}

EXPERIMENT_CUMULATIVE_CI_COLUMNS: dict[str, pl.DataType] = {
    "unit_season": pl.Utf8(),
    "unit_gw": pl.Int64(),
    "cum_diff": pl.Float64(),
    "ci_lo": pl.Float64(),
    "ci_hi": pl.Float64(),
    "treatment_arm": pl.Utf8(),
    "metric": pl.Utf8(),
}

__all__ = [
    "EXPERIMENTS_CATALOG_COLUMNS",
    "EXPERIMENT_ARMS_COLUMNS",
    "EXPERIMENT_CUMULATIVE_CI_COLUMNS",
    "EXPERIMENT_STAGE1_COLUMNS",
    "ExperimentArmsSchema",
    "ExperimentCumulativeCiSchema",
    "ExperimentStage1Schema",
    "ExperimentsCatalogSchema",
]
