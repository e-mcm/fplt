"""Pandera schemas for experiment ``results/`` tables (Stage C §3.8)."""

from __future__ import annotations

import pandera.polars as pa


class ArmMetricsSchema(pa.DataFrameModel):
    """Arm × window × metric values under ``results/arm_metrics.parquet``."""

    arm: str
    window: str
    metric: str
    value: float
    se: float = pa.Field(nullable=True)
    n: int = pa.Field(ge=0)
    stage: str
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm", "window", "metric", "stage"]  # noqa: RUF012


class ArmMetricsByGwSchema(pa.DataFrameModel):
    """Per-gameweek stage-1 arm metrics under ``results/arm_metrics_by_gw.parquet``.

    One row per arm × deadline (``season``, ``gw``) × metric, defined exactly
    like the aggregate ``ArmMetricsSchema`` rows (same Measure adapters on one
    deadline). Stage 1 pairs these across arms to screen on a real series.
    """

    arm: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    metric: str
    value: float
    n: int = pa.Field(ge=0)
    stage: str
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm", "season", "gw", "metric", "stage"]  # noqa: RUF012


class PairedMetricsSchema(pa.DataFrameModel):
    """Treatment − control diffs under ``results/paired.parquet``."""

    treatment_arm: str
    control_arm: str
    window: str
    metric: str
    diff: float
    ci_lo: float = pa.Field(nullable=True)
    ci_hi: float = pa.Field(nullable=True)
    p: float = pa.Field(nullable=True)
    method: str = pa.Field(nullable=True)
    stage: str
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["treatment_arm", "control_arm", "window", "metric", "stage"]  # noqa: RUF012


class PerUnitDiffSchema(pa.DataFrameModel):
    """Per-gameweek (or per-player) diffs under ``results/per_unit.parquet``."""

    treatment_arm: str
    control_arm: str
    window: str
    metric: str
    unit_season: str
    unit_gw: int = pa.Field(ge=1, le=38)
    player_key: int = pa.Field(nullable=True)
    diff: float
    stage: str
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "treatment_arm",
            "control_arm",
            "window",
            "metric",
            "stage",
            "unit_season",
            "unit_gw",
            "player_key",
        ]
