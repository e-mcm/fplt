"""Pandera schemas for the standing model-health board (B7).

``fplt.automation.model_health`` builds three tables from the scored ledger
for one season window: the per-GW paired squared-error gap between the
production model and each challenger, a per-challenger summary with the
alert flag, and calibration slices (xPts decile / position) per model.
"""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

HEALTH_MEASURES: tuple[str, ...] = (
    "xpts",
    "p_played",
    "p_60",
    "p_goal",
    "p_cs",
    "p_haul",
)
HEALTH_SLICE_KINDS: tuple[str, ...] = ("all", "position", "xpts_decile")
HEALTH_ROLES: tuple[str, ...] = ("production", "challenger")


class ModelHealthGapSchema(pa.DataFrameModel):
    """Paired squared-error gap for one challenger in one target gameweek.

    Rows pair production and challenger predictions on the same player and
    fixture. ``gap`` is production MSE minus challenger MSE, so a positive gap
    means production was worse. ``gap_se`` is the within-GW standard error of
    the row-level differences (null with one row). The ``cum_*`` columns are
    season-to-date over the per-GW gaps up to and including this GW: mean,
    standard error across GWs (null before two GWs), and ``cum_z`` = mean ÷
    SE (null when SE is null or 0). ``beyond`` is ``cum_z > k``.
    """

    production_model_id: str
    challenger_model_id: str
    target_season: str
    target_gw: int = pa.Field(ge=1, le=38)
    n_rows: int = pa.Field(ge=1)
    production_mse: float = pa.Field(ge=0)
    challenger_mse: float = pa.Field(ge=0)
    gap: float
    gap_se: float = pa.Field(ge=0, nullable=True)
    cum_n_gws: int = pa.Field(ge=1)
    cum_gap_mean: float
    cum_gap_se: float = pa.Field(ge=0, nullable=True)
    cum_z: float = pa.Field(nullable=True)
    beyond: bool

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "production_model_id",
            "challenger_model_id",
            "target_season",
            "target_gw",
        ]


class ModelHealthSummarySchema(pa.DataFrameModel):
    """Season-window summary of the paired gap for one challenger.

    ``n_worse`` counts GWs with a positive gap (production worse).
    ``streak`` is the number of consecutive ``beyond`` GWs ending at
    ``last_gw``; ``alert`` is ``streak >= m``. ``streak_start_gw`` is the
    first GW of that streak (null when ``streak`` is 0); it identifies one
    alert episode so a notifier can alert once per episode.
    """

    production_model_id: str
    challenger_model_id: str
    target_season: str
    first_gw: int = pa.Field(ge=1, le=38)
    last_gw: int = pa.Field(ge=1, le=38)
    n_gws: int = pa.Field(ge=1)
    n_rows: int = pa.Field(ge=1)
    mean_gap: float
    se_gap: float = pa.Field(ge=0, nullable=True)
    n_worse: int = pa.Field(ge=0)
    streak: int = pa.Field(ge=0)
    streak_start_gw: int = pa.Field(ge=1, le=38, nullable=True)
    k: float = pa.Field(gt=0)
    m: int = pa.Field(ge=1)
    alert: bool

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "production_model_id",
            "challenger_model_id",
            "target_season",
        ]


class ModelHealthCalibrationSchema(pa.DataFrameModel):
    """Predicted mean vs realised mean for one model, slice and measure.

    ``measure`` is a ledger prediction column; its realised counterpart is
    ``actual_pts`` for ``xpts``, minutes > 0 / ≥ 60 for ``p_played`` /
    ``p_60``, goals ≥ 1, clean sheet ≥ 1, and points ≥ 10 for ``p_haul``.
    ``gap`` is realised minus predicted (positive = under-predicted).
    Decile slices rank ``xpts`` over the model's scored rows in the window
    (1 = lowest).
    """

    model_id: str
    role: str = pa.Field(isin=list(HEALTH_ROLES))
    target_season: str
    measure: str = pa.Field(isin=list(HEALTH_MEASURES))
    slice_kind: str = pa.Field(isin=list(HEALTH_SLICE_KINDS))
    slice_value: str
    n: int = pa.Field(ge=1)
    predicted_mean: float
    realised_mean: float
    gap: float

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = [  # noqa: RUF012
            "model_id",
            "target_season",
            "measure",
            "slice_kind",
            "slice_value",
        ]


MODEL_HEALTH_GAP_COLUMNS: dict[str, pl.DataType] = {
    "production_model_id": pl.Utf8(),
    "challenger_model_id": pl.Utf8(),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "n_rows": pl.Int64(),
    "production_mse": pl.Float64(),
    "challenger_mse": pl.Float64(),
    "gap": pl.Float64(),
    "gap_se": pl.Float64(),
    "cum_n_gws": pl.Int64(),
    "cum_gap_mean": pl.Float64(),
    "cum_gap_se": pl.Float64(),
    "cum_z": pl.Float64(),
    "beyond": pl.Boolean(),
}

MODEL_HEALTH_SUMMARY_COLUMNS: dict[str, pl.DataType] = {
    "production_model_id": pl.Utf8(),
    "challenger_model_id": pl.Utf8(),
    "target_season": pl.Utf8(),
    "first_gw": pl.Int64(),
    "last_gw": pl.Int64(),
    "n_gws": pl.Int64(),
    "n_rows": pl.Int64(),
    "mean_gap": pl.Float64(),
    "se_gap": pl.Float64(),
    "n_worse": pl.Int64(),
    "streak": pl.Int64(),
    "streak_start_gw": pl.Int64(),
    "k": pl.Float64(),
    "m": pl.Int64(),
    "alert": pl.Boolean(),
}

MODEL_HEALTH_CALIBRATION_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.Utf8(),
    "role": pl.Utf8(),
    "target_season": pl.Utf8(),
    "measure": pl.Utf8(),
    "slice_kind": pl.Utf8(),
    "slice_value": pl.Utf8(),
    "n": pl.Int64(),
    "predicted_mean": pl.Float64(),
    "realised_mean": pl.Float64(),
    "gap": pl.Float64(),
}
