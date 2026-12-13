"""Pandera schema for two-stage screening arm results (toolkit §2.6)."""

from __future__ import annotations

import pandera.polars as pa
import polars as pl

from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.probability import probability_field

TWO_STAGE_SCREEN_COLUMNS: dict[str, pl.DataType] = {
    "arm": pl.Utf8(),
    "stop_stage": pl.Utf8(),
    "stop_reason": pl.Utf8(),
    "stage1_effect": pl.Float64(),
    "stage1_p": pl.Float64(),
    "stage1_q": pl.Float64(),
    "stage1_pass": pl.Boolean(),
    "stage2_selected": pl.Boolean(),
    "stage2_effect": pl.Float64(),
    "stage2_p": pl.Float64(),
    "schema_version": pl.Int64(),
}


class TwoStageScreenSchema(pa.DataFrameModel):
    """One row per arm from a two-stage screening batch.

    ``stop_stage`` is ``control``, ``stage1``, or ``stage2``. ``stop_reason``
    records why the arm left the funnel (``control``, ``baseline`` (a
    comparison-only arm: raw stage-1 effect / p kept, no q, never selected),
    ``stage1_fail``, ``stage1_guardrail``, ``stage1_insufficient_gws`` (too few
    paired GWs to test), ``stage2_cap``, ``stage2_complete``, or
    ``stage1_skipped`` (a decision-only proposal: stage 1 not run, every arm
    sent to stage 2, ``stage1_pass`` false)). Stage-1
    fields are the component/forecast margin test before BH-FDR; stage-2
    fields are filled only for arms that ran decision-level measures
    (``docs/proposals/model-improvement-toolkit.md`` §2.6).
    """

    arm: str
    stop_stage: str
    stop_reason: str
    stage1_effect: float = pa.Field(nullable=True)
    stage1_p: float = probability_field(nullable=True)
    stage1_q: float = probability_field(nullable=True)
    stage1_pass: bool
    stage2_selected: bool
    stage2_effect: float = pa.Field(nullable=True)
    stage2_p: float = probability_field(nullable=True)
    schema_version: int = pa.Field(ge=1)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["arm"]  # noqa: RUF012


__all__ = [
    "SCHEMA_VERSION",
    "TWO_STAGE_SCREEN_COLUMNS",
    "TwoStageScreenSchema",
]
