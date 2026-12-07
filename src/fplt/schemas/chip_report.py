"""Pandera schemas for the ``fplt chip-report`` tables (``fplt.optimise.chip_report``).

All three tables describe one base model's chip arms in one season, read from
the decision ledger. ``arm`` is ``off`` for the bare model id and ``<arm>``
for ``<model_id>::chip_<arm>`` (``parse_chip_arm_model_id``).
"""

from __future__ import annotations

import pandera.polars as pa

from fplt.schemas.attainable import ChipTimingSchema


class ChipArmGwSchema(pa.DataFrameModel):
    """Per arm × gameweek realised net points against the control arm."""

    model_id: str = pa.Field(description="Decision-ledger model id of the arm.")
    base_model_id: str
    season: str
    arm: str
    gw: int = pa.Field(ge=1, le=38)
    net_points: int = pa.Field(description="Realised points after the hit.")
    control_points: int = pa.Field(description="Control arm net points this GW.")
    diff_vs_control: int = pa.Field(description="net_points - control_points.")
    cum_diff: int = pa.Field(description="Running sum of diff_vs_control by gw.")
    hit: float = pa.Field(ge=0)
    chip: str = pa.Field(nullable=True, description="Chip played; null if none.")

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw"]  # noqa: RUF012


class ChipArmSummarySchema(pa.DataFrameModel):
    """Per arm season points against the control arm."""

    model_id: str
    base_model_id: str
    season: str
    arm: str
    total_points: int
    diff_vs_control: int
    gameweeks: int = pa.Field(ge=1)
    chips: str = pa.Field(
        description="Chips played as 'GW<n> <chip>' joined by ', '; '' if none."
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season"]  # noqa: RUF012


class ChipArmTimingSchema(ChipTimingSchema):
    """``ChipTimingSchema`` rows with the chip ``arm`` the model id encodes.

    Inherits ``ChipTimingSchema.Config`` (strict, grain model × season × chip
    × window; ``arm`` is a function of ``model_id``).
    """

    arm: str
