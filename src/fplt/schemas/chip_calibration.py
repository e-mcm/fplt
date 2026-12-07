"""Pandera schema for the chip hold-gate calibration gain series."""

from __future__ import annotations

import pandera.polars as pa

_GATED = ["bboost", "3xc", "freehit"]


class ChipGainSchema(pa.DataFrameModel):
    """One gated chip's forecast gain at one deadline of a chips-off squad path.

    ``gain`` is the hold gate's own expected-points gain
    (``fplt.optimise.chip_gate.deadline_chip_gain``) for the fifteen owned
    entering the deadline, from forecasts made at that deadline for that
    week. ``window`` is the ``ChipRules`` window holding the chip's grant.
    ``is_landmark`` marks a league-level double (BB / TC) or blank (FH) in
    the fixtures visible at the deadline.
    """

    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    window: str
    chip: str = pa.Field(isin=_GATED)
    gain: float
    is_landmark: bool

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw", "chip"]  # noqa: RUF012
