"""Pandera schema for the Wildcard hold-value calibration gain series."""

from __future__ import annotations

import pandera.polars as pa


class WildcardGainSchema(pa.DataFrameModel):
    """The Wildcard's forecast gain at one deadline of a chips-off squad path.

    ``gain`` is ``measure_wildcard_value``'s gain
    (``fplt.optimise.wildcard_value``): decayed expected points of the best
    plan with the Wildcard played at the deadline minus the best plan with
    it forbidden, over ``horizon`` steps, for the squad entering the
    deadline and the forecasts made at it. It can be slightly negative (a
    Wildcard resets banked free transfers). ``window`` is the ``ChipRules``
    window holding the Wildcard grant.
    """

    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    window: str
    horizon: int = pa.Field(ge=1, le=38)
    gain: float

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw"]  # noqa: RUF012
