"""Pandera schema for the live plan's chip outlook (``fplt.optimise.chip_outlook``)."""

from __future__ import annotations

import pandera.polars as pa

CHIP_OUTLOOK_STATUSES = ["played", "forced", "allowed", "held", "beyond_horizon"]


class ChipOutlookSchema(pa.DataFrameModel):
    """One remaining chip in one remaining week of its window, at one deadline.

    Rows cover every week from the deadline to the window's ``stop_event``
    for each chip with a use left in that window (the scheduler's grid).
    """

    season: str
    as_of_gw: int = pa.Field(ge=1, le=38, description="Deadline being planned.")
    chip: str = pa.Field(isin=["bboost", "3xc", "freehit", "wildcard"])
    window: str = pa.Field(description="ChipRules window id of the chip's grant.")
    gw: int = pa.Field(ge=1, le=38, description="Week the chip could be played.")
    gain: float = pa.Field(
        nullable=True,
        description=(
            "deadline_chip_gain xPts on the owned squad from forecasts made at "
            "as_of_gw; null for a week with no forecast, or no squad. Wildcard: "
            "null unless measured (fplt plan --wildcard-value), then only in the "
            "as_of_gw week: measure_wildcard_value's forecast gain (plan with "
            "the Wildcard forced now minus plan with it forbidden) over "
            "gain_horizon weeks. Reported only; no decision reads it."
        ),
    )
    gain_horizon: int = pa.Field(
        nullable=True,
        ge=1,
        description=(
            "Weeks the Wildcard gain was measured over; null on every other "
            "row (one-week gains of BB / TC / FH, unmeasured Wildcard)."
        ),
    )
    is_landmark: bool = pa.Field(
        nullable=True,
        description=(
            "League double (BB / TC) or blank (FH) in deadline-visible "
            "fixtures; null for Wildcard."
        ),
    )
    in_horizon: bool = pa.Field(description="gw is a step of the solved plan.")
    forced: bool = pa.Field(description="ChipUseWindows forces the chip this week.")
    status: str = pa.Field(
        isin=CHIP_OUTLOOK_STATUSES,
        description=(
            "played: the solved plan plays it (forced or not); forced: forced "
            "but not played (beyond the horizon, or skipped); allowed / held: "
            "in-horizon week the windows allow or forbid; beyond_horizon: later "
            "week, not forced."
        ),
    )
    threshold: float = pa.Field(
        nullable=True,
        description="Hold-gate gain threshold for the week; null when no gate.",
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["season", "as_of_gw", "chip", "gw"]  # noqa: RUF012
