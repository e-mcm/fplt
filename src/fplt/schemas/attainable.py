"""Pandera schemas for attainable-share, component-regret and chip-timing tables."""

from __future__ import annotations

import pandera.polars as pa


class ComponentRegretSchema(pa.DataFrameModel):
    """Per model × season × gameweek regret against hindsight components."""

    model_id: str
    season: str
    gw: int = pa.Field(ge=1, le=38)
    realised_points: int
    captaincy_regret: int = pa.Field(ge=0)
    xi_bench_regret: int = pa.Field(ge=0)
    transfer_regret: int = pa.Field(ge=0)
    chip_timing_regret: int = pa.Field(
        nullable=True,
        ge=0,
        description="Bench Boost / Triple Captain grant regret charged on the "
        "week the chip was played, or the window's last ledger week if it "
        "expired unplayed; 0 on every other week. Null when the policy played "
        "no chip that season, or on a chip week whose window the frame does "
        "not span (see chip_grant_regret).",
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "gw"]  # noqa: RUF012


class AttainableShareSchema(pa.DataFrameModel):
    """Season totals with share of constrained-hindsight attainable points."""

    model_id: str
    season: str
    total_points: int
    attainable_points: int = pa.Field(ge=0)
    share_of_attainable: float = pa.Field(ge=0)
    gameweeks: int = pa.Field(ge=0)
    captaincy_regret: int = pa.Field(ge=0)
    xi_bench_regret: int = pa.Field(ge=0)
    transfer_regret: int = pa.Field(ge=0)
    chip_timing_regret: int = pa.Field(nullable=True, ge=0)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season"]  # noqa: RUF012


class ChipTimingSchema(pa.DataFrameModel):
    """Season chip timing: one row per model × season × chip × chip window.

    Gains are realised points (the ``score_gameweek`` units) that Bench Boost
    or Triple Captain adds on the policy's own fifteen in a gameweek, against
    no scoring chip. Built by ``fplt.optimise.chip_timing.chip_timing``.
    """

    model_id: str
    season: str
    chip: str = pa.Field(isin=["bboost", "3xc"])
    window: str = pa.Field(description="ChipRules window id.")
    played_gw: int = pa.Field(nullable=True, ge=1, le=38)
    gain_at_played: int = pa.Field(nullable=True)
    best_gw: int = pa.Field(ge=1, le=38, description="Earliest best week on ties.")
    best_gain: int
    median_gain: float = pa.Field(description="Median gain over eligible weeks.")
    n_weeks: int = pa.Field(ge=1, description="Eligible weeks in the window.")
    regret_vs_best: int = pa.Field(nullable=True, ge=0)
    vs_median: float = pa.Field(nullable=True)

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "chip", "window"]  # noqa: RUF012


class ChipGrantRegretSchema(pa.DataFrameModel):
    """Chip-timing regret per grant: one row per model × season × chip × window.

    Only Bench Boost / Triple Captain grants whose ``ChipRules`` window the
    ledger spans (first ledger week ≤ window start, last ≥ window stop) get a
    row: only then is the grant known to be held for the whole window. Gains
    and ``best_*`` come from ``chip_timing``. Built by
    ``fplt.optimise.chip_timing.chip_grant_regret``.
    """

    model_id: str
    season: str
    chip: str = pa.Field(isin=["bboost", "3xc"])
    window: str = pa.Field(description="ChipRules window id.")
    played_gw: int = pa.Field(nullable=True, ge=1, le=38)
    gain_at_played: int = pa.Field(nullable=True)
    best_gw: int = pa.Field(ge=1, le=38, description="Earliest best week on ties.")
    best_gain: int
    charged_gw: int = pa.Field(
        ge=1,
        le=38,
        description="Week the regret is charged to: the played week, or the "
        "window's last ledger week when the chip expired unplayed.",
    )
    regret: int = pa.Field(
        ge=0,
        description="max(0, best_gain - gain_at_played), with gain 0 if unplayed.",
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "chip", "window"]  # noqa: RUF012


class ChipCaptureSchema(pa.DataFrameModel):
    """Per-chip capture ratio: one row per model × season × chip × window.

    ``capture = gain_at_played / best_gain`` compares chip policies with less
    noise than season points. Gains come from ``chip_timing``; ``held`` from
    ``spanned_windows``. Built by ``fplt.optimise.chip_timing.chip_capture``.
    """

    model_id: str
    season: str
    chip: str = pa.Field(isin=["bboost", "3xc"])
    window: str = pa.Field(description="ChipRules window id.")
    held: bool = pa.Field(
        description="Ledger spans the window, so the grant was held for all of it."
    )
    played_gw: int = pa.Field(nullable=True, ge=1, le=38)
    gain_at_played: int = pa.Field(nullable=True)
    best_gw: int = pa.Field(ge=1, le=38, description="Earliest best week on ties.")
    best_gain: int
    capture: float = pa.Field(
        nullable=True,
        description="gain_at_played / best_gain (at most 1; negative if the "
        "played week lost points); 0 if it expired unplayed; null when not held "
        "or best_gain <= 0.",
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "chip", "window"]  # noqa: RUF012


class FreeHitCaptureSchema(pa.DataFrameModel):
    """Free Hit capture ratio: one row per model × season × Free Hit window.

    Built by ``fplt.optimise.free_hit_capture.free_hit_capture``. The week
    gain is the realised score of the best legal fifteen by the deadline
    forecasts (budget = list-price value of the permanent fifteen) minus the
    permanent fifteen's realised score, so played and best weeks compare like
    with like. Columns match ``ChipCaptureSchema`` plus
    ``actual_gain_at_played``.
    """

    model_id: str
    season: str
    chip: str = pa.Field(isin=["freehit"])
    window: str = pa.Field(description="ChipRules window id.")
    held: bool = pa.Field(
        description="Ledger spans the window, so the grant was held for all of it."
    )
    played_gw: int = pa.Field(nullable=True, ge=1, le=38)
    gain_at_played: int = pa.Field(
        nullable=True, description="Counterfactual Free Hit gain in the played week."
    )
    best_gw: int = pa.Field(ge=1, le=38, description="Earliest best week on ties.")
    best_gain: int = pa.Field(description="Best counterfactual gain in the window.")
    capture: float = pa.Field(
        nullable=True,
        description="gain_at_played / best_gain; 0 if it expired unplayed; null "
        "when not held or best_gain <= 0.",
    )
    actual_gain_at_played: int = pa.Field(
        nullable=True,
        description="Realised score of the Free Hit squad the policy fielded "
        "minus the permanent fifteen's score that week; null when not played.",
    )

    class Config(pa.DataFrameModel.Config):
        strict = True
        coerce = True
        unique = ["model_id", "season", "chip", "window"]  # noqa: RUF012
