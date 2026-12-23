"""Long-horizon MILP heuristics for H≥6 transfer plans.

Only week 1 is executed. Later steps exist so free transfers bank and
chips schedule correctly; they may be approximate. This module holds the
policy knobs and pick-shifting helpers used to seed HiGHS from a prior
plan. Relax-and-fix and coarsening hook off ``LongHorizonPolicy``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fplt.optimise.chip_windows import ChipUseWindows
from fplt.scoring.chips import ChipName

# Auto-apply relax-and-fix / coarsening at this horizon and above (§4).
LONG_HORIZON_MIN = 6


class LongHorizonPolicy(BaseModel):
    """Optional MILP shrink knobs for long horizons.

    ``plan_squad`` applies enabled heuristics when
    ``horizon >= auto_min_horizon``. Warm starts are always available via
    ``warm_start=`` regardless of horizon.

    Far-step captain/vice/TC coarsening skips any step whose gameweek has a
    **forced** chip (``ChipUseWindows.forced``), so rule-based TC/FH landmarks
    stay feasible inside H≥6 look-aheads.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    auto_min_horizon: int = Field(
        default=LONG_HORIZON_MIN,
        ge=2,
        description="Minimum horizon before relax-and-fix / coarsening auto-apply.",
    )
    relax_and_fix: bool = Field(
        default=True,
        description=(
            "Keep the first ``binary_steps`` steps integer; relax later steps "
            "to continuous, solve, then fix week-1 and re-solve."
        ),
    )
    binary_steps: int = Field(
        default=2,
        ge=1,
        description="Leading steps that stay binary under relax-and-fix.",
    )
    coarsen_from_step: int | None = Field(
        default=3,
        description=(
            "Drop captain/vice detail from this step onward (0-indexed) when "
            "``should_auto_apply`` is true. None disables coarsening. Forced-chip "
            "gameweeks keep armbands even past this step."
        ),
    )

    @field_validator("coarsen_from_step")
    @classmethod
    def _coarsen_non_negative(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"coarsen_from_step must be >= 0, got {value}")
        return value

    def should_auto_apply(self, horizon: int) -> bool:
        """True when ``horizon`` is long enough for these heuristics."""
        return horizon >= self.auto_min_horizon

    def effective_coarsen_from(self, horizon: int) -> int | None:
        """Return the first coarsened step, or None when coarsening is off."""
        if self.coarsen_from_step is None or not self.should_auto_apply(horizon):
            return None
        if self.coarsen_from_step >= horizon:
            return None
        return self.coarsen_from_step


def coarsen_steps(
    horizon: int,
    coarsen_from_step: int | None,
    *,
    gameweeks: Sequence[int] | None = None,
    chip_windows: ChipUseWindows | None = None,
) -> frozenset[int]:
    """Return 0-indexed steps that drop captain/vice/TC under coarsening.

    Args:
        horizon: Plan length.
        coarsen_from_step: First step to coarsen, or None to disable.
        gameweeks: Target GW for each step (required to honour forced chips).
        chip_windows: Optional forced/allowed hooks; forced GWs keep armbands.

    Returns:
        Steps whose armband vars are pinned off and whose captain/TC
        objective is zeroed. Empty when coarsening is off.
    """
    if coarsen_from_step is None:
        return frozenset()
    forced_gws = _forced_gameweeks(chip_windows)
    skip: set[int] = set()
    if gameweeks is not None and forced_gws:
        for step, gameweek in enumerate(gameweeks):
            if step >= horizon:
                break
            if int(gameweek) in forced_gws:
                skip.add(step)
    return frozenset(
        step
        for step in range(horizon)
        if step >= coarsen_from_step and step not in skip
    )


def _forced_gameweeks(chip_windows: ChipUseWindows | None) -> frozenset[int]:
    """Union of forced and ``must_use`` chip gameweeks (empty without hooks).

    A ``must_use`` week may be where the MILP plays the chip, so it is kept
    out of coarsening like a forced week (TC needs a captain there).
    """
    if chip_windows is None:
        return frozenset()
    weeks: set[int] = set()
    forced: Mapping[ChipName, frozenset[int]] = chip_windows.forced
    for gws in (*forced.values(), *chip_windows.must_use.values()):
        weeks.update(int(gw) for gw in gws)
    return frozenset(weeks)


# Relax-and-fix + far-step coarsening (from step 3) on at H≥6.
DEFAULT_LONG_HORIZON_POLICY = LongHorizonPolicy()


def shift_horizon_picks(picks: pl.DataFrame, *, steps: int = 1) -> pl.DataFrame:
    """Drop the first ``steps`` horizon rows and renumber remaining steps from 0.

    Args:
        picks: Horizon picks (``step`` column required).
        steps: How many leading steps to discard (default 1 = last week → this).

    Returns:
        A copy with ``step' = step - steps`` for rows with ``step >= steps``.

    Raises:
        ValueError: ``steps`` is negative or ``step`` is missing.
    """
    if steps < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    if "step" not in picks.columns:
        raise ValueError("picks must include a step column")
    if steps == 0:
        return picks
    return picks.filter(pl.col("step") >= steps).with_columns(
        (pl.col("step") - steps).alias("step")
    )
