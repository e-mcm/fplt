"""Forecast value of playing the Wildcard this deadline, in expected points.

Bench Boost, Triple Captain and Free Hit have a one-week gain
(``deadline_chip_gain``). A Wildcard's gain is spread over the weeks after
the rebuild, so it is measured with two ``plan_squad`` solves from the same
deadline forecasts, squad, decay and settings:

    gain = points(Wildcard forced at step 0) - points(Wildcard forbidden)

Other chips are forbidden in both solves, so the difference is the
Wildcard's alone. Both use ``GameweekPlan.points``: decayed expected points
of the XI and captain minus (undecayed) hit costs, with no chip terminal
value.

What the number is NOT:

* It is a **forecast** gain and overstates the realised one: a free rebuild
  picks the highest forecasts, and some of those are forecast errors.
* It is not calibrated on past seasons.
* It does not value a Wildcard played to set up another chip (other chips
  are forbidden in both solves).
* No scheduler, hold gate or optimiser decision reads it; it is reported
  only (``fplt plan --wildcard-value``).

It can be slightly negative over more than one week: the planner resets the
next free-transfer count to 1 after a Wildcard, so a plan that would have
banked a transfer loses it. Over a one-week horizon it is ``>= 0`` up to the
MILP's vice-captain tie-break and ``mip_rel_gap``. At horizons where
``LongHorizonPolicy`` relax-and-fix applies, both solves relax the same far
steps, so their ``points`` there are approximate in the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from fplt.optimise.chip_windows import ChipUseWindows, window_uses_left
from fplt.optimise.highs_options import HighsSolveOptions
from fplt.optimise.long_horizon import LongHorizonPolicy
from fplt.optimise.objective_levers import PlannerObjectiveName
from fplt.optimise.plan import GameweekPlan, plan_squad
from fplt.optimise.state import SquadState
from fplt.scoring.chips import ChipName, ChipRules

__all__ = [
    "DEFAULT_WILDCARD_VALUE_HORIZON",
    "WildcardHorizonError",
    "WildcardUnavailableError",
    "WildcardValue",
    "measure_wildcard_value",
    "require_wildcard_playable",
    "wildcard_value_horizon",
]

# Longest look-ahead the Wildcard is measured over by default (cap on the
# forecast range at the deadline). Longer than the live plan's
# ``DEFAULT_PLAN_HORIZON`` because a rebuild pays back over many weeks; 8
# matches the longest horizon the chip boards run (``LongHorizonPolicy``
# relax-and-fix keeps it solvable). Not tuned: change it here, not inline.
DEFAULT_WILDCARD_VALUE_HORIZON = 8

_OTHER_CHIPS: tuple[ChipName, ...] = ("freehit", "bboost", "3xc")
_log = logging.getLogger(__name__)


class WildcardUnavailableError(ValueError):
    """The Wildcard cannot be played at this deadline, so it has no value."""


class WildcardHorizonError(ValueError):
    """The forecasts do not cover the requested measurement horizon."""


@dataclass(frozen=True)
class WildcardValue:
    """Measured Wildcard gain at one deadline.

    ``gain`` is ``objective_wildcard - objective_no_wildcard``. Objectives
    are ``GameweekPlan.points``. ``status_*`` is the HiGHS model status name
    and ``gap_*`` its relative MIP gap (on the MILP objective) for each solve.
    """

    gameweek: int
    horizon: int
    gain: float
    objective_wildcard: float
    objective_no_wildcard: float
    status_wildcard: str | None
    status_no_wildcard: str | None
    gap_wildcard: float | None
    gap_no_wildcard: float | None


def require_wildcard_playable(
    rules: ChipRules, state: SquadState, gameweek: int
) -> None:
    """Raise unless the Wildcard can be played at ``gameweek``.

    Args:
        rules: Chip rules of the plan.
        state: Squad entering the deadline (owned players and chips).
        gameweek: Deadline being planned.

    Raises:
        WildcardUnavailableError: The squad is an initial draft, no window
            granting a Wildcard contains ``gameweek``, or no use is left in it.
    """
    if not state.owned:
        raise WildcardUnavailableError(
            f"GW{gameweek}: the squad is an initial draft; no Wildcard to value"
        )
    granting = {grant.window for grant in rules.grants if grant.name == "wildcard"}
    windows = [
        window
        for window in rules.windows
        if window.id in granting and window.start_event <= gameweek <= window.stop_event
    ]
    if not windows:
        raise WildcardUnavailableError(f"GW{gameweek} is outside every Wildcard window")
    if not any(
        window_uses_left(rules, state.chips, "wildcard", window) > 0
        for window in windows
    ):
        ids = ", ".join(window.id for window in windows)
        raise WildcardUnavailableError(
            f"GW{gameweek}: no Wildcard left in window {ids}"
        )


def wildcard_value_horizon(
    points: pl.DataFrame,
    gameweeks: Sequence[int],
    *,
    horizon: int | None = None,
    blank: frozenset[int] = frozenset(),
) -> int:
    """Return the measurement horizon the forecasts support.

    Args:
        points: ``HorizonPointsSchema`` rows indexed by step of ``gameweeks``.
        gameweeks: Target gameweek of each step from the deadline, already
            capped at the season's end (``horizon_gameweeks``).
        horizon: Requested horizon. ``None`` takes the forecast range: the
            leading steps with forecasts (or a blank week), capped at
            ``DEFAULT_WILDCARD_VALUE_HORIZON`` and ``len(gameweeks)``.
        blank: Gameweeks with no fixtures, which have no forecasts by
            construction and count as covered.

    Returns:
        Number of steps to measure over.

    Raises:
        WildcardHorizonError: No step is covered, or ``horizon`` is below 1
            or reaches past the covered steps (never silently truncated).
    """
    present = {int(step) for step in points["step"].unique().to_list()}
    covered = 0
    for step, gameweek in enumerate(gameweeks):
        if step not in present and gameweek not in blank:
            break
        covered += 1
    if horizon is None:
        if covered == 0:
            raise WildcardHorizonError(
                f"no forecasts for GW{gameweeks[0] if gameweeks else '?'}: "
                "cannot measure the Wildcard"
            )
        return min(DEFAULT_WILDCARD_VALUE_HORIZON, covered)
    if horizon < 1 or horizon > covered:
        raise WildcardHorizonError(
            f"Wildcard horizon {horizon} needs forecasts for "
            f"{list(gameweeks[:horizon])}; they cover {covered} week(s)"
        )
    return horizon


def measure_wildcard_value(
    players: pl.DataFrame,
    points: pl.DataFrame,
    state: SquadState,
    *,
    season: str,
    gameweeks: Sequence[int],
    horizon: int | None = None,
    blank: frozenset[int] = frozenset(),
    chip_rules_season: str | None = None,
    price_forecast: pl.DataFrame | None = None,
    step_weights: Sequence[float] | None = None,
    highs_options: HighsSolveOptions | None = None,
    long_horizon_policy: LongHorizonPolicy | None = None,
    shrinkage: float = 0.0,
    objective: PlannerObjectiveName = "mean",
    risk_lambda: float = 0.0,
) -> WildcardValue:
    """Measure the forecast gain of playing the Wildcard at ``gameweeks[0]``.

    Solves ``plan_squad`` twice with identical inputs except the chip
    windows: Wildcard forced at step 0, then Wildcard forbidden at every
    step; Free Hit, Bench Boost and Triple Captain are forbidden in both.
    Lineup re-optimisation is off: it changes picks, never ``points``.
    Read the module docstring for what the number is not.

    Args:
        players: ``CandidateSchema`` rows.
        points: ``HorizonPointsSchema`` rows (optional ``xpts_sd``) indexed by
            step of ``gameweeks``.
        state: Squad entering the deadline.
        season: Season planned.
        gameweeks: Target gameweek per step from the deadline (at least the
            measurement horizon; ``horizon_gameweeks(deadline, cap)``).
        horizon: Steps to measure over; ``None`` uses
            ``wildcard_value_horizon``'s default.
        blank: Gameweeks with no fixtures (count as covered).
        chip_rules_season: Chip-rules year; defaults to ``season``.
        price_forecast: Optional ``PriceForecastSchema`` (steps past the
            horizon are dropped).
        step_weights: Optional per-step weights, at least ``horizon`` long.
        highs_options: HiGHS knobs for both solves.
        long_horizon_policy: Long-horizon MILP policy for both solves.
        shrinkage: ``PlannerSpec.shrinkage`` for both solves.
        objective: ``PlannerSpec.objective`` for both solves.
        risk_lambda: ``PlannerSpec.risk_lambda`` for both solves.

    Returns:
        The gain, both objectives, the horizon and each solve's status / gap.

    Raises:
        WildcardUnavailableError: The Wildcard cannot be played this deadline.
        WildcardHorizonError: Forecasts or ``step_weights`` do not cover the
            horizon.
        ValueError: A solve fails, or the forced solve does not play it.
    """
    if not gameweeks:
        raise WildcardHorizonError("no gameweeks to measure the Wildcard over")
    deadline = int(gameweeks[0])
    rules = ChipRules.for_season(chip_rules_season or season)
    require_wildcard_playable(rules, state, deadline)
    steps = wildcard_value_horizon(points, gameweeks, horizon=horizon, blank=blank)
    if step_weights is not None and len(step_weights) < steps:
        raise WildcardHorizonError(
            f"step_weights cover {len(step_weights)} step(s); the Wildcard "
            f"horizon is {steps}"
        )
    window = [int(gw) for gw in gameweeks[:steps]]
    none: dict[ChipName, frozenset[int]] = {chip: frozenset() for chip in _OTHER_CHIPS}
    forced = ChipUseWindows(
        allowed={**none, "wildcard": frozenset({deadline})},
        forced={"wildcard": frozenset({deadline})},
    )
    forbidden = ChipUseWindows(allowed={**none, "wildcard": frozenset()})

    def solve(windows: ChipUseWindows) -> GameweekPlan:
        return plan_squad(
            players,
            points.filter(pl.col("step") < steps),
            state,
            initial=False,
            horizon=steps,
            season=season,
            gameweeks=window,
            chip_windows=windows,
            chip_rules_season=chip_rules_season,
            highs_options=highs_options,
            long_horizon_policy=long_horizon_policy,
            lineup_reopt=False,
            price_forecast=None
            if price_forecast is None
            else price_forecast.filter(pl.col("step") < steps),
            step_weights=None if step_weights is None else step_weights[:steps],
            shrinkage=shrinkage,
            objective=objective,
            risk_lambda=risk_lambda,
        )

    played = solve(forced)
    if played.chips[:1] != ("wildcard",):
        raise ValueError(
            f"GW{deadline}: the forced Wildcard solve did not play it "
            f"(chips {played.chips})"
        )
    held = solve(forbidden)
    value = WildcardValue(
        gameweek=deadline,
        horizon=steps,
        gain=played.points - held.points,
        objective_wildcard=played.points,
        objective_no_wildcard=held.points,
        status_wildcard=played.mip_status,
        status_no_wildcard=held.mip_status,
        gap_wildcard=played.mip_gap,
        gap_no_wildcard=held.mip_gap,
    )
    _log.info(
        "wildcard value gw=%s horizon=%s gain=%.2f with=%.2f without=%.2f "
        "status=%s/%s gap=%s/%s (forecast gain, not calibrated, not used "
        "by any decision)",
        value.gameweek,
        value.horizon,
        value.gain,
        value.objective_wildcard,
        value.objective_no_wildcard,
        value.status_wildcard,
        value.status_no_wildcard,
        value.gap_wildcard,
        value.gap_no_wildcard,
    )
    return value
