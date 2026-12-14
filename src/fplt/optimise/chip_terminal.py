"""Terminal values of held chips for the opt-in ``valued`` chip arm.

The short-horizon MILP (``plan_squad``) gives a chip left unused at the end
of its horizon no value and discounts later weeks, so with flat forecasts it
plays any allowed chip at the first step. ``plan_squad`` already takes
``chip_terminal_values``; this module fills it from the points hold gate
(``fplt.optimise.chip_gate``): the value of one Bench Boost, Triple Captain
or Free Hit use held past the horizon's last gameweek is the gate's
optimal-stopping hold value over the rest of the chip's ``ChipRules`` window.
Wildcard gets no value (it stays on the scheduler's heuristic).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast

import polars as pl

from fplt.optimise.chip_gate import (
    GATED_CHIPS,
    LANDMARK_OF,
    ChipHoldGate,
    GatedChip,
    deadline_chip_gain,
    landmark_gameweeks,
)
from fplt.optimise.chip_scheduler import score_chip_opportunities
from fplt.optimise.free_hit_gain import FreeHitMarket
from fplt.optimise.state import ChipInventory
from fplt.schemas.plan import ExpectedPointsSchema
from fplt.scoring.chips import ChipGrant, ChipRules
from fplt.utils.frames import require_dataframe

__all__ = ["ChipTerminalValueError", "chip_terminal_values"]


class ChipTerminalValueError(ValueError):
    """The ``valued`` chip arm cannot value a held chip (no gate or forecasts)."""


def chip_terminal_values(
    hold_gate: ChipHoldGate | None,
    *,
    season: str,
    rules: ChipRules,
    inventory: ChipInventory,
    horizon: Sequence[int],
    fixtures: pl.DataFrame,
    forecasts: pl.DataFrame,
    candidates: pl.DataFrame,
    owned_player_keys: Sequence[int],
    free_hit_market: FreeHitMarket | None = None,
) -> dict[ChipGrant, float]:
    """Return ``plan_squad``'s ``chip_terminal_values`` for one deadline.

    For each BB / TC / FH grant with a use left whose window is open during
    the horizon, the value is ``hold_gate.threshold`` (``margin * V``) at the
    horizon's last gameweek: ``V`` is the expected gain of holding the chip
    past that week, so the first week it could then be played is the next
    one. It is 0 when the window ends inside the horizon, so a chip about to
    expire is still played on its best in-horizon week. Inputs match the
    ``gated`` scheduler's: deadline-visible landmarks, and under
    ``centre: squad`` the shift ``hold_gate.squad_shift`` of the squad's
    ``deadline_chip_gain`` over every forecast week left in the window. A
    draft deadline (no owned squad) has no gains to centre on and uses the
    fitted quantiles unshifted.

    Discounting: ``plan_squad`` (``_chip_terminal_costs``) weights the held
    value by the last step's objective weight ``w_end`` and a play at step
    ``t`` by ``weights[t]``, so a chip is played at step ``t`` only when
    ``weights[t] * gain_t > w_end * margin * V``. The held value is
    discounted like a play at the horizon's last week, no more, though it
    can only be played later; no further tunable is added.

    Known limitation: a gate fitted on the ``unconstrained`` Free Hit gain
    (budget and club cap ignored, ``chip_points_gain``) has a hold value
    above what a Free Hit gains in the MILP, so Free Hit tends to be held
    until its window is about to end. A gate fitted on ``feasible`` gains
    avoids that; either way the squad's gains use the gate's measure.

    Args:
        hold_gate: Points hold gate (``load_chip_hold_gate``).
        season: Fixture season label.
        rules: Chip rules the plan runs under.
        inventory: Chips left entering the deadline.
        horizon: Target gameweek of each plan step, in order.
        fixtures: Staged fixtures visible at the deadline (``FixturesSchema``).
        forecasts: ``ExpectedPointsSchema`` rows (``player_key``, ``gw``,
            ``xpts``) made at the deadline (``horizon[0]``).
        candidates: ``CandidateSchema`` rows; ``player_key`` → ``position``
            (the Free Hit pool, as the gate uses).
        owned_player_keys: Squad owned at the deadline (empty: a draft).
        free_hit_market: Needed when ``hold_gate.free_hit_gain`` is
            ``feasible`` and ``centre`` is ``squad``; unused otherwise.

    Returns:
        Grant → value (xPts, ``>= 0``); Wildcard, spent grants and windows
        that are finished or not yet open in the horizon are absent.

    Raises:
        ChipTerminalValueError: ``hold_gate`` is ``None``, or a horizon
            week has no forecasts while a grant needs a hold value.
        ChipGateConfigError: The gate has no quantiles for a grant's window.
        FreeHitMarketError: A ``feasible`` gate needs ``free_hit_market``
            data it lacks.
        FreeHitInfeasibleError: A ``feasible`` gate and no legal fifteen
            fits a week's budget (``deadline_chip_gain``).
        ValueError: ``horizon`` is empty, or an owned player lacks a
            position (``deadline_chip_gain``).
    """
    if hold_gate is None:
        raise ChipTerminalValueError(
            f"chip arm 'valued' needs a chip hold gate ({season})"
        )
    if not horizon:
        raise ValueError("chip terminal values need a non-empty horizon")
    first, last = horizon[0], max(horizon)
    windows = {window.id: window for window in rules.windows}
    cells = score_chip_opportunities(
        fixtures, season=season, rules=rules, as_of_gw=first, inventory=inventory
    )
    weeks: dict[ChipGrant, list[int]] = {}
    for cell in cells:
        if cell.chip in GATED_CHIPS and windows[cell.window].start_event <= last:
            weeks.setdefault(cell.grant, []).append(cell.gameweek)
    values = {grant: 0.0 for grant in weeks if windows[grant.window].stop_event <= last}
    held = [grant for grant in weeks if grant not in values]
    if not held:
        return values
    weekly = require_dataframe(ExpectedPointsSchema.validate(forecasts))
    xpts_by_gw: dict[int, dict[int, float]] = {}
    for key, gw, xpts in weekly.select("player_key", "gw", "xpts").iter_rows():
        xpts_by_gw.setdefault(int(gw), {})[int(key)] = float(xpts)
    missing = [gw for gw in horizon if gw not in xpts_by_gw]
    if missing:
        raise ChipTerminalValueError(
            f"chip terminal values {season} GW{first}: no forecasts for "
            f"GW{', GW'.join(map(str, missing))} of the horizon"
        )
    positions = {
        int(key): str(pos)
        for key, pos in candidates.select("player_key", "position").iter_rows()
    }
    owned = list(owned_player_keys)
    marks = landmark_gameweeks(fixtures, season=season)
    for grant in held:
        chip = cast(GatedChip, grant.name)
        shift = 0.0
        # Only ``centre: squad`` reads the gains (``squad_shift`` is 0 otherwise).
        if owned and hold_gate.centre == "squad":
            gains = [
                deadline_chip_gain(
                    chip,
                    week=xpts_by_gw[gw],
                    positions=positions,
                    owned=owned,
                    free_hit_gain=hold_gate.free_hit_gain,
                    market=free_hit_market,
                )
                for gw in weeks[grant]
                if gw in xpts_by_gw
            ]
            shift = hold_gate.squad_shift(chip, grant.window, gains)
        values[grant] = hold_gate.threshold(
            chip,
            grant.window,
            gameweek=last,
            stop=windows[grant.window].stop_event,
            visible_landmarks=marks[LANDMARK_OF[chip]],
            shift=shift,
        )
    return values
