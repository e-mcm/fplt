"""Chip outlook for one plan deadline: forecast gain per week and why.

The live plan plays or holds each chip through ``ChipUseWindows`` and the
short-horizon MILP, and neither shows its working. This module lays it out
for the plan report: for every chip with a use left in its ``ChipRules``
window, one row per remaining week of that window with the hold gate's
expected-points gain (``deadline_chip_gain``, so the numbers match what the
gate and its calibration compare), the landmark flag, and the week's status
under the windows the plan used. It only reads; the solved plan is unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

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
from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.state import ChipInventory
from fplt.schemas.chip_outlook import ChipOutlookSchema
from fplt.schemas.plan import ExpectedPointsSchema
from fplt.scoring.chips import ChipName, ChipRules
from fplt.utils.frames import require_dataframe

__all__ = ["build_chip_outlook"]

_GATED: dict[str, GatedChip] = {chip: chip for chip in GATED_CHIPS}
_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.String(),
    "as_of_gw": pl.Int64(),
    "chip": pl.String(),
    "window": pl.String(),
    "gw": pl.Int64(),
    "gain": pl.Float64(),
    "is_landmark": pl.Boolean(),
    "in_horizon": pl.Boolean(),
    "forced": pl.Boolean(),
    "status": pl.String(),
    "threshold": pl.Float64(),
}


def _status(
    chip: ChipName,
    gw: int,
    *,
    played: Mapping[int, str | None],
    windows: ChipUseWindows,
) -> str:
    """Return the ``ChipOutlookSchema.status`` of ``chip`` in week ``gw``."""
    if gw in played and played[gw] == chip:
        return "played"
    if gw in windows.forced.get(chip, frozenset()):
        return "forced"
    if gw not in played:
        return "beyond_horizon"
    allowed = windows.allowed.get(chip)
    if gw not in windows.no_chip and (allowed is None or gw in allowed):
        return "allowed"
    return "held"


def build_chip_outlook(
    *,
    season: str,
    as_of_gw: int,
    rules: ChipRules,
    inventory: ChipInventory,
    forecasts: pl.DataFrame,
    candidates: pl.DataFrame,
    owned_player_keys: Sequence[int],
    fixtures: pl.DataFrame,
    windows: ChipUseWindows,
    horizon: Sequence[int],
    plan_chips: Sequence[str | None],
    hold_gate: ChipHoldGate | None = None,
) -> pl.DataFrame:
    """Build the chip outlook for one deadline.

    Args:
        season: Season planned.
        as_of_gw: Deadline planned.
        rules: Chip rules of the plan.
        inventory: Chips left entering the deadline (before the plan).
        forecasts: ``ExpectedPointsSchema`` rows (``player_key``, ``gw``,
            ``xpts``; fixtures summed) made at ``as_of_gw`` only.
        candidates: ``CandidateSchema`` rows; ``position`` per player key
            (the Free Hit pool, as the gate uses).
        owned_player_keys: Squad owned at the deadline; empty (a draft)
            leaves every gain null.
        fixtures: Staged fixtures visible at the deadline (``FixturesSchema``).
        windows: ``ChipUseWindows`` the plan was solved under.
        horizon: Target gameweek of each plan step.
        plan_chips: Chip the solved plan plays at each step (``None`` if none).
        hold_gate: Points hold gate the windows were built with, if any; its
            threshold fills ``threshold`` for in-horizon BB / TC / FH weeks.

    Returns:
        ``ChipOutlookSchema`` rows sorted by chip, window and gameweek.

    Raises:
        ValueError: ``plan_chips`` and ``horizon`` differ in length, or an
            owned player lacks a position (``deadline_chip_gain``).
        pandera.errors.SchemaError: ``forecasts`` repeats a player × week.
    """
    if len(plan_chips) != len(horizon):
        raise ValueError(
            f"chip outlook GW{as_of_gw}: {len(plan_chips)} plan chips for "
            f"{len(horizon)} horizon weeks"
        )
    weekly = require_dataframe(ExpectedPointsSchema.validate(forecasts))
    xpts_by_gw: dict[int, dict[int, float]] = {}
    for key, gw, xpts in weekly.select("player_key", "gw", "xpts").iter_rows():
        xpts_by_gw.setdefault(int(gw), {})[int(key)] = float(xpts)
    positions = {
        int(key): str(pos)
        for key, pos in candidates.select("player_key", "position").iter_rows()
    }
    owned = list(owned_player_keys)
    played = dict(zip(horizon, plan_chips, strict=True))
    marks = landmark_gameweeks(fixtures, season=season)
    stops = {window.id: window.stop_event for window in rules.windows}
    grid = score_chip_opportunities(
        fixtures, season=season, rules=rules, as_of_gw=as_of_gw, inventory=inventory
    )
    rows: list[dict[str, Any]] = []
    for cell in grid:
        gated = _GATED.get(cell.chip)
        week = xpts_by_gw.get(cell.gameweek)
        gain = threshold = None
        if gated is not None and owned and week:
            gain = deadline_chip_gain(
                gated, week=week, positions=positions, owned=owned
            )
        if (
            gated is not None
            and hold_gate is not None
            and owned
            and cell.gameweek in played
        ):
            threshold = hold_gate.threshold(
                gated,
                cell.window,
                gameweek=cell.gameweek,
                stop=stops[cell.window],
                visible_landmarks=marks[LANDMARK_OF[gated]],
            )
        rows.append(
            {
                "season": season,
                "as_of_gw": as_of_gw,
                "chip": cell.chip,
                "window": cell.window,
                "gw": cell.gameweek,
                "gain": gain,
                "is_landmark": None
                if gated is None
                else cell.gameweek in marks[LANDMARK_OF[gated]],
                "in_horizon": cell.gameweek in played,
                "forced": cell.gameweek in windows.forced.get(cell.chip, ()),
                "status": _status(
                    cell.chip, cell.gameweek, played=played, windows=windows
                ),
                "threshold": threshold,
            }
        )
    frame = pl.DataFrame(rows, schema=_COLUMNS)
    return require_dataframe(ChipOutlookSchema.validate(frame))
