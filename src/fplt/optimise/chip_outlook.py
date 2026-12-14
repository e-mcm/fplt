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

import logging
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
from fplt.optimise.free_hit_gain import FreeHitGainMeasure, FreeHitMarket
from fplt.optimise.state import ChipInventory
from fplt.optimise.wildcard_value import WildcardValue
from fplt.schemas.chip_outlook import ChipOutlookSchema
from fplt.schemas.plan import ExpectedPointsSchema
from fplt.scoring.chips import ChipName, ChipRules
from fplt.utils.frames import require_dataframe

__all__ = [
    "build_chip_outlook",
    "chip_outlook_reasons",
    "format_chip_outlook",
    "log_chip_outlook",
]

CHIP_LABELS: dict[str, str] = {
    "bboost": "Bench Boost",
    "3xc": "Triple Captain",
    "freehit": "Free Hit",
    "wildcard": "Wildcard",
}
_GATED: dict[str, GatedChip] = {chip: chip for chip in GATED_CHIPS}
_ALLOWED = ("played", "forced", "allowed")
_COLUMNS: dict[str, pl.DataType] = {
    "season": pl.String(),
    "as_of_gw": pl.Int64(),
    "chip": pl.String(),
    "window": pl.String(),
    "gw": pl.Int64(),
    "gain": pl.Float64(),
    "gain_horizon": pl.Int64(),
    "is_landmark": pl.Boolean(),
    "in_horizon": pl.Boolean(),
    "forced": pl.Boolean(),
    "status": pl.String(),
    "threshold": pl.Float64(),
}
logger = logging.getLogger(__name__)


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
    wildcard: WildcardValue | None = None,
    free_hit_gain: FreeHitGainMeasure | None = None,
    free_hit_market: FreeHitMarket | None = None,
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
        wildcard: Optional ``measure_wildcard_value`` result for this
            deadline. It fills ``gain`` / ``gain_horizon`` of the Wildcard row
            for ``as_of_gw`` only; every other Wildcard gain stays null.
        free_hit_gain: Free Hit gain measure. ``None``: ``hold_gate``'s
            (``unconstrained`` without a gate). Pass the plan's gate measure
            when the gate is not passed (the ``valued`` arm), so the gains
            are the ones its hold values were fitted on.
        free_hit_market: Needed for a ``feasible`` Free Hit gain.

    Returns:
        ``ChipOutlookSchema`` rows sorted by chip, window and gameweek.

    Raises:
        ValueError: ``plan_chips`` and ``horizon`` differ in length, an
            owned player lacks a position (``deadline_chip_gain``), or
            ``wildcard`` was measured at another deadline, or
            ``free_hit_gain`` differs from ``hold_gate``'s.
        FreeHitMarketError: ``feasible`` without a complete market.
        FreeHitInfeasibleError: ``feasible`` and no legal fifteen fits a
            week's budget (``deadline_chip_gain``).
        pandera.errors.SchemaError: ``forecasts`` repeats a player × week.
    """
    if len(plan_chips) != len(horizon):
        raise ValueError(
            f"chip outlook GW{as_of_gw}: {len(plan_chips)} plan chips for "
            f"{len(horizon)} horizon weeks"
        )
    if wildcard is not None and wildcard.gameweek != as_of_gw:
        raise ValueError(
            f"chip outlook GW{as_of_gw}: Wildcard value measured at "
            f"GW{wildcard.gameweek}"
        )
    measure = _measure(as_of_gw, hold_gate, free_hit_gain)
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
    gains: dict[tuple[str, int], float] = {}
    window_gains: dict[tuple[str, str], list[float]] = {}
    for cell in grid:
        gated = _GATED.get(cell.chip)
        week = xpts_by_gw.get(cell.gameweek)
        if gated is not None and owned and week:
            gain = deadline_chip_gain(
                gated,
                week=week,
                positions=positions,
                owned=owned,
                free_hit_gain=measure,
                market=free_hit_market,
            )
            gains[cell.chip, cell.gameweek] = gain
            window_gains.setdefault((cell.chip, cell.window), []).append(gain)
    if wildcard is not None:
        gains["wildcard", as_of_gw] = wildcard.gain
    rows: list[dict[str, Any]] = []
    for cell in grid:
        gated = _GATED.get(cell.chip)
        gain = gains.get((cell.chip, cell.gameweek))
        threshold = None
        if (
            gated is not None
            and hold_gate is not None
            and gain is not None
            and cell.gameweek in played
        ):
            # Same shift as the scheduler: one per chip x window, from every
            # forecast week left in the window (0 under ``centre: calibrated``).
            threshold = hold_gate.threshold(
                gated,
                cell.window,
                gameweek=cell.gameweek,
                stop=stops[cell.window],
                visible_landmarks=marks[LANDMARK_OF[gated]],
                shift=hold_gate.squad_shift(
                    gated, cell.window, window_gains[cell.chip, cell.window]
                ),
            )
        rows.append(
            {
                "season": season,
                "as_of_gw": as_of_gw,
                "chip": cell.chip,
                "window": cell.window,
                "gw": cell.gameweek,
                "gain": gain,
                "gain_horizon": wildcard.horizon
                if wildcard is not None
                and cell.chip == "wildcard"
                and cell.gameweek == as_of_gw
                else None,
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


def _measure(
    as_of_gw: int,
    hold_gate: ChipHoldGate | None,
    free_hit_gain: FreeHitGainMeasure | None,
) -> FreeHitGainMeasure:
    """Return the outlook's Free Hit measure; refuse one the gate was not fit on."""
    if hold_gate is None:
        return "unconstrained" if free_hit_gain is None else free_hit_gain
    if free_hit_gain is not None and free_hit_gain != hold_gate.free_hit_gain:
        raise ValueError(
            f"chip outlook GW{as_of_gw}: Free Hit gain {free_hit_gain!r} but the "
            f"hold gate was fitted on {hold_gate.free_hit_gain!r}"
        )
    return hold_gate.free_hit_gain


def _gws(weeks: Sequence[int]) -> str:
    return ", ".join(f"GW{gw}" for gw in weeks)


def _ranges(weeks: Sequence[int]) -> str:
    """Return ``GW21-23, GW25`` for sorted ``weeks``."""
    spans: list[list[int]] = []
    for gw in weeks:
        if spans and gw == spans[-1][1] + 1:
            spans[-1][1] = gw
        else:
            spans.append([gw, gw])
    return ", ".join(f"GW{a}" if a == b else f"GW{a}-{b}" for a, b in spans)


def _num(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f}"


def _reason(rows: Sequence[Mapping[str, Any]]) -> str:
    """Return the one-line reason for one chip × window's rows (sorted by gw)."""
    chip, window = str(rows[0]["chip"]), str(rows[0]["window"])
    acted = [r for r in rows if r["status"] in ("played", "forced")]
    pick = acted[0] if acted else rows[0]
    if not acted:
        decision = "held"
    elif pick["status"] == "played":
        why = ", forced by the scheduler" if pick["forced"] else ""
        decision = f"played GW{pick['gw']}{why}"
    elif pick["in_horizon"]:
        decision = f"forced GW{pick['gw']} but not played"
    else:
        decision = f"forced GW{pick['gw']}, beyond the horizon"
    near = [r for r in rows if r["in_horizon"]]
    ok = [int(r["gw"]) for r in near if r["status"] in _ALLOWED]
    if not near:
        parts = [f"window opens GW{rows[0]['gw']}"]
    elif len(ok) == len(near):
        parts = ["allowed in every horizon week"]
    elif not ok:
        parts = ["allowed in no horizon week"]
    else:
        parts = [f"allowed {_gws(ok)}"]
    measured = [r for r in rows if r["gain_horizon"] is not None]
    if measured:
        row = measured[0]
        parts.append(
            f"forecast gain {_num(row['gain'])} in GW{row['gw']} over "
            f"{row['gain_horizon']} weeks (not calibrated; no decision uses it)"
        )
    if chip != "wildcard":
        kind = LANDMARK_OF[_GATED[chip]]
        seen = [int(r["gw"]) for r in rows if r["is_landmark"]]
        parts.append(f"{kind} visible {_gws(seen)}" if seen else f"no {kind} visible")
        later = [r for r in rows if r["gw"] > pick["gw"] and r["gain"] is not None]
        best = max(later, key=lambda r: r["gain"], default=None)
        where = "" if acted else f" in GW{pick['gw']}"
        if pick["gain"] is None and best is None:
            parts.append("no forecast yet")
        else:
            tail = (
                "no later forecast"
                if best is None
                else f"best later forecast {best['gain']:.1f} in GW{best['gw']}"
            )
            parts.append(f"gain {_num(pick['gain'])}{where}, {tail}")
    return f"{CHIP_LABELS[chip]} ({window}): {decision} ({'; '.join(parts)})"


def _groups(frame: pl.DataFrame) -> list[list[dict[str, Any]]]:
    order = {chip: index for index, chip in enumerate(CHIP_LABELS)}
    rows = sorted(
        frame.iter_rows(named=True),
        key=lambda r: (order[r["chip"]], r["window"], r["gw"]),
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["chip"], row["window"]), []).append(row)
    return list(groups.values())


def chip_outlook_reasons(frame: pl.DataFrame) -> list[str]:
    """Return one plain reason line per chip × window of a chip outlook.

    Args:
        frame: ``ChipOutlookSchema`` rows for one deadline.

    Returns:
        Lines such as ``Free Hit (first): played GW15 (allowed in every
        horizon week; no blank visible; gain 5.8, best later forecast 8.1 in
        GW17)``, in chip order.
    """
    return [_reason(rows) for rows in _groups(frame)]


def format_chip_outlook(frame: pl.DataFrame) -> str:
    """Render a chip outlook as markdown: a reason and a table per chip.

    Weeks beyond the horizon with no forecast, no landmark and no force are
    left out of the table and listed in one line, to keep it short.

    Args:
        frame: ``ChipOutlookSchema`` rows for one deadline.

    Returns:
        Markdown body (no section heading); a note when no chip is left.
    """
    groups = _groups(frame)
    if not groups:
        return "No chips left to play."
    lines: list[str] = []
    for rows in groups:
        shown = [
            r
            for r in rows
            if r["in_horizon"]
            or r["gain"] is not None
            or r["is_landmark"]
            or r["status"] == "forced"
        ]
        lines.append(f"**{_reason(rows)}**")
        if shown:
            lines += [
                "",
                "| GW | Gain | Landmark | Status | Threshold |",
                "| --- | --- | --- | --- | --- |",
            ]
            lines += [
                f"| {r['gw']} | {_num(r['gain'])} | "
                f"{'yes' if r['is_landmark'] else ''} | {r['status']}"
                f"{' (forced)' if r['forced'] and r['status'] == 'played' else ''} | "
                f"{'' if r['threshold'] is None else _num(r['threshold'])} |"
                for r in shown
            ]
        hidden = [int(r["gw"]) for r in rows if r not in shown]
        if hidden:
            lines += ["", f"No forecast yet: {_ranges(hidden)}."]
        lines.append("")
    return "\n".join(lines).rstrip()


def log_chip_outlook(frame: pl.DataFrame) -> None:
    """Log one INFO line per chip × window: this week's status and gain.

    Args:
        frame: ``ChipOutlookSchema`` rows for one deadline.
    """
    for rows in _groups(frame):
        first = rows[0]
        logger.info(
            "chip outlook gw=%s chip=%s window=%s week=GW%s status=%s gain=%s | %s",
            first["as_of_gw"],
            first["chip"],
            first["window"],
            first["gw"],
            first["status"],
            _num(first["gain"]),
            _reason(rows),
        )
