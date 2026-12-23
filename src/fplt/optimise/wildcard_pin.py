"""Wildcard pin for chip backtest boards (backtest-only, never live).

Comparing chip arms on season points is confounded by the Wildcard: its week
swings a season by far more than better Bench Boost / Triple Captain timing.
A pin plays the Wildcard in the same gameweeks in every chip arm, so a board
isolates the BB / TC / FH decisions the arms actually differ on. The caveat:
a pin hides any cost an arm has from pushing its Wildcard into worse weeks.

A pin **fully fixes** the Wildcard: a chip-rules window with no pinned week
plays no Wildcard at all in that window.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from fplt.optimise.chip_windows import ChipUseWindows, window_uses_left
from fplt.optimise.state import ChipInventory
from fplt.scoring.chips import ChipName, ChipRules, ChipWindow

__all__ = [
    "apply_wildcard_pin",
    "pinned_wildcard_model_id",
    "validate_wildcard_pin",
]

logger = logging.getLogger(__name__)


def pinned_wildcard_model_id(model_id: str, pin: Sequence[int]) -> str:
    """Tag a base ledger model id with a Wildcard pin.

    Pinned boards write every arm (``off`` included) under this base, e.g.
    ``abc::wc_pin_2_25`` and ``abc::wc_pin_2_25::chip_gated``, so a pinned
    board can never overwrite, mix with or be read as an unpinned one.
    ``parse_chip_arm_model_id`` splits it like any other base.
    """
    return f"{model_id}::wc_pin_{'_'.join(str(gw) for gw in sorted(pin))}"


def validate_wildcard_pin(
    pin: Sequence[int],
    rules: ChipRules,
    *,
    gameweeks: Sequence[int],
    draft_gw: int | None,
) -> tuple[int, ...]:
    """Check a Wildcard pin before any simulation.

    Args:
        pin: Gameweeks the Wildcard must be played in.
        rules: Chip rules the board runs under.
        gameweeks: Deadlines the board plays.
        draft_gw: The initial-draft deadline, if any. FPL allows no Wildcard
            on a draft and ``plan_squad`` skips a forced one there with a
            WARNING, so a pin must not land on it.

    Returns:
        The pinned gameweeks, sorted.

    Raises:
        ValueError: ``pin`` is empty, repeats a week, names a week that is not
            played, is the draft, or lies outside every Wildcard window, or a
            window holds more pinned weeks than it grants Wildcards.
    """
    weeks = sorted(pin)
    if not weeks:
        raise ValueError("pin_wildcard must name at least one gameweek")
    repeated = sorted({gw for gw in weeks if weeks.count(gw) > 1})
    if repeated:
        raise ValueError(f"pin_wildcard repeats gameweeks {repeated}")
    played = set(gameweeks)
    granted = {w.id: _wildcards(rules, w) for w in rules.windows}
    wc_windows = [w for w in rules.windows if granted[w.id] > 0]
    spans = ", ".join(f"{w.id} GW{w.start_event}-{w.stop_event}" for w in wc_windows)
    for gw in weeks:
        if gw not in played:
            raise ValueError(
                f"pinned Wildcard GW{gw} is not a simulated gameweek "
                f"({min(played, default=None)}..{max(played, default=None)})"
            )
        if gw == draft_gw:
            raise ValueError(
                f"pinned Wildcard GW{gw} is the initial draft; FPL allows no "
                "Wildcard on a draft"
            )
        if not any(_inside(w, gw) for w in wc_windows):
            raise ValueError(
                f"pinned Wildcard GW{gw} is outside every Wildcard window ({spans})"
            )
    for window in wc_windows:
        inside = [gw for gw in weeks if _inside(window, gw)]
        if len(inside) > granted[window.id]:
            raise ValueError(
                f"window {window.id!r} grants {granted[window.id]} Wildcard(s) "
                f"but the pin names {inside}"
            )
    return tuple(weeks)


def apply_wildcard_pin(
    windows: ChipUseWindows,
    pin: Sequence[int],
    *,
    rules: ChipRules,
    as_of_gw: int,
    inventory: ChipInventory,
) -> ChipUseWindows:
    """Restrict one deadline's chip windows to the pinned Wildcard weeks.

    A pinned week from ``as_of_gw`` on whose window still has a Wildcard is
    the only week the Wildcard is allowed, and it is **forced** as soon as it
    is inside the planning horizon (the MILP ignores forced weeks beyond it),
    so the squad path before the pin plans around the coming rebuild rather
    than spending transfers it will throw away. Windows with no live pinned
    week (no pin, pin already past, or Wildcard spent) allow no Wildcard.

    The pin wins collisions: another chip forced on a pinned week loses that
    force (logged at WARNING; it may then expire unused), a ``must_use``
    chip loses the pinned weeks from its set (WARNING), and the week leaves
    ``no_chip``. Every other hook is passed through unchanged.

    Args:
        windows: The arm's own windows for this deadline.
        pin: Validated pinned gameweeks (``validate_wildcard_pin``).
        rules: Chip rules in use.
        as_of_gw: Deadline being planned.
        inventory: Chips left entering the deadline.

    Returns:
        Adjusted ``ChipUseWindows``.
    """
    live = frozenset(
        gw
        for window in rules.windows
        if window_uses_left(rules, inventory, "wildcard", window) > 0
        for gw in pin
        if gw >= as_of_gw and _inside(window, gw)
    )
    forced: dict[ChipName, frozenset[int]] = {}
    for chip, weeks in windows.forced.items():
        if chip == "wildcard":
            continue
        if weeks & live:
            logger.warning(
                "wildcard pin displaces forced %s in GW%s (deadline GW%s)",
                chip,
                sorted(weeks & live),
                as_of_gw,
            )
        if weeks - live:
            forced[chip] = weeks - live
    if live:
        forced["wildcard"] = live
    must_use: dict[ChipName, frozenset[int]] = {}
    for chip, weeks in windows.must_use.items():
        if chip == "wildcard":
            continue
        if weeks & live:
            logger.warning(
                "wildcard pin takes must_use %s week(s) GW%s (deadline GW%s)",
                chip,
                sorted(weeks & live),
                as_of_gw,
            )
        if weeks - live:
            must_use[chip] = weeks - live
    return ChipUseWindows(
        allowed={**windows.allowed, "wildcard": live},
        forced=forced,
        must_use=must_use,
        no_chip=windows.no_chip - live,
    )


def _wildcards(rules: ChipRules, window: ChipWindow) -> int:
    return sum(
        1
        for grant in rules.grants
        if grant.name == "wildcard" and grant.window == window.id
    )


def _inside(window: ChipWindow, gameweek: int) -> bool:
    return window.start_event <= gameweek <= window.stop_event
