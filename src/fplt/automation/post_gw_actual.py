"""The manager's actually played team as a post_gw decision line (``actual``).

post_gw scores the primary line's recommendation and its candidate lines,
but the owner does not always follow the recommendation (GW13 2026-27: the
plan scored 77 with a bench boost and a Barnes transfer; the team played
scored 48 with neither). This module turns the public
``entry/{id}/event/{gw}/picks`` payloads into ``DecisionSchema`` rows so
``fplt.analysis.line_comparison`` scores the team played beside every line,
GW by GW and season to date, with and without chips.

The rows keep the picks as made (XI = slots 1-11, captain / vice as chosen)
plus FPL's bench order as ``bench_slot``, so ``score_gameweek`` applies the
same autosubs, vice cover and chip as FPL. Each GW's rescore is checked
against FPL's own ``entry_history.points`` minus the transfer cost; a mismatch
is logged (WARNING) and the GW is still kept.

Degradation: a GW whose payload is malformed or names a player missing from
staged ``players`` is skipped with a log line; nothing here raises into the
post_gw run. ``strict=True`` (the scoring anchor,
``fplt.automation.scoring_anchor``) raises ``ActualLineError`` instead.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any, cast

import polars as pl
from pandera.errors import SchemaError
from polars.exceptions import PolarsError

from fplt.optimise.realised import score_gameweek
from fplt.schemas.plan import DecisionSchema
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

__all__ = ["ACTUAL_LINE", "ActualLineError", "actual_decisions"]

ACTUAL_LINE = "actual"
_XI_SLOTS = 11
_DEGRADE = (KeyError, TypeError, ValueError, PolarsError, SchemaError)


class ActualLineError(ValueError):
    """A gameweek's public picks could not be turned into decision rows."""


def actual_decisions(
    *,
    season: str,
    picks_by_gw: Mapping[int, Mapping[str, Any]],
    transfers: Sequence[Mapping[str, Any]] | None,
    players: pl.DataFrame,
    outcomes: pl.DataFrame,
    xpts: pl.DataFrame | None = None,
    strict: bool = False,
) -> pl.DataFrame | None:
    """Build the ``actual`` line's decision rows from public entry picks.

    Args:
        season: Season label written on every row.
        picks_by_gw: ``{gw: entry picks payload}`` (``picks``, ``active_chip``,
            ``entry_history``).
        transfers: Public transfer log (``element_in`` / ``element_out`` /
            ``event``); ``None`` leaves ``bought`` false and adds no sold rows.
        players: Staged ``players`` rows for ``season``, one per
            ``player_key`` (``element_id``, ``player_key``, ``position``).
        outcomes: ``gw`` / ``player_key`` / ``actual_pts`` / ``actual_minutes``
            per player-GW (DGW fixtures summed).
        xpts: Optional ``gw`` / ``player_key`` / ``xpts`` (the primary line's
            official predictions summed per player-GW); missing players get 0.
        strict: Raise on an unusable GW instead of skipping it with a log line.

    Returns:
        ``DecisionSchema`` rows (``model_id`` = ``actual``) plus ``bench_slot``
        for every usable GW in order, or ``None`` when no GW is usable.

    Raises:
        ActualLineError: ``strict`` and a GW's payload is malformed or names a
            player missing from staged ``players`` (names season and GW).
    """
    by_element = {
        int(element): (int(key), str(position))
        for element, key, position in players.select(
            "element_id", "player_key", "position"
        ).iter_rows()
    }
    moves = _moves_by_gw(transfers)
    parts: list[pl.DataFrame] = []
    for gw in sorted(picks_by_gw):
        try:
            week = _gw_rows(
                season,
                gw,
                picks_by_gw[gw],
                bought=moves.get(gw, ([], []))[0],
                sold=moves.get(gw, ([], []))[1],
                by_element=by_element,
                outcomes=outcomes.filter(pl.col("gw") == gw),
                xpts=None if xpts is None else xpts.filter(pl.col("gw") == gw),
            )
        except _DEGRADE as exc:
            if strict:
                raise ActualLineError(
                    f"actual line {season} gw={gw}: {type(exc).__name__}: {exc}"
                ) from exc
            logger.warning(
                "post_gw actual: skipping gw=%s: %s: %s", gw, type(exc).__name__, exc
            )
            continue
        _check_official(week, picks_by_gw[gw], gw=gw)
        parts.append(week)
    return pl.concat(parts, how="diagonal_relaxed") if parts else None


def _gw_rows(
    season: str,
    gw: int,
    payload: Mapping[str, Any],
    *,
    bought: Sequence[int],
    sold: Sequence[int],
    by_element: Mapping[int, tuple[int, str]],
    outcomes: pl.DataFrame,
    xpts: pl.DataFrame | None,
) -> pl.DataFrame:
    """One GW's 15 picks (plus sold players) as validated decision rows."""
    picks = cast(list[dict[str, Any]], payload["picks"])
    history = cast(dict[str, Any], payload.get("entry_history") or {})
    hit = float(history.get("event_transfers_cost") or 0)
    chip_raw = payload.get("active_chip")
    chip = str(chip_raw) if chip_raw else None
    rows: list[dict[str, object]] = []
    held: set[int] = set()
    for pick in picks:
        element = int(pick["element"])
        if element not in by_element:
            raise KeyError(f"element {element} not in staged players")
        player_key, position = by_element[element]
        slot = int(pick["position"])
        held.add(element)
        rows.append(
            _row(
                season,
                gw,
                player_key,
                position,
                in_xi=slot <= _XI_SLOTS,
                captain=bool(pick.get("is_captain")),
                vice=bool(pick.get("is_vice_captain")),
                bought=element in bought,
                sold=False,
                hit=hit,
                chip=chip,
                bench_slot=slot - _XI_SLOTS if slot > _XI_SLOTS else None,
            )
        )
    # A wildcard / free hit week can log the same player sold twice (bought
    # back and sold again before the deadline): one sold row per player.
    for element in dict.fromkeys(sold):
        if element in held or element not in by_element:
            continue
        player_key, position = by_element[element]
        rows.append(
            _row(
                season,
                gw,
                player_key,
                position,
                in_xi=False,
                captain=False,
                vice=False,
                bought=False,
                sold=True,
                hit=hit,
                chip=chip,
                bench_slot=None,
            )
        )
    frame = pl.DataFrame(rows).join(
        outcomes.select("player_key", "actual_pts", "actual_minutes"),
        on="player_key",
        how="left",
        validate="m:1",
    )
    if xpts is not None and not xpts.is_empty():
        frame = frame.join(
            xpts.select("player_key", "xpts"),
            on="player_key",
            how="left",
            validate="m:1",
        )
    else:
        frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("xpts"))
    frame = frame.with_columns(
        pl.col("xpts").fill_null(0.0),
        pl.col("actual_pts").fill_null(0),
        pl.col("actual_minutes").fill_null(0),
    )
    columns = list(DecisionSchema.to_schema().columns)
    valid = require_dataframe(DecisionSchema.validate(frame.select(columns)))
    return valid.with_columns(frame["bench_slot"].cast(pl.Int64))


def _row(
    season: str,
    gw: int,
    player_key: int,
    position: str,
    *,
    in_xi: bool,
    captain: bool,
    vice: bool,
    bought: bool,
    sold: bool,
    hit: float,
    chip: str | None,
    bench_slot: int | None,
) -> dict[str, object]:
    return {
        "model_id": ACTUAL_LINE,
        "season": season,
        "gw": gw,
        "player_key": player_key,
        "position": position,
        "in_xi": in_xi,
        "captain": captain,
        "vice": vice,
        "bought": bought,
        "sold": sold,
        "hit": hit,
        "free_transfers": 0,  # not needed to score; FPL does not expose it here
        "chip": chip,
        "bench_slot": bench_slot,
    }


def _moves_by_gw(
    transfers: Sequence[Mapping[str, Any]] | None,
) -> dict[int, tuple[list[int], list[int]]]:
    """``{gw: (elements bought, elements sold)}`` from the public transfer log."""
    out: dict[int, tuple[list[int], list[int]]] = {}
    for move in transfers or []:
        try:
            gw = int(move["event"])
            bought, sold = out.setdefault(gw, ([], []))
            bought.append(int(move["element_in"]))
            sold.append(int(move["element_out"]))
        except (KeyError, TypeError, ValueError):
            continue
    return out


def _check_official(week: pl.DataFrame, payload: Mapping[str, Any], *, gw: int) -> None:
    """Warn when our rescore differs from FPL's own GW points (net of hits)."""
    history = payload.get("entry_history")
    if not isinstance(history, dict):
        return
    official_raw = cast(dict[str, Any], history).get("points")
    if official_raw is None:
        return
    hit = float(week["hit"][0])
    official = int(official_raw) - int(hit)
    ours = score_gameweek(week, hit=hit)
    if ours != official:
        logger.warning(
            "post_gw actual: gw=%s rescore %s != FPL %s (net of hits)",
            gw,
            ours,
            official,
        )
