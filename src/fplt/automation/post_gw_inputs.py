"""Hydrate official pointers and the runs they name for post_gw (#441).

post_gw reads each checked GW's T-90m pointers (primary and candidate
decisions, official predictions / PMFs, and its own fingerprint) plus the
predict and plan runs they name. It also pulls the earlier plan checkpoints
(``T-30m``, ``T-6h``, ``T-24h``): when the T-90m slate died before writing
anything, those pointers are the decision that was published. The ops-tick
GHA cache keeps ``runs/`` but not ``official/``, so without this step a tick
sees no pointers, finds no decisions for the primary model, and never writes
the brief the experiment loop reads.

Pulls are read-only and degrade: a failed pull is logged and skipped, and
post_gw then behaves as before for that GW.

``fetch_gw_context`` does the same for the scorecard's FPL context (GW
average / highest, the manager's rank history and the overall-rank ladder).
Ops never pulls ``raw/``, so the local bootstrap / ladder captures post_gw
used to read were never there and those columns were always empty.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

from fplt.automation.post_gw_lines import PLAN_FALLBACK_CHECKPOINTS
from fplt.data.fpl_client import FPLAPIError, FPLClient
from fplt.data.overall_rank import OverallRankSnapshot, fetch_overall_rank_snapshot
from fplt.data.remote import Remote, RemoteError, pull
from fplt.store.official import official_checkpoint_dir
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)

__all__ = ["GwContext", "fetch_gw_context", "hydrate_official_history"]

_CHECKPOINT = "T-90m"
_RUN_KEYS = ("predict_run_id", "plan_run_id")


def hydrate_official_history(
    data_dir: Path,
    remote: Remote,
    *,
    season: str,
    gws: Sequence[int],
    checkpoint: str = _CHECKPOINT,
) -> list[str]:
    """Pull ``checkpoint`` pointers for ``gws`` and any runs missing locally.

    One filtered pull copies the pointer files for every GW, including the
    earlier plan checkpoints a missed T-90m falls back to; then each run a
    pointer names is pulled only when its local folder is absent (the GHA
    cache usually holds it already).

    Args:
        data_dir: Local data root that receives ``official/`` and ``runs/``.
        remote: Data-bucket remote (official index and official runs).
        season: Season label.
        gws: Gameweeks whose pointers are wanted.
        checkpoint: Official checkpoint id.

    Returns:
        Run ids pulled by this call, in pull order.
    """
    if not gws:
        return []
    dest = data_dir / "official" / f"season={season}"
    checkpoints = (
        checkpoint,
        *[c for c in PLAN_FALLBACK_CHECKPOINTS if c != checkpoint],
    )
    include = [
        f"gw={gw}/checkpoint={cp}/**" for gw in sorted(set(gws)) for cp in checkpoints
    ]
    try:
        pull(remote, f"official/season={season}", dest, include=include)
    except RemoteError as exc:
        logger.warning("post_gw inputs: official pull failed (%s); skipping", exc)
        return []
    pulled: list[str] = []
    for run_id in _pointer_run_ids(data_dir, season, gws, checkpoints):
        local = run_dir(data_dir, run_id)
        if local.is_dir():
            continue
        try:
            pull(remote, f"runs/run={run_id}", local)
        except RemoteError as exc:
            logger.warning("post_gw inputs: run %s pull failed (%s)", run_id, exc)
            continue
        pulled.append(run_id)
    logger.info(
        "post_gw inputs: season=%s gws=%s runs_pulled=%d",
        season,
        len(set(gws)),
        len(pulled),
    )
    return pulled


def _pointer_run_ids(
    data_dir: Path, season: str, gws: Sequence[int], checkpoints: Sequence[str]
) -> list[str]:
    """Distinct run ids named by the line pointers of ``gws``, in GW order."""
    seen: dict[str, None] = {}
    for gw in sorted(set(gws)):
        for checkpoint in checkpoints:
            seen = _pointer_ids_at(data_dir, season, gw, checkpoint, seen)
    return list(seen)


def _pointer_ids_at(
    data_dir: Path,
    season: str,
    gw: int,
    checkpoint: str,
    seen: dict[str, None],
) -> dict[str, None]:
    base = official_checkpoint_dir(
        data_dir, season=season, gw=gw, checkpoint=checkpoint
    )
    for path in sorted(base.glob("line=*.json")):
        try:
            raw: object = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("post_gw inputs: unreadable %s (%s)", path, exc)
            continue
        if not isinstance(raw, dict):
            continue
        pointer = cast(dict[str, object], raw)
        for key in _RUN_KEYS:
            value = pointer.get(key)
            if isinstance(value, str) and value:
                seen.setdefault(value, None)
    return seen


@dataclass(frozen=True)
class GwContext:
    """Live FPL context for post_gw scorecards (each part ``None`` on failure)."""

    bootstrap: dict[str, Any] | None = None
    entry_history: dict[str, Any] | None = None
    rank_snapshot: OverallRankSnapshot | None = None
    entry_picks: dict[int, dict[str, Any]] = field(
        default_factory=lambda: dict[int, dict[str, Any]]()
    )
    entry_transfers: list[dict[str, Any]] | None = None


def fetch_gw_context(
    fpl: FPLClient, *, entry_id: int | None, through_gw: int | None = None
) -> GwContext:
    """Fetch bootstrap-static, the entry's history / picks / transfers and the ladder.

    Public, read-only endpoints, fetched once per tick that has post_gw work.
    Each part degrades to ``None`` (or a missing GW of picks) on an API error
    so the run still goes ahead.

    Args:
        fpl: FPL HTTP client (no token needed).
        entry_id: Manager entry id (``FPLT_ENTRY_ID``); ``None`` skips the
            entry's history, picks and transfers.
        through_gw: Last GW whose picks are fetched (GW1 onwards, for the
            season-to-date ``actual`` line); ``None`` fetches no picks.

    Returns:
        ``GwContext`` with whatever could be fetched.
    """
    bootstrap: dict[str, Any] | None = None
    history: dict[str, Any] | None = None
    ladder: OverallRankSnapshot | None = None
    try:
        bootstrap = fpl.bootstrap_static()
    except FPLAPIError as exc:
        logger.warning("post_gw context: bootstrap-static failed (%s)", exc)
    picks: dict[int, dict[str, Any]] = {}
    transfers: list[dict[str, Any]] | None = None
    if entry_id is not None:
        try:
            history = fpl.entry_history(entry_id)
        except FPLAPIError as exc:
            logger.warning("post_gw context: entry history failed (%s)", exc)
        for gw in range(1, (through_gw or 0) + 1):
            try:
                picks[gw] = fpl.entry_picks(entry_id, gw)
            except FPLAPIError as exc:
                # e.g. GWs before the entry existed; the line skips them.
                logger.info("post_gw context: picks gw=%s unavailable (%s)", gw, exc)
        if through_gw:
            try:
                transfers = fpl.entry_transfers(entry_id)
            except FPLAPIError as exc:
                logger.warning("post_gw context: transfers failed (%s)", exc)
    try:
        ladder = fetch_overall_rank_snapshot(fpl)
    except FPLAPIError as exc:
        logger.warning("post_gw context: overall-rank ladder failed (%s)", exc)
    return GwContext(
        bootstrap=bootstrap,
        entry_history=history,
        rank_snapshot=ladder,
        entry_picks=picks,
        entry_transfers=transfers,
    )
