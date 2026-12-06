"""Pick the newest succeeded post_gw run per season / GW / model.

Each ``POST_GW_ANALYSIS_VERSION`` bump re-scores already-checked GWs as new
write-once ``purpose=post_gw`` runs, so ``runs/`` can hold several runs for
one GW. Season-to-date readers that concatenated every run's table counted
such a GW once per run. They now read through these helpers, which keep only
rows from the newest succeeded run for each ``(season, gw, model_id)``.
"Newest" is the largest ``run_id``: ids are minted time-sortable
(``mint_run_id``), the same order the Last-week catalog uses. A live run
always beats a post-GW replay run (``source=replay``, #40) for the same key,
whichever is newer: replays only fill GWs live ops never scored.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fplt.store.push import load_run_manifest
from fplt.store.runs import DEGRADED_INPUTS_TAG, is_replay_run

logger = logging.getLogger(__name__)

__all__ = [
    "POST_GW_RUN_KEY",
    "ReplayCoverage",
    "newest_run_rows",
    "replay_coverage",
    "succeeded_post_gw_run_ids",
]

POST_GW_RUN_KEY = ("season", "gw", "model_id")
_PURPOSE = "post_gw"
_RUN_COL = "__post_gw_run_id"


def succeeded_post_gw_run_ids(data_dir: Path) -> list[str]:
    """Return local succeeded ``purpose=post_gw`` run ids in rank order.

    A run counts when it has the ``_SUCCESS`` marker and a readable manifest
    with ``purpose=post_gw`` and ``status=succeeded``; failed or unfinished
    runs are skipped. Replay runs come first, then live runs, each oldest
    first, so the last run in the list is the one ``newest_run_rows`` keeps.

    Args:
        data_dir: Local data root containing ``runs/``.

    Returns:
        Replay run ids, then live run ids, each in ascending run-id order.
    """
    root = data_dir / "runs"
    if not root.is_dir():
        return []
    ids: list[str] = []
    replays: list[str] = []
    for path in sorted(root.glob("run=*")):
        if not (path / "_SUCCESS").is_file():
            continue
        run_id = path.name.removeprefix("run=")
        try:
            manifest = load_run_manifest(data_dir, run_id)
        except (FileNotFoundError, ValueError) as exc:
            logger.debug("skip run %s: %s", run_id, exc)
            continue
        if manifest.purpose == _PURPOSE and manifest.status == "succeeded":
            (replays if is_replay_run(manifest) else ids).append(run_id)
    return replays + ids


def newest_run_rows(
    frames: Sequence[tuple[str, pl.DataFrame]],
    *,
    keys: Sequence[str] = POST_GW_RUN_KEY,
) -> pl.DataFrame:
    """Concat per-run tables, keeping each key's rows from its last run only.

    Args:
        frames: ``(run_id, table)`` pairs in rank order, lowest first (the
            order ``succeeded_post_gw_run_ids`` returns). Every table must
            carry the ``keys`` columns.
        keys: Columns identifying one scored unit (default season, GW, model).

    Returns:
        The surviving rows of the input tables' schema (e.g.
        ``ForecastScoresSchema``), or an empty frame with no columns when
        every table is empty.
    """
    present = [(run_id, f) for run_id, f in frames if not f.is_empty()]
    if not present:
        return pl.DataFrame()
    tagged = pl.concat(
        [
            f.with_columns(pl.lit(rank, dtype=pl.Int64).alias(_RUN_COL))
            for rank, (_run_id, f) in enumerate(present)
        ],
        how="diagonal_relaxed",
    )
    newest = pl.col(_RUN_COL) == pl.col(_RUN_COL).max().over(list(keys))
    return tagged.filter(newest).drop(_RUN_COL)


@dataclass(frozen=True)
class ReplayCoverage:
    """Earlier GWs whose season-to-date rows come only from replay runs (#40).

    Attributes:
        replayed: GWs scored by a replay post_gw run and no live one.
        degraded: The subset whose replay inputs were degraded.
    """

    replayed: tuple[int, ...]
    degraded: tuple[int, ...]


def replay_coverage(
    data_dir: Path, *, season: str, before_gw: int, model_id: str
) -> ReplayCoverage:
    """Return the replay-only GWs before ``before_gw`` for ``model_id``.

    A GW with any live post_gw run is live (live beats replay in
    ``newest_run_rows``), so it is not reported.

    Args:
        data_dir: Local data root containing ``runs/``.
        season: Season of the season-to-date aggregate.
        before_gw: GW being analysed; only earlier GWs count.
        model_id: Model whose replay runs count.

    Returns:
        Sorted replay-only GWs and their degraded subset.
    """
    live: set[int] = set()
    replays: dict[int, bool] = {}
    for run_id in succeeded_post_gw_run_ids(data_dir):
        manifest = load_run_manifest(data_dir, run_id)
        first = manifest.as_of[0]
        if first.season != season or first.gw >= before_gw:
            continue
        if not is_replay_run(manifest):
            live.add(first.gw)
        elif manifest.model_id == model_id:
            degraded = DEGRADED_INPUTS_TAG in manifest.tags
            replays[first.gw] = replays.get(first.gw, False) or degraded
    only = sorted(set(replays) - live)
    return ReplayCoverage(
        replayed=tuple(only), degraded=tuple(gw for gw in only if replays[gw])
    )
