"""Post-GW replay: re-predict past gameweeks from T−90m PIT views (#40).

Live post_gw history starts where official T−90m runs start (GW13 2026-27).
A replay fills earlier GWs with forecasts from one spec, predicted after the
fact from a PIT view rewound to each GW's T−90m. Runs are ``kind=adhoc``,
``mode=backtest``, tagged ``source=replay`` (never mistaken for live, see
``fplt.store.runs.is_replay_run``), and fingerprinted with the replay mode so
the producer is idempotent: a GW whose replay fingerprint is already in
``runs/by_fp/`` is skipped. Decisions are not replayed
(``docs/proposals/post-gw-replay-backfill.md``).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.automation.biggest_misses import t90_cutoff
from fplt.automation.official_slate import resolve_build_id, slate_predict
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.store.builds import load_build_manifest
from fplt.store.fingerprint import fp_index_exists, load_fp_index, run_fingerprint
from fplt.store.runs import DEGRADED_INPUTS_TAG, REPLAY_SOURCE, SOURCE_TAG
from fplt.types import GWKey

logger = logging.getLogger(__name__)

__all__ = [
    "DEGRADED_INPUTS_TAG",
    "REPLAY_HORIZON",
    "STATUS_FLAGS_DEGRADED",
    "ReplayRun",
    "replay_forecasts",
    "replay_tags",
    "status_flags_degraded",
]

# player_status visible at T−90m is vaastav backfill only: no news / chance
# flags, so the availability gate and injury overlay are inert.
STATUS_FLAGS_DEGRADED = "player_status_flags"
# post_gw scores the target GW only, so one GW of horizon is enough.
REPLAY_HORIZON = 1


@dataclass(frozen=True)
class ReplayRun:
    """One replayed GW.

    Attributes:
        key: Gameweek replayed.
        run_id: Predict run id; ``None`` when the fingerprint is recorded only
            in the remote ``by_fp`` listing.
        reused: True when an earlier replay with the same fingerprint exists.
        degraded: True when the replay's ``player_status`` lacks live flags.
    """

    key: GWKey
    run_id: str | None
    reused: bool
    degraded: bool


def status_flags_degraded(view: PITView, season: str) -> bool:
    """Return True when no live-sourced ``player_status`` row is visible.

    Args:
        view: PIT view at the replay cutoff.
        season: Season being replayed.

    Returns:
        True when every visible current-season status row is a vaastav
        backfill row (or none is visible).
    """
    sources = (
        view.latest("player_status", by=["season", "player_key"])
        .filter(pl.col("season") == season)
        .select("source")
        .collect()
        .get_column("source")
    )
    return bool((sources == "vaastav").all())


def replay_tags(*, degraded: bool) -> dict[str, str]:
    """Return the manifest tags for a replay predict run."""
    tags = {SOURCE_TAG: REPLAY_SOURCE}
    if degraded:
        tags[DEGRADED_INPUTS_TAG] = STATUS_FLAGS_DEGRADED
    return tags


def replay_forecasts(
    data_dir: Path,
    *,
    season: str,
    gws: Iterable[int],
    spec_name: str,
    build_id: str | None = None,
    remote_by_fp: set[str] | None = None,
    now: datetime | None = None,
) -> list[ReplayRun]:
    """Write replay predict runs (with points PMF) for past gameweeks.

    Reads staged data already under ``data_dir``; the caller pulls it.

    Args:
        data_dir: Local data root.
        season: Season to replay.
        gws: Gameweeks to replay (duplicates ignored, run in order).
        spec_name: ``ModelSpec`` name, normally the production primary.
        build_id: Curated build id; defaults to ``status/curated/latest.json``.
        remote_by_fp: Optional remote ``runs/by_fp/`` listing for skip checks.
        now: Clock for the past-deadline check.

    Returns:
        One ``ReplayRun`` per gameweek, in GW order.

    Raises:
        ValueError: Unknown spec, or a gameweek whose deadline has not passed.
    """
    specs = load_model_specs()
    if spec_name not in specs:
        raise ValueError(f"unknown model spec {spec_name!r}")
    spec = specs[spec_name]
    moment = datetime.now(UTC) if now is None else now
    resolved = resolve_build_id(data_dir, build_id)
    build = load_build_manifest(data_dir, resolved)
    store = DataStore(data_dir)
    pit = PITData(store)
    out: list[ReplayRun] = []
    for gw in sorted(set(gws)):
        key = GWKey(season, gw)
        deadline = store.deadline(key)
        if deadline >= moment:
            raise ValueError(f"cannot replay {season} gw{gw}: deadline not passed")
        cutoff = t90_cutoff(deadline)
        degraded = status_flags_degraded(pit.view(key).rewind(key, cutoff), season)
        fp = run_fingerprint(
            spec=spec,
            build=build,
            target_gw=key,
            run_type="predict",
            kind="adhoc",
            mode="backtest",
        )
        if fp_index_exists(data_dir, fp, remote_listing=remote_by_fp):
            entry = load_fp_index(data_dir, fp)
            run_id = entry.run_id if entry is not None else None
            logger.info("replay: %s gw%d already replayed (%s)", season, gw, run_id)
            out.append(ReplayRun(key, run_id, reused=True, degraded=degraded))
            continue
        run_id = slate_predict(
            data_dir,
            spec_name,
            key=key,
            horizon=REPLAY_HORIZON,
            checkpoint=None,
            build_id=resolved,
            fp=fp,
            prod_tag=None,
            build=build,
            kind="adhoc",
            purpose=f"replay {spec_name} {season} gw{gw}",
            write_pmf=True,
            mode="backtest",
            cutoff=cutoff,
            tags=replay_tags(degraded=degraded),
        )
        logger.info(
            "replay: %s gw%d run_id=%s degraded=%s", season, gw, run_id, degraded
        )
        out.append(ReplayRun(key, run_id, reused=False, degraded=degraded))
    return out
