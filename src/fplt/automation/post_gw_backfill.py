"""Owner-dispatched post-GW replay backfill (#40): predict, then score.

``fplt post-gw-replay`` (workflow ``post-gw-replay.yml``) pulls the curated
build's tables, writes replay predict runs (``replay_forecasts``) and scores
each one as a forecast-only post_gw run (``run_post_gw_replay``). The
workflow shares the ``ops`` concurrency group and ops-state cache, so the
next ops tick finds the replay runs locally for season-to-date aggregates.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fplt.automation.ops_data import load_ops_build_context, pull_required_tables
from fplt.automation.post_gw import PostGwResult, run_post_gw_replay
from fplt.automation.post_gw_replay import ReplayRun, replay_forecasts
from fplt.data.remote import Remote
from fplt.models.spec import load_model_specs
from fplt.settings import Settings, get_settings
from fplt.store.fingerprint import required_tables

logger = logging.getLogger(__name__)

# Staged tables post_gw scoring reads beyond the spec's own inputs.
POST_GW_TABLES: frozenset[str] = frozenset(
    {
        "player_fixture_outcomes",
        "fixture_outcomes",
        "player_fixture_stats",
        "player_status",
        "predicted_lineups",
        "player_injuries",
        "fixtures",
        "players",
        "gameweeks",
    }
)


@dataclass(frozen=True)
class BackfillResult:
    """Replay predict runs and the post_gw runs that scored them."""

    replays: tuple[ReplayRun, ...]
    scored: tuple[PostGwResult, ...]


def parse_gw_range(text: str) -> list[int]:
    """Parse ``"1-12"`` / ``"1,3,5-7"`` into sorted distinct gameweeks.

    Raises:
        ValueError: Empty, malformed, reversed or out-of-range (1–38) input.
    """
    gws: set[int] = set()
    for part in (p.strip() for p in text.split(",")):
        if not part:
            raise ValueError(f"empty gameweek in {text!r}")
        lo_text, _, hi_text = part.partition("-")
        try:
            lo = int(lo_text)
            hi = int(hi_text) if hi_text else lo
        except ValueError as exc:
            raise ValueError(f"bad gameweek range {part!r}") from exc
        if not 1 <= lo <= hi <= 38:
            raise ValueError(f"gameweek range {part!r} must be within 1-38")
        gws.update(range(lo, hi + 1))
    return sorted(gws)


def run_replay_backfill(
    *,
    season: str,
    gws: Sequence[int],
    spec_name: str,
    data_dir: Path | None = None,
    settings: Settings | None = None,
    remote: Remote | None = None,
) -> BackfillResult:
    """Replay ``gws`` with ``spec_name`` and score each replay (#40).

    Args:
        season: Season to replay.
        gws: Past, data-checked gameweeks.
        spec_name: ``ModelSpec`` name (normally the production primary).
        data_dir: Local data root; defaults to ``settings.data_dir``.
        settings: Process settings (buckets, data dir).
        remote: Optional pre-built data remote (tests).

    Returns:
        Replay predict runs and post_gw results, in GW order. A GW whose
        replay is known only remotely is not re-scored here.

    Raises:
        ValueError: Unknown spec or no curated build.
    """
    cfg = get_settings() if settings is None else settings
    root = cfg.data_dir if data_dir is None else data_dir
    specs = load_model_specs()
    if spec_name not in specs:
        raise ValueError(f"unknown model spec {spec_name!r}")
    ctx = load_ops_build_context(root, settings=cfg, remote=remote)
    if ctx is None:
        raise ValueError("post-gw replay needs a curated build (curated/latest.json)")
    build = ctx.build
    tables = (required_tables(specs[spec_name]) | POST_GW_TABLES) & set(build.tables)
    pull_required_tables(root, build.build_id, tables, settings=cfg, remote=remote)
    replays = replay_forecasts(
        root, season=season, gws=gws, spec_name=spec_name, build_id=build.build_id
    )
    scored = [
        run_post_gw_replay(
            root, run.key, predict_run_id=run.run_id, build=build, settings=cfg
        )
        for run in replays
        if run.run_id is not None
    ]
    return BackfillResult(replays=tuple(replays), scored=tuple(scored))


def format_backfill_status(result: BackfillResult) -> str:
    """Render one line per replayed GW for the CLI / job log."""
    by_gw = {r.key.gw: r for r in result.scored}
    lines = ["post-gw replay:"]
    for run in result.replays:
        scored = by_gw.get(run.key.gw)
        post = "-" if scored is None else (scored.run_id or "already scored")
        lines.append(
            f"  {run.key.season} GW{run.key.gw}: predict={run.run_id or 'remote'}"
            f"{' (reused)' if run.reused else ''}"
            f"{' degraded' if run.degraded else ''} post_gw={post}"
        )
    if not result.replays:
        lines.append("  (no gameweeks)")
    return "\n".join(lines) + "\n"
