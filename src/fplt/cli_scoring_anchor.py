"""CLI wiring for ``fplt scoring-anchor``."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from fplt.settings import get_settings

logger = logging.getLogger(__name__)


def add_scoring_anchor_parser(sub: Any, log_flags: argparse.ArgumentParser) -> None:
    """Register ``fplt scoring-anchor`` on the top-level subparsers."""
    from fplt.data.overall_rank import OVERALL_LEAGUE_ID

    anchor = sub.add_parser(
        "scoring-anchor",
        parents=[log_flags],
        help=(
            "Rescore the top public FPL teams with the repo scorer on staged "
            "outcomes and compare with FPL's own points (exit 1 on any "
            "team-gameweek that does not match exactly)"
        ),
    )
    anchor.add_argument(
        "--teams",
        dest="anchor_teams",
        type=int,
        required=True,
        help="Number of entries from the top of the league",
    )
    anchor.add_argument(
        "--season",
        dest="anchor_season",
        help="Season label (default: the current season; must be the live one)",
    )
    anchor.add_argument(
        "--league",
        dest="anchor_league",
        type=int,
        default=OVERALL_LEAGUE_ID,
        help=f"Classic league id (default: Overall, {OVERALL_LEAGUE_ID})",
    )
    anchor.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (default: settings.data_dir)",
    )


def run_scoring_anchor_cli(args: argparse.Namespace) -> None:
    """Dispatch ``fplt scoring-anchor``; exit 1 when the anchor fails."""
    from fplt.automation.scoring_anchor import ScoringAnchorError
    from fplt.automation.scoring_anchor_live import run_scoring_anchor
    from fplt.data.fpl_client import FPLAPIError, FPLClient
    from fplt.data.overall_rank import season_label
    from fplt.data.store import DataStore
    from fplt.schemas.scoring_anchor import ANCHOR_MATCH

    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else get_settings().data_dir
    )
    season = args.anchor_season or season_label(datetime.now(tz=UTC))
    try:
        with FPLClient() as client:
            table = run_scoring_anchor(
                DataStore(data_dir),
                client,
                season=season,
                teams=int(args.anchor_teams),
                league_id=int(args.anchor_league),
            )
    except ScoringAnchorError as exc:
        bad = exc.table.filter(pl.col("status") != ANCHOR_MATCH)
        if not bad.is_empty():
            sys.stdout.write(bad.write_csv())
        logger.exception("scoring anchor failed")
        raise SystemExit(1) from exc
    except FPLAPIError as exc:
        logger.exception("scoring anchor %s: fetch failed", season)
        raise SystemExit(2) from exc
    sys.stdout.write(
        f"scoring anchor {season}: {table.height} of {table.height} team-gameweeks "
        f"match FPL exactly ({table['entry_id'].n_unique()} entries, "
        f"{table['gw'].n_unique()} gameweeks)\n"
    )
