"""CLI wiring for ``fplt players`` (#783)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from fplt.settings import get_settings

logger = logging.getLogger(__name__)


def add_players_parser(sub: Any, log_flags: argparse.ArgumentParser) -> None:
    """Register ``fplt players`` on the top-level subparsers."""
    players = sub.add_parser(
        "players",
        parents=[log_flags],
        help=(
            "Labelled top predictions for a predict run "
            "(This-week players table; default run = newest official primary)"
        ),
    )
    players.add_argument(
        "--run",
        dest="players_run",
        help="Predict run id (default: primary line from newest official pointer)",
    )
    players.add_argument(
        "--gw",
        dest="players_gw",
        type=int,
        help="As-of / target gameweek (default: official selection or run as_of)",
    )
    players.add_argument(
        "--horizon",
        dest="players_horizon",
        type=int,
        default=1,
        help="Horizon gameweeks (default: 1; adds opp / event probs in single-GW)",
    )
    players.add_argument(
        "--position",
        dest="players_position",
        choices=["GK", "DEF", "MID", "FWD"],
        help="Filter to one position",
    )
    players.add_argument(
        "--top",
        dest="players_top",
        type=int,
        help="Keep the top N rows by total xPts",
    )
    players.add_argument(
        "--my-squad",
        dest="players_my_squad",
        action="store_true",
        help="Restrict to the official plan's step-0 squad when available",
    )
    players.add_argument(
        "--player",
        dest="players_player",
        type=int,
        help="Player key for fixture drill-down instead of the table",
    )
    players.add_argument(
        "--format",
        dest="players_format",
        choices=["md", "csv", "json"],
        default="md",
        help="Output format (default: md)",
    )
    players.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (default: settings.data_dir)",
    )


def run_players_cli(args: argparse.Namespace) -> None:
    """Dispatch ``fplt players``."""
    from fplt.analysis.players_export import format_players_frame, run_players

    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else get_settings().data_dir
    )
    try:
        export = run_players(
            data_dir,
            run_id=getattr(args, "players_run", None),
            gw=getattr(args, "players_gw", None),
            horizon=int(getattr(args, "players_horizon", 1) or 1),
            position=getattr(args, "players_position", None),
            top=getattr(args, "players_top", None),
            my_squad=bool(getattr(args, "players_my_squad", False)),
            player_key=getattr(args, "players_player", None),
        )
    except (FileNotFoundError, ValueError) as exc:
        logger.exception("players failed: %s", exc)
        raise SystemExit(2) from exc
    fmt = str(getattr(args, "players_format", "md") or "md")
    text = format_players_frame(export.frame, fmt)  # type: ignore[arg-type]
    sys.stdout.write(text)
    if not text.endswith("\n"):
        sys.stdout.write("\n")
