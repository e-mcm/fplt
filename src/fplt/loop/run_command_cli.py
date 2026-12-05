"""CLI wiring for ``fplt loop run-command`` (loop #448, experiment-loop §4.1)."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from fplt.loop.run_command import (
    RunCommandError,
    format_plan_lines,
    plan_run_command,
)

logger = logging.getLogger(__name__)


def register_run_command_parser(
    loop_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt loop run-command`` under the ``loop`` subparsers."""
    parser = loop_sub.add_parser(
        "run-command",
        parents=[log_flags],
        help=(
            "Plan a /run-experiment comment: authorize (owner or admin), "
            "resolve <slug|all> to proposal paths on main, print allowed=/ "
            "dispatch= lines for experiment-command.yml"
        ),
    )
    parser.add_argument(
        "--body",
        required=True,
        help="Raw issue/PR comment body (pass via env in GHA)",
    )
    parser.add_argument(
        "--association",
        required=True,
        help="github.event.comment.author_association",
    )
    parser.add_argument(
        "--actor",
        required=True,
        help="Comment author login",
    )
    parser.add_argument(
        "--repo",
        required=True,
        help="owner/name repository",
    )
    parser.add_argument(
        "--proposals-dir",
        type=Path,
        help="Override configs/experiments/proposals/",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        help="Repo root for relative path resolution (default: cwd)",
    )


def run_run_command_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt loop run-command``.

    Prints ``allowed=`` / ``dispatch=`` lines. Exit 0 when the body is not a
    command, when the actor is ignored, or when a plan is ready. Exit 1 when
    an authorized actor posts a malformed or unmatched target.

    Raises:
        SystemExit: Planning failed for an authorized actor (code 1).
    """
    repo_root = Path(args.repo_root) if args.repo_root is not None else Path.cwd()
    proposals_dir = Path(args.proposals_dir) if args.proposals_dir is not None else None
    try:
        plan = plan_run_command(
            args.body,
            author_association=args.association,
            actor=args.actor,
            repo=args.repo,
            proposals_dir=proposals_dir,
            repo_root=repo_root,
        )
    except RunCommandError as exc:
        print(f"error={exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if plan is None:
        print("allowed=false")
        print("reason=not a /run-experiment command")
        return
    for line in format_plan_lines(plan):
        print(line)
    if not plan.allowed:
        return
    if not plan.specs:
        print("error=no specs resolved", file=sys.stderr)
        raise SystemExit(1)


__all__ = ["register_run_command_parser", "run_run_command_cli"]
