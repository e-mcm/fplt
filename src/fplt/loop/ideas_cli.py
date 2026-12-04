"""CLI wiring for ``fplt loop ideas`` (#443).

Argparse registration and command handlers live here so ``cli.py`` only needs
a thin registration call plus one dispatch line.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from fplt.data.remote import RemoteError
from fplt.loop.ideas import (
    DuplicateIdeaError,
    check_proposal_path,
    default_register_path,
    format_ideas_table,
    list_ideas,
    load_idea_register,
)
from fplt.schemas.loop_ideas import IDEA_STATUSES, IdeaStatus


def register_ideas_parser(
    loop_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt loop ideas list|check`` under the loop subparsers.

    Args:
        loop_sub: ``loop`` command subparsers (``argparse._SubParsersAction``).
        log_flags: Shared logging parent parser.
    """
    ideas = loop_sub.add_parser(
        "ideas",
        parents=[log_flags],
        help=(
            "List the idea register or check a proposal for duplicate "
            "pipeline_hash vs base (#443)"
        ),
    )
    ideas_sub = ideas.add_subparsers(dest="ideas_command")
    ideas_list = ideas_sub.add_parser(
        "list",
        parents=[log_flags],
        help="Print idea-register rows (optionally filtered by status)",
    )
    ideas_list.add_argument(
        "--register",
        type=Path,
        help="Override configs/experiments/register.yaml",
    )
    ideas_list.add_argument(
        "--status",
        choices=IDEA_STATUSES,
        help="Keep only ideas with this status",
    )
    ideas_sync = ideas_sub.add_parser(
        "sync",
        parents=[log_flags],
        help=(
            "Apply status/experiments/register_updates.jsonl (mirrored from "
            "fplt-lab) to the register (#506)"
        ),
    )
    ideas_sync.add_argument(
        "--register", type=Path, help="Override configs/experiments/register.yaml"
    )
    ideas_sync.add_argument(
        "--updates",
        type=Path,
        help="Override <data_dir>/status/experiments/register_updates.jsonl",
    )
    ideas_sync.add_argument(
        "--dry-run", action="store_true", help="Report without writing the register"
    )
    ideas_sync.add_argument(
        "--pull",
        action="store_true",
        help=(
            "First pull status/experiments/ from fplt-lab (read-only) into the "
            "data dir (B4: experiment-register-sync.yml)"
        ),
    )
    ideas_check = ideas_sub.add_parser(
        "check",
        parents=[log_flags],
        help=(
            "Fail when the proposal's resolved pipeline_hash vs base already "
            "exists in the register (unless rerun_reason is set)"
        ),
    )
    ideas_check.add_argument(
        "spec",
        type=Path,
        help="Proposal YAML under configs/experiments/proposals/",
    )
    ideas_check.add_argument(
        "--register",
        type=Path,
        help="Override configs/experiments/register.yaml",
    )


def run_ideas_cli(args: argparse.Namespace) -> None:
    """Dispatch ``fplt loop ideas`` subcommands.

    Args:
        args: Parsed argparse namespace (``ideas_command``, …).
    """
    command = getattr(args, "ideas_command", None)
    if command == "list":
        _ideas_list(args)
        return
    if command == "check":
        _ideas_check(args)
        return
    if command == "sync":
        _ideas_sync(args)
        return
    raise SystemExit("fplt loop ideas: pass list, check or sync")


def _ideas_list(args: argparse.Namespace) -> None:
    register_path = (
        Path(args.register) if args.register is not None else default_register_path()
    )
    try:
        register = load_idea_register(register_path)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    status: IdeaStatus | None = args.status
    entries = list_ideas(register, status=status)
    if not entries:
        print("no ideas" + (f" with status={status}" if status else ""))
        return
    sys.stdout.write(format_ideas_table(entries))


def _ideas_sync(args: argparse.Namespace) -> None:
    from fplt.loop.ideas_sync import sync_register
    from fplt.loop.runner import REGISTER_UPDATES_KEY
    from fplt.settings import get_settings

    register_path = (
        Path(args.register) if args.register is not None else default_register_path()
    )
    updates_path = (
        Path(args.updates)
        if args.updates is not None
        else get_settings().data_dir / REGISTER_UPDATES_KEY
    )
    try:
        if getattr(args, "pull", False):
            from fplt.loop.runner import pull_status
            from fplt.store.pull_experiments import require_lab_remote

            pull_status(get_settings().data_dir, require_lab_remote())
        result = sync_register(updates_path, register_path, dry_run=args.dry_run)
    except (FileNotFoundError, ValueError, RemoteError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    for report in result.rejected:
        print(f"rejected: {report}", file=sys.stderr)
    verb = "would apply" if args.dry_run else "applied"
    print(
        f"{verb}={len(result.applied)} already_applied={len(result.skipped)} "
        f"rejected={len(result.rejected)} seeded={len(result.seeded)}"
    )


def _ideas_check(args: argparse.Namespace) -> None:
    register_path = Path(args.register) if args.register is not None else None
    try:
        hashes = check_proposal_path(
            Path(args.spec),
            register_path=register_path,
        )
    except DuplicateIdeaError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    except (FileNotFoundError, ValueError, ValidationError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"ok: {len(hashes)} treatment hash(es)")


__all__ = [
    "register_ideas_parser",
    "run_ideas_cli",
]
