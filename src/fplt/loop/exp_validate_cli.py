"""CLI wiring for ``fplt exp validate`` (#444)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.loop.config import load_loop_config
from fplt.loop.validate import (
    ValidationIssue,
    iter_proposal_specs,
    proposal_cap_issues,
    validate_proposal_path,
)
from fplt.settings import get_settings


def register_exp_validate_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp validate`` under the exp subparsers.

    Args:
        exp_sub: ``exp`` command subparsers.
        log_flags: Shared logging parent parser.
    """
    validate = exp_sub.add_parser(
        "validate",
        parents=[log_flags],
        help=(
            "Validate a proposal YAML (or all under configs/experiments/"
            "proposals/) against Loop-4 rules (#444)"
        ),
    )
    validate.add_argument(
        "spec",
        nargs="?",
        type=Path,
        help=(
            "Proposal YAML path. When omitted, validate every "
            "<season>-gw<N>-*.yaml under configs/experiments/proposals/"
        ),
    )
    validate.add_argument(
        "--brief",
        type=Path,
        help="brief.json for gap_ids checks",
    )
    validate.add_argument(
        "--data-dir",
        type=Path,
        help="Search runs/run=*/brief.json by season/GW from the filename",
    )
    validate.add_argument(
        "--register",
        type=Path,
        help="Override configs/experiments/register.yaml",
    )
    validate.add_argument(
        "--config",
        type=Path,
        help="Override configs/loop.yaml",
    )
    validate.add_argument(
        "--holdout-season",
        help="Override standing holdout season label",
    )
    validate.add_argument(
        "--allow-missing-brief",
        action="store_true",
        help="Skip the gap_ids rule when no brief is available (CI scaffolding)",
    )
    validate.add_argument(
        "--open-proposals",
        type=Path,
        help=(
            "Folder of proposal YAMLs from open proposal PR branches; a proposal "
            "repeating one fails duplicate_content (missing folder = none)"
        ),
    )


def run_exp_validate_cli(args: argparse.Namespace) -> None:
    """Dispatch ``fplt exp validate``.

    Args:
        args: Parsed argparse namespace.
    """
    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else get_settings().data_dir
    )
    config = load_loop_config(Path(args.config) if args.config is not None else None)
    specs: list[Path]
    if args.spec is not None:
        specs = [Path(args.spec)]
    else:
        specs = iter_proposal_specs()
        if not specs:
            print("no proposal specs under configs/experiments/proposals/; ok")
            return

    open_dir: Path | None = args.open_proposals
    open_proposals: list[Path] = []
    if open_dir is not None and open_dir.is_dir():
        open_proposals = sorted(open_dir.rglob("*.yaml"))
    failed = 0
    # B4: loop.max_proposals per gameweek, counted over each spec's folder.
    caps: dict[Path, list[ValidationIssue]] = {}
    for folder in sorted({path.parent for path in specs}):
        caps.update(proposal_cap_issues(iter_proposal_specs(folder), config))
    for spec_path in specs:
        try:
            result = validate_proposal_path(
                spec_path,
                brief_path=Path(args.brief) if args.brief is not None else None,
                data_dir=data_dir,
                register_path=(
                    Path(args.register) if args.register is not None else None
                ),
                loop_config=config,
                holdout_season=(
                    str(args.holdout_season)
                    if args.holdout_season is not None
                    else None
                ),
                require_brief=not bool(args.allow_missing_brief),
                open_proposals=open_proposals,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"{spec_path}: ERROR {exc}", file=sys.stderr)
            failed += 1
            continue
        for note in result.notes:
            print(f"{spec_path}: {note}")
        issues = [*result.issues, *caps.get(spec_path, [])]
        if not issues:
            print(f"{spec_path}: ok ({len(result.pipeline_hashes)} treatment hash(es))")
            continue
        failed += 1
        for issue in issues:
            print(f"{spec_path}: {issue.rule}: {issue.message}", file=sys.stderr)
    if failed:
        raise SystemExit(1)


__all__ = [
    "register_exp_validate_parser",
    "run_exp_validate_cli",
]
