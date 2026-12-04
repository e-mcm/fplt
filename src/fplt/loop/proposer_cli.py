"""CLI wiring for ``fplt loop proposer`` (B4: scheduled proposer agent)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from fplt.loop.config import load_loop_config
from fplt.loop.proposer import (
    PROPOSALS_RELDIR,
    build_proposer_prompt,
    existing_proposals,
    latest_proposer_target,
    proposer_key_missing,
)
from fplt.settings import get_settings


def register_proposer_parser(
    loop_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt loop proposer`` under the ``loop`` subparsers."""
    parser = loop_sub.add_parser(
        "proposer",
        parents=[log_flags],
        help=(
            "Gate and plan the scheduled proposer agent "
            "(experiment-proposer.yml); prints skip= or target= lines"
        ),
    )
    parser.add_argument(
        "--gate-only",
        action="store_true",
        help="Only check the agent's API key (before any data pull)",
    )
    parser.add_argument("--season", help="Propose for this season (default: latest)")
    parser.add_argument("--gw", type=int, help="Propose for this GW (needs --season)")
    parser.add_argument("--prompt-out", type=Path, help="Write the agent prompt here")
    parser.add_argument("--config", type=Path, help="Override configs/loop.yaml")
    parser.add_argument(
        "--proposals-dir",
        type=Path,
        default=Path(PROPOSALS_RELDIR),
        help="Override configs/experiments/proposals",
    )


def run_proposer_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt loop proposer``.

    A missing API key, a missing brief or a GW that already has proposals
    prints ``skip=<reason>`` and exits 0, so the scheduled workflow stays green.

    Raises:
        SystemExit: Bad ``--season`` / ``--gw`` filter (code 1).
    """
    reason = proposer_key_missing(os.environ)
    if reason is not None:
        print(f"skip={reason}")
        return
    if args.gate_only:
        print("enabled=true")
        return
    data_dir = get_settings().data_dir
    try:
        target = latest_proposer_target(data_dir, season=args.season, gw=args.gw)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    if target is None:
        print(f"skip=no post-GW brief under {data_dir / 'runs'}")
        return
    existing = existing_proposals(target, Path(args.proposals_dir))
    if existing:
        print(
            f"skip={target.season} GW{target.gw} already has proposals: "
            + ", ".join(existing)
        )
        return
    config = load_loop_config(Path(args.config) if args.config is not None else None)
    prompt = build_proposer_prompt(
        target, max_proposals=config.max_proposals, data_dir=data_dir
    )
    if args.prompt_out is not None:
        Path(args.prompt_out).write_text(prompt, encoding="utf-8")
    print(f"target={target.season}-gw{target.gw}")
    print(f"run_id={target.run_id}")
    print(f"branch={target.branch}")


__all__ = ["register_proposer_parser", "run_proposer_cli"]
