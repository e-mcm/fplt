"""CLI wiring for ``fplt loop auto-run`` (B4 step 3, experiment-loop §4.2)."""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fplt.data.remote import RemoteError
from fplt.loop.auto_run import format_decision, plan_auto_runs, pull_budget_ledger
from fplt.loop.config import load_loop_config
from fplt.loop.runner import load_budget
from fplt.schemas.loop_budget import BudgetLedger
from fplt.settings import get_settings


def register_auto_run_parser(
    loop_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt loop auto-run`` under the ``loop`` subparsers."""
    parser = loop_sub.add_parser(
        "auto-run",
        parents=[log_flags],
        help=(
            "Plan which merged proposals to dispatch to experiment.yml "
            "(auto_run gate, validate, weekly GHA budget); prints dispatch= / "
            "skip= lines"
        ),
    )
    parser.add_argument("specs", nargs="*", type=Path, help="Proposal YAMLs merged")
    parser.add_argument(
        "--budget",
        type=Path,
        help="Local budget.json (default: pull status/experiments/ from fplt-lab)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Override configs/loop.yaml",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (where the budget is pulled)",
    )


def run_auto_run_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt loop auto-run``.

    With ``auto_run: false`` nothing is read from R2 and every spec is
    skipped. Exit code is 0 whether or not anything is dispatched; the
    workflow dispatches the ``dispatch=`` lines.

    Raises:
        SystemExit: The budget could not be read (code 1).
    """
    from fplt.store.pull_experiments import require_lab_remote

    config = load_loop_config(Path(args.config) if args.config is not None else None)
    specs = [Path(spec) for spec in args.specs]
    if not config.auto_run:
        print("auto_run=false (configs/loop.yaml): nothing is dispatched")
        ledger = BudgetLedger()
    else:
        try:
            if args.budget is not None:
                ledger = load_budget(Path(args.budget))
            else:
                data_dir = (
                    Path(args.data_dir)
                    if args.data_dir is not None
                    else get_settings().data_dir
                )
                ledger = pull_budget_ledger(data_dir, require_lab_remote())
        except (OSError, ValueError, RemoteError) as exc:
            print(f"auto-run: cannot read the budget: {exc}", file=sys.stderr)
            raise SystemExit(1) from exc
    decisions = plan_auto_runs(
        specs, config=config, ledger=ledger, now=datetime.now(UTC)
    )
    if not decisions:
        print("auto-run: no proposals added")
    for decision in decisions:
        print(format_decision(decision))


__all__ = ["register_auto_run_parser", "run_auto_run_cli"]
