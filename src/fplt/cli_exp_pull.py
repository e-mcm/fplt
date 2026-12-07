"""CLI wiring for ``fplt exp pull-control-runs`` (power gate in GHA).

``experiment.yml`` stays thin: one step pulls, read-only from ``fplt-lab``,
the earlier backtest runs the spec's power estimate reads, so ``fplt exp run``
checks the gate on a fresh runner instead of finding no estimate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.settings import get_settings


def add_exp_pull_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp pull-control-runs <spec>`` under ``exp``."""
    parser = exp_sub.add_parser(
        "pull-control-runs",
        parents=[log_flags],
        help=(
            "Pull (read-only, FPLT_LAB_BUCKET) the earlier backtest runs the "
            "spec's power gate reads, with their catalog rows"
        ),
    )
    parser.add_argument("spec", help="EvalSpec or proposal stem / path")
    parser.add_argument(
        "--evals-dir",
        type=Path,
        help="Override configs/evals when a stem is passed",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (default: settings.data_dir)",
    )


def run_exp_pull_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt exp pull-control-runs`` and print one summary line.

    Raises:
        SystemExit: The spec does not load, the lab remote is not configured,
            or a transfer failed (code 1).
    """
    from fplt.data.remote import RemoteError
    from fplt.store.pull_control_runs import power_run_targets, pull_control_runs
    from fplt.store.pull_experiments import require_lab_remote

    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else get_settings().data_dir
    )
    evals_dir = Path(args.evals_dir) if args.evals_dir is not None else None
    try:
        targets = power_run_targets(str(args.spec), evals_dir=evals_dir)
        run_ids = pull_control_runs(data_dir, require_lab_remote(), targets)
    except (FileNotFoundError, KeyError, ValueError, RemoteError) as exc:
        print(f"exp pull-control-runs: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(
        f"control runs pull: labels={list(targets.spec_labels)} "
        f"seasons={list(targets.seasons)} runs={list(run_ids)}"
    )


__all__ = ["add_exp_pull_parser", "run_exp_pull_cli"]
