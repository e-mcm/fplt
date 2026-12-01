"""CLI wiring for ``fplt exp summary`` (render a finished experiment's report)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.data.remote import RemoteError, pull
from fplt.loop.exp_report import safe_render_report
from fplt.settings import get_settings
from fplt.store.experiments import experiment_dir
from fplt.store.pull_experiments import require_lab_remote


def register_exp_summary_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp summary`` under the exp subparsers."""
    cmd = exp_sub.add_parser(
        "summary",
        parents=[log_flags],
        help="Render the phone summary (text + HTML) of a finished experiment",
    )
    cmd.add_argument("experiment_id", help="Finished experiment id")
    cmd.add_argument(
        "--pull",
        action="store_true",
        help="Read-only pull of experiments/exp=<id>/ from fplt-lab first",
    )
    cmd.add_argument("--out", type=Path, help="Write report.html + summary.txt here")
    cmd.add_argument("--data-dir", type=Path, help="Override FPLT_DATA_DIR")


def run_exp_summary_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt exp summary``: print the text body, optionally write files."""
    cfg = get_settings()
    data_dir = Path(args.data_dir) if args.data_dir is not None else cfg.data_dir
    exp_id = str(args.experiment_id)
    try:
        if args.pull:
            pull(
                require_lab_remote(cfg),
                f"experiments/exp={exp_id}",
                experiment_dir(data_dir, exp_id),
            )
        rendered = safe_render_report(data_dir, exp_id)
    except (RemoteError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    if rendered is None:
        print(f"could not render a report for {exp_id}", file=sys.stderr)
        raise SystemExit(1)
    if args.out is not None:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "report.html").write_text(rendered.html, encoding="utf-8")
        (Path(args.out) / "summary.txt").write_text(rendered.text, encoding="utf-8")
    print(rendered.text, end="")
