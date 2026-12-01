"""CLI wiring for ``fplt exp publish`` (loop #447, runner step 4-5).

Pushes a finished experiment to ``fplt-lab`` only, updates the weekly budget
ledger and the idea-register update log, and sends the ntfy summary.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.data.remote import Remote, RemoteError, r2_credentials_complete
from fplt.loop.exp_delivery import add_report_args, notify_secrets, report_expire
from fplt.loop.runner import publish_experiment
from fplt.settings import get_settings


def register_exp_publish_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp publish`` under the exp subparsers."""
    pub = exp_sub.add_parser(
        "publish",
        parents=[log_flags],
        help="Push an experiment to fplt-lab, update budget + register, ntfy (#447)",
    )
    pub.add_argument("experiment_id", help="Finished experiment id")
    pub.add_argument("--spec", required=True, help="Spec the runner executed")
    pub.add_argument(
        "--minutes", type=float, required=True, help="Wall-clock minutes consumed"
    )
    pub.add_argument("--data-dir", type=Path, help="Override FPLT_DATA_DIR")
    add_report_args(pub, no_report=True)


def run_exp_publish_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt exp publish``; exit 1 when the lab bucket is unusable."""
    cfg = get_settings()
    data_dir = Path(args.data_dir) if args.data_dir is not None else cfg.data_dir
    lab = None
    if cfg.lab_bucket and r2_credentials_complete(cfg):
        lab = Remote.from_settings(cfg, bucket=cfg.lab_bucket)
    if lab is None:
        print(
            "fplt exp publish requires FPLT_LAB_BUCKET and FPLT_R2_*", file=sys.stderr
        )
        raise SystemExit(1)
    ntfy = cfg.ntfy_url.get_secret_value() if cfg.ntfy_url else None
    try:
        line = publish_experiment(
            data_dir,
            str(args.experiment_id),
            spec=str(args.spec),
            minutes=float(args.minutes),
            lab=lab,
            ntfy_url=ntfy,
            report_expire=report_expire(args),
            secrets=notify_secrets(cfg),
        )
    except (RemoteError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(line)
