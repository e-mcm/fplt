"""CLI wiring for ``fplt exp summary`` (render a finished experiment's report)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.data.remote import RemoteError, pull
from fplt.loop.exp_delivery import (
    DEFAULT_EXPIRE,
    add_report_args,
    notify_secrets,
    report_expire,
    send_summary,
)
from fplt.loop.exp_report import safe_render_report
from fplt.loop.runner import format_verdict_line, read_verdict
from fplt.settings import Settings, get_settings, secret_value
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
    cmd.add_argument(
        "--notify",
        action="store_true",
        help="Upload report.html to fplt-lab (write-once) and send the ntfy summary",
    )
    cmd.add_argument("--spec", help="Spec name for the report header and title")
    add_report_args(cmd)


def _notify(
    cfg: Settings, data_dir: Path, exp_id: str, args: argparse.Namespace
) -> bool:
    """Send the summary (upload + link + ntfy); False (with a message) on failure."""
    ntfy = secret_value(cfg.ntfy_url)
    if ntfy is None:
        print("fplt exp summary --notify requires FPLT_NTFY_URL", file=sys.stderr)
        return False
    verdict = read_verdict(data_dir, exp_id)
    spec = str(args.spec) if args.spec else "summary"
    sent = send_summary(
        require_lab_remote(cfg),
        data_dir,
        exp_id,
        ntfy_url=ntfy,
        title=format_verdict_line(exp_id, spec, verdict.overall if verdict else None),
        spec=args.spec,
        expire=report_expire(args) or DEFAULT_EXPIRE,
        secrets=notify_secrets(cfg),
    )
    if not sent:
        print(f"could not send the summary for {exp_id}", file=sys.stderr)
    return sent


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
        rendered = safe_render_report(data_dir, exp_id, spec=args.spec)
    except (RemoteError, FileNotFoundError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    if args.notify and not _notify(cfg, data_dir, exp_id, args):
        raise SystemExit(1)
    if rendered is None:
        print(f"could not render a report for {exp_id}", file=sys.stderr)
        raise SystemExit(1)
    if args.out is not None:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "report.html").write_text(rendered.html, encoding="utf-8")
        (Path(args.out) / "summary.txt").write_text(rendered.text, encoding="utf-8")
    print(rendered.text, end="")
