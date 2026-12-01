"""Deliver an experiment summary to the phone: ntfy body + pre-signed report link.

The text body goes in the ntfy message; the HTML report is uploaded once to
``fplt-lab`` (``experiments/exp=<id>/results/report.html``, write-once) and a
time-limited pre-signed GET URL is attached as the ntfy ``Click`` target.
Pre-signed links beat ntfy attachments here: ntfy.sh limits an attachment to
15 MB and keeps it for 3 hours, while a link lives up to 7 days and costs no
ntfy quota. The URL is a bearer link to that one object, is sent only to the
(secret) ntfy topic and is never logged. Every failure degrades to a plainer
message; nothing here may fail ``fplt exp publish``.
"""

from __future__ import annotations

import argparse
import logging
import tempfile
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from urllib.request import Request

from fplt.automation.notify import notify
from fplt.automation.runbook import OPS_03_WORKFLOW_FAILURE
from fplt.data.remote import MAX_PRESIGN, Remote, lsf, presign_get, push
from fplt.loop.exp_report import safe_render_report
from fplt.settings import Settings, secret_value

logger = logging.getLogger(__name__)

DEFAULT_EXPIRE = MAX_PRESIGN
REPORT_NAME = "report.html"


def _hours(text: str) -> float:
    """Parse ``--report-expire-hours``; 1 minute to 7 days."""
    try:
        value = float(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from exc
    if not 1 / 60 <= value <= MAX_PRESIGN.total_seconds() / 3600:
        raise argparse.ArgumentTypeError("must be between 0.017 and 168 hours")
    return value


def add_report_args(
    parser: argparse.ArgumentParser, *, no_report: bool = False
) -> None:
    """Add ``--report-expire-hours`` (and optionally ``--no-report``) to a parser."""
    parser.add_argument(
        "--report-expire-hours",
        type=_hours,
        default=DEFAULT_EXPIRE.total_seconds() / 3600,
        help="Lifetime of the pre-signed report link in hours (max 168, default 168)",
    )
    if no_report:
        parser.add_argument(
            "--no-report",
            action="store_true",
            help="Send only the one-line ntfy message (no report upload or link)",
        )


def report_expire(args: argparse.Namespace) -> timedelta | None:
    """Return the link lifetime from parsed args (``None`` with ``--no-report``)."""
    if getattr(args, "no_report", False):
        return None
    return timedelta(hours=float(args.report_expire_hours))


def notify_secrets(settings: Settings) -> tuple[str, ...]:
    """Return configured secrets to scrub from the rendered summary."""
    found = (
        secret_value(settings.r2_access_key_id),
        secret_value(settings.r2_secret_access_key),
        secret_value(settings.ntfy_url),
    )
    return tuple(s for s in found if s)


def report_key(experiment_id: str) -> str:
    """Return the lab object key of an experiment's HTML report."""
    return f"experiments/exp={experiment_id}/results/{REPORT_NAME}"


def upload_report(lab: Remote, experiment_id: str, html_text: str) -> str:
    """Upload ``report.html`` once (write-once) and return its object key.

    An existing report is kept as is (never overwritten), so re-sending a
    summary reuses the stored page.

    Args:
        lab: The ``fplt-lab`` remote.
        experiment_id: Finished experiment.
        html_text: Rendered HTML.

    Returns:
        The object key.

    Raises:
        ValueError: ``lab`` is not a lab-kind remote.
        RemoteError: A transfer failed.
    """
    if lab.kind != "lab":
        raise ValueError(f"reports upload to the lab bucket; got {lab.kind!r}")
    key = report_key(experiment_id)
    folder = key.rsplit("/", 1)[0]
    if REPORT_NAME not in lsf(lab, folder, recursive=False):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / REPORT_NAME).write_text(html_text, encoding="utf-8")
            push(lab, Path(tmp), folder)
    return key


def send_summary(
    lab: Remote,
    data_dir: Path,
    experiment_id: str,
    *,
    ntfy_url: str | None,
    title: str,
    spec: str | None = None,
    minutes: float | None = None,
    expire: timedelta = DEFAULT_EXPIRE,
    secrets: tuple[str, ...] = (),
    post: Callable[[Request], object] | None = None,
) -> bool:
    """Render, upload, pre-sign and send the summary; never raises.

    Falls back to a text-only message when the upload or pre-signing fails.

    Args:
        lab: The ``fplt-lab`` remote (the only remote written).
        data_dir: Local data root holding the experiment.
        experiment_id: Finished experiment.
        ntfy_url: ntfy topic; ``None`` sends nothing.
        title: ntfy title (the one-line verdict).
        spec: Spec name for the report header.
        minutes: Job minutes, when known.
        expire: Link lifetime (at most 7 days).
        secrets: Strings to redact from the rendered text.
        post: ntfy HTTP sender override (tests).

    Returns:
        True when a summary message was sent; False when rendering or the send
        failed, or there is no topic, so the caller sends its one-liner.
    """
    if not ntfy_url:
        return False
    rendered = safe_render_report(
        data_dir, experiment_id, spec=spec, minutes=minutes, secrets=secrets
    )
    if rendered is None:
        return False
    link: str | None = None
    try:
        link = presign_get(
            lab,
            upload_report(lab, experiment_id, rendered.html),
            expire=expire,
        )
    except Exception as exc:  # noqa: BLE001 - degrade to text-only
        logger.warning("exp report link unavailable: %s", type(exc).__name__)
    try:
        return notify(
            ntfy_url,
            title,
            rendered.text,
            post,
            click=link,
            runbook_anchor=OPS_03_WORKFLOW_FAILURE,
        )
    except Exception as exc:  # noqa: BLE001 - caller falls back to the one-liner
        logger.warning("exp summary ntfy failed: %s", type(exc).__name__)
        return False


__all__ = [
    "DEFAULT_EXPIRE",
    "add_report_args",
    "notify_secrets",
    "report_expire",
    "report_key",
    "send_summary",
    "upload_report",
]
