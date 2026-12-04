"""Write, summarise and alert on a curated-store audit report (#609).

``fplt data audit`` runs ``fplt.data.audit.run_audit`` and hands the
``DataAuditSchema`` report to these helpers: a parquet under ``status/``
(the rewritable, derived prefix), a text summary, GitHub workflow
annotations, and an ntfy alert for failing checks.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from urllib.request import Request

import polars as pl

from fplt.automation.notify import notify
from fplt.automation.runbook import DATA_AUDIT
from fplt.data.audit import worst_status
from fplt.schemas.data_audit import DataAuditSchema

DATA_AUDIT_RELATIVE = Path("status") / "data_audit"
_REPORT_NAME = "latest.parquet"
_Post = Callable[[Request], object]


def audit_report_dir(data_dir: Path) -> Path:
    """Default report directory: ``<data_dir>/status/data_audit``."""
    return data_dir / DATA_AUDIT_RELATIVE


def write_audit_report(report: pl.DataFrame, out_dir: Path) -> Path:
    """Validate ``report`` (``DataAuditSchema``) and write ``latest.parquet``.

    Returns:
        Path of the written parquet (replaced on every run; derived data).
    """
    DataAuditSchema.validate(report)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / _REPORT_NAME
    report.write_parquet(path)
    return path


def _problems(report: pl.DataFrame, statuses: tuple[str, ...]) -> list[str]:
    rows = report.filter(pl.col("status").is_in(statuses)).sort(
        ["status", "check", "table"]
    )
    lines: list[str] = []
    for row in rows.iter_rows(named=True):
        season = f" {row['season']}" if row["season"] is not None else ""
        lines.append(
            f"{row['status'].upper()} {row['check']} {row['table']}{season}: "
            f"{row['metric']:g} (warn>{row['warn_threshold']:g} "
            f"fail>{row['fail_threshold']:g}) {row['detail']}"
        )
    return lines


def format_audit_summary(report: pl.DataFrame) -> str:
    """One header line with status counts, then one line per warn / fail row."""
    counts = {s: report.filter(pl.col("status") == s).height for s in ("ok", "warn")}
    fails = report.height - counts["ok"] - counts["warn"]
    stamp = report["available_at"][0] if report.height else "n/a"
    header = (
        f"data audit: worst={worst_status(report)} ok={counts['ok']} "
        f"warn={counts['warn']} fail={fails} at={stamp}"
    )
    lines = [header, *(f"  {line}" for line in _problems(report, ("fail", "warn")))]
    return "\n".join(lines) + "\n"


def _escape(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def github_annotations(report: pl.DataFrame) -> list[str]:
    """``::warning`` / ``::error`` workflow commands for warn / fail rows."""
    commands: list[str] = []
    for line in _problems(report, ("fail", "warn")):
        level = "error" if line.startswith("FAIL") else "warning"
        commands.append(f"::{level} title=fplt data audit::{_escape(line)}")
    return commands


def notify_audit_failure(
    report: pl.DataFrame, url: str | None, post: _Post | None = None
) -> bool:
    """POST one ntfy alert listing failing checks; no-op without fails or URL.

    Warn rows only annotate the workflow run: the audit runs after every
    curate build and has no alert-once state yet, so warn-level ntfy would
    repeat every 15 minutes.

    Returns:
        True when an alert was sent.
    """
    lines = _problems(report, ("fail",))
    if not lines or not url:
        return False
    message = "\n".join(lines) + "\ninspect: uv run fplt data audit"
    return notify(
        url, "fplt data audit failed", message, post=post, runbook_anchor=DATA_AUDIT
    )
