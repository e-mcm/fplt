"""Readable GitHub Actions job report: summary markdown + workflow annotations.

Run as the final ``if: always()`` step of a workflow job::

    uv run python -m fplt.automation.ci_report --workflow ops-tick \\
        --console-log "$RUNNER_TEMP/console.log"

It reads only what the run already wrote (``data/timing/*.json``, the tee'd
console log, ``$CI_JOB_STATUS``), appends a short markdown block to
``$GITHUB_STEP_SUMMARY`` and prints ``::error`` / ``::warning`` commands so the
run page says what happened. It never raises and always exits 0: reporting must
not change a job's conclusion. All text passes through ``redact_text``.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fplt.utils.logging import redact_text
from fplt.utils.timing import SHARED_SUBPHASES, load_timing_records

logger = logging.getLogger(__name__)

_MAX_REASON = 300
_TAIL_LINES = 5
_LEVEL_RE = re.compile(r"^\S+ (WARNING|ERROR|CRITICAL) \[")
_LOG_LINE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\S+ [A-Z]+ \[")
_PHASE_RE = re.compile(r"\] (?:\{[^}]*\} )?phase (start|end): (\S+)")
_TIMEOUT_SLACK = 0.98


@dataclass(frozen=True)
class CiReport:
    """Everything the renderer needs, already extracted from run artifacts."""

    workflow: str
    outcome: str  # success | failed | cancelled | timed-out
    elapsed_min: float | None = None
    in_flight_phase: str | None = None
    final_line: str | None = None
    phases: Mapping[str, float] = field(default_factory=dict[str, float])
    problems: Sequence[str] = ()

    @property
    def reason(self) -> str:
        """One-line reason used for the annotation title."""
        where = f" in phase {self.in_flight_phase}" if self.in_flight_phase else ""
        mins = f" after {self.elapsed_min:.0f} min" if self.elapsed_min else ""
        if self.outcome == "success":
            return self.final_line or "succeeded"
        if self.outcome == "cancelled":
            return f"cancelled (runner shutdown or manual cancel){mins}{where}"
        if self.outcome == "timed-out":
            return f"hit the job timeout{mins}{where}"
        detail = self.problems[-1] if self.problems else self.final_line
        return f"failed{mins}{where}" + (f": {detail}" if detail else "")


def classify_outcome(
    status: str, *, elapsed_min: float | None, timeout_min: float | None
) -> str:
    """Map ``job.status`` (+ elapsed vs timeout) to a report outcome."""
    if status == "success":
        return "success"
    if status == "cancelled":
        if elapsed_min and timeout_min and elapsed_min >= timeout_min * _TIMEOUT_SLACK:
            return "timed-out"
        return "cancelled"
    return "failed"


def parse_console(text: str) -> tuple[str | None, str | None, list[str]]:
    """Extract ``(in_flight_phase, final_line, last WARNING/ERROR lines)``.

    ``final_line`` is the last non-empty line that is not a log record (the
    CLI's status line). The in-flight phase is the last ``phase start:`` with
    no later ``phase end:`` of the same name.
    """
    open_phases: list[str] = []
    final: str | None = None
    problems: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _PHASE_RE.search(line)
        if match:
            kind, name = match.groups()
            if kind == "start":
                open_phases.append(name)
            elif name in open_phases:
                open_phases.reverse()
                open_phases.remove(name)
                open_phases.reverse()
        if _LEVEL_RE.match(line):
            problems.append(line)
        elif not _LOG_LINE_RE.match(line) and not line.startswith("::"):
            final = line
    return (open_phases[-1] if open_phases else None, final, problems[-_TAIL_LINES:])


def load_phases(data_dir: Path, *, since_epoch: float | None) -> dict[str, float]:
    """Sum top-level phase seconds of timing records written since ``since_epoch``."""
    phases: dict[str, float] = {}
    for record in load_timing_records(data_dir):
        path = Path(str(record.get("_path", "")))
        if since_epoch is not None and path.stat().st_mtime < since_epoch:
            continue
        raw = record.get("phases")
        if not isinstance(raw, dict):
            continue
        for name, value in raw.items():  # pyright: ignore[reportUnknownVariableType]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if str(name) in SHARED_SUBPHASES or value <= 0:  # pyright: ignore[reportUnknownArgumentType]
                continue
            phases[str(name)] = phases.get(str(name), 0.0) + float(value)  # pyright: ignore[reportUnknownArgumentType]
    return phases


def render_summary(report: CiReport) -> str:
    """Render the markdown job summary."""
    lines = [f"### {report.workflow}: {report.outcome}", "", report.reason, ""]
    if report.phases:
        lines += ["| Phase | Seconds |", "| --- | ---: |"]
        ranked = sorted(report.phases.items(), key=lambda kv: kv[1], reverse=True)
        lines += [f"| `{name}` | {sec:.1f} |" for name, sec in ranked]
        lines.append("")
    elif report.outcome != "success":
        lines += ["_No timing artifact was written (run ended before finalize)._", ""]
    if report.problems:
        lines += ["Last warnings/errors:", "", "```text", *report.problems, "```", ""]
    return "\n".join(lines)


def _escape(text: str, *, prop: bool = False) -> str:
    out = text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    if prop:
        out = out.replace(":", "%3A").replace(",", "%2C")
    return out


def render_annotations(report: CiReport) -> list[str]:
    """Return ``::error`` / ``::warning`` workflow commands for the run page."""
    title = _escape(f"{report.workflow}: {report.reason}"[:_MAX_REASON], prop=True)
    body = _escape("; ".join(report.problems[-2:]) or report.reason)
    if report.outcome != "success":
        return [f"::error title={title}::{body}"]
    if report.problems:
        n = len(report.problems)
        return [
            f"::warning title={_escape(report.workflow, prop=True)}%3A {n} warning(s)::{body}"  # noqa: E501
        ]
    return []


def build_report(
    *,
    workflow: str,
    status: str,
    data_dir: Path,
    console_log: Path | None,
    started_epoch: float | None,
    timeout_min: float | None,
    now: float | None = None,
    secrets: Sequence[str] = (),
) -> CiReport:
    """Collect artifacts into a redacted ``CiReport``."""
    now = time.time() if now is None else now
    elapsed = (now - started_epoch) / 60 if started_epoch else None
    text = ""
    if console_log is not None and console_log.is_file():
        text = console_log.read_text(encoding="utf-8", errors="replace")
    phase, final, problems = parse_console(text)

    def scrub(value: str) -> str:
        return redact_text(value, secrets=secrets)

    return CiReport(
        workflow=workflow,
        outcome=classify_outcome(status, elapsed_min=elapsed, timeout_min=timeout_min),
        elapsed_min=elapsed,
        in_flight_phase=phase,
        final_line=scrub(final) if final else None,
        phases=load_phases(data_dir, since_epoch=started_epoch),
        problems=[scrub(p)[:_MAX_REASON] for p in problems],
    )


def emit(report: CiReport, *, summary_path: Path | None, out: Any = None) -> None:
    """Append the summary to ``summary_path`` (else stdout) and print annotations."""
    stream = sys.stdout if out is None else out
    text = render_summary(report)
    if summary_path is not None:
        with summary_path.open("a", encoding="utf-8") as handle:
            handle.write(text + "\n")
    else:
        print(text, file=stream)
    for command in render_annotations(report):
        print(command, file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point; always returns 0 (reporting never fails a job)."""
    parser = argparse.ArgumentParser(description="Write a readable GHA job report.")
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--console-log", type=Path)
    parser.add_argument("--timeout-minutes", type=float)
    args = parser.parse_args(argv)
    try:
        env = os.environ
        started = env.get("JOB_STARTED_AT", "").strip()
        secrets: list[str] = []
        try:
            from fplt.settings import get_settings

            secrets = get_settings().configured_secrets()
        except Exception:  # noqa: BLE001 — settings must not break reporting
            logger.debug("settings unavailable for redaction", exc_info=True)
        data_dir = Path(env.get("FPLT_DATA_DIR") or "data")
        report = build_report(
            workflow=args.workflow,
            status=env.get("CI_JOB_STATUS", "failure"),
            data_dir=data_dir,
            console_log=args.console_log,
            started_epoch=float(started) if started else None,
            timeout_min=args.timeout_minutes,
            secrets=secrets,
        )
        summary = env.get("GITHUB_STEP_SUMMARY")
        emit(report, summary_path=Path(summary) if summary else None)
    except Exception as exc:  # noqa: BLE001 — never fail the job
        print(f"::warning title=ci-report failed::{type(exc).__name__}")
    return 0


if __name__ == "__main__":  # pragma: no cover — module entry point
    raise SystemExit(main())
