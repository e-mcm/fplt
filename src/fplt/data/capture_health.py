"""Separate healthy \"nothing new\" captures from source-unavailable runs.

Capture jobs must not look green when the upstream is down: heartbeat pings
and exit 0 would hide an outage. This helper records a consecutive-unavailable
counter under ``status/<source>_unavailable.json`` (rewritable ``status/``
prefix), emits a GitHub ``::warning::``, suppresses the heartbeat, and exits
non-zero after ``unavailable_threshold`` consecutive failures.

A third state, ``skipped_no_credentials``, covers a capture whose API key is
not configured: the job stays green (exit 0, so no ntfy on every run) but the
heartbeat is suppressed and ``credentials_alert`` is true on the first such
run only, so the workflow alerts once.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLD = 3
_THRESHOLD_ENV = "FPLT_CAPTURE_UNAVAILABLE_THRESHOLD"
_THRESHOLD_LINE = re.compile(r"^unavailable_threshold\s*:\s*(\d+)\s*(?:#.*)?$")
_STALE_HOURS_LINE = re.compile(r"^fixtures_stale_hours\s*:\s*(\d+)\s*(?:#.*)?$")
DEFAULT_FIXTURES_STALE_HOURS = 6
STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"
STATUS_SKIPPED_NO_CREDENTIALS = "skipped_no_credentials"


@dataclass(frozen=True)
class CaptureHealthResult:
    """Decision for one capture attempt after updating unavailable state."""

    source: str
    available: bool
    consecutive_unavailable: int
    threshold: int
    ping_heartbeat: bool
    exit_code: int
    status_path: Path
    message: str
    status: str = STATUS_OK
    credentials_alert: bool = False


def default_config_path() -> Path:
    """Return the repo ``configs/ops/capture_health.yaml`` path."""
    root = Path(__file__).resolve().parents[3]
    return root / "configs" / "ops" / "capture_health.yaml"


def load_unavailable_threshold(path: Path | None = None) -> int:
    """Load ``unavailable_threshold`` from YAML, env, or the default.

    Precedence: ``FPLT_CAPTURE_UNAVAILABLE_THRESHOLD`` env, then ``path``
    (default ``configs/ops/capture_health.yaml``), then ``DEFAULT_THRESHOLD``.

    Args:
        path: Optional YAML path. Missing file falls through to the default.

    Returns:
        Positive integer threshold of consecutive unavailable runs.
    """
    raw = os.environ.get(_THRESHOLD_ENV, "").strip()
    if raw:
        value = int(raw)
        if value < 1:
            raise ValueError(f"{_THRESHOLD_ENV} must be >= 1, got {value}")
        return value
    cfg = path if path is not None else default_config_path()
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            match = _THRESHOLD_LINE.match(line.strip())
            if match is not None:
                value = int(match.group(1))
                if value < 1:
                    raise ValueError(
                        f"unavailable_threshold must be >= 1 in {cfg}, got {value}"
                    )
                return value
    return DEFAULT_THRESHOLD


def load_fixtures_stale_hours(path: Path | None = None) -> int:
    """Load ``fixtures_stale_hours`` (football_data ``fixtures.csv`` alert age).

    Args:
        path: Optional YAML path (default ``configs/ops/capture_health.yaml``).

    Returns:
        Hours; ``DEFAULT_FIXTURES_STALE_HOURS`` when the key is absent.

    Raises:
        ValueError: The configured value is below 1.
    """
    cfg = path if path is not None else default_config_path()
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            match = _STALE_HOURS_LINE.match(line.strip())
            if match is not None:
                value = int(match.group(1))
                if value < 1:
                    raise ValueError(
                        f"fixtures_stale_hours must be >= 1 in {cfg}, got {value}"
                    )
                return value
    return DEFAULT_FIXTURES_STALE_HOURS


def status_filename(source: str) -> str:
    """Return ``<source>_unavailable.json`` for a capture source key."""
    key = source.strip().lower().replace(" ", "_")
    if not key or "/" in key or ".." in key:
        raise ValueError(f"invalid capture source name: {source!r}")
    return f"{key}_unavailable.json"


def status_path(status_dir: Path, source: str) -> Path:
    """Return the local path for ``source``'s unavailable counter file."""
    return status_dir / status_filename(source)


def load_unavailable_state(path: Path) -> dict[str, Any] | None:
    """Load a status JSON object, or ``None`` when the file is missing.

    Args:
        path: Path to ``status/<source>_unavailable.json``.

    Returns:
        Parsed object, or ``None`` if ``path`` does not exist.

    Raises:
        ValueError: The file exists but is not a JSON object.
    """
    if not path.is_file():
        return None
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"status file must be a JSON object: {path}")
    return cast(dict[str, Any], payload)


def _write_state(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def emit_github_warning(message: str) -> None:
    """Emit a GitHub Actions warning annotation (plain text locally)."""
    # Annotations must be a single line; collapse newlines. Write to stdout
    # (not logging) so Actions parses the ``::warning::`` token.
    clean = " ".join(message.split())
    sys.stdout.write(f"::warning::{clean}\n")
    sys.stdout.flush()


def set_github_output(name: str, value: str) -> None:
    """Append ``name=value`` to ``GITHUB_OUTPUT`` when running in Actions."""
    target = os.environ.get("GITHUB_OUTPUT")
    if not target:
        return
    with Path(target).open("a", encoding="utf-8") as handle:
        handle.write(f"{name}={value}\n")


def apply_github_outputs(result: CaptureHealthResult) -> None:
    """Write ``source_ok`` / ``ping_heartbeat`` / ``credentials_alert`` outputs."""
    ok = "true" if result.available else "false"
    ping = "true" if result.ping_heartbeat else "false"
    alert = "true" if result.credentials_alert else "false"
    set_github_output("source_ok", ok)
    set_github_output("ping_heartbeat", ping)
    set_github_output("credentials_alert", alert)


def record_capture_outcome(
    *,
    source: str,
    status_dir: Path,
    available: bool,
    reason: str = "",
    threshold: int | None = None,
    now: datetime | None = None,
    emit_warning: bool = True,
) -> CaptureHealthResult:
    """Update unavailable state and return exit / heartbeat decisions.

    Args:
        source: Capture source key (``understat``, ``api_football``, …).
        status_dir: Local directory mirroring R2 ``status/``.
        available: True when the source responded usefully (including
            nothing-new). False when the source was unreachable / erroring.
        reason: Human-readable cause when ``available`` is false.
        threshold: Consecutive-unavailable limit before non-zero exit.
            Defaults to :func:`load_unavailable_threshold`.
        now: Clock for ``updated_at`` (UTC). Defaults to wall clock.
        emit_warning: When true, print ``::warning::`` on unavailable.

    Returns:
        :class:`CaptureHealthResult` with exit code and heartbeat flag.
    """
    limit = threshold if threshold is not None else load_unavailable_threshold()
    if limit < 1:
        raise ValueError(f"threshold must be >= 1, got {limit}")
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    path = status_path(status_dir, source)
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")

    if available:
        payload = {
            "source": source,
            "consecutive_unavailable": 0,
            "threshold": limit,
            "last_reason": "",
            "updated_at": stamp,
            "available": True,
            "status": STATUS_OK,
        }
        _write_state(path, payload)
        result = CaptureHealthResult(
            source=source,
            available=True,
            consecutive_unavailable=0,
            threshold=limit,
            ping_heartbeat=True,
            exit_code=0,
            status_path=path,
            message="source available",
        )
        apply_github_outputs(result)
        return result

    prior = load_unavailable_state(path)
    previous = 0
    if prior is not None:
        raw_count = prior.get("consecutive_unavailable", 0)
        previous = int(raw_count) if raw_count is not None else 0
    consecutive = previous + 1
    detail = reason.strip() or "source unavailable"
    payload = {
        "source": source,
        "consecutive_unavailable": consecutive,
        "threshold": limit,
        "last_reason": detail,
        "updated_at": stamp,
        "available": False,
        "status": STATUS_UNAVAILABLE,
    }
    _write_state(path, payload)
    message = f"{source} unavailable ({consecutive}/{limit} consecutive): {detail}"
    if emit_warning:
        emit_github_warning(message)
    exit_code = 1 if consecutive >= limit else 0
    if exit_code != 0:
        message = (
            f"{message}; threshold reached — failing the job "
            "(see docs/ops-runbook.md#source-unavailable)"
        )
        logger.error("%s", message)
    result = CaptureHealthResult(
        source=source,
        available=False,
        consecutive_unavailable=consecutive,
        threshold=limit,
        ping_heartbeat=False,
        exit_code=exit_code,
        status_path=path,
        message=message,
        status=STATUS_UNAVAILABLE,
    )
    apply_github_outputs(result)
    return result


def _utc(now: datetime | None) -> datetime:
    moment = now if now is not None else datetime.now(UTC)
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def record_capture_skipped_no_credentials(
    *,
    source: str,
    status_dir: Path,
    reason: str = "",
    now: datetime | None = None,
    emit_warning: bool = True,
) -> CaptureHealthResult:
    """Record a capture that never ran because its API credential is unset.

    Distinct from ``unavailable``: the upstream was never asked, so the
    consecutive-unavailable counter is left as it was and the job exits 0 (a
    missing key must not fail the job, and so ntfy, on every run). It is still
    a problem: ``source_ok`` is false, so the heartbeat is not pinged and the
    healthchecks.io check goes down once. ``credentials_alert`` is true only
    on the run that enters this state (``skipped_since`` is kept after that),
    so the workflow sends one ntfy until the key is set and a capture succeeds.

    Args:
        source: Capture source key (``api_football``).
        status_dir: Local directory mirroring R2 ``status/``.
        reason: Which credential is missing (names only, never values).
        now: Clock for ``updated_at`` (UTC). Defaults to wall clock.
        emit_warning: When true, print a ``::warning::`` annotation.

    Returns:
        :class:`CaptureHealthResult` with ``exit_code=0`` and no heartbeat.
    """
    moment = _utc(now)
    path = status_path(status_dir, source)
    stamp = moment.strftime("%Y-%m-%dT%H:%M:%SZ")
    prior = load_unavailable_state(path) or {}
    already = prior.get("status") == STATUS_SKIPPED_NO_CREDENTIALS
    since = str(prior.get("skipped_since") or stamp) if already else stamp
    raw_count = prior.get("consecutive_unavailable", 0)
    consecutive = int(raw_count) if raw_count is not None else 0
    raw_limit = prior.get("threshold")
    limit = int(raw_limit) if raw_limit is not None else DEFAULT_THRESHOLD
    detail = reason.strip() or "API credential not configured"
    _write_state(
        path,
        {
            "source": source,
            "status": STATUS_SKIPPED_NO_CREDENTIALS,
            "consecutive_unavailable": consecutive,
            "threshold": limit,
            "last_reason": detail,
            "updated_at": stamp,
            "skipped_since": since,
            "available": False,
        },
    )
    message = (
        f"{source} skipped: no credentials since {since} ({detail}); nothing is "
        "captured until the secret is set "
        "(see docs/ops-runbook.md#capture-skipped-no-credentials)"
    )
    if emit_warning:
        emit_github_warning(message)
    result = CaptureHealthResult(
        source=source,
        available=False,
        consecutive_unavailable=consecutive,
        threshold=limit,
        ping_heartbeat=False,
        exit_code=0,
        status_path=path,
        message=message,
        status=STATUS_SKIPPED_NO_CREDENTIALS,
        credentials_alert=not already,
    )
    apply_github_outputs(result)
    return result
