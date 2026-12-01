"""Breadcrumbs for long CLI runs: heartbeat, SIGTERM note, failure summary (#558).

A hosted runner that is killed mid-phase used to leave no trace of what it was
doing. ``run_guard`` wraps a CLI entry point and

* logs ``still running: phase=… elapsed=… rss=… of … GiB`` every
  ``FPLT_HEARTBEAT_SECONDS`` (default 60; ``0`` disables) from a daemon thread,
  at WARNING once RSS reaches 85% of total RAM;
* logs ``received SIGTERM during phase=…`` and chains to the previous handler;
* ends with ``FAILED in phase=…: Type: message (after Ns)`` on error and always
  with a ``<command> summary`` block.

Everything here is exception-safe: a failure in sampling or logging never
fails, delays or hangs the run.
"""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from types import FrameType

from fplt.utils.timing import (
    current_max_rss_kb,
    current_phase,
    current_phase_elapsed,
    failed_phase,
    open_phases,
    phase_history,
    reset_phase_tracking,
)

logger = logging.getLogger(__name__)

HEARTBEAT_ENV = "FPLT_HEARTBEAT_SECONDS"
DEFAULT_HEARTBEAT_S = 60.0
RSS_WARN_FRACTION = 0.85
_KIB_PER_GIB = 1024 * 1024


def read_rss_kb(proc_statm: str = "/proc/self/statm") -> int | None:
    """Return current resident set size in KiB, or ``None`` if unknown.

    Reads ``/proc`` (current RSS) and falls back to the process high-water
    mark where ``/proc`` is absent (macOS). Never raises.
    """
    try:
        with open(proc_statm, encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") // 1024
    except Exception:  # noqa: BLE001
        return _peak_rss_kb()


def _peak_rss_kb() -> int | None:
    try:
        return current_max_rss_kb() or None
    except Exception:  # noqa: BLE001
        return None


def total_ram_kb(proc_meminfo: str = "/proc/meminfo") -> int | None:
    """Return ``MemTotal`` in KiB from ``/proc/meminfo``, or ``None``."""
    try:
        with open(proc_meminfo, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1])
    except Exception:  # noqa: BLE001
        return None
    return None


def _gib(kb: int | None) -> str:
    return "?" if kb is None else f"{kb / _KIB_PER_GIB:.1f}"


def describe_state(started: float) -> tuple[str, bool]:
    """Describe phase / elapsed / memory for a breadcrumb line.

    Args:
        started: ``time.monotonic()`` value when the run began.

    Returns:
        ``(text, over_threshold)``; ``over_threshold`` is True when RSS is at or
        above ``RSS_WARN_FRACTION`` of total RAM.
    """
    rss = read_rss_kb()
    total = total_ram_kb()
    phase = current_phase() or "-"
    phase_s = current_phase_elapsed()
    text = f"phase={phase}"
    if phase_s is not None:
        text += f" phase_elapsed={phase_s:.0f}s"
    text += f" elapsed={time.monotonic() - started:.0f}s rss={_gib(rss)} GiB"
    if total is not None:
        text += f" of {_gib(total)} GiB"
    over = rss is not None and total is not None and rss >= RSS_WARN_FRACTION * total
    return text, over


def heartbeat_interval(environ: Mapping[str, str] | None = None) -> float | None:
    """Resolve the heartbeat period in seconds; ``None`` means disabled.

    ``FPLT_HEARTBEAT_SECONDS`` wins (``0`` disables, junk falls back to the
    default). Under pytest with the variable unset the heartbeat is off so the
    suite never spawns threads.
    """
    env = os.environ if environ is None else environ
    raw = env.get(HEARTBEAT_ENV, "").strip()
    if not raw:
        return None if env.get("PYTEST_CURRENT_TEST") else DEFAULT_HEARTBEAT_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_HEARTBEAT_S
    return value if value > 0 else None


class Heartbeat:
    """Daemon thread that logs a ``still running`` line every ``interval_s``."""

    def __init__(self, interval_s: float, *, started: float | None = None) -> None:
        """Create (but do not start) a heartbeat.

        Args:
            interval_s: Seconds between lines.
            started: ``time.monotonic()`` of the run start (default: now).
        """
        self.interval_s = interval_s
        self.started = time.monotonic() if started is None else started
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="fplt-heartbeat", daemon=True
        )

    def start(self) -> None:
        """Start the daemon thread."""
        self._thread.start()

    def stop(self) -> None:
        """Signal the thread and wait briefly for it (never blocks the run)."""
        self._stop.set()
        with suppress(Exception):
            if self._thread.is_alive():
                self._thread.join(timeout=2.0)

    def beat(self) -> None:
        """Log one heartbeat line; never raises."""
        try:
            text, over = describe_state(self.started)
            if over:
                logger.warning(
                    "still running: %s (RSS at or above %d%% of RAM; OOM kill risk)",
                    text,
                    int(RSS_WARN_FRACTION * 100),
                )
            else:
                logger.info("still running: %s", text)
        except Exception:  # noqa: BLE001 — a heartbeat must never fail the run
            return

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self.beat()


def install_sigterm_logger(
    started: float, on_term: Callable[[], None] | None = None
) -> Callable[[], None]:
    """Log phase / elapsed / RSS on SIGTERM, then chain to the old handler.

    Args:
        started: ``time.monotonic()`` of the run start.
        on_term: Optional callback (e.g. print the run summary) run after the
            breadcrumb and before chaining; exceptions are swallowed.

    Returns:
        A callable that restores the previous handler. A no-op when the handler
        cannot be installed (not the main thread, unsupported platform).
    """
    try:
        previous = signal.getsignal(signal.SIGTERM)

        def handler(signum: int, frame: FrameType | None) -> None:
            with suppress(Exception):
                text, _ = describe_state(started)
                logger.error("received SIGTERM during %s", text)
                if on_term is not None:
                    on_term()
            if callable(previous):
                previous(signum, frame)
            elif previous == signal.SIG_IGN:
                return
            else:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
                os.kill(os.getpid(), signal.SIGTERM)

        signal.signal(signal.SIGTERM, handler)
    except Exception:  # noqa: BLE001 — e.g. ValueError off the main thread
        return lambda: None

    def restore() -> None:
        with suppress(Exception):
            signal.signal(signal.SIGTERM, previous)

    return restore


@dataclass
class RunGuard:
    """State shared with the caller of ``run_guard``.

    Attributes:
        command: Name used in the summary title (e.g. ``ops-tick``).
        details: Extra summary lines the caller sets once it has a result.
        started: ``time.monotonic()`` at entry.
    """

    command: str
    details: list[str] = field(default_factory=list[str])
    started: float = field(default_factory=time.monotonic)
    _summarised: bool = False

    def summary_lines(self, status: str) -> list[str]:
        """Build the summary block (phases ran / failed / still open)."""
        history = phase_history()
        ok = [f"{n} {s:.0f}s" for n, s, good in history if good and "/" not in n]
        bad = [f"{n} {s:.0f}s" for n, s, good in history if not good]
        lines = [
            f"{self.command} summary: status={status} "
            f"wall={time.monotonic() - self.started:.0f}s",
            f"  phases ok:     {', '.join(ok) or 'none'}",
            f"  phases failed: {', '.join(bad) or 'none'}",
            f"  still open:    {', '.join(open_phases()) or 'none'}",
        ]
        lines.extend(f"  {line}" for line in self.details)
        return lines

    def log_summary(self, status: str) -> None:
        """Log the summary block once; never raises."""
        if self._summarised:
            return
        self._summarised = True
        with suppress(Exception):
            logger.info("\n".join(self.summary_lines(status)))


def failure_text(exc: BaseException, started: float) -> str:
    """Return ``FAILED in phase=…: Type: message (after Ns)`` for ``exc``."""
    cause = exc.__cause__ if isinstance(exc, SystemExit) and exc.__cause__ else exc
    phase = failed_phase() or current_phase() or "-"
    message = str(cause) or "(no message)"
    if isinstance(cause, SystemExit):
        message = f"exit code {cause.code}"
    return (
        f"FAILED in phase={phase}: {type(cause).__name__}: {message} "
        f"(after {time.monotonic() - started:.0f}s)"
    )


@contextmanager
def run_guard(command: str) -> Iterator[RunGuard]:
    """Wrap a CLI entry point with heartbeat, SIGTERM note and summaries.

    Args:
        command: Label for the summary block (``ops-tick``, ``curate`` …).

    Yields:
        A ``RunGuard`` whose ``details`` the caller may fill for the summary.
    """
    # A fresh run must not inherit phases / failures tracked by earlier code.
    reset_phase_tracking()
    guard = RunGuard(command)
    beat: Heartbeat | None = None
    restore: Callable[[], None] = lambda: None  # noqa: E731
    with suppress(Exception):  # breadcrumbs are best effort
        interval = heartbeat_interval()
        if interval is not None:
            beat = Heartbeat(interval, started=guard.started)
            beat.start()
    restore = install_sigterm_logger(
        guard.started, lambda: guard.log_summary("KILLED (SIGTERM)")
    )
    status = "ok"
    failure: str | None = None
    try:
        yield guard
    except BaseException as exc:
        if not (isinstance(exc, SystemExit) and exc.code in (None, 0)):
            status = "FAILED"
            with suppress(Exception):
                failure = failure_text(exc, guard.started)
        raise
    finally:
        if beat is not None:
            beat.stop()
        restore()
        guard.log_summary(status)
        if failure is not None:
            # Last line of the log: what failed, where, and after how long.
            with suppress(Exception):
                logger.log(logging.ERROR, failure)
