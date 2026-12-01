"""Heartbeat, SIGTERM breadcrumb, phase tracker and run summaries (#558)."""

from __future__ import annotations

import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from fplt.utils import breadcrumbs as bc
from fplt.utils.timing import (
    current_phase,
    current_phase_elapsed,
    failed_phase,
    open_phases,
    phase_history,
    reset_phase_tracking,
    timed_phase,
)


@pytest.fixture(autouse=True)
def _clean_tracker() -> None:
    reset_phase_tracking()
    yield
    reset_phase_tracking()


# --- phase tracker ----------------------------------------------------------


def test_current_phase_tracks_innermost_open_phase() -> None:
    assert current_phase() is None
    assert current_phase_elapsed() is None
    with timed_phase("plan"):
        with timed_phase("plan/price_forecast"):
            assert current_phase() == "plan/price_forecast"
            assert open_phases() == ["plan", "plan/price_forecast"]
            assert (current_phase_elapsed() or 0.0) >= 0.0
        assert current_phase() == "plan"
    assert current_phase() is None
    names = [n for n, _, ok in phase_history() if ok]
    assert names == ["plan/price_forecast", "plan"]


def test_failed_phase_is_innermost_and_history_marks_failure() -> None:
    with pytest.raises(ValueError, match="boom"):  # noqa: PT012
        with timed_phase("outer"):
            with timed_phase("inner"):
                raise ValueError("boom")
    assert failed_phase() == "inner"
    assert [(n, ok) for n, _, ok in phase_history()] == [
        ("inner", False),
        ("outer", False),
    ]


def test_history_is_capped() -> None:
    for _ in range(250):
        with timed_phase("x"):
            pass
    assert len(phase_history()) == 200


def test_tracker_never_raises_when_lock_breaks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Broken:
        def __enter__(self) -> None:
            raise RuntimeError("lock")

        def __exit__(self, *a: object) -> None:
            return None

    from fplt.utils import timing

    with monkeypatch.context() as patch:
        patch.setattr(timing, "_phase_lock", Broken())
        with pytest.raises(KeyError):  # noqa: PT012
            with timed_phase("p"):
                assert current_phase() is None
                assert current_phase_elapsed() is None
                raise KeyError("still propagates")


# --- samplers ---------------------------------------------------------------


def test_read_rss_kb_reads_proc_and_falls_back(tmp_path: Path) -> None:
    live = bc.read_rss_kb()
    assert live is not None
    assert live > 0
    statm = tmp_path / "statm"
    statm.write_text("100 256 10 0 0 0 0\n")
    page_kb = os.sysconf("SC_PAGE_SIZE") // 1024
    assert bc.read_rss_kb(str(statm)) == 256 * page_kb
    # unreadable /proc -> high-water fallback, still an int
    assert isinstance(bc.read_rss_kb(str(tmp_path / "missing")), int)


def test_read_rss_kb_none_when_everything_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def boom() -> int:
        raise OSError("no")

    monkeypatch.setattr(bc, "current_max_rss_kb", boom)
    assert bc.read_rss_kb(str(tmp_path / "missing")) is None


def test_total_ram_kb(tmp_path: Path) -> None:
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemFree: 1 kB\nMemTotal:       16384000 kB\n")
    assert bc.total_ram_kb(str(meminfo)) == 16384000
    meminfo.write_text("MemFree: 1 kB\n")
    assert bc.total_ram_kb(str(meminfo)) is None
    assert bc.total_ram_kb(str(tmp_path / "missing")) is None


def test_describe_state_formats_and_flags_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gib = 1024 * 1024
    monkeypatch.setattr(bc, "read_rss_kb", lambda: int(12.4 * gib))
    monkeypatch.setattr(bc, "total_ram_kb", lambda: int(15.6 * gib))
    with timed_phase("plan/price_forecast"):
        text, over = bc.describe_state(time.monotonic() - 412)
    assert "phase=plan/price_forecast" in text
    assert "elapsed=412s" in text
    assert "rss=12.4 GiB of 15.6 GiB" in text
    assert over is False
    monkeypatch.setattr(bc, "read_rss_kb", lambda: int(14 * gib))
    text, over = bc.describe_state(time.monotonic())
    assert over is True
    assert "phase=-" in text


def test_describe_state_with_unknown_readings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(bc, "read_rss_kb", lambda: None)
    monkeypatch.setattr(bc, "total_ram_kb", lambda: None)
    text, over = bc.describe_state(time.monotonic())
    assert "rss=? GiB" in text
    assert "of" not in text
    assert over is False


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, 60.0),
        ({"PYTEST_CURRENT_TEST": "x"}, None),
        ({"PYTEST_CURRENT_TEST": "x", "FPLT_HEARTBEAT_SECONDS": "5"}, 5.0),
        ({"FPLT_HEARTBEAT_SECONDS": "0"}, None),
        ({"FPLT_HEARTBEAT_SECONDS": "-3"}, None),
        ({"FPLT_HEARTBEAT_SECONDS": "junk"}, 60.0),
    ],
)
def test_heartbeat_interval(env: dict[str, str], expected: float | None) -> None:
    assert bc.heartbeat_interval(env) == expected


# --- heartbeat --------------------------------------------------------------


def test_beat_logs_info_then_warning_when_memory_high(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    beat = bc.Heartbeat(60)
    monkeypatch.setattr(bc, "describe_state", lambda started: ("phase=x", False))
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        beat.beat()
        monkeypatch.setattr(bc, "describe_state", lambda started: ("phase=x", True))
        beat.beat()
    levels = [(r.levelno, r.getMessage()) for r in caplog.records]
    assert levels[0] == (logging.INFO, "still running: phase=x")
    assert levels[1][0] == logging.WARNING
    assert "OOM kill risk" in levels[1][1]


def test_beat_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(started: float) -> tuple[str, bool]:
        raise RuntimeError("sampler died")

    monkeypatch.setattr(bc, "describe_state", boom)
    bc.Heartbeat(60).beat()


def test_heartbeat_thread_starts_beats_and_stops(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(bc, "describe_state", lambda started: ("phase=x", False))
    beat = bc.Heartbeat(0.01)
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        beat.start()
        deadline = time.monotonic() + 5
        while not caplog.records and time.monotonic() < deadline:
            time.sleep(0.01)
        beat.stop()
    assert caplog.records
    assert not beat._thread.is_alive()
    assert beat._thread.daemon


# --- SIGTERM ----------------------------------------------------------------


class _FakeSignals:
    def __init__(self, previous: Any) -> None:
        self.handlers: dict[int, Any] = {signal.SIGTERM: previous}

    def getsignal(self, signum: int) -> Any:
        return self.handlers[signum]

    def signal(self, signum: int, handler: Any) -> Any:
        old = self.handlers.get(signum)
        self.handlers[signum] = handler
        return old


def _install(
    monkeypatch: pytest.MonkeyPatch, previous: Any, **kw: Any
) -> tuple[_FakeSignals, Any]:
    fake = _FakeSignals(previous)
    monkeypatch.setattr(bc.signal, "getsignal", fake.getsignal)
    monkeypatch.setattr(bc.signal, "signal", fake.signal)
    restore = bc.install_sigterm_logger(time.monotonic() - 7, **kw)
    return fake, restore


def test_sigterm_logs_runs_callback_and_chains(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    calls: list[tuple[int, object]] = []
    seen: list[str] = []
    fake, restore = _install(
        monkeypatch, lambda s, f: calls.append((s, f)), on_term=lambda: seen.append("t")
    )
    handler = fake.handlers[signal.SIGTERM]
    with timed_phase("plan/chips"), caplog.at_level(logging.INFO):
        handler(signal.SIGTERM, None)
    assert calls == [(signal.SIGTERM, None)]
    assert seen == ["t"]
    msg = next(r.getMessage() for r in caplog.records if "SIGTERM" in r.getMessage())
    assert "received SIGTERM during phase=plan/chips" in msg
    assert "elapsed=7s" in msg
    restore()
    assert fake.handlers[signal.SIGTERM] is not handler


def test_sigterm_default_previous_reraises_default_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(bc.os, "kill", lambda pid, sig: killed.append((pid, sig)))
    fake, _ = _install(monkeypatch, signal.SIG_DFL)
    fake.handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert fake.handlers[signal.SIGTERM] == signal.SIG_DFL
    assert killed
    assert killed[0][1] == signal.SIGTERM


def test_sigterm_ignored_previous_stays_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    killed: list[object] = []
    monkeypatch.setattr(bc.os, "kill", lambda *a: killed.append(a))
    fake, _ = _install(monkeypatch, signal.SIG_IGN)
    fake.handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert killed == []


def test_sigterm_callback_failure_still_chains(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def bad() -> None:
        raise RuntimeError("summary broke")

    fake, _ = _install(monkeypatch, lambda s, f: calls.append(s), on_term=bad)
    fake.handlers[signal.SIGTERM](signal.SIGTERM, None)
    assert calls == [signal.SIGTERM]


def test_install_is_noop_when_signal_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*a: object) -> None:
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr(bc.signal, "signal", refuse)
    restore = bc.install_sigterm_logger(time.monotonic())
    restore()


def test_restore_swallows_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, restore = _install(monkeypatch, signal.SIG_DFL)

    def refuse(*a: object) -> None:
        raise ValueError("nope")

    monkeypatch.setattr(bc.signal, "signal", refuse)
    restore()


def test_real_sigterm_handler_installs_in_a_thread_safely() -> None:
    out: list[Any] = []
    thread = threading.Thread(
        target=lambda: out.append(bc.install_sigterm_logger(time.monotonic()))
    )
    thread.start()
    thread.join()
    out[0]()  # off the main thread install is a no-op; calling restore is safe


# --- run_guard --------------------------------------------------------------


def _msgs(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


def test_run_guard_success_logs_summary_with_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        with bc.run_guard("ops-tick") as guard:
            with timed_phase("post_gw"):
                pass
            guard.details = ["checkpoints run:   T-90m"]
    text = _msgs(caplog)[-1]
    assert text.startswith("ops-tick summary: status=ok wall=")
    assert "phases ok:     post_gw" in text
    assert "phases failed: none" in text
    assert "  checkpoints run:   T-90m" in text
    assert not any("FAILED" in m for m in _msgs(caplog))


def test_run_guard_failure_ends_with_failed_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        with pytest.raises(RuntimeError):  # noqa: PT012
            with bc.run_guard("ops-tick"):
                with timed_phase("plan/chips"):
                    raise RuntimeError("solver exploded")
    msgs = _msgs(caplog)
    assert "status=FAILED" in msgs[-2]
    assert "plan/chips" in msgs[-2]
    assert msgs[-1].startswith(
        "FAILED in phase=plan/chips: RuntimeError: solver exploded (after "
    )
    assert caplog.records[-1].levelno == logging.ERROR


def test_run_guard_system_exit_uses_cause_and_zero_is_ok(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        with pytest.raises(SystemExit):
            with bc.run_guard("curate"):
                raise SystemExit(0)
        assert "status=ok" in _msgs(caplog)[-1]
        with pytest.raises(SystemExit):  # noqa: PT012
            with bc.run_guard("curate"):
                try:
                    raise ValueError("bad raw")
                except ValueError as exc:
                    raise SystemExit(1) from exc
        assert "FAILED in phase=-: ValueError: bad raw" in _msgs(caplog)[-1]
        with pytest.raises(SystemExit):
            with bc.run_guard("curate"):
                raise SystemExit(3)
        assert "SystemExit: exit code 3" in _msgs(caplog)[-1]
        with pytest.raises(RuntimeError):
            with bc.run_guard("curate"):
                raise RuntimeError
        assert "RuntimeError: (no message)" in _msgs(caplog)[-1]


def test_run_guard_summary_logged_once_and_on_sigterm(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fake = _FakeSignals(lambda s, f: None)
    monkeypatch.setattr(bc.signal, "getsignal", fake.getsignal)
    monkeypatch.setattr(bc.signal, "signal", fake.signal)
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        with bc.run_guard("ops-tick"):
            fake.handlers[signal.SIGTERM](signal.SIGTERM, None)
    summaries = [m for m in _msgs(caplog) if "summary:" in m]
    assert len(summaries) == 1
    assert "KILLED (SIGTERM)" in summaries[0]


def test_run_guard_heartbeat_off_under_pytest_and_on_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[bc.Heartbeat] = []
    real_start = bc.Heartbeat.start

    def spy(self: bc.Heartbeat) -> None:
        started.append(self)
        real_start(self)

    monkeypatch.setattr(bc.Heartbeat, "start", spy)
    monkeypatch.delenv("FPLT_HEARTBEAT_SECONDS", raising=False)
    with bc.run_guard("x"):
        pass
    assert started == []
    monkeypatch.setenv("FPLT_HEARTBEAT_SECONDS", "30")
    with bc.run_guard("x"):
        assert started[0]._thread.is_alive()
    assert not started[0]._thread.is_alive()


def test_run_guard_survives_heartbeat_setup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*a: object, **k: object) -> None:
        raise RuntimeError("no threads")

    monkeypatch.setattr(bc, "heartbeat_interval", boom)
    with bc.run_guard("x") as guard:
        assert guard.command == "x"


def test_run_guard_ignores_failure_state_from_earlier_runs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with pytest.raises(ValueError, match="old"):
        with timed_phase("stale/phase"):
            raise ValueError("old")
    assert failed_phase() == "stale/phase"
    with caplog.at_level(logging.INFO, logger="fplt.utils.breadcrumbs"):
        with pytest.raises(RuntimeError):  # noqa: PT012
            with bc.run_guard("x"):
                raise RuntimeError("new")
    assert caplog.messages[-1].startswith("FAILED in phase=-: RuntimeError: new")
