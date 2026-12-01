"""Unit tests for ``fplt.automation.ci_report`` (no GHA needed)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from fplt.automation import ci_report as cr

TS = "2026-12-01T10:00:00.000Z"


def _log(*lines: str) -> str:
    return "\n".join(lines) + "\n"


def _timing(root: Path, phases: dict[str, object], name: str = "plan_1.json") -> Path:
    path = root / "timing" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"kind": "plan", "phases": phases}), encoding="utf-8")
    return path


def test_classify_outcome() -> None:
    """Status maps to outcome; near-timeout cancellation is a timeout."""
    assert cr.classify_outcome("success", elapsed_min=1, timeout_min=90) == "success"
    assert cr.classify_outcome("failure", elapsed_min=1, timeout_min=90) == "failed"
    assert (
        cr.classify_outcome("cancelled", elapsed_min=47, timeout_min=90) == "cancelled"
    )
    assert (
        cr.classify_outcome("cancelled", elapsed_min=90, timeout_min=90) == "timed-out"
    )
    assert (
        cr.classify_outcome("cancelled", elapsed_min=None, timeout_min=None)
        == "cancelled"
    )


def test_parse_console_tracks_open_phase_final_line_and_tail() -> None:
    """Unmatched phase start is in flight; non-log line is the final line."""
    warns = [f"{TS} WARNING [x] w{i}" for i in range(7)]
    text = _log(
        f"{TS} INFO [fplt.utils.timing] phase start: ingest",
        f"{TS} INFO [fplt.utils.timing] phase end: ingest elapsed=1s",
        f"{TS} INFO [fplt.utils.timing] {{run_id=r}} phase start: plan/price_forecast",
        *warns,
        f"{TS} ERROR [fplt.cli] boom",
        "",
        "checkpoint=T-90 status=ok",
        "::group::ignored",
    )
    phase, final, problems = cr.parse_console(text)
    assert phase == "plan/price_forecast"
    assert final == "checkpoint=T-90 status=ok"
    assert len(problems) == 5
    assert problems[-1].endswith("boom")


def test_parse_console_empty() -> None:
    """No lines gives no phase, final line or problems."""
    assert cr.parse_console("") == (None, None, [])


def test_load_phases_filters_by_start_and_shared(tmp_path: Path) -> None:
    """Old records, shared subphases, junk values are skipped; same names sum."""
    old = _timing(tmp_path, {"plan": 5.0}, "old.json")
    os.utime(old, (1, 1))
    _timing(tmp_path, {"plan": 2.0, "ingest": 3.0, "bad": "x", "neg": -1, "t": True})
    _timing(tmp_path, {"plan": 1.5}, "plan_2.json")
    (tmp_path / "timing" / "nophases.json").write_text("{}", encoding="utf-8")
    (tmp_path / "timing" / "badphases.json").write_text(
        '{"phases": []}', encoding="utf-8"
    )
    phases = cr.load_phases(tmp_path, since_epoch=1000.0)
    assert phases["plan"] == pytest.approx(3.5)
    assert phases["ingest"] == 3.0
    assert "bad" not in phases
    assert "neg" not in phases
    assert "t" not in phases


def test_load_phases_missing_dir(tmp_path: Path) -> None:
    """A missing timing dir yields no phases."""
    assert cr.load_phases(tmp_path / "nope", since_epoch=None) == {}


def test_success_report_and_summary(tmp_path: Path) -> None:
    """Success renders a phase table (slowest first) and no annotation."""
    _timing(tmp_path, {"ingest": 12.0, "plan": 30.0})
    log = tmp_path / "c.log"
    log.write_text(_log("done ok"), encoding="utf-8")
    report = cr.build_report(
        workflow="ops-tick",
        status="success",
        data_dir=tmp_path,
        console_log=log,
        started_epoch=None,
        timeout_min=None,
    )
    md = cr.render_summary(report)
    assert report.reason == "done ok"
    assert md.index("`plan`") < md.index("`ingest`")
    assert cr.render_annotations(report) == []


def test_success_without_final_line_reason() -> None:
    """A green run with no result line still has a reason."""
    assert cr.CiReport("w", "success").reason == "succeeded"


def test_success_with_warnings_annotates_warning() -> None:
    """Warnings on a green run give a ::warning, not ::error."""
    report = cr.CiReport("curate", "success", problems=[f"{TS} WARNING [a] low"])
    (cmd,) = cr.render_annotations(report)
    assert cmd.startswith("::warning title=curate%3A 1 warning(s)::")


def test_failed_report_names_error_and_phase(tmp_path: Path) -> None:
    """A failure surfaces the buried ERROR line and open phase."""
    log = tmp_path / "c.log"
    log.write_text(
        _log(
            f"{TS} INFO [t] phase start: parity",
            f"{TS} ERROR [fplt.cli] curate full parity failed: build_id=a vs pointer=b",
        ),
        encoding="utf-8",
    )
    report = cr.build_report(
        workflow="curate-full",
        status="failure",
        data_dir=tmp_path,
        console_log=log,
        started_epoch=None,
        timeout_min=None,
    )
    assert "parity failed: build_id=a vs pointer=b" in report.reason
    assert "in phase parity" in report.reason
    md = cr.render_summary(report)
    assert "No timing artifact" in md
    assert "```text" in md
    (cmd,) = cr.render_annotations(report)
    assert cmd.startswith("::error title=curate-full%3A failed")


def test_failed_without_problems_uses_final_line_or_bare() -> None:
    """Failure reason falls back to the final line, then to bare text."""
    assert cr.CiReport("w", "failed", final_line="Traceback x").reason.endswith(
        ": Traceback x"
    )
    assert cr.CiReport("w", "failed").reason == "failed"


def test_runner_killed_without_final_line(tmp_path: Path) -> None:
    """Cancelled with no result line still says where and how long."""
    log = tmp_path / "c.log"
    log.write_text(
        _log(f"{TS} INFO [t] phase start: plan/price_forecast"), encoding="utf-8"
    )
    report = cr.build_report(
        workflow="ops-tick",
        status="cancelled",
        data_dir=tmp_path,
        console_log=log,
        started_epoch=1000.0,
        timeout_min=90,
        now=1000.0 + 47 * 60,
    )
    assert report.outcome == "cancelled"
    assert report.reason == (
        "cancelled (runner shutdown or manual cancel) after 47 min"
        " in phase plan/price_forecast"
    )
    (cmd,) = cr.render_annotations(report)
    assert "47 min" in cmd


def test_timed_out_and_missing_log(tmp_path: Path) -> None:
    """A cancellation at the timeout is reported as such; no log is fine."""
    report = cr.build_report(
        workflow="experiment",
        status="cancelled",
        data_dir=tmp_path,
        console_log=tmp_path / "missing.log",
        started_epoch=0.5,
        timeout_min=10,
        now=0.5 + 600,
    )
    assert report.reason == "hit the job timeout after 10 min"


def test_secrets_are_redacted(tmp_path: Path) -> None:
    """Configured secrets and auth headers never reach the report."""
    log = tmp_path / "c.log"
    log.write_text(
        _log(
            f"{TS} ERROR [x] bad token hunter2 Authorization: Bearer abc.def",
            "tail hunter2",
        ),
        encoding="utf-8",
    )
    report = cr.build_report(
        workflow="w",
        status="failure",
        data_dir=tmp_path,
        console_log=log,
        started_epoch=None,
        timeout_min=None,
        secrets=["hunter2"],
    )
    blob = cr.render_summary(report) + "".join(cr.render_annotations(report))
    assert "hunter2" not in blob
    assert "abc.def" not in blob


def test_annotation_escaping() -> None:
    """Newlines, percent, colons and commas are escaped per command rules."""
    report = cr.CiReport("w", "failed", problems=["100% a\nb"])
    (cmd,) = cr.render_annotations(report)
    assert "\n" not in cmd
    assert "%25" in cmd
    assert "%0A" in cmd
    assert "title=w%3A" in cmd


def test_emit_writes_step_summary_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Summary is appended to the file; annotations go to stdout."""
    summary = tmp_path / "summary.md"
    summary.write_text("existing\n", encoding="utf-8")
    report = cr.CiReport("w", "failed", problems=["x"])
    cr.emit(report, summary_path=summary)
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("existing\n")
    assert "### w: failed" in text
    assert capsys.readouterr().out.startswith("::error")


def test_emit_stdout_without_summary(capsys: pytest.CaptureFixture[str]) -> None:
    """Without a summary path the markdown goes to stdout."""
    cr.emit(cr.CiReport("w", "success", final_line="ok"), summary_path=None)
    assert "### w: success" in capsys.readouterr().out


def test_main_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``main`` reads env, writes the summary and returns 0."""
    log = tmp_path / "c.log"
    log.write_text(_log(f"{TS} ERROR [x] kaput"), encoding="utf-8")
    summary = tmp_path / "s.md"
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("CI_JOB_STATUS", "failure")
    monkeypatch.setenv("JOB_STARTED_AT", "1")
    assert cr.main(["--workflow", "curate", "--console-log", str(log)]) == 0
    assert "kaput" in summary.read_text(encoding="utf-8")
    assert "::error" in capsys.readouterr().out


def test_main_never_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Internal errors become a warning and exit 0."""
    monkeypatch.setenv("JOB_STARTED_AT", "not-a-number")
    assert cr.main(["--workflow", "x"]) == 0
    assert "::warning title=ci-report failed::ValueError" in capsys.readouterr().out
