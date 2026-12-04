"""`fplt data audit` report, summary, annotations, ntfy and CLI (#609)."""

from __future__ import annotations

from pathlib import Path
from urllib.request import Request

import polars as pl
import pytest

from fplt.automation.runbook import DATA_AUDIT
from fplt.cli import main
from fplt.data.audit import (
    CHECK_COPIES,
    AuditFinding,
    Threshold,
    audit_frame,
    run_audit,
)
from fplt.data.audit_report import (
    audit_report_dir,
    format_audit_summary,
    github_annotations,
    notify_audit_failure,
    write_audit_report,
)
from fplt.settings import get_settings
from tests.unit.test_data_audit import (
    NOW,
    _clean_store,
    _config,
    _recaptured_store,
)

_LIMITS = Threshold(warn=1, fail=2)


def _report(*metrics: float) -> pl.DataFrame:
    findings = [
        AuditFinding(CHECK_COPIES, f"t{i}", "2026-27", m, _LIMITS, f"detail {i}")
        for i, m in enumerate(metrics)
    ]
    return audit_frame(findings, NOW)


@pytest.fixture
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("FPLT_NTFY_URL", raising=False)
    get_settings.cache_clear()
    yield None
    get_settings.cache_clear()


def test_report_dir_is_under_status(tmp_path: Path) -> None:
    assert audit_report_dir(tmp_path) == tmp_path / "status" / "data_audit"


def test_write_audit_report_round_trips(tmp_path: Path) -> None:
    report = run_audit(_clean_store(tmp_path / "data"), now=NOW, config=_config())
    path = write_audit_report(report, tmp_path / "out")
    assert path == tmp_path / "out" / "latest.parquet"
    assert pl.read_parquet(path).height == report.height
    # Replaced, not appended, on the next run.
    write_audit_report(report, tmp_path / "out")
    assert pl.read_parquet(path).height == report.height


def test_summary_lists_fail_before_warn() -> None:
    text = format_audit_summary(_report(0.0, 1.5, 9.0))
    lines = text.splitlines()
    assert lines[0].startswith("data audit: worst=fail ok=1 warn=1 fail=1 at=")
    assert lines[1].startswith("  FAIL copies_per_key t2 2026-27: 9 (warn>1 fail>2)")
    assert lines[2].startswith("  WARN copies_per_key t1 2026-27: 1.5")
    assert len(lines) == 3


def test_summary_of_empty_report() -> None:
    text = format_audit_summary(audit_frame([], NOW))
    assert text == "data audit: worst=ok ok=0 warn=0 fail=0 at=n/a\n"


def test_summary_omits_null_season() -> None:
    report = audit_frame(
        [AuditFinding(CHECK_COPIES, "t", None, 5.0, _LIMITS, "x")], NOW
    )
    assert "FAIL copies_per_key t: 5" in format_audit_summary(report)


def test_github_annotations_levels_and_escaping() -> None:
    findings = [
        AuditFinding(CHECK_COPIES, "a", None, 1.5, _LIMITS, "50%\nnext"),
        AuditFinding(CHECK_COPIES, "b", None, 3.0, _LIMITS, "bad"),
        AuditFinding(CHECK_COPIES, "c", None, 0.0, _LIMITS, "fine"),
    ]
    commands = github_annotations(audit_frame(findings, NOW))
    assert len(commands) == 2
    assert commands[0].startswith("::error title=fplt data audit::FAIL")
    assert commands[1].startswith("::warning title=fplt data audit::WARN")
    assert "50%25%0Anext" in commands[1]


def test_notify_sends_only_fails_with_runbook() -> None:
    sent: list[Request] = []
    assert notify_audit_failure(_report(9.0, 1.5), "https://ntfy.test/t", sent.append)
    (request,) = sent
    body = request.data.decode("utf-8") if isinstance(request.data, bytes) else ""
    assert "FAIL copies_per_key t0" in body
    assert "WARN" not in body
    assert DATA_AUDIT in body
    assert request.get_header("Title") == "fplt data audit failed"


def test_notify_noop_without_fail_or_url() -> None:
    sent: list[Request] = []
    assert not notify_audit_failure(
        _report(0.0, 1.5), "https://ntfy.test/t", sent.append
    )
    assert not notify_audit_failure(_report(9.0), None, sent.append)
    assert sent == []


# --- CLI ------------------------------------------------------------------


def test_cli_skips_empty_store(
    tmp_path: Path, fresh_settings: object, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "audit", "--data-dir", str(tmp_path)])
    assert "no staged tables" in capsys.readouterr().out
    assert not audit_report_dir(tmp_path).exists()


def test_cli_ok_writes_report(
    tmp_path: Path, fresh_settings: object, capsys: pytest.CaptureFixture[str]
) -> None:
    _clean_store(tmp_path)
    main(["data", "audit", "--data-dir", str(tmp_path), "--now", NOW.isoformat()])
    out = capsys.readouterr().out
    assert "worst=ok" in out
    assert "::" not in out
    assert (audit_report_dir(tmp_path) / "latest.parquet").is_file()


def test_cli_fail_exits_one_annotates_and_notifies(
    tmp_path: Path,
    fresh_settings: object,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _recaptured_store(tmp_path / "data")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("FPLT_NTFY_URL", "https://ntfy.test/t")
    get_settings.cache_clear()
    alerts: list[str] = []

    def fake_notify(url: str | None, title: str, message: str, **_: object) -> bool:
        alerts.append(f"{url} {title} {message}")
        return True

    monkeypatch.setattr("fplt.data.audit_report.notify", fake_notify)
    out_dir = tmp_path / "scratch"
    argv = ["data", "audit", "--data-dir", str(tmp_path / "data")]
    argv += ["--out", str(out_dir), "--now", NOW.isoformat(), "--notify"]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "worst=fail" in out
    assert "::error title=fplt data audit::FAIL copies_per_key" in out
    assert (out_dir / "latest.parquet").is_file()
    assert not audit_report_dir(tmp_path / "data").exists()
    (alert,) = alerts
    assert alert.startswith("https://ntfy.test/t fplt data audit failed")


def test_cli_bad_config_exits_two(
    tmp_path: Path, fresh_settings: object, capsys: pytest.CaptureFixture[str]
) -> None:
    _clean_store(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["data", "audit", "--data-dir", str(tmp_path), "--config", "nope.yaml"])
    assert exc.value.code == 2
    assert "config not found" in capsys.readouterr().err


def test_cli_naive_now_exits_two(
    tmp_path: Path, fresh_settings: object, capsys: pytest.CaptureFixture[str]
) -> None:
    _clean_store(tmp_path)
    with pytest.raises(SystemExit) as exc:
        main(["data", "audit", "--data-dir", str(tmp_path), "--now", "2026-12-10"])
    assert exc.value.code == 2
    assert "timezone-aware" in capsys.readouterr().err


def test_cli_defaults_data_dir_from_settings(
    tmp_path: Path,
    fresh_settings: object,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    main(["data", "audit"])
    assert str(tmp_path) in capsys.readouterr().out
