"""Unit tests for fplt.data.capture_health (no network)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fplt.data.capture_health import (
    DEFAULT_FIXTURES_STALE_HOURS,
    DEFAULT_THRESHOLD,
    STATUS_OK,
    STATUS_SKIPPED_NO_CREDENTIALS,
    STATUS_UNAVAILABLE,
    load_fixtures_stale_hours,
    load_unavailable_state,
    load_unavailable_threshold,
    record_capture_outcome,
    record_capture_skipped_no_credentials,
    status_path,
)

_NOW = datetime(2026, 11, 28, 4, 34, tzinfo=UTC)


def test_load_threshold_default_and_missing_file(tmp_path: Path) -> None:
    assert load_unavailable_threshold(tmp_path / "missing.yaml") == DEFAULT_THRESHOLD


def test_load_threshold_from_yaml(tmp_path: Path) -> None:
    path = tmp_path / "capture_health.yaml"
    path.write_text("unavailable_threshold: 5\n", encoding="utf-8")
    assert load_unavailable_threshold(path) == 5


def test_load_threshold_env_overrides_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "capture_health.yaml"
    path.write_text("unavailable_threshold: 5\n", encoding="utf-8")
    monkeypatch.setenv("FPLT_CAPTURE_UNAVAILABLE_THRESHOLD", "2")
    assert load_unavailable_threshold(path) == 2


def test_load_threshold_rejects_non_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_CAPTURE_UNAVAILABLE_THRESHOLD", "0")
    with pytest.raises(ValueError, match="must be >= 1"):
        load_unavailable_threshold(tmp_path / "x.yaml")


def test_load_fixtures_stale_hours(tmp_path: Path) -> None:
    assert load_fixtures_stale_hours(tmp_path / "missing.yaml") == (
        DEFAULT_FIXTURES_STALE_HOURS
    )
    path = tmp_path / "capture_health.yaml"
    path.write_text("unavailable_threshold: 3\nfixtures_stale_hours: 4  # h\n")
    assert load_fixtures_stale_hours(path) == 4
    path.write_text("unavailable_threshold: 3\n")
    assert load_fixtures_stale_hours(path) == DEFAULT_FIXTURES_STALE_HOURS
    path.write_text("fixtures_stale_hours: 0\n")
    with pytest.raises(ValueError, match="fixtures_stale_hours must be >= 1"):
        load_fixtures_stale_hours(path)
    # The repo config sets it explicitly.
    assert load_fixtures_stale_hours() == 6


def test_missing_status_file_starts_at_one(tmp_path: Path) -> None:
    path = status_path(tmp_path, "understat")
    assert load_unavailable_state(path) is None
    result = record_capture_outcome(
        source="understat",
        status_dir=tmp_path,
        available=False,
        reason="maintenance HTML",
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    assert result.consecutive_unavailable == 1
    assert result.exit_code == 0
    assert result.ping_heartbeat is False
    assert result.available is False
    state = load_unavailable_state(path)
    assert state is not None
    assert state["consecutive_unavailable"] == 1
    assert state["last_reason"] == "maintenance HTML"


def test_counter_increments_and_threshold_fails(tmp_path: Path) -> None:
    for expected in (1, 2):
        result = record_capture_outcome(
            source="understat",
            status_dir=tmp_path,
            available=False,
            reason="down",
            threshold=3,
            now=_NOW,
            emit_warning=False,
        )
        assert result.consecutive_unavailable == expected
        assert result.exit_code == 0
        assert result.ping_heartbeat is False
    result = record_capture_outcome(
        source="understat",
        status_dir=tmp_path,
        available=False,
        reason="down",
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    assert result.consecutive_unavailable == 3
    assert result.exit_code == 1
    assert result.ping_heartbeat is False


def test_success_resets_counter(tmp_path: Path) -> None:
    record_capture_outcome(
        source="api_football",
        status_dir=tmp_path,
        available=False,
        reason="500",
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    result = record_capture_outcome(
        source="api_football",
        status_dir=tmp_path,
        available=True,
        threshold=3,
        now=_NOW,
    )
    assert result.consecutive_unavailable == 0
    assert result.exit_code == 0
    assert result.ping_heartbeat is True
    assert result.available is True
    state = load_unavailable_state(status_path(tmp_path, "api_football"))
    assert state is not None
    assert state["consecutive_unavailable"] == 0
    assert state["available"] is True


def test_emit_warning_annotation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    record_capture_outcome(
        source="football_data",
        status_dir=tmp_path,
        available=False,
        reason="connection reset",
        threshold=3,
        now=_NOW,
        emit_warning=True,
    )
    out = capsys.readouterr().out
    assert "::warning::" in out
    assert "football_data unavailable" in out
    assert "connection reset" in out


def test_github_outputs_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "github_output"
    out.write_text("", encoding="utf-8")
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    record_capture_outcome(
        source="vaastav",
        status_dir=tmp_path / "status",
        available=False,
        reason="git clone failed",
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    text = out.read_text(encoding="utf-8")
    assert "source_ok=false" in text
    assert "ping_heartbeat=false" in text


def test_status_file_roundtrip_json(tmp_path: Path) -> None:
    result = record_capture_outcome(
        source="understat",
        status_dir=tmp_path,
        available=False,
        reason="maintenance",
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    raw = json.loads(result.status_path.read_text(encoding="utf-8"))
    assert raw["source"] == "understat"
    assert raw["updated_at"] == "2026-11-28T04:34:00Z"


def test_invalid_source_name_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid capture source"):
        status_path(tmp_path, "../evil")


def test_repo_config_default_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    # configs/ops/capture_health.yaml ships with the issue default of 3.
    monkeypatch.delenv("FPLT_CAPTURE_UNAVAILABLE_THRESHOLD", raising=False)
    assert load_unavailable_threshold() == 3


def test_skipped_no_credentials_alerts_once_and_stays_green(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    status_dir = tmp_path / "status"
    first = record_capture_skipped_no_credentials(
        source="api_football",
        status_dir=status_dir,
        reason="API_FOOTBALL_KEY unset",
        now=_NOW,
    )
    assert first.status == STATUS_SKIPPED_NO_CREDENTIALS
    assert first.exit_code == 0
    assert first.ping_heartbeat is False
    assert first.available is False
    assert first.credentials_alert is True
    assert first.threshold == DEFAULT_THRESHOLD
    assert "::warning::api_football skipped: no credentials" in capsys.readouterr().out
    text = out.read_text(encoding="utf-8")
    assert "source_ok=false" in text
    assert "credentials_alert=true" in text

    later = datetime(2026, 11, 28, 10, 34, tzinfo=UTC)
    second = record_capture_skipped_no_credentials(
        source="api_football",
        status_dir=status_dir,
        now=later,
        emit_warning=False,
    )
    assert second.credentials_alert is False  # alert once, not every run
    state = load_unavailable_state(second.status_path)
    assert state is not None
    assert state["status"] == STATUS_SKIPPED_NO_CREDENTIALS
    assert state["skipped_since"] == "2026-11-28T04:34:00Z"
    assert state["updated_at"] == "2026-11-28T10:34:00Z"
    assert state["last_reason"] == "API credential not configured"


def test_skipped_no_credentials_keeps_counter_and_rearms_after_success(
    tmp_path: Path,
) -> None:
    status_dir = tmp_path / "status"
    record_capture_outcome(
        source="api_football",
        status_dir=status_dir,
        available=False,
        reason="503",
        threshold=5,
        now=_NOW,
        emit_warning=False,
    )
    skipped = record_capture_skipped_no_credentials(
        source="api_football", status_dir=status_dir, now=_NOW, emit_warning=False
    )
    # The upstream was never asked: neither reset nor bump the outage counter.
    assert skipped.consecutive_unavailable == 1
    assert skipped.threshold == 5
    assert skipped.credentials_alert is True  # entering from "unavailable"
    ok = record_capture_outcome(
        source="api_football",
        status_dir=status_dir,
        available=True,
        threshold=5,
        now=_NOW,
    )
    assert ok.status == STATUS_OK
    again = record_capture_skipped_no_credentials(
        source="api_football", status_dir=status_dir, now=_NOW, emit_warning=False
    )
    assert again.credentials_alert is True  # key removed again: alert again


def test_status_field_on_outcomes(tmp_path: Path) -> None:
    down = record_capture_outcome(
        source="understat",
        status_dir=tmp_path,
        available=False,
        threshold=3,
        now=_NOW,
        emit_warning=False,
    )
    assert down.status == STATUS_UNAVAILABLE
    raw = json.loads(down.status_path.read_text(encoding="utf-8"))
    assert raw["status"] == STATUS_UNAVAILABLE


def test_skipped_no_credentials_naive_clock_and_null_counts(tmp_path: Path) -> None:
    path = status_path(tmp_path, "api_football")
    path.write_text(
        json.dumps({"consecutive_unavailable": None, "threshold": None}),
        encoding="utf-8",
    )
    result = record_capture_skipped_no_credentials(
        source="api_football",
        status_dir=tmp_path,
        now=datetime(2026, 11, 28, 4, 34),  # noqa: DTZ001 - naive on purpose
        emit_warning=False,
    )
    assert result.consecutive_unavailable == 0
    assert result.threshold == DEFAULT_THRESHOLD
    state = load_unavailable_state(path)
    assert state is not None
    assert state["updated_at"] == "2026-11-28T04:34:00Z"


def test_skipped_no_credentials_default_clock(tmp_path: Path) -> None:
    result = record_capture_skipped_no_credentials(
        source="api_football", status_dir=tmp_path, emit_warning=False
    )
    assert result.status == STATUS_SKIPPED_NO_CREDENTIALS
