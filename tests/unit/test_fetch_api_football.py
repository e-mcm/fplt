"""API-Football fetch script: write-once, key env, rate-limit skip."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from scripts.fetch_api_football import (
    capture,
    capture_fixtures,
    fixtures_path,
    injuries_path,
    load_competitions,
    resolve_api_key,
    should_fetch,
    write_once,
)


def test_resolve_api_key_prefers_fplt_name() -> None:
    assert (
        resolve_api_key(
            {
                "FPLT_API_FOOTBALL_KEY": "a",
                "API_FOOTBALL_KEY": "b",
                "APISPORTS_KEY": "c",
            }
        )
        == "a"
    )
    assert resolve_api_key({"API_FOOTBALL_KEY": "b"}) == "b"
    assert resolve_api_key({"APISPORTS_KEY": "c"}) == "c"
    assert resolve_api_key({}) is None


def test_write_once_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "injuries.json.gz"
    assert write_once(path, {"ok": 1}) is True
    assert write_once(path, {"ok": 2}) is False
    # Original payload retained.
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert json.load(handle) == {"ok": 1}


def test_should_fetch_respects_min_interval(tmp_path: Path) -> None:
    season = "2024-25"
    first = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
    path = injuries_path(tmp_path, season, first)
    write_once(path, {"response": []})
    now = first + timedelta(hours=2)
    assert should_fetch(tmp_path, season, now, min_interval=timedelta(hours=4)) is False
    later = first + timedelta(hours=5)
    assert (
        should_fetch(tmp_path, season, later, min_interval=timedelta(hours=4)) is True
    )


def test_capture_skips_without_http_when_recent(tmp_path: Path) -> None:
    season = "2024-25"
    first = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
    write_once(injuries_path(tmp_path, season, first), {"response": []})

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request {request.url}")

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        result = capture(
            client,
            tmp_path,
            season,
            now=first + timedelta(hours=1),
            min_interval_hours=4.0,
        )
    assert result.skipped is True
    assert result.wrote is False


def test_capture_writes_from_mock_http(tmp_path: Path) -> None:
    season = "2024-25"
    moment = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
    payload = {"response": [{"player": {"id": 1}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/injuries")
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        result = capture(
            client,
            tmp_path,
            season,
            now=moment,
            min_interval_hours=0.0,
        )
    assert result.wrote is True
    assert result.path is not None
    assert result.path.exists()


def test_main_without_key_records_skipped_no_credentials(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression: a missing secret soft-skipped as healthy, so nobody noticed."""
    from scripts import fetch_api_football as mod

    for name in ("FPLT_API_FOOTBALL_KEY", "API_FOOTBALL_KEY", "APISPORTS_KEY"):
        monkeypatch.delenv(name, raising=False)
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    status_dir = tmp_path / "status"
    argv = ["--out", str(tmp_path), "--season", "2024-25"]
    argv += ["--status-dir", str(status_dir)]
    assert mod.main(argv) == 0  # green job: no ntfy spam every 6h
    state = json.loads(
        (status_dir / "api_football_unavailable.json").read_text(encoding="utf-8")
    )
    assert state["status"] == "skipped_no_credentials"
    assert "API_FOOTBALL_KEY" in state["last_reason"]
    text = output.read_text(encoding="utf-8")
    assert "source_ok=false" in text  # heartbeat suppressed
    assert "credentials_alert=true" in text  # first skip alerts
    assert "::warning::" in capsys.readouterr().out
    output.write_text("", encoding="utf-8")
    assert mod.main(argv) == 0
    assert "credentials_alert=false" in output.read_text(encoding="utf-8")


def test_main_unavailable_http_warns_and_counts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import fetch_api_football as mod

    monkeypatch.setenv("FPLT_API_FOOTBALL_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="upstream down")

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(mod.httpx, "Client", fake_client)
    status_dir = tmp_path / "status"
    code = mod.main(
        [
            "--out",
            str(tmp_path / "raw"),
            "--season",
            "2024-25",
            "--status-dir",
            str(status_dir),
            "--unavailable-threshold",
            "3",
            "--skip-fixtures",
            "--min-interval-hours",
            "0",
        ]
    )
    assert code == 0
    out = capsys.readouterr()
    assert "::warning::" in out.out
    state = json.loads(
        (status_dir / "api_football_unavailable.json").read_text(encoding="utf-8")
    )
    assert state["consecutive_unavailable"] == 1


def test_load_competitions_includes_cups_not_epl() -> None:
    pairs = load_competitions()
    assert (2, "ucl") in pairs
    assert all(league_id != 39 for league_id, _ in pairs)


def test_capture_fixtures_writes_from_mock_http(tmp_path: Path) -> None:
    season = "2024-25"
    moment = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
    payload = {"response": [{"fixture": {"id": 1}}]}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/fixtures")
        assert "league=2" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        result = capture_fixtures(
            client,
            tmp_path,
            season,
            2,
            now=moment,
            min_interval_hours=0.0,
        )
    assert result.wrote is True
    assert result.kind == "fixtures"
    assert result.path == fixtures_path(tmp_path, season, 2, moment)
    assert result.path is not None
    assert result.path.exists()


# Body API-Sports returned for a free key asking for 2026-27 (2026-12-14).
_PLAN_ERROR = {
    "get": "injuries",
    "parameters": {"league": "39", "season": "2026"},
    "errors": {
        "plan": "Free plans do not have access to this season, try from 2022 to 2024."
    },
    "results": 0,
    "paging": {"current": 1, "total": 1},
    "response": [],
}


@pytest.mark.parametrize("errors", [_PLAN_ERROR["errors"], ["bad key"]])
def test_check_api_errors_raises_on_dict_or_list(errors: object) -> None:
    from scripts.fetch_api_football import ApiFootballErrorResponse, check_api_errors

    with pytest.raises(ApiFootballErrorResponse, match="/injuries .*returned errors"):
        check_api_errors({**_PLAN_ERROR, "errors": errors}, "injuries")


@pytest.mark.parametrize("errors", [[], {}, None])
def test_check_api_errors_passes_empty_errors(errors: object) -> None:
    from scripts.fetch_api_football import check_api_errors

    check_api_errors({"errors": errors, "response": [{"x": 1}]}, "fixtures")


@pytest.mark.parametrize("kind", ["injuries", "fixtures"])
def test_capture_writes_nothing_on_error_body(tmp_path: Path, kind: str) -> None:
    """Regression: a plan-error body was written as a capture and looked ok."""
    from scripts.fetch_api_football import ApiFootballErrorResponse

    moment = datetime(2026, 12, 14, 13, 52, tzinfo=UTC)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_PLAN_ERROR)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:

        def run() -> object:
            if kind == "injuries":
                return capture(
                    client, tmp_path, "2026-27", now=moment, min_interval_hours=0.0
                )
            return capture_fixtures(
                client, tmp_path, "2026-27", 45, now=moment, min_interval_hours=0.0
            )

        with pytest.raises(ApiFootballErrorResponse, match="Free plans"):
            run()
    assert not list(tmp_path.rglob("*.json.gz"))


def test_main_error_body_fails_run_and_marks_unavailable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Regression: a free-plan key ran green with status ok and no data."""
    from scripts import fetch_api_football as mod

    monkeypatch.setenv("FPLT_API_FOOTBALL_KEY", "test-key")
    output = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_PLAN_ERROR)

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(mod.httpx, "Client", fake_client)
    status_dir = tmp_path / "status"
    raw = tmp_path / "raw"
    code = mod.main(
        [
            "--out",
            str(raw),
            "--season",
            "2026-27",
            "--status-dir",
            str(status_dir),
            "--unavailable-threshold",
            "3",
            "--min-interval-hours",
            "0",
        ]
    )
    assert code == 1  # first run fails, not after 3
    assert "::error::season=2026-27 api_football refused" in capsys.readouterr().out
    state = json.loads(
        (status_dir / "api_football_unavailable.json").read_text(encoding="utf-8")
    )
    assert state["available"] is False
    assert "Free plans" in state["last_reason"]
    assert "source_ok=false" in output.read_text(encoding="utf-8")
    assert not list(raw.rglob("*.json.gz"))
