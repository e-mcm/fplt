"""Prem Projections raw page capture: flag, rate limit, layout guard, write-once."""

from __future__ import annotations

import gzip
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from fplt.cli import main
from fplt.data.premprojections import (
    PREMPROJECTIONS_LINEUPS_URL,
    PremProjectionsDisabled,
    PremProjectionsPageError,
    PremProjectionsRateLimit,
    capture_premprojections_lineups,
    fetch_premprojections_lineups,
    premprojections_raw_path,
    reset_premprojections_rate_limit,
)
from fplt.settings import get_settings

_PAGE = (
    '<div class="lu-grid"><div class="lu-club"><h3>Arsenal</h3>'
    '<div class="lu-row"><span class="lu-name">Raya</span>'
    '<span class="lu-pct">90%</span></div></div></div>'
)
_URL = "https://example.test/fpl/lineups/"
_STAMP = datetime(2026, 12, 28, 9, 40, 5, tzinfo=UTC)


def _client(body: str, status: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "fplt" in request.headers["User-Agent"]
        return httpx.Response(status, text=body)

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.fixture(autouse=True)
def _reset_rate_limit() -> None:
    reset_premprojections_rate_limit()


def test_raw_path_is_utc_stamped() -> None:
    paris = datetime.fromisoformat("2026-12-28T10:40:05+01:00")
    path = premprojections_raw_path(Path("raw"), "2026-27", paris)
    assert path == Path(
        "raw/premprojections/season=2026-27/"
        "captured_at=2026-12-28T09-40-05Z/lineups.html.gz"
    )


def test_fetch_refuses_when_disabled() -> None:
    with pytest.raises(PremProjectionsDisabled, match="ENABLED=1"):
        fetch_premprojections_lineups(enabled=False)


def test_fetch_returns_page_then_rate_limits() -> None:
    client = _client(_PAGE)
    html = fetch_premprojections_lineups(
        client=client, enabled=True, min_interval_seconds=60, url=_URL
    )
    assert html == _PAGE
    with pytest.raises(PremProjectionsRateLimit, match="min interval 60s"):
        fetch_premprojections_lineups(
            client=client, enabled=True, min_interval_seconds=60, url=_URL
        )
    client.close()


def test_fetch_raises_named_error_when_layout_changes() -> None:
    client = _client("<html>Just a moment...</html>")
    with pytest.raises(PremProjectionsPageError, match="lu-club"):
        fetch_premprojections_lineups(
            client=client, enabled=True, min_interval_seconds=0, url=_URL
        )
    client.close()


def test_fetch_raises_on_http_error() -> None:
    client = _client("gone", status=503)
    with pytest.raises(httpx.HTTPStatusError):
        fetch_premprojections_lineups(
            client=client, enabled=True, min_interval_seconds=0, url=_URL
        )
    client.close()


def test_fetch_closes_owned_client(monkeypatch: pytest.MonkeyPatch) -> None:
    closed: list[bool] = []

    class TrackingClient(httpx.Client):
        def close(self) -> None:
            closed.append(True)
            super().close()

    def factory(*args: object, **kwargs: object) -> httpx.Client:
        opts = dict(kwargs)
        opts["transport"] = httpx.MockTransport(
            lambda request: httpx.Response(200, text=_PAGE)
        )
        return TrackingClient(*args, **opts)  # type: ignore[arg-type]

    monkeypatch.setattr("fplt.data.premprojections.httpx.Client", factory)
    assert fetch_premprojections_lineups(enabled=True, min_interval_seconds=0) == _PAGE
    assert closed == [True]


def test_capture_writes_gzipped_page_once(tmp_path: Path) -> None:
    client = _client(_PAGE)
    path, written = capture_premprojections_lineups(
        tmp_path / "raw",
        "2026-27",
        enabled=True,
        min_interval_seconds=0,
        captured_at=_STAMP,
        client=client,
        url=_URL,
    )
    assert written is True
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert handle.read() == _PAGE

    def refuse(request: httpx.Request) -> httpx.Response:
        raise AssertionError("an existing capture must not be re-fetched")

    again = httpx.Client(transport=httpx.MockTransport(refuse))
    same, rewritten = capture_premprojections_lineups(
        tmp_path / "raw",
        "2026-27",
        enabled=True,
        min_interval_seconds=0,
        captured_at=_STAMP,
        client=again,
        url=_URL,
    )
    assert (same, rewritten) == (path, False)
    client.close()
    again.close()


def test_capture_treats_naive_stamp_as_utc(tmp_path: Path) -> None:
    client = _client(_PAGE)
    path, _ = capture_premprojections_lineups(
        tmp_path / "raw",
        "2026-27",
        enabled=True,
        min_interval_seconds=0,
        captured_at=datetime(2026, 12, 28, 9, 40, 5),
        client=client,
        url=_URL,
    )
    assert path == premprojections_raw_path(tmp_path / "raw", "2026-27", _STAMP)
    client.close()


def test_default_url_is_the_lineups_page() -> None:
    assert PREMPROJECTIONS_LINEUPS_URL == "https://premprojections.com/fpl/lineups/"


def test_cli_capture_disabled_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FPLT_PREMPROJECTIONS_LINEUPS_ENABLED", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as excinfo:
            main(["capture-premprojections", "--season", "2026-27"])
        assert excinfo.value.code == 2
    finally:
        get_settings.cache_clear()


def test_cli_capture_writes_raw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FPLT_PREMPROJECTIONS_LINEUPS_ENABLED", "1")
    get_settings.cache_clear()
    real_client = httpx.Client
    monkeypatch.setattr(
        "fplt.data.premprojections.httpx.Client",
        lambda *a, **k: real_client(
            transport=httpx.MockTransport(lambda r: httpx.Response(200, text=_PAGE))
        ),
    )
    try:
        main(["capture-premprojections", "--season", "2026-27"])
    finally:
        get_settings.cache_clear()
    written = list((tmp_path / "raw" / "premprojections").rglob("lineups.html.gz"))
    assert len(written) == 1
    assert "season=2026-27" in str(written[0])
