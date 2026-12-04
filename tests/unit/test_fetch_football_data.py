"""fetch_football_data helpers stay write-once and need no network."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import httpx
import pytest

_PATH = Path(__file__).parents[2] / "scripts" / "fetch_football_data.py"
_SPEC = importlib.util.spec_from_file_location("fplt_fetch_football_data", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
fetch = importlib.util.module_from_spec(_SPEC)
sys.modules["fplt_fetch_football_data"] = fetch
_SPEC.loader.exec_module(fetch)


def test_e0_url_uses_season_token() -> None:
    assert fetch.e0_url("2024-25") == (
        "https://www.football-data.co.uk/mmz4281/2425/E0.csv"
    )


def test_write_once_refuses_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "football_data" / "season=2024-25" / "E0.csv"
    assert fetch.write_once(path, "first") is True
    assert path.read_text(encoding="utf-8") == "first"
    assert fetch.write_once(path, "second") is False
    assert path.read_text(encoding="utf-8") == "first"


def test_fetch_season_skips_existing_without_http(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    dest = fetch.e0_raw_path(root, "2024-25")
    dest.parent.mkdir(parents=True)
    dest.write_text("already", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError(f"unexpected request {request.url}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = fetch.fetch_season(client, root, "2024-25")
    assert result.wrote is False
    assert dest.read_text(encoding="utf-8") == "already"


def test_fetch_season_writes_once(tmp_path: Path) -> None:
    root = tmp_path / "raw"

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url).endswith("/2425/E0.csv")
        return httpx.Response(200, text="Div,Date\nE0,01/01/2024\n")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    first = fetch.fetch_season(client, root, "2024-25")
    second = fetch.fetch_season(client, root, "2024-25")
    assert first.wrote is True
    assert second.wrote is False
    assert first.path.read_text(encoding="utf-8").startswith("Div,Date")


def test_fetch_season_captured_at_is_separate_write_once(tmp_path: Path) -> None:
    root = tmp_path / "raw"
    bodies = iter(["first\n", "second\n"])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=next(bodies))

    client = httpx.Client(transport=httpx.MockTransport(handler))
    legacy = fetch.fetch_season(client, root, "2024-25")
    monthly = fetch.fetch_season(client, root, "2024-25", captured_at="2025-11-01")
    assert legacy.wrote is True
    assert monthly.wrote is True
    assert monthly.path == fetch.e0_raw_path(root, "2024-25", captured_at="2025-11-01")
    assert monthly.path.read_text(encoding="utf-8") == "second\n"
    again = fetch.fetch_season(client, root, "2024-25", captured_at="2025-11-01")
    assert again.wrote is False


def test_fetch_season_follows_www_to_apex_redirect(tmp_path: Path) -> None:
    """www.football-data.co.uk 302s to the apex host before serving CSV."""
    root = tmp_path / "raw"
    apex = "https://football-data.co.uk/mmz4281/2425/E0.csv"
    body = "Div,Date\nE0,16/08/2024\n"

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == fetch.e0_url("2024-25"):
            return httpx.Response(302, headers={"Location": apex})
        if url == apex:
            return httpx.Response(200, text=body)
        raise AssertionError(f"unexpected request {url}")

    client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
    result = fetch.fetch_season(client, root, "2024-25")
    assert result.wrote is True
    assert result.path.read_text(encoding="utf-8") == body


def test_main_rejects_bad_captured_at(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fetch.main(
            ["--out", str(tmp_path), "--season", "2024-25", "--captured-at", "nope"]
        )


def test_main_unavailable_http_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="boom")

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", fake_client)
    status_dir = tmp_path / "status"
    code = fetch.main(
        [
            "--out",
            str(tmp_path / "raw"),
            "--season",
            "2024-25",
            "--status-dir",
            str(status_dir),
            "--unavailable-threshold",
            "2",
        ]
    )
    assert code == 0
    assert (
        fetch.main(
            [
                "--out",
                str(tmp_path / "raw"),
                "--season",
                "2024-25",
                "--status-dir",
                str(status_dir),
                "--unavailable-threshold",
                "2",
            ]
        )
        == 1
    )


def test_fetch_fixtures_writes_stamped_capture_once(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    root = tmp_path / "raw"
    moment = datetime(2026, 12, 4, 18, 20, 5, tzinfo=UTC)
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, text="Div,Date\nE0,06/12/2026\n")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    first = fetch.fetch_fixtures(client, root, moment)
    again = fetch.fetch_fixtures(client, root, moment)
    assert first.wrote is True
    assert again.wrote is False
    assert calls == [fetch.FIXTURES_URL]
    assert first.path == (
        root
        / "football_data"
        / "season=2026-27"
        / "fixtures"
        / "captured_at=2026-12-04T18-20-05Z"
        / "fixtures.csv"
    )


def test_main_fixtures_only_skips_e0(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text="Div\nE0\n")

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", fake_client)
    base = ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path / "s")]
    assert fetch.main([*base, "--fixtures", "--no-e0"]) == 0
    assert seen == [fetch.FIXTURES_URL]
    other = ["--out", str(tmp_path / "raw2"), "--status-dir", str(tmp_path / "s")]
    assert fetch.main([*other, "--season", "2024-25", "--fixtures"]) == 0
    assert seen[1:] == [fetch.e0_url("2024-25"), fetch.FIXTURES_URL]
    assert len(list((tmp_path / "raw").rglob("fixtures.csv"))) >= 1


@pytest.mark.parametrize(
    ("season", "ok"),
    [
        ("2024-25", True),
        ("1999-00", True),
        ("2024-26", False),
        ("2024/25", False),
        ("24-25", False),
        ("", False),
    ],
)
def test_valid_season(season: str, ok: bool) -> None:
    assert fetch.valid_season(season) is ok


def test_main_rejects_bad_season(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fetch.main(["--out", str(tmp_path), "--season", "2024-26"])


def test_main_backfill_season_lands_under_todays_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A past-season dispatch writes under the real capture day, write-once."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, text="Div,HomeTeam\nE0,Arsenal\n")

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", fake_client)
    raw = tmp_path / "raw"
    argv = [
        "--out",
        str(raw),
        "--status-dir",
        str(tmp_path / "s"),
        "--season",
        "2024-25",
        "--captured-at",
        "2026-12-05",
    ]
    assert fetch.main(argv) == 0
    dest = raw / "football_data" / "season=2024-25" / "captured_at=2026-12-05"
    assert (dest / "E0.csv").is_file()
    assert seen == [fetch.e0_url("2024-25")]
    # Re-dispatch the same day: existing capture kept, no second download.
    assert fetch.main(argv) == 0
    assert seen == [fetch.e0_url("2024-25")]


def test_main_no_e0_requires_fixtures(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fetch.main(["--out", str(tmp_path), "--no-e0"])
