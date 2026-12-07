"""fetch_football_data helpers stay write-once and need no network."""

from __future__ import annotations

import importlib.util
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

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


# --- fixtures.csv throttle at the ops-tick checkpoints (bug:workflow) -------

_DEADLINE = datetime(2026, 12, 1, 18, 30, tzinfo=UTC)  # GW13 2026-27


def _listing(*stamps: str) -> list[str]:
    return [
        "season=2026-27/captured_at=2026-12-01/E0.csv",
        *(f"season=2026-27/fixtures/captured_at={s}/fixtures.csv" for s in stamps),
    ]


def test_checkpoint_offsets_match_ops_tick_checkpoints() -> None:
    """The capture throttle uses the ops-tick T-24h / T-6h / T-90m offsets."""
    from fplt.automation.checkpoints import CHECKPOINTS

    ops = {cp.id: cp.offset for cp in CHECKPOINTS}
    assert fetch.CHECKPOINT_OFFSETS == (ops["T-24h"], ops["T-6h"], ops["T-90m"])


def test_latest_fixtures_capture_reads_the_listing() -> None:
    known = _listing("2026-11-30T09-04-00Z", "2026-12-01T12-16-00Z")
    assert fetch.latest_fixtures_capture(known) == datetime(
        2026, 12, 1, 12, 16, tzinfo=UTC
    )
    assert fetch.latest_fixtures_capture(_listing()) is None
    with pytest.raises(ValueError, match="does not match format"):
        fetch.latest_fixtures_capture(_listing("2026-12-01"))


def test_read_known_distinguishes_missing_from_empty(tmp_path: Path) -> None:
    assert fetch.read_known(None) is None
    assert fetch.read_known(tmp_path / "missing.txt") is None
    path = tmp_path / "known.txt"
    path.write_text("\na/b\n\n")
    assert fetch.read_known(path) == ["a/b"]


def test_next_deadline_is_earliest_future_event() -> None:
    bootstrap = {
        "events": [
            {"deadline_time": "2026-11-28T11:00:00Z"},
            {"deadline_time": "2026-12-04T18:30:00Z"},
            {"deadline_time": "2026-12-01T18:30:00Z"},
        ]
    }
    now = datetime(2026, 11, 30, tzinfo=UTC)
    assert fetch.next_deadline(bootstrap, now) == _DEADLINE
    assert fetch.next_deadline(bootstrap, datetime(2027, 1, 1, tzinfo=UTC)) is None
    assert fetch.next_deadline({}, now) is None


@pytest.mark.parametrize(
    ("now", "last", "due"),
    [
        # Nothing known: capture.
        (datetime(2026, 11, 30, 12, 0, tzinfo=UTC), None, True),
        # 1 h after the last capture, no checkpoint passed: skip.
        (
            datetime(2026, 11, 30, 13, 0, tzinfo=UTC),
            datetime(2026, 11, 30, 12, 0, tzinfo=UTC),
            False,
        ),
        # Cadence reached.
        (
            datetime(2026, 11, 30, 15, 0, tzinfo=UTC),
            datetime(2026, 11, 30, 12, 0, tzinfo=UTC),
            True,
        ),
        # T-24h (18:30) passed since the last capture.
        (
            datetime(2026, 11, 30, 18, 31, tzinfo=UTC),
            datetime(2026, 11, 30, 18, 0, tzinfo=UTC),
            True,
        ),
        # T-90m (17:00) passed since the last capture.
        (
            datetime(2026, 12, 1, 17, 5, tzinfo=UTC),
            datetime(2026, 12, 1, 16, 0, tzinfo=UTC),
            True,
        ),
        # Already captured after T-90m.
        (
            datetime(2026, 12, 1, 17, 30, tzinfo=UTC),
            datetime(2026, 12, 1, 17, 5, tzinfo=UTC),
            False,
        ),
    ],
)
def test_fixtures_capture_due(now: datetime, last: datetime | None, due: bool) -> None:
    assert fetch.fixtures_capture_due(now, _DEADLINE, last) is due


def test_fixtures_capture_due_without_deadline_captures() -> None:
    last = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
    assert fetch.fixtures_capture_due(last + timedelta(minutes=15), None, last)


@settings(max_examples=50)
@given(gaps=st.lists(st.integers(min_value=1, max_value=60), min_size=1))
def test_late_runs_still_capture_every_checkpoint(gaps: list[int]) -> None:
    """Kind guard: however late or sparse the cron runs (gaps up to 1 h).

    Each checkpoint is captured by the first run after it, and no gap between
    captures exceeds the cadence plus the gap between runs.
    """
    now = _DEADLINE - timedelta(hours=30)
    captures: list[datetime] = []
    runs: list[datetime] = []
    index = 0
    while now < _DEADLINE:
        runs.append(now)
        last = captures[-1] if captures else None
        if fetch.fixtures_capture_due(now, _DEADLINE, last):
            captures.append(now)
        now += timedelta(minutes=gaps[index % len(gaps)])
        index += 1
    for offset in fetch.CHECKPOINT_OFFSETS:
        fire = _DEADLINE - offset
        first_run = min(run for run in runs if run >= fire)
        assert first_run in captures
    for before, after in zip(captures, captures[1:], strict=False):
        assert after - before <= fetch.FIXTURES_CADENCE + timedelta(minutes=60)


def test_fixtures_stale_only_near_a_deadline() -> None:
    six = timedelta(hours=6)
    near = _DEADLINE - timedelta(hours=10)
    assert fetch.fixtures_stale(near, _DEADLINE, near - timedelta(hours=7), six)
    assert fetch.fixtures_stale(near, _DEADLINE, None, six)
    assert not fetch.fixtures_stale(near, _DEADLINE, near - timedelta(hours=5), six)
    far = _DEADLINE - timedelta(hours=30)
    assert not fetch.fixtures_stale(far, _DEADLINE, None, six)
    assert not fetch.fixtures_stale(near, None, None, six)


def _fake_http(
    monkeypatch: pytest.MonkeyPatch, *, bootstrap_status: int = 200
) -> list[str]:
    seen: list[str] = []
    bootstrap = {"events": [{"deadline_time": "2026-12-01T18:30:00Z"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == fetch.FPL_BOOTSTRAP_URL:
            return httpx.Response(bootstrap_status, json=bootstrap)
        return httpx.Response(200, text="Div\nE0\n")

    real_client = httpx.Client

    def fake_client(*args: object, **kwargs: object) -> httpx.Client:
        kwargs = dict(kwargs)
        kwargs["transport"] = httpx.MockTransport(handler)
        return real_client(*args, **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", fake_client)
    return seen


def _due_argv(tmp_path: Path, known: list[str] | None) -> list[str]:
    argv = [
        "--out",
        str(tmp_path / "raw"),
        "--status-dir",
        str(tmp_path / "status"),
        "--fixtures",
        "--no-e0",
        "--only-if-due",
        "--known",
        str(tmp_path / "known.txt"),
    ]
    if known is not None:
        (tmp_path / "known.txt").write_text("\n".join(known) + "\n")
    return argv


def _outputs(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    pairs = [line.split("=", 1) for line in path.read_text().splitlines()]
    return {key: value for key, value in pairs}


def test_main_only_if_due_skips_when_not_due(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = _fake_http(monkeypatch)
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    argv = _due_argv(tmp_path, _listing("2026-11-30T12-00-00Z"))
    now = datetime(2026, 11, 30, 13, 0, tzinfo=UTC)
    assert fetch.main(argv, now=now) == 0
    assert seen == [fetch.FPL_BOOTSTRAP_URL]
    assert not list((tmp_path / "raw").rglob("fixtures.csv"))
    assert _outputs(out) == {"source_ok": "true"}


def test_main_only_if_due_alerts_when_stale_then_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Regression (bug:workflow): GW13's capture gap went unnoticed."""
    seen = _fake_http(monkeypatch)
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    # Last capture 2026-11-30 09:04; the next run comes 2026-12-01 12:16.
    argv = _due_argv(tmp_path, _listing("2026-11-30T09-04-00Z"))
    now = datetime(2026, 12, 1, 12, 16, tzinfo=UTC)
    assert fetch.main(argv, now=now) == 0
    assert seen == [fetch.FPL_BOOTSTRAP_URL, fetch.FIXTURES_URL]
    assert len(list((tmp_path / "raw").rglob("fixtures.csv"))) == 1
    outputs = _outputs(out)
    message = outputs["fixtures_stale_message"]
    assert outputs["fixtures_stale"] == "true"
    assert "2026-12-01 18:30 UTC deadline" in message
    assert "2026-11-30T09-04-00Z is older than 6h" in message
    assert outputs["source_ok"] == "true"
    assert "::warning::fixtures.csv stale" in capsys.readouterr().out


def test_main_only_if_due_without_listing_captures_and_never_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_http(monkeypatch)
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    argv = _due_argv(tmp_path, None)
    now = datetime(2026, 12, 1, 12, 16, tzinfo=UTC)
    assert fetch.main(argv, now=now) == 0
    assert len(list((tmp_path / "raw").rglob("fixtures.csv"))) == 1
    assert "fixtures_stale" not in _outputs(out)


def test_main_only_if_due_unknown_deadline_warns_and_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen = _fake_http(monkeypatch, bootstrap_status=503)
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    argv = _due_argv(tmp_path, _listing("2026-12-01T12-00-00Z"))
    now = datetime(2026, 12, 1, 12, 16, tzinfo=UTC)
    assert fetch.main([*argv, "--stale-hours", "1"], now=now) == 0
    assert seen == [fetch.FPL_BOOTSTRAP_URL, fetch.FIXTURES_URL]
    assert "fixtures_stale" not in _outputs(out)
    assert "next FPL deadline unknown" in capsys.readouterr().out


def test_main_only_if_due_needs_fixtures_only(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fetch.main(["--out", str(tmp_path), "--fixtures", "--only-if-due"])
