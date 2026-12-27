"""fetch_the_odds_api: write-once captures, throttle, key handling, no network."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

_PATH = Path(__file__).parents[2] / "scripts" / "fetch_the_odds_api.py"
_SPEC = importlib.util.spec_from_file_location("fplt_fetch_the_odds_api", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
fetch = importlib.util.module_from_spec(_SPEC)
sys.modules["fplt_fetch_the_odds_api"] = fetch
_SPEC.loader.exec_module(fetch)

_NOW = datetime(2026, 12, 27, 14, 50, tzinfo=UTC)
_DEADLINE = datetime(2026, 12, 29, 18, 0, tzinfo=UTC)
_CHECKPOINTS = (timedelta(hours=24), timedelta(hours=6), timedelta(minutes=90))
# Shape of a /v4/sports/soccer_epl/odds response (one event, one bookmaker).
_EVENTS: list[dict[str, Any]] = [
    {
        "id": "e1",
        "sport_key": "soccer_epl",
        "commence_time": "2026-12-30T19:30:00Z",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "bookmakers": [
            {
                "key": "williamhill",
                "markets": [
                    {
                        "key": "h2h",
                        "outcomes": [
                            {"name": "Arsenal", "price": 2.0},
                            {"name": "Chelsea", "price": 3.8},
                            {"name": "Draw", "price": 3.5},
                        ],
                    }
                ],
            }
        ],
    }
]


def _client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _odds_ok(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=_EVENTS, headers={"x-requests-remaining": "478"})


def _read(path: Path) -> Any:
    return json.loads(gzip.decompress(path.read_bytes()))


def test_odds_raw_path_layout(tmp_path: Path) -> None:
    path = fetch.odds_raw_path(tmp_path, "2026-27", "2026-12-27T14-50-00Z")
    assert path.relative_to(tmp_path).as_posix() == (
        "the_odds_api/season=2026-27/captured_at=2026-12-27T14-50-00Z/odds.json.gz"
    )


def test_write_once_never_overwrites(tmp_path: Path) -> None:
    path = tmp_path / "a" / "odds.json.gz"
    assert fetch.write_once(path, b"[1]") is True
    assert fetch.write_once(path, b"[2]") is False
    assert _read(path) == [1]


def test_fetch_odds_writes_verbatim_body_and_sends_params(tmp_path: Path) -> None:
    seen: list[httpx.URL] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url)
        return _odds_ok(request)

    result = fetch.fetch_odds(_client(handler), tmp_path, "k3y", _NOW)
    assert result.wrote is True
    assert result.events == 1
    assert result.remaining == 478
    assert _read(result.path) == _EVENTS
    assert result.path == fetch.odds_raw_path(
        tmp_path, "2026-27", "2026-12-27T14-50-00Z"
    )
    params = dict(seen[0].params)
    assert params == {**fetch.ODDS_PARAMS, "apiKey": "k3y"}
    assert seen[0].path == "/v4/sports/soccer_epl/odds"


def test_fetch_odds_without_quota_header(tmp_path: Path) -> None:
    result = fetch.fetch_odds(
        _client(lambda r: httpx.Response(200, json=[])), tmp_path, "k", _NOW
    )
    assert result.remaining is None
    assert result.events == 0


@pytest.mark.parametrize("status", [401, 403, 422, 429])
def test_fetch_odds_refusal_writes_nothing(tmp_path: Path, status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"message": "OUT_OF_USAGE_CREDITS"})

    with pytest.raises(fetch.OddsApiRefused, match=f"HTTP {status}") as info:
        fetch.fetch_odds(_client(handler), tmp_path, "secretkey", _NOW)
    assert "secretkey" not in str(info.value)
    assert not any(tmp_path.rglob("*.gz"))


@pytest.mark.parametrize(
    ("body", "match"),
    [(b"not json", "not JSON"), (b'{"message": "x"}', "not a list")],
)
def test_fetch_odds_bad_body_is_refused(
    tmp_path: Path, body: bytes, match: str
) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    with pytest.raises(fetch.OddsApiRefused, match=match):
        fetch.fetch_odds(_client(handler), tmp_path, "k", _NOW)
    assert not any(tmp_path.rglob("*.gz"))


def test_fetch_odds_server_error_raises_http_error(tmp_path: Path) -> None:
    with pytest.raises(httpx.HTTPStatusError, match="HTTP 503"):
        fetch.fetch_odds(_client(lambda r: httpx.Response(503)), tmp_path, "k", _NOW)


def test_latest_capture_reads_listing() -> None:
    known = [
        "season=2026-27/captured_at=2026-12-27T08-05-00Z/odds.json.gz",
        "season=2026-27/captured_at=2026-12-27T14-05-00Z/odds.json.gz",
        "season=2026-27/other.txt",
    ]
    assert fetch.latest_capture(known) == datetime(2026, 12, 27, 14, 5, tzinfo=UTC)
    assert fetch.latest_capture([]) is None


def test_latest_capture_rejects_bad_stamp() -> None:
    with pytest.raises(ValueError, match="does not match"):
        fetch.latest_capture(["season=2026-27/captured_at=2026-12-27/odds.json.gz"])


def test_capture_due_cadence_and_checkpoints() -> None:
    due = fetch.capture_due
    assert due(_NOW, _DEADLINE, None, _CHECKPOINTS) is True
    assert due(_NOW, None, _NOW - timedelta(minutes=5), _CHECKPOINTS) is True
    assert due(_NOW, _DEADLINE, _NOW - fetch.CADENCE, _CHECKPOINTS) is True
    assert due(_NOW, _DEADLINE, _NOW - timedelta(hours=1), _CHECKPOINTS) is False
    t6 = _DEADLINE - timedelta(hours=6)
    minute = timedelta(minutes=1)
    assert due(t6 + minute, _DEADLINE, t6 - timedelta(hours=1), _CHECKPOINTS)
    assert not due(t6 + 2 * minute, _DEADLINE, t6 + minute, _CHECKPOINTS)


@given(
    last_age=st.integers(min_value=0, max_value=48 * 60),
    to_deadline=st.integers(min_value=0, max_value=72 * 60),
)
def test_capture_due_property_never_waits_past_cadence(
    last_age: int, to_deadline: int
) -> None:
    """Due whenever the last capture is CADENCE old; never due twice in a minute
    unless a checkpoint falls inside that minute."""
    now = _NOW
    last = now - timedelta(minutes=last_age)
    deadline = now + timedelta(minutes=to_deadline)
    result = fetch.capture_due(now, deadline, last, _CHECKPOINTS)
    if now - last >= fetch.CADENCE:
        assert result is True
    crossed = any(last < deadline - off <= now for off in _CHECKPOINTS)
    if now - last < fetch.CADENCE:
        assert result is crossed


def test_checkpoints_come_from_football_data_script() -> None:
    from fplt.automation.checkpoints import CHECKPOINTS

    ops = {cp.id: cp.offset for cp in CHECKPOINTS}
    fd = fetch._football_data()
    assert fd.CHECKPOINT_OFFSETS == (ops["T-24h"], ops["T-6h"], ops["T-90m"])


def _status(status_dir: Path) -> dict[str, Any]:
    return json.loads((status_dir / "the_odds_api_unavailable.json").read_text())


def _patch_client(monkeypatch: pytest.MonkeyPatch, handler: Any) -> None:
    real = httpx.Client

    def make(*args: Any, **kwargs: Any) -> httpx.Client:
        kwargs["transport"] = httpx.MockTransport(handler)
        return real(*args, **kwargs)

    monkeypatch.setattr(fetch.httpx, "Client", make)


def test_main_without_key_records_skipped_no_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("THE_ODDS_API_KEY", raising=False)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out.txt"))

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no request without a key")

    _patch_client(monkeypatch, handler)
    code = fetch.main(["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)])
    assert code == 0
    assert _status(tmp_path)["status"] == "skipped_no_credentials"
    outputs = (tmp_path / "out.txt").read_text()
    assert "credentials_alert=true" in outputs
    assert "source_ok=false" in outputs
    assert "THE_ODDS_API_KEY" in capsys.readouterr().err


def test_main_captures_and_marks_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "k")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out.txt"))
    _patch_client(monkeypatch, _odds_ok)
    raw = tmp_path / "raw"
    code = fetch.main(["--out", str(raw), "--status-dir", str(tmp_path)], now=_NOW)
    assert code == 0
    assert _status(tmp_path)["status"] == "ok"
    assert len(list(raw.rglob("odds.json.gz"))) == 1
    captured = capsys.readouterr()
    assert "credits_remaining=478" in captured.err
    assert "credits left" not in captured.out


def test_main_warns_on_low_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "k")
    _patch_client(
        monkeypatch,
        lambda r: httpx.Response(200, json=[], headers={"x-requests-remaining": "6"}),
    )
    code = fetch.main(
        ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)], now=_NOW
    )
    assert code == 0
    assert "::warning::the_odds_api: 6 credits left" in capsys.readouterr().out


def test_main_refusal_fails_run_without_leaking_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "topsecret")
    _patch_client(monkeypatch, lambda r: httpx.Response(401, json={"message": "bad"}))
    code = fetch.main(
        ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)], now=_NOW
    )
    assert code == 1
    assert _status(tmp_path)["consecutive_unavailable"] == 1
    captured = capsys.readouterr()
    assert "::error::the_odds_api refused: HTTP 401" in captured.out
    assert "topsecret" not in captured.out + captured.err


def test_main_network_error_counts_unavailable_without_url(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "topsecret")

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"cannot reach {request.url}", request=request)

    _patch_client(monkeypatch, handler)
    code = fetch.main(
        [
            "--out",
            str(tmp_path / "raw"),
            "--status-dir",
            str(tmp_path),
            "--unavailable-threshold",
            "3",
        ],
        now=_NOW,
    )
    assert code == 0
    state = _status(tmp_path)
    assert state["consecutive_unavailable"] == 1
    captured = capsys.readouterr()
    assert "the_odds_api unavailable: ConnectError" in captured.err
    assert "topsecret" not in captured.out + captured.err + json.dumps(state)


def _bootstrap_and_odds(deadline: datetime, odds_calls: list[int]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fantasy.premierleague.com":
            return httpx.Response(
                200, json={"events": [{"deadline_time": deadline.isoformat()}]}
            )
        odds_calls.append(1)
        return _odds_ok(request)

    return handler


def _known(tmp_path: Path, last: datetime) -> Path:
    path = tmp_path / "known.txt"
    stamp = last.strftime("%Y-%m-%dT%H-%M-%SZ")
    path.write_text(f"season=2026-27/captured_at={stamp}/odds.json.gz\n")
    return path


def test_main_only_if_due_skips_recent_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "k")
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "out.txt"))
    calls: list[int] = []
    _patch_client(monkeypatch, _bootstrap_and_odds(_DEADLINE, calls))
    known = _known(tmp_path, _NOW - timedelta(hours=1))
    args = ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)]
    code = fetch.main([*args, "--only-if-due", "--known", str(known)], now=_NOW)
    assert code == 0
    assert calls == []
    assert "source_ok=true" in (tmp_path / "out.txt").read_text()


def test_main_only_if_due_captures_at_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "k")
    calls: list[int] = []
    deadline = _NOW + timedelta(hours=6) - timedelta(minutes=1)
    _patch_client(monkeypatch, _bootstrap_and_odds(deadline, calls))
    known = _known(tmp_path, _NOW - timedelta(hours=1))
    args = ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)]
    code = fetch.main([*args, "--only-if-due", "--known", str(known)], now=_NOW)
    assert code == 0
    assert calls == [1]


def test_main_only_if_due_unknown_deadline_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("THE_ODDS_API_KEY", "k")
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "fantasy.premierleague.com":
            return httpx.Response(503)
        calls.append(1)
        return _odds_ok(request)

    _patch_client(monkeypatch, handler)
    known = _known(tmp_path, _NOW - timedelta(hours=1))
    args = ["--out", str(tmp_path / "raw"), "--status-dir", str(tmp_path)]
    code = fetch.main([*args, "--only-if-due", "--known", str(known)], now=_NOW)
    assert code == 0
    assert calls == [1]
    assert "next FPL deadline unknown" in capsys.readouterr().out


def test_load_script_raises_on_missing_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "fplt_missing_module", raising=False)
    with pytest.raises(FileNotFoundError):
        fetch._load_script("fplt_missing_module", "scripts/does_not_exist.py")
