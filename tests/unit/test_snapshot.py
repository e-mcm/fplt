"""Snapshot decisions and a dry run against a recorded payload."""

from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx

_PATH = Path(__file__).parents[2] / "scripts" / "snapshot.py"
_SPEC = importlib.util.spec_from_file_location("fplt_snapshot", _PATH)
assert _SPEC is not None
assert _SPEC.loader is not None
snapshot = importlib.util.module_from_spec(_SPEC)
sys.modules["fplt_snapshot"] = snapshot
_SPEC.loader.exec_module(snapshot)

_FIXTURES = Path(__file__).parents[1] / "fixtures" / "snapshot"
_NOW = datetime(2024, 8, 16, 10, 0, tzinfo=UTC)


def _load(name: str) -> object:
    return json.loads((_FIXTURES / name).read_text())


def test_should_snapshot_when_deadline_is_close() -> None:
    deadline = _NOW + timedelta(hours=5)
    last = _NOW - timedelta(hours=1)
    assert snapshot.should_snapshot(_NOW, deadline, last)


def test_dense_window_snapshots_every_fifteen_minutes() -> None:
    deadline = _NOW + timedelta(hours=2)
    assert snapshot.should_snapshot(_NOW, deadline, _NOW - timedelta(minutes=15))
    assert not snapshot.should_snapshot(_NOW, deadline, _NOW - timedelta(minutes=5))


def test_near_window_skips_fresh_hourly_capture() -> None:
    deadline = _NOW + timedelta(hours=5)
    assert not snapshot.should_snapshot(_NOW, deadline, _NOW - timedelta(minutes=30))


def test_should_snapshot_when_stale() -> None:
    deadline = _NOW + timedelta(days=3)
    last = _NOW - timedelta(hours=13)
    assert snapshot.should_snapshot(_NOW, deadline, last)


def test_skips_when_fresh_and_deadline_is_far() -> None:
    deadline = _NOW + timedelta(days=3)
    last = _NOW - timedelta(hours=2)
    assert not snapshot.should_snapshot(_NOW, deadline, last)


def test_dry_run_writes_gzipped_json_once(tmp_path: Path) -> None:
    bootstrap = _load("bootstrap_static.json")
    fixtures = _load("fixtures.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bootstrap-static/"):
            return httpx.Response(200, json=bootstrap)
        if request.url.path.endswith("/fixtures/"):
            return httpx.Response(200, json=fixtures)
        raise AssertionError(request.url.path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    root = tmp_path / "raw"
    first = snapshot.capture(client, root, now=_NOW)
    second = snapshot.capture(client, root, now=_NOW)
    assert first.wrote_static
    assert not second.wrote_static
    path = snapshot.snapshot_path(root, "2024-25", _NOW, "bootstrap_static")
    assert path.exists()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        assert json.load(handle)["events"][0]["id"] == 1
    fixtures_path = snapshot.snapshot_path(root, "2024-25", _NOW, "fixtures")
    assert fixtures_path.exists()


def test_checked_gameweek_is_captured_once(tmp_path: Path) -> None:
    bootstrap = _load("bootstrap_checked.json")
    calls = {"live": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/bootstrap-static/"):
            return httpx.Response(200, json=bootstrap)
        if request.url.path.endswith("/fixtures/"):
            return httpx.Response(200, json=[])
        if request.url.path.endswith("/event/1/live/"):
            calls["live"] += 1
            return httpx.Response(200, json=_load("event_live.json"))
        raise AssertionError(request.url.path)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    snapshot.capture(client, tmp_path, now=_NOW)
    snapshot.capture(client, tmp_path, now=_NOW + timedelta(minutes=5))
    assert calls["live"] == 1


def _known_live(season: str, gw: int, at: datetime) -> str:
    stamp = at.strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"season={season}/event_live/gw={gw}/captured_at={stamp}/event_live.json.gz"


def _known_static(season: str, at: datetime) -> str:
    stamp = at.strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"season={season}/captured_at={stamp}/bootstrap_static.json.gz"


def _checked_client(calls: dict[str, int]) -> httpx.Client:
    bootstrap = _load("bootstrap_checked.json")

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/bootstrap-static/"):
            return httpx.Response(200, json=bootstrap)
        if path.endswith("/fixtures/"):
            calls["fixtures"] = calls.get("fixtures", 0) + 1
            return httpx.Response(200, json=[])
        if path.endswith("/event/1/live/"):
            calls["live"] = calls.get("live", 0) + 1
            return httpx.Response(200, json=_load("event_live.json"))
        raise AssertionError(path)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_fresh_dir_with_known_captures_skips_refetch(tmp_path: Path) -> None:
    """Regression for #609: GHA runs in an empty dir every time.

    Before ``known``, each run saw no earlier capture, so it wrote bootstrap
    on every run and refetched every checked gameweek's live payload.
    """
    calls: dict[str, int] = {}
    client = _checked_client(calls)
    first = snapshot.capture(client, tmp_path / "run1", now=_NOW)
    assert first.wrote_static
    assert first.live_gameweeks == [1]
    known = [
        str(p.relative_to(tmp_path / "run1" / "fpl_api"))
        for p in (tmp_path / "run1").rglob("*.json.gz")
    ]
    later = _NOW + timedelta(minutes=15)
    second = snapshot.capture(client, tmp_path / "run2", now=later, known=known)
    assert not second.wrote_static
    assert second.live_gameweeks == []
    assert calls == {"fixtures": 1, "live": 1}
    assert not (tmp_path / "run2").exists()


def test_without_known_a_fresh_dir_refetches(tmp_path: Path) -> None:
    calls: dict[str, int] = {}
    client = _checked_client(calls)
    snapshot.capture(client, tmp_path / "run1", now=_NOW)
    snapshot.capture(client, tmp_path / "run2", now=_NOW + timedelta(minutes=15))
    assert calls["live"] == 2


def test_known_bootstrap_drives_the_throttle(tmp_path: Path) -> None:
    season = "2024-25"
    assert snapshot.latest_snapshot(tmp_path, season) is None
    older = _NOW - timedelta(hours=13)
    newer = _NOW - timedelta(hours=2)
    known = [
        _known_static(season, older),
        _known_static(season, newer),
        _known_static("2023-24", _NOW),
        f"season={season}/captured_at=x/fixtures.json.gz",
    ]
    assert snapshot.latest_snapshot(tmp_path, season, known) == newer


def test_latest_live_merges_disk_and_known(tmp_path: Path) -> None:
    season = "2024-25"
    on_disk = snapshot.event_live_path(tmp_path, season, 1, _NOW - timedelta(days=2))
    on_disk.parent.mkdir(parents=True)
    on_disk.write_bytes(b"")
    assert snapshot.latest_live(tmp_path, season, 1) == _NOW - timedelta(days=2)
    known = [
        _known_live(season, 1, _NOW - timedelta(days=1)),
        _known_live(season, 2, _NOW),
    ]
    assert snapshot.latest_live(tmp_path, season, 1, known) == _NOW - timedelta(days=1)
    assert snapshot.latest_live(tmp_path, season, 3, known) is None


def test_live_due_rechecks_recent_gameweeks_daily() -> None:
    checked = [1, 2, 3, 4]
    day = timedelta(hours=24)
    assert snapshot.live_due(1, checked, None, _NOW)
    assert not snapshot.live_due(4, checked, _NOW - timedelta(hours=23), _NOW)
    assert snapshot.live_due(4, checked, _NOW - day, _NOW)
    assert snapshot.live_due(3, checked, _NOW - day, _NOW)
    assert not snapshot.live_due(2, checked, _NOW - timedelta(days=30), _NOW)


def test_correction_recheck_refetches_recent_gameweek(tmp_path: Path) -> None:
    """A gameweek checked yesterday is fetched again so FPL corrections land."""
    calls: dict[str, int] = {}
    client = _checked_client(calls)
    known = [
        _known_static("2024-25", _NOW - timedelta(hours=1)),
        _known_live("2024-25", 1, _NOW - timedelta(hours=25)),
    ]
    result = snapshot.capture(client, tmp_path, now=_NOW, known=known)
    assert result.live_gameweeks == [1]
    assert calls == {"live": 1}
    fresh = [_known_live("2024-25", 1, _NOW - timedelta(hours=1)), known[0]]
    again = snapshot.capture(client, tmp_path / "next", now=_NOW, known=fresh)
    assert again.live_gameweeks == []
    assert calls == {"live": 1}


def test_read_known(tmp_path: Path) -> None:
    assert snapshot.read_known(None) == []
    assert snapshot.read_known(tmp_path / "missing.txt") == []
    path = tmp_path / "known.txt"
    path.write_text("a/b.json.gz\n\n  c/d.json.gz  \n")
    assert snapshot.read_known(path) == ["a/b.json.gz", "c/d.json.gz"]
