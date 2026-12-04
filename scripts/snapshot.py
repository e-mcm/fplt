"""Capture FPL API snapshots.

This file imports only the standard library and httpx so it can run in a
minimal GitHub Actions job. Raw responses are written once as gzipped JSON.

Cadence (workflow cron every 15 minutes; this function throttles writes):

- Within 3 hours of the next deadline: at most every 15 minutes.
- Within 6 hours: at most every hour.
- Otherwise: at most every 12 hours.

``event/{gw}/live`` is fetched once per ``data_checked`` gameweek, and the
newest ``_LIVE_RECHECK_GWS`` checked gameweeks are fetched again at most every
``_LIVE_RECHECK`` so later FPL corrections still land in raw.

The workflow runs in an empty directory, so it passes ``--known``: the raw
paths already in the bucket (``rclone lsf -R`` of ``raw/fpl_api/``). Without
it every run looked like the first, which disabled the throttle and refetched
every checked gameweek on every run (#609).
"""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

API_ROOT = "https://fantasy.premierleague.com/api"
_DEADLINE_WINDOW = timedelta(hours=6)
_DENSE_WINDOW = timedelta(hours=3)
_DENSE_STALENESS = timedelta(minutes=15)
_NEAR_STALENESS = timedelta(hours=1)
_MAX_STALENESS = timedelta(hours=12)
_LIVE_RECHECK = timedelta(hours=24)
_LIVE_RECHECK_GWS = 2


def season_label(moment: datetime) -> str:
    """FPL season containing ``moment``. A season starts in July."""
    year = moment.year if moment.month >= 7 else moment.year - 1
    return f"{year}-{(year + 1) % 100:02d}"


def _parse_deadline(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def next_deadline(bootstrap: dict[str, Any], now: datetime) -> datetime | None:
    """Earliest event deadline that is still in the future."""
    future: list[datetime] = []
    for event in bootstrap.get("events", []):
        deadline = _parse_deadline(str(event["deadline_time"]))
        if deadline >= now:
            future.append(deadline)
    return min(future) if future else None


def should_snapshot(
    now: datetime,
    deadline: datetime | None,
    last_snapshot: datetime | None,
) -> bool:
    """True when the cadence says a new bootstrap/fixtures capture is due."""
    if deadline is not None:
        until = deadline - now
        if timedelta(0) <= until <= _DENSE_WINDOW:
            return last_snapshot is None or now - last_snapshot >= _DENSE_STALENESS
        if timedelta(0) <= until <= _DEADLINE_WINDOW:
            return last_snapshot is None or now - last_snapshot >= _NEAR_STALENESS
    if last_snapshot is None or now - last_snapshot > _MAX_STALENESS:
        return True
    return False


def checked_gameweeks(bootstrap: dict[str, Any]) -> list[int]:
    """Gameweeks whose results are official (``data_checked``)."""
    return [
        int(event["id"])
        for event in bootstrap.get("events", [])
        if event.get("data_checked")
    ]


def stamp(moment: datetime) -> str:
    """Filesystem-safe UTC timestamp."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")


def snapshot_path(root: Path, season: str, captured_at: datetime, name: str) -> Path:
    """Path for a bootstrap or fixtures snapshot. Never used for event live."""
    return (
        root
        / "fpl_api"
        / f"season={season}"
        / f"captured_at={stamp(captured_at)}"
        / f"{name}.json.gz"
    )


def event_live_path(root: Path, season: str, gw: int, captured_at: datetime) -> Path:
    """Path for one gameweek's live payload."""
    return (
        root
        / "fpl_api"
        / f"season={season}"
        / "event_live"
        / f"gw={gw}"
        / f"captured_at={stamp(captured_at)}"
        / "event_live.json.gz"
    )


def write_once(path: Path, payload: Any) -> bool:
    """Write gzipped JSON if ``path`` does not exist. Return whether it wrote."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    return True


def read_known(path: Path | None) -> list[str]:
    """Raw paths already in the bucket, relative to ``raw/fpl_api/``."""
    if path is None or not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def _parse_stamp(value: str) -> datetime:
    return datetime.strptime(value, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=UTC)


def _latest_stamp(
    root: Path, prefix: str, filename: str, known: Sequence[str]
) -> datetime | None:
    """Newest ``captured_at`` under ``fpl_api/<prefix>`` on disk or in ``known``."""
    stamps = [
        path.parent.name.removeprefix("captured_at=")
        for path in (root / "fpl_api" / prefix).glob(f"captured_at=*/{filename}")
    ]
    lead = f"{prefix}/captured_at="
    for entry in known:
        if entry.startswith(lead) and entry.endswith(f"/{filename}"):
            stamps.append(entry[len(lead) :].split("/", 1)[0])
    if not stamps:
        return None
    return _parse_stamp(max(stamps))


def latest_snapshot(
    root: Path, season: str, known: Sequence[str] = ()
) -> datetime | None:
    """Most recent bootstrap capture for ``season`` on disk or in ``known``."""
    return _latest_stamp(root, f"season={season}", "bootstrap_static.json.gz", known)


def latest_live(
    root: Path, season: str, gw: int, known: Sequence[str] = ()
) -> datetime | None:
    """Most recent ``event/{gw}/live`` capture on disk or in ``known``."""
    return _latest_stamp(
        root, f"season={season}/event_live/gw={gw}", "event_live.json.gz", known
    )


def live_due(
    gw: int, checked: Sequence[int], last: datetime | None, now: datetime
) -> bool:
    """Whether ``event/{gw}/live`` should be fetched now.

    Always for a checked gameweek with no capture. Otherwise only for the
    newest ``_LIVE_RECHECK_GWS`` checked gameweeks, once ``_LIVE_RECHECK`` has
    passed, so FPL's post-check corrections are picked up without refetching
    the whole season on every run.
    """
    if last is None:
        return True
    recent = sorted(checked)[-_LIVE_RECHECK_GWS:]
    return gw in recent and now - last >= _LIVE_RECHECK


@dataclass(frozen=True)
class CaptureResult:
    """Files written by one capture."""

    wrote_static: bool
    live_gameweeks: list[int]


def capture(
    client: httpx.Client,
    root: Path,
    now: datetime | None = None,
    known: Sequence[str] = (),
) -> CaptureResult:
    """Snapshot bootstrap and fixtures when due, and any due live payloads.

    ``known`` lists raw paths already in the bucket (relative to
    ``raw/fpl_api/``) so a run in an empty directory still sees earlier
    captures.
    """
    moment = now or datetime.now(UTC)
    bootstrap = client.get(f"{API_ROOT}/bootstrap-static/").json()
    season = season_label(moment)
    deadline = next_deadline(bootstrap, moment)
    last = latest_snapshot(root, season, known)
    wrote_static = False
    if should_snapshot(moment, deadline, last):
        fixtures = client.get(f"{API_ROOT}/fixtures/").json()
        captured = snapshot_path(root, season, moment, "bootstrap_static")
        wrote_static = write_once(captured, bootstrap)
        write_once(snapshot_path(root, season, moment, "fixtures"), fixtures)
    live: list[int] = []
    checked = checked_gameweeks(bootstrap)
    for gw in checked:
        path = event_live_path(root, season, gw, moment)
        if path.exists():
            continue
        if not live_due(gw, checked, latest_live(root, season, gw, known), moment):
            continue
        payload = client.get(f"{API_ROOT}/event/{gw}/live/").json()
        if write_once(path, payload):
            live.append(gw)
    return CaptureResult(wrote_static=wrote_static, live_gameweeks=live)


def main(argv: list[str] | None = None) -> None:
    """Capture into ``--out`` (default ``./data/raw``)."""
    parser = argparse.ArgumentParser(prog="snapshot")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--known",
        type=Path,
        default=None,
        help="File of raw paths already in the bucket (rclone lsf -R raw/fpl_api/)",
    )
    args = parser.parse_args(argv)
    known = read_known(args.known)
    with httpx.Client(timeout=30.0) as client:
        result = capture(client, args.out, known=known)
    print(
        f"static={'wrote' if result.wrote_static else 'skipped'} "
        f"live={result.live_gameweeks}"
    )


if __name__ == "__main__":
    main()
