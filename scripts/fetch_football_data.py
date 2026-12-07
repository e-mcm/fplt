"""Download football-data.co.uk CSVs write-once into raw storage.

This file imports only the standard library and httpx so it can run in a
minimal job. Existing paths are never overwritten. Pass ``--captured-at`` for
monthly refresh captures under ``season=…/captured_at=…/E0.csv``. Pass
``--fixtures`` to also capture ``fixtures.csv`` (upcoming matches with
pre-match odds) under ``season=…/fixtures/captured_at=<UTC stamp>/``, and
``--no-e0`` to capture only that.

``--only-if-due`` throttles the ``fixtures.csv`` capture the way
``scripts/snapshot.py`` throttles FPL captures: the workflow runs it often and
passes ``--known`` (an ``rclone lsf -R`` listing of ``raw/football_data/``), and
a capture is written only when the last one is ``FIXTURES_CADENCE`` old or one
of the ops-tick deadline checkpoints (T-24h / T-6h / T-90m) has passed since
it. A missed run is caught up on the next one. Before capturing, a run that
finds no capture newer than ``fixtures_stale_hours`` within T-24h of a
deadline sets the ``fixtures_stale`` output so the workflow alerts.
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import httpx


def _capture_health() -> ModuleType:
    """Load ``fplt.data.capture_health`` without importing heavy ``fplt.data``."""
    name = "fplt_data_capture_health"
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "fplt"
        / "data"
        / "capture_health.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load capture_health from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


API_ROOT = "https://www.football-data.co.uk/mmz4281"
FIXTURES_URL = "https://www.football-data.co.uk/fixtures.csv"
FPL_BOOTSTRAP_URL = "https://fantasy.premierleague.com/api/bootstrap-static/"
# Base fixtures.csv cadence; the deadline checkpoints add captures on top.
FIXTURES_CADENCE = timedelta(hours=3)
# The ops-tick checkpoints T-24h / T-6h / T-90m
# (fplt.automation.checkpoints.CHECKPOINTS; a unit test pins the match).
CHECKPOINT_OFFSETS = (timedelta(hours=24), timedelta(hours=6), timedelta(minutes=90))
_STAMP = "%Y-%m-%dT%H-%M-%SZ"
_USER_AGENT = (
    "Mozilla/5.0 (compatible; fplt-football-data-fetch/1.0; "
    "+https://github.com/e-mcm/fplt)"
)
_CAPTURED_AT = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_SEASON = re.compile(r"^(\d{4})-(\d{2})$")


@dataclass(frozen=True)
class CaptureResult:
    """Whether a season CSV was written."""

    season: str
    path: Path
    wrote: bool


def season_token(season: str) -> str:
    """Convert ``2024-25`` to football-data's ``2425`` path token."""
    start, end = season.split("-", 1)
    return f"{int(start) % 100:02d}{int(end) % 100:02d}"


def season_label(moment: datetime) -> str:
    """FPL season containing ``moment``. A season starts in July."""
    year = moment.year if moment.month >= 7 else moment.year - 1
    return f"{year}-{(year + 1) % 100:02d}"


def valid_season(season: str) -> bool:
    """True for an FPL season label ``YYYY-YY`` whose years are consecutive."""
    match = _SEASON.match(season)
    if match is None:
        return False
    start, end = int(match.group(1)), int(match.group(2))
    return (start + 1) % 100 == end


def e0_url(season: str) -> str:
    """Public CSV URL for one Premier League season."""
    return f"{API_ROOT}/{season_token(season)}/E0.csv"


def e0_raw_path(raw_root: Path, season: str, *, captured_at: str | None = None) -> Path:
    """Write-once path for one E0 CSV under ``raw/football_data``."""
    base = raw_root / "football_data" / f"season={season}"
    if captured_at is None:
        return base / "E0.csv"
    return base / f"captured_at={captured_at}" / "E0.csv"


def fixtures_raw_path(raw_root: Path, season: str, captured_at: str) -> Path:
    """Write-once path for one ``fixtures.csv`` capture (full UTC stamp)."""
    return (
        raw_root
        / "football_data"
        / f"season={season}"
        / "fixtures"
        / f"captured_at={captured_at}"
        / "fixtures.csv"
    )


def write_once(path: Path, body: str) -> bool:
    """Write UTF-8 text if ``path`` does not exist. Return whether it wrote."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    return True


def fetch_season(
    client: httpx.Client,
    root: Path,
    season: str,
    *,
    captured_at: str | None = None,
) -> CaptureResult:
    """Download one E0 CSV into ``root`` unless the destination already exists."""
    path = e0_raw_path(root, season, captured_at=captured_at)
    if path.exists():
        return CaptureResult(season=season, path=path, wrote=False)
    response = client.get(e0_url(season))
    response.raise_for_status()
    wrote = write_once(path, response.text)
    return CaptureResult(season=season, path=path, wrote=wrote)


def fetch_fixtures(client: httpx.Client, root: Path, moment: datetime) -> CaptureResult:
    """Download ``fixtures.csv`` stamped with ``moment`` (UTC) write-once."""
    season = season_label(moment)
    stamp = moment.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    path = fixtures_raw_path(root, season, stamp)
    if path.exists():
        return CaptureResult(season=season, path=path, wrote=False)
    response = client.get(FIXTURES_URL)
    response.raise_for_status()
    return CaptureResult(
        season=season, path=path, wrote=write_once(path, response.text)
    )


def read_known(path: Path | None) -> list[str] | None:
    """Listed ``raw/football_data/`` paths, or ``None`` when no listing exists."""
    if path is None or not path.is_file():
        return None
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def latest_fixtures_capture(known: Sequence[str]) -> datetime | None:
    """Newest ``fixtures.csv`` ``captured_at`` in a ``raw/football_data/`` listing.

    Raises:
        ValueError: A ``captured_at=`` directory is not a full UTC stamp.
    """
    stamps: list[datetime] = []
    for entry in known:
        parts = entry.split("/")
        if len(parts) != 4 or parts[1] != "fixtures" or parts[3] != "fixtures.csv":
            continue
        stamp = parts[2].removeprefix("captured_at=")
        stamps.append(datetime.strptime(stamp, _STAMP).replace(tzinfo=UTC))
    return max(stamps, default=None)


def next_deadline(bootstrap: dict[str, Any], now: datetime) -> datetime | None:
    """Earliest ``events[].deadline_time`` at or after ``now``."""
    future = [
        deadline
        for event in bootstrap.get("events", [])
        if (deadline := datetime.fromisoformat(str(event["deadline_time"]))) >= now
    ]
    return min(future, default=None)


def fixtures_capture_due(
    now: datetime, deadline: datetime | None, last: datetime | None
) -> bool:
    """Whether a ``fixtures.csv`` capture is due (no deadline known: capture)."""
    if last is None or deadline is None or now - last >= FIXTURES_CADENCE:
        return True
    return any(last < deadline - offset <= now for offset in CHECKPOINT_OFFSETS)


def fixtures_stale(
    now: datetime,
    deadline: datetime | None,
    last: datetime | None,
    max_age: timedelta,
) -> bool:
    """True within T-24h of a deadline when no capture is newer than ``max_age``."""
    if deadline is None or not timedelta(0) <= deadline - now <= CHECKPOINT_OFFSETS[0]:
        return False
    return last is None or now - last > max_age


def _due_or_skip(
    client: httpx.Client, args: argparse.Namespace, moment: datetime
) -> bool:
    """Run the ``--only-if-due`` throttle and staleness check; return due."""
    health = _capture_health()
    known = read_known(args.known)
    last = None if known is None else latest_fixtures_capture(known)
    try:
        response = client.get(FPL_BOOTSTRAP_URL)
        response.raise_for_status()
        deadline = next_deadline(response.json(), moment)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        health.emit_github_warning(
            f"football_data: next FPL deadline unknown ({exc}); "
            "capturing fixtures.csv without the throttle or staleness check"
        )
        deadline = None
    hours = (
        health.load_fixtures_stale_hours()
        if args.stale_hours is None
        else args.stale_hours
    )
    if known is not None and fixtures_stale(
        moment, deadline, last, timedelta(hours=hours)
    ):
        newest = "none" if last is None else last.strftime(_STAMP)
        message = (
            f"fixtures.csv stale before the {deadline:%Y-%m-%d %H:%M} UTC deadline: "
            f"newest capture {newest} is older than {hours}h "
            "(docs/ops-runbook.md#fixtures-capture-stale)"
        )
        health.emit_github_warning(message)
        health.set_github_output("fixtures_stale", "true")
        health.set_github_output("fixtures_stale_message", message)
    return fixtures_capture_due(moment, deadline, last)


def main(argv: list[str] | None = None, *, now: datetime | None = None) -> int:
    """CLI entry: fetch E0 season CSVs and/or ``fixtures.csv`` write-once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Raw root (usually $FPLT_DATA_DIR/raw)",
    )
    parser.add_argument(
        "--season",
        action="append",
        help=(
            "FPL season label, e.g. 2024-25 (repeatable). Default: current. "
            "A past season is a backfill: it lands under today's --captured-at, "
            "never a historical stamp."
        ),
    )
    parser.add_argument(
        "--captured-at",
        default=None,
        help=(
            "UTC calendar day YYYY-MM-DD for a monthly write-once capture path. "
            "Omit for legacy season=/E0.csv."
        ),
    )
    parser.add_argument(
        "--status-dir",
        type=Path,
        default=Path("data/status"),
        help="Local status/ mirror for unavailable counters (R2 status/).",
    )
    parser.add_argument(
        "--unavailable-threshold",
        type=int,
        default=None,
        help="Consecutive unavailable runs before exit non-zero (default: config).",
    )
    parser.add_argument(
        "--fixtures",
        action="store_true",
        help="Also capture fixtures.csv (upcoming matches, pre-match odds).",
    )
    parser.add_argument(
        "--no-e0",
        action="store_true",
        help="Skip the E0 season CSVs (needs --fixtures).",
    )
    parser.add_argument(
        "--only-if-due",
        action="store_true",
        help="Capture fixtures.csv only when due (needs --fixtures --no-e0).",
    )
    parser.add_argument(
        "--known",
        type=Path,
        default=None,
        help="rclone lsf -R listing of raw/football_data/ (missing = unknown).",
    )
    parser.add_argument(
        "--stale-hours",
        type=int,
        default=None,
        help="fixtures.csv staleness alert age (default: config).",
    )
    args = parser.parse_args(argv)
    if args.no_e0 and not args.fixtures:
        parser.error("--no-e0 needs --fixtures")
    if args.only_if_due and not (args.fixtures and args.no_e0):
        parser.error("--only-if-due needs --fixtures --no-e0")
    captured_at: str | None = args.captured_at
    if captured_at is not None and _CAPTURED_AT.match(captured_at) is None:
        parser.error("--captured-at must be YYYY-MM-DD")
    seasons: list[str] = (
        list(args.season) if args.season else [season_label(datetime.now(tz=UTC))]
    )
    bad = [season for season in seasons if not valid_season(season)]
    if bad:
        parser.error(f"--season must be YYYY-YY (consecutive years), got {bad}")
    health = _capture_health()
    threshold = args.unavailable_threshold
    moment = datetime.now(tz=UTC) if now is None else now
    # football-data.co.uk 302s www → apex; httpx defaults to not following.
    with httpx.Client(
        headers={"User-Agent": _USER_AGENT},
        timeout=60.0,
        follow_redirects=True,
    ) as client:
        if args.only_if_due and not _due_or_skip(client, args, moment):
            print("fixtures.csv not due", file=sys.stderr)
            health.set_github_output("source_ok", "true")
            return 0
        try:
            results: list[CaptureResult] = []
            if not args.no_e0:
                for season in seasons:
                    results.append(
                        fetch_season(client, args.out, season, captured_at=captured_at)
                    )
            if args.fixtures:
                results.append(fetch_fixtures(client, args.out, moment))
            for result in results:
                state = "wrote" if result.wrote else "exists"
                print(f"{state} {result.path}", file=sys.stderr)
        except httpx.HTTPError as exc:
            outcome = health.record_capture_outcome(
                source="football_data",
                status_dir=args.status_dir,
                available=False,
                reason=str(exc),
                threshold=threshold,
                now=moment,
            )
            print(f"football_data unavailable: {exc}", file=sys.stderr)
            return int(outcome.exit_code)
    outcome = health.record_capture_outcome(
        source="football_data",
        status_dir=args.status_dir,
        available=True,
        threshold=threshold,
        now=moment,
    )
    return int(outcome.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
