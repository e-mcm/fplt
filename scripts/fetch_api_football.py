"""Capture API-Football injuries and cup/Europe fixtures.

This file imports only the standard library, httpx, and PyYAML so it can run
in a minimal GitHub Actions job. Raw responses are written once as gzipped
JSON under ``data/raw/api_football/...``.

The API key is read from the environment only — never from argv:

- ``FPLT_API_FOOTBALL_KEY`` (preferred; matches ``fplt.settings``)
- ``API_FOOTBALL_KEY``
- ``APISPORTS_KEY``

Free tier is ~100 requests/day. Default capture skips when a snapshot for the
same path already exists within ``--min-interval-hours`` (default 4, matching
upstream injury refresh cadence). Cup / Europe leagues come from
``configs/api_football/competitions.yaml`` (Premier League omitted — FPL
fixtures already cover it).
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import httpx
import yaml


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


API_ROOT = "https://v3.football.api-sports.io"
EPL_LEAGUE_ID = 39
_USER_AGENT = "Mozilla/5.0 (compatible; fplt-api-football-fetch/1.0; +https://github.com/e-mcm/fplt)"
_KEY_ENV_NAMES = (
    "FPLT_API_FOOTBALL_KEY",
    "API_FOOTBALL_KEY",
    "APISPORTS_KEY",
)
_CAPTURED_RE = re.compile(r"captured_at=(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z)")
_COMPETITIONS = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "api_football"
    / "competitions.yaml"
)


def season_label(moment: datetime) -> str:
    """FPL season containing ``moment``. A season starts in July."""
    year = moment.year if moment.month >= 7 else moment.year - 1
    return f"{year}-{(year + 1) % 100:02d}"


def api_season_year(season: str) -> int:
    """``2024-25`` → ``2024`` (API-Football season start year)."""
    return int(season.split("-", 1)[0])


def stamp(moment: datetime) -> str:
    """Filesystem-safe UTC timestamp."""
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")


def injuries_path(root: Path, season: str, captured_at: datetime) -> Path:
    """Write-once path for one league-season injuries snapshot."""
    return (
        root
        / "api_football"
        / f"season={season}"
        / "injuries"
        / f"captured_at={stamp(captured_at)}"
        / "injuries.json.gz"
    )


def fixtures_path(
    root: Path, season: str, league_id: int, captured_at: datetime
) -> Path:
    """Write-once path for one cup/Europe fixtures snapshot."""
    return (
        root
        / "api_football"
        / f"season={season}"
        / "fixtures"
        / f"league={league_id}"
        / f"captured_at={stamp(captured_at)}"
        / "fixtures.json.gz"
    )


def write_once(path: Path, payload: Any) -> bool:
    """Write gzipped JSON if ``path`` does not exist. Return whether it wrote."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    return True


def resolve_api_key(environ: dict[str, str] | None = None) -> str | None:
    """Return the first non-empty API-Football key from known env names."""
    env = environ if environ is not None else cast(dict[str, str], os.environ)
    for name in _KEY_ENV_NAMES:
        value = env.get(name, "").strip()
        if value:
            return value
    return None


def parse_captured_at(path: Path) -> datetime | None:
    """Parse ``captured_at=...`` from a snapshot path."""
    match = _CAPTURED_RE.search(path.as_posix())
    if match is None:
        return None
    parts = match.group(1)
    iso = f"{parts[0:10]}T{parts[11:13]}:{parts[14:16]}:{parts[17:19]}+00:00"
    return datetime.fromisoformat(iso).astimezone(UTC)


def latest_capture(
    root: Path,
    season: str,
    *,
    kind: str,
    league_id: int | None = None,
) -> datetime | None:
    """Newest ``captured_at`` already on disk for ``season`` / kind."""
    if kind == "injuries":
        base = root / "api_football" / f"season={season}" / "injuries"
        pattern = "captured_at=*/injuries.json.gz"
    else:
        if league_id is None:
            raise ValueError("league_id required for fixtures latest_capture")
        base = (
            root
            / "api_football"
            / f"season={season}"
            / "fixtures"
            / f"league={league_id}"
        )
        pattern = "captured_at=*/fixtures.json.gz"
    if not base.exists():
        return None
    newest: datetime | None = None
    for path in base.glob(pattern):
        when = parse_captured_at(path)
        if when is None:
            continue
        if newest is None or when > newest:
            newest = when
    return newest


def should_fetch(
    root: Path,
    season: str,
    now: datetime,
    *,
    min_interval: timedelta,
    kind: str = "injuries",
    league_id: int | None = None,
) -> bool:
    """True when no recent write-once snapshot exists for the path."""
    previous = latest_capture(root, season, kind=kind, league_id=league_id)
    if previous is None:
        return True
    return now - previous >= min_interval


def load_competitions(path: Path | None = None) -> list[tuple[int, str]]:
    """Load ``(league_id, name)`` pairs from competitions YAML."""
    target = path if path is not None else _COMPETITIONS
    if not target.exists():
        return []
    parsed: object = yaml.safe_load(target.read_text(encoding="utf-8"))
    if parsed is None:
        return []
    if not isinstance(parsed, dict):
        raise ValueError(f"competitions at {target} must be a mapping")
    loaded = cast(dict[str, Any], parsed)
    raw = loaded.get("competitions", [])
    if not isinstance(raw, list):
        raise ValueError("competitions must be a list")
    out: list[tuple[int, str]] = []
    for entry in cast(list[Any], raw):
        if not isinstance(entry, dict):
            raise ValueError("each competition entry must be a mapping")
        item = cast(dict[str, Any], entry)
        out.append((int(item["id"]), str(item["name"])))
    return out


class ApiFootballErrorResponse(ValueError):
    """API-Football answered HTTP 200 with a non-empty ``errors`` field.

    API-Sports reports plan limits (e.g. a free key asking for the current
    season), quota exhaustion and bad keys this way, with ``response: []``.
    Saving that body as a capture would look like a healthy, empty source.
    """


def check_api_errors(payload: dict[str, Any], endpoint: str) -> None:
    """Raise when an API-Football body carries ``errors``.

    Args:
        payload: Decoded JSON body.
        endpoint: Endpoint name for the message (``injuries`` / ``fixtures``).

    Raises:
        ApiFootballErrorResponse: ``errors`` is a non-empty list or dict.
    """
    errors = payload.get("errors")
    if errors:
        params = payload.get("parameters")
        raise ApiFootballErrorResponse(
            f"/{endpoint} {params} returned errors: {errors}"
        )


def fetch_injuries(
    client: httpx.Client,
    *,
    league: int,
    season_year: int,
) -> dict[str, Any]:
    """GET ``/injuries`` for one league-season and return the JSON body."""
    response = client.get(
        f"{API_ROOT}/injuries",
        params={"league": league, "season": season_year},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("/injuries must return a JSON object")
    body = cast(dict[str, Any], payload)
    check_api_errors(body, "injuries")
    return body


def fetch_fixtures(
    client: httpx.Client,
    *,
    league: int,
    season_year: int,
) -> dict[str, Any]:
    """GET ``/fixtures`` for one league-season and return the JSON body."""
    response = client.get(
        f"{API_ROOT}/fixtures",
        params={"league": league, "season": season_year},
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise ValueError("/fixtures must return a JSON object")
    body = cast(dict[str, Any], payload)
    check_api_errors(body, "fixtures")
    return body


@dataclass(frozen=True)
class CaptureResult:
    """Outcome of one capture attempt."""

    wrote: bool
    skipped: bool
    path: Path | None
    kind: str = "injuries"
    league_id: int | None = None


def capture(
    client: httpx.Client,
    root: Path,
    season: str,
    *,
    now: datetime | None = None,
    min_interval_hours: float = 4.0,
    league: int = EPL_LEAGUE_ID,
    delay: float = 0.0,
) -> CaptureResult:
    """Fetch EPL injuries for ``season`` when the rate-limit window allows.

    Args:
        client: Authenticated httpx client (``x-apisports-key`` header set).
        root: ``$FPLT_DATA_DIR/raw``.
        season: FPL season label such as ``2024-25``.
        now: Capture clock (UTC). Defaults to wall clock.
        min_interval_hours: Skip the HTTP call when a newer-than-this snapshot
            already exists (conserves free-tier quota).
        league: API-Football league id (39 = Premier League).
        delay: Optional sleep after a successful write (tests / politeness).

    Returns:
        Whether a new file was written, or skipped for rate limiting / write-once.
    """
    moment = now or datetime.now(UTC)
    interval = timedelta(hours=min_interval_hours)
    path = injuries_path(root, season, moment)
    if not should_fetch(root, season, moment, min_interval=interval, kind="injuries"):
        return CaptureResult(wrote=False, skipped=True, path=None, kind="injuries")
    if path.exists():
        return CaptureResult(wrote=False, skipped=True, path=path, kind="injuries")
    payload = fetch_injuries(client, league=league, season_year=api_season_year(season))
    wrote = write_once(path, payload)
    if wrote and delay > 0:
        time.sleep(delay)
    return CaptureResult(
        wrote=wrote, skipped=not wrote, path=path if wrote else None, kind="injuries"
    )


def capture_fixtures(
    client: httpx.Client,
    root: Path,
    season: str,
    league_id: int,
    *,
    now: datetime | None = None,
    min_interval_hours: float = 4.0,
    delay: float = 0.0,
) -> CaptureResult:
    """Fetch one cup/Europe league season of fixtures when the window allows."""
    moment = now or datetime.now(UTC)
    interval = timedelta(hours=min_interval_hours)
    path = fixtures_path(root, season, league_id, moment)
    if not should_fetch(
        root,
        season,
        moment,
        min_interval=interval,
        kind="fixtures",
        league_id=league_id,
    ):
        return CaptureResult(
            wrote=False,
            skipped=True,
            path=None,
            kind="fixtures",
            league_id=league_id,
        )
    if path.exists():
        return CaptureResult(
            wrote=False,
            skipped=True,
            path=path,
            kind="fixtures",
            league_id=league_id,
        )
    payload = fetch_fixtures(
        client, league=league_id, season_year=api_season_year(season)
    )
    wrote = write_once(path, payload)
    if wrote and delay > 0:
        time.sleep(delay)
    return CaptureResult(
        wrote=wrote,
        skipped=not wrote,
        path=path if wrote else None,
        kind="fixtures",
        league_id=league_id,
    )


def main(argv: list[str] | None = None) -> int:
    """Capture injuries + cup/Europe fixtures into ``--out``."""
    parser = argparse.ArgumentParser(prog="fetch_api_football")
    parser.add_argument("--out", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--season",
        type=str,
        default=None,
        help="FPL season label such as 2024-25 (default: current).",
    )
    parser.add_argument(
        "--min-interval-hours",
        type=float,
        default=4.0,
        help="Skip fetch when a snapshot newer than this already exists.",
    )
    parser.add_argument(
        "--league",
        type=int,
        default=EPL_LEAGUE_ID,
        help="API-Football league id for injuries (default: 39 Premier League).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.25,
        help="Seconds to sleep between successful writes (default 0.25).",
    )
    parser.add_argument(
        "--skip-fixtures",
        action="store_true",
        help="Only capture injuries (skip cup/Europe fixtures).",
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
    args = parser.parse_args(argv)
    key = resolve_api_key()
    health = _capture_health()
    if not key:
        # A missing secret is a distinct, visible state (not "healthy"): the
        # job stays green but no heartbeat is pinged and the first such run
        # raises credentials_alert so the workflow alerts once.
        names = ", ".join(_KEY_ENV_NAMES)
        print(f"missing API-Football key; set one of: {names}", file=sys.stderr)
        health.record_capture_skipped_no_credentials(
            source="api_football",
            status_dir=args.status_dir,
            reason=f"none of {names} is set",
        )
        return 0
    moment = datetime.now(UTC)
    season = args.season or season_label(moment)
    threshold = args.unavailable_threshold
    with httpx.Client(
        timeout=30.0,
        headers={
            "User-Agent": _USER_AGENT,
            "x-apisports-key": key,
            "Accept": "application/json",
        },
    ) as client:
        try:
            result = capture(
                client,
                args.out,
                season,
                now=moment,
                min_interval_hours=args.min_interval_hours,
                league=args.league,
                delay=args.delay,
            )
            if result.skipped and not result.wrote:
                print(f"season={season} injuries=skipped")
            else:
                print(
                    f"season={season} injuries={'wrote' if result.wrote else 'exists'}"
                )
            if not args.skip_fixtures:
                for league_id, name in load_competitions():
                    fixture_result = capture_fixtures(
                        client,
                        args.out,
                        season,
                        league_id,
                        now=moment,
                        min_interval_hours=args.min_interval_hours,
                        delay=args.delay,
                    )
                    status = (
                        "wrote"
                        if fixture_result.wrote
                        else ("skipped" if fixture_result.skipped else "exists")
                    )
                    print(
                        f"season={season} fixtures={name} league={league_id} {status}"
                    )
        except ApiFootballErrorResponse as exc:
            # Not transient: a plan / quota / key problem the owner must fix.
            # Fail this run (ntfy via notify-failure) instead of counting it
            # towards the unavailable threshold, and write no raw file.
            health.record_capture_outcome(
                source="api_football",
                status_dir=args.status_dir,
                available=False,
                reason=str(exc),
                threshold=threshold,
                now=moment,
            )
            print(f"::error::season={season} api_football refused: {exc}")
            return 1
        except (httpx.HTTPError, ValueError, json.JSONDecodeError) as exc:
            outcome = health.record_capture_outcome(
                source="api_football",
                status_dir=args.status_dir,
                available=False,
                reason=str(exc),
                threshold=threshold,
                now=moment,
            )
            print(f"season={season} unavailable: {exc}", file=sys.stderr)
            return int(outcome.exit_code)
    outcome = health.record_capture_outcome(
        source="api_football",
        status_dir=args.status_dir,
        available=True,
        threshold=threshold,
        now=moment,
    )
    return int(outcome.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
