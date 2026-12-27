"""Capture The Odds API Premier League pre-match odds write-once into raw storage.

This file imports only the standard library and httpx so it can run in a
minimal job. Each capture is the verbatim JSON body of one
``/v4/sports/soccer_epl/odds`` call (UK bookmakers, 1X2 + totals), gzipped
under ``the_odds_api/season=…/captured_at=<UTC stamp>/odds.json.gz``.

The API key is read from ``THE_ODDS_API_KEY`` only, never from argv. The key
travels in the query string, so error messages here never include the URL.

The free plan has 500 credits a month and one call costs 2 (two markets, one
region). ``--only-if-due`` keeps a 15-minute cron inside that budget: a capture
is due when the newest one is ``CADENCE`` old or an ops-tick checkpoint
(T-24h / T-6h / T-90m, shared with ``fetch_football_data.py``) has passed since
it. About 120 cadence captures plus ~15 checkpoint captures a month use ~270
credits. The workflow passes ``--known``, an ``rclone lsf -R`` listing of
``raw/the_odds_api/``.
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import cast

import httpx


def _load_script(name: str, relative: str) -> ModuleType:
    """Load a repo module by path without importing the heavy ``fplt`` package."""
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    path = Path(__file__).resolve().parents[1] / relative
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _capture_health() -> ModuleType:
    """Load ``fplt.data.capture_health``."""
    return _load_script("fplt_data_capture_health", "src/fplt/data/capture_health.py")


def _football_data() -> ModuleType:
    """Load ``scripts/fetch_football_data.py`` (deadline + checkpoint helpers)."""
    return _load_script("fplt_fetch_football_data", "scripts/fetch_football_data.py")


SOURCE = "the_odds_api"
KEY_ENV = "THE_ODDS_API_KEY"
ODDS_URL = "https://api.the-odds-api.com/v4/sports/soccer_epl/odds"
ODDS_PARAMS = {
    "regions": "uk",
    "markets": "h2h,totals",
    "oddsFormat": "decimal",
    "dateFormat": "iso",
}
# Base cadence; the deadline checkpoints add captures on top (budget above).
CADENCE = timedelta(hours=6)
# Warn when fewer than this many credits remain this month (~20 calls).
LOW_CREDITS = 40
_STAMP = "%Y-%m-%dT%H-%M-%SZ"
_FILENAME = "odds.json.gz"
_USER_AGENT = "fplt-the-odds-api-fetch/1.0 (+https://github.com/e-mcm/fplt)"


class OddsApiRefused(RuntimeError):
    """The Odds API refused the call (bad key, quota used up, bad request)."""


@dataclass(frozen=True)
class CaptureResult:
    """One odds capture: where it landed, whether it wrote, credits left."""

    path: Path
    wrote: bool
    events: int
    remaining: int | None


def odds_raw_path(raw_root: Path, season: str, stamp: str) -> Path:
    """Write-once path for one odds capture (full UTC ``stamp``)."""
    return raw_root / SOURCE / f"season={season}" / f"captured_at={stamp}" / _FILENAME


def write_once(path: Path, body: bytes) -> bool:
    """Gzip ``body`` to ``path`` if it does not exist. Return whether it wrote."""
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(body, mtime=0))
    return True


def latest_capture(known: Sequence[str]) -> datetime | None:
    """Newest ``captured_at`` in a ``raw/the_odds_api/`` listing.

    Raises:
        ValueError: A ``captured_at=`` directory is not a full UTC stamp.
    """
    stamps: list[datetime] = []
    for entry in known:
        parts = entry.split("/")
        if len(parts) != 3 or parts[2] != _FILENAME:
            continue
        stamp = parts[1].removeprefix("captured_at=")
        stamps.append(datetime.strptime(stamp, _STAMP).replace(tzinfo=UTC))
    return max(stamps, default=None)


def capture_due(
    now: datetime,
    deadline: datetime | None,
    last: datetime | None,
    checkpoints: Sequence[timedelta],
) -> bool:
    """Whether a capture is due (no history or no deadline known: capture)."""
    if last is None or deadline is None or now - last >= CADENCE:
        return True
    return any(last < deadline - offset <= now for offset in checkpoints)


def _remaining(response: httpx.Response) -> int | None:
    """``x-requests-remaining`` as an int, or ``None`` when absent."""
    raw = response.headers.get("x-requests-remaining")
    return None if raw is None else int(float(raw))


def fetch_odds(
    client: httpx.Client, root: Path, key: str, moment: datetime
) -> CaptureResult:
    """Call the odds endpoint once and write the body write-once.

    Raises:
        OddsApiRefused: HTTP 401 / 403 / 422 / 429, or a body that is not a
            JSON list of events. Nothing is written.
        httpx.HTTPError: Network failure or a 5xx (the source is down).
    """
    season = _football_data().season_label(moment)
    path = odds_raw_path(root, season, moment.astimezone(UTC).strftime(_STAMP))
    response = client.get(ODDS_URL, params={**ODDS_PARAMS, "apiKey": key})
    if response.status_code in (401, 403, 422, 429):
        # The body names the cause (e.g. OUT_OF_USAGE_CREDITS); never the URL.
        raise OddsApiRefused(f"HTTP {response.status_code}: {response.text[:300]}")
    if response.is_error:
        raise httpx.HTTPStatusError(
            f"HTTP {response.status_code}", request=response.request, response=response
        )
    try:
        events: object = json.loads(response.content)
    except json.JSONDecodeError as exc:
        raise OddsApiRefused(f"body is not JSON: {exc}") from exc
    if not isinstance(events, list):
        raise OddsApiRefused(f"body is not a list of events: {str(events)[:300]}")
    count = len(cast(list[object], events))
    wrote = write_once(path, response.content)
    return CaptureResult(
        path=path, wrote=wrote, events=count, remaining=_remaining(response)
    )


def _due(client: httpx.Client, known_path: Path | None, moment: datetime) -> bool:
    """Run the ``--only-if-due`` throttle against the R2 listing."""
    fd = _football_data()
    known = fd.read_known(known_path)
    last = None if known is None else latest_capture(known)
    try:
        response = client.get(fd.FPL_BOOTSTRAP_URL)
        response.raise_for_status()
        deadline = fd.next_deadline(response.json(), moment)
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        _capture_health().emit_github_warning(
            f"{SOURCE}: next FPL deadline unknown ({exc}); capturing without throttle"
        )
        deadline = None
    return capture_due(moment, deadline, last, fd.CHECKPOINT_OFFSETS)


def main(argv: list[str] | None = None, *, now: datetime | None = None) -> int:
    """CLI entry: capture one odds snapshot (when due) into ``--out``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="Raw root")
    parser.add_argument("--status-dir", type=Path, default=Path("data/status"))
    parser.add_argument("--unavailable-threshold", type=int, default=None)
    parser.add_argument("--only-if-due", action="store_true")
    parser.add_argument(
        "--known",
        type=Path,
        default=None,
        help="rclone lsf -R listing of raw/the_odds_api/ (missing = unknown).",
    )
    args = parser.parse_args(argv)
    health = _capture_health()
    key = os.environ.get(KEY_ENV, "").strip()
    if not key:
        print(f"missing The Odds API key; set {KEY_ENV}", file=sys.stderr)
        health.record_capture_skipped_no_credentials(
            source=SOURCE, status_dir=args.status_dir, reason=f"{KEY_ENV} is not set"
        )
        return 0
    moment = datetime.now(tz=UTC) if now is None else now
    threshold = args.unavailable_threshold
    with httpx.Client(headers={"User-Agent": _USER_AGENT}, timeout=30.0) as client:
        if args.only_if_due and not _due(client, args.known, moment):
            print(f"{SOURCE} not due", file=sys.stderr)
            health.set_github_output("source_ok", "true")
            return 0
        try:
            result = fetch_odds(client, args.out, key, moment)
        except OddsApiRefused as exc:
            # Not transient: the key, quota or request must be fixed. Fail now.
            health.record_capture_outcome(
                source=SOURCE,
                status_dir=args.status_dir,
                available=False,
                reason=str(exc),
                threshold=threshold,
                now=moment,
            )
            print(f"::error::{SOURCE} refused: {exc}")
            return 1
        except httpx.HTTPError as exc:
            # str(exc) on a request error can carry the URL (and key): drop it.
            reason = type(exc).__name__
            outcome = health.record_capture_outcome(
                source=SOURCE,
                status_dir=args.status_dir,
                available=False,
                reason=reason,
                threshold=threshold,
                now=moment,
            )
            print(f"{SOURCE} unavailable: {reason}", file=sys.stderr)
            return int(outcome.exit_code)
    state = "wrote" if result.wrote else "exists"
    print(
        f"{state} {result.path} events={result.events} "
        f"credits_remaining={result.remaining}",
        file=sys.stderr,
    )
    if result.remaining is not None and result.remaining < LOW_CREDITS:
        health.emit_github_warning(
            f"{SOURCE}: {result.remaining} credits left this month "
            f"(below {LOW_CREDITS}); captures stop when they run out"
        )
    outcome = health.record_capture_outcome(
        source=SOURCE,
        status_dir=args.status_dir,
        available=True,
        threshold=threshold,
        now=moment,
    )
    return int(outcome.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
