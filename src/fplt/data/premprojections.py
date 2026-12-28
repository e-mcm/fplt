"""Raw capture of Prem Projections start probabilities (experimental).

Prem Projections publishes one page of per-player start probabilities for
every club's next gameweek (``/fpl/lineups/``), produced by its own model. It
has no JSON feed and no history, so the page is captured as it is published,
write-once under ``raw/premprojections/``, to be audited against official
starts (like Touchline Wire) before anything parses or stages it.

Raw-only: nothing here stages a table or feeds a model. Live fetch is gated
by ``FPLT_PREMPROJECTIONS_LINEUPS_ENABLED`` and rate-limited.
"""

from __future__ import annotations

import gzip
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

PREMPROJECTIONS_LINEUPS_URL = "https://premprojections.com/fpl/lineups/"
PREMPROJECTIONS_USER_AGENT = "fplt/0.1 (+https://github.com/e-mcm/fplt; OSS research)"
# Marker of the per-club block; its absence means the page layout changed.
PAGE_MARKER = 'class="lu-club"'
DEFAULT_MIN_INTERVAL_SECONDS = 300

_last_fetch_monotonic: float | None = None


class PremProjectionsDisabled(RuntimeError):
    """Live fetch refused because the feature flag is off."""


class PremProjectionsRateLimit(RuntimeError):
    """Live fetch refused because the min interval has not elapsed."""


class PremProjectionsPageError(ValueError):
    """The fetched page has no lineup blocks (layout change or error page)."""


def reset_premprojections_rate_limit() -> None:
    """Forget the last fetch time (tests only)."""
    global _last_fetch_monotonic
    _last_fetch_monotonic = None


def premprojections_raw_path(
    raw_root: Path, season: str, captured_at: datetime
) -> Path:
    """Return the write-once path for one captured lineups page."""
    stamp = captured_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return (
        raw_root
        / "premprojections"
        / f"season={season}"
        / f"captured_at={stamp}"
        / "lineups.html.gz"
    )


def fetch_premprojections_lineups(
    *,
    client: httpx.Client | None = None,
    enabled: bool = False,
    min_interval_seconds: int = DEFAULT_MIN_INTERVAL_SECONDS,
    url: str = PREMPROJECTIONS_LINEUPS_URL,
) -> str:
    """GET the Prem Projections lineups page as HTML text.

    Args:
        client: Optional shared ``httpx.Client``.
        enabled: Must be true (``FPLT_PREMPROJECTIONS_LINEUPS_ENABLED``).
        min_interval_seconds: Minimum gap between live fetches in this process.
        url: Override for tests.

    Returns:
        The page HTML.

    Raises:
        PremProjectionsDisabled: ``enabled`` is false.
        PremProjectionsRateLimit: Called again too soon.
        PremProjectionsPageError: The page has no ``lu-club`` lineup blocks.
        httpx.HTTPError: Transport or HTTP failure.
    """
    global _last_fetch_monotonic
    if not enabled:
        raise PremProjectionsDisabled(
            "Prem Projections lineups fetch is disabled; set "
            "FPLT_PREMPROJECTIONS_LINEUPS_ENABLED=1"
        )
    now = time.monotonic()
    last = _last_fetch_monotonic
    if last is not None and (now - last) < min_interval_seconds:
        wait = min_interval_seconds - (now - last)
        raise PremProjectionsRateLimit(
            f"Prem Projections rate limit: wait {wait:.0f}s "
            f"(min interval {min_interval_seconds}s)"
        )
    headers = {"User-Agent": PREMPROJECTIONS_USER_AGENT, "Accept": "text/html"}
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, headers=headers)
    try:
        if not owns_client:
            http.headers.update(headers)
        response = http.get(url, follow_redirects=True)
        response.raise_for_status()
        html = response.text
    finally:
        if owns_client:
            http.close()
    _last_fetch_monotonic = time.monotonic()
    if PAGE_MARKER not in html:
        raise PremProjectionsPageError(
            f"Prem Projections page {url} has no {PAGE_MARKER} blocks "
            f"({len(html)} chars): layout changed or error page"
        )
    return html


def capture_premprojections_lineups(
    raw_root: Path,
    season: str,
    *,
    enabled: bool = False,
    min_interval_seconds: int = DEFAULT_MIN_INTERVAL_SECONDS,
    captured_at: datetime | None = None,
    client: httpx.Client | None = None,
    url: str = PREMPROJECTIONS_LINEUPS_URL,
) -> tuple[Path, bool]:
    """Fetch the lineups page and write it write-once under ``raw_root``.

    Args:
        raw_root: ``$FPLT_DATA_DIR/raw``.
        season: FPL season label for the path.
        enabled: Feature flag for live HTTP.
        min_interval_seconds: Process-local rate limit.
        captured_at: Capture stamp (default: now UTC; naive means UTC).
        client: Optional shared HTTP client.
        url: Override for tests.

    Returns:
        ``(path, written)``; ``written`` is false when the path already
        existed, in which case nothing is fetched.
    """
    stamp = captured_at or datetime.now(tz=UTC)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=UTC)
    path = premprojections_raw_path(raw_root, season, stamp)
    if path.exists():
        return path, False
    html = fetch_premprojections_lineups(
        client=client,
        enabled=enabled,
        min_interval_seconds=min_interval_seconds,
        url=url,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(html)
    return path, True
