"""Flag a stale vaastav upstream, so a silent stall cannot starve staging.

vaastav stopped publishing 2026-27 after GW10 while every capture run still
succeeded: "nothing new" looked healthy. Two checks catch that. In season,
the upstream HEAD commit must be newer than ``vaastav_stale_after_days``
(``configs/ops/capture_health.yaml``). And vaastav's latest GW for the season
must not be behind the latest GW the FPL API marks ``data_checked``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from fplt.data.capture_health import default_config_path
from fplt.data.overall_rank import season_label


@dataclass(frozen=True)
class VaastavFreshness:
    """Freshness of the vaastav upstream for the FPL API's current season."""

    season: str
    in_season: bool
    upstream_committed_at: datetime
    vaastav_gw: int
    checked_gw: int
    stale_after: timedelta
    now: datetime

    @property
    def problems(self) -> list[str]:
        """One line per failed check; empty when vaastav is fresh."""
        found: list[str] = []
        age = self.now - self.upstream_committed_at
        if self.in_season and age > self.stale_after:
            found.append(
                f"vaastav upstream HEAD unchanged since "
                f"{self.upstream_committed_at:%Y-%m-%d} ({age.days}d > "
                f"{self.stale_after.days}d)"
            )
        if self.vaastav_gw < self.checked_gw:
            found.append(
                f"vaastav {self.season} ends at GW{self.vaastav_gw}; "
                f"FPL has data_checked GW{self.checked_gw}"
            )
        return found


def load_stale_after(path: Path | None = None) -> timedelta:
    """Read ``vaastav_stale_after_days`` from the capture-health config.

    Raises:
        ValueError: The key is missing or not a positive integer.
    """
    cfg = path if path is not None else default_config_path()
    data: Any = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
    days = data.get("vaastav_stale_after_days")
    if not isinstance(days, int) or isinstance(days, bool) or days < 1:
        raise ValueError(f"{cfg}: vaastav_stale_after_days must be >= 1, got {days!r}")
    return timedelta(days=days)


def vaastav_latest_gw(data_dir: Path, season: str) -> int:
    """Highest ``GW`` in ``data/<season>/gws/merged_gw.csv``; 0 when absent."""
    path = data_dir / season / "gws" / "merged_gw.csv"
    if not path.is_file():
        return 0
    latest = pl.read_csv(path, columns=["GW"])["GW"].max()
    return int(latest) if isinstance(latest, int) else 0


def check_vaastav_freshness(
    *,
    data_dir: Path,
    bootstrap: dict[str, Any],
    upstream_committed_at: datetime,
    now: datetime,
    stale_after: timedelta,
) -> VaastavFreshness:
    """Compare the vaastav checkout with an FPL ``bootstrap-static`` payload.

    The season is the one holding GW1's deadline. It is in season once GW1
    is ``data_checked`` and until every event is.

    Args:
        data_dir: The checkout's ``data/`` directory.
        bootstrap: FPL ``bootstrap-static`` JSON.
        upstream_committed_at: Committer time of the checkout's HEAD.
        now: Clock (UTC).
        stale_after: Longest in-season gap between upstream commits.

    Raises:
        ValueError: ``bootstrap`` lists no events.
    """
    events: list[dict[str, Any]] = bootstrap.get("events") or []
    if not events:
        raise ValueError("bootstrap-static lists no events")
    first = min(events, key=lambda event: int(event["id"]))
    season = season_label(datetime.fromisoformat(str(first["deadline_time"])))
    checked = [int(event["id"]) for event in events if event.get("data_checked")]
    checked_gw = max(checked, default=0)
    return VaastavFreshness(
        season=season,
        in_season=0 < len(checked) < len(events),
        upstream_committed_at=upstream_committed_at,
        vaastav_gw=vaastav_latest_gw(data_dir, season),
        checked_gw=checked_gw,
        stale_after=stale_after,
        now=now,
    )
