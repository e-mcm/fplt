"""vaastav freshness checks: stale upstream sha, or GWs behind the FPL API."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from fplt.data.vaastav_freshness import (
    check_vaastav_freshness,
    load_stale_after,
    vaastav_latest_gw,
)

_NOW = datetime(2026, 12, 7, 6, 0, tzinfo=UTC)
_EIGHT_DAYS = timedelta(days=8)


def _bootstrap(checked: int, total: int = 38) -> dict[str, Any]:
    start = datetime(2026, 8, 21, 17, 30, tzinfo=UTC)
    return {
        "events": [
            {
                "id": gw,
                "deadline_time": (start + timedelta(weeks=gw - 1)).strftime(
                    "%Y-%m-%dT%H:%M:%SZ"
                ),
                "data_checked": gw <= checked,
            }
            for gw in range(total, 0, -1)  # FPL order does not matter
        ]
    }


def _data(tmp_path: Path, gws: list[int], season: str = "2026-27") -> Path:
    gw_dir = tmp_path / "data" / season / "gws"
    gw_dir.mkdir(parents=True)
    body = "element,GW\n" + "".join(f"1,{gw}\n" for gw in gws)
    (gw_dir / "merged_gw.csv").write_text(body, encoding="utf-8")
    return tmp_path / "data"


def _check(data: Path, bootstrap: dict[str, Any], committed: datetime) -> list[str]:
    return check_vaastav_freshness(
        data_dir=data,
        bootstrap=bootstrap,
        upstream_committed_at=committed,
        now=_NOW,
        stale_after=_EIGHT_DAYS,
    ).problems


def test_fresh_upstream_has_no_problems(tmp_path: Path) -> None:
    data = _data(tmp_path, [1, 2, 13, 14])
    assert _check(data, _bootstrap(checked=14), _NOW - timedelta(days=2)) == []


def test_stalled_upstream_in_season_alerts_both_checks(tmp_path: Path) -> None:
    """Regression: vaastav stopped at GW10 while every capture run looked green."""
    data = _data(tmp_path, [9, 10])
    problems = _check(data, _bootstrap(checked=14), datetime(2026, 11, 10, tzinfo=UTC))
    assert problems == [
        "vaastav upstream HEAD unchanged since 2026-11-10 (27d > 8d)",
        "vaastav 2026-27 ends at GW10; FPL has data_checked GW14",
    ]


def test_old_sha_out_of_season_is_fine(tmp_path: Path) -> None:
    data = _data(tmp_path, [38])
    old = _NOW - timedelta(days=60)
    assert _check(data, _bootstrap(checked=38), old) == []  # season over
    assert _check(data, _bootstrap(checked=0), old) == []  # not started


def test_exactly_stale_after_is_not_stale(tmp_path: Path) -> None:
    data = _data(tmp_path, [14])
    assert _check(data, _bootstrap(checked=14), _NOW - _EIGHT_DAYS) == []


def test_missing_season_counts_as_gw0(tmp_path: Path) -> None:
    data = _data(tmp_path, [38], season="2025-26")
    assert vaastav_latest_gw(data, "2026-27") == 0
    assert vaastav_latest_gw(data, "2025-26") == 38
    problems = _check(data, _bootstrap(checked=1), _NOW)
    assert problems == ["vaastav 2026-27 ends at GW0; FPL has data_checked GW1"]


def test_header_only_merged_gw_is_gw0(tmp_path: Path) -> None:
    data = _data(tmp_path, [])
    assert vaastav_latest_gw(data, "2026-27") == 0


def test_bootstrap_without_events_raises(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no events"):
        _check(_data(tmp_path, [1]), {"events": []}, _NOW)


def test_load_stale_after(tmp_path: Path) -> None:
    assert load_stale_after() == _EIGHT_DAYS  # the committed config
    cfg = tmp_path / "capture_health.yaml"
    cfg.write_text("unavailable_threshold: 3\nvaastav_stale_after_days: 3\n")
    assert load_stale_after(cfg) == timedelta(days=3)
    for bad in ("", "vaastav_stale_after_days: 0\n", "vaastav_stale_after_days: x\n"):
        cfg.write_text(bad)
        with pytest.raises(ValueError, match="vaastav_stale_after_days"):
            load_stale_after(cfg)
