"""Audit counts raw event_live captures, so recapture loops survive D2.

Since D2 staging collapses unchanged ``player_fixture_stats`` copies, a
recapture loop that re-fetches identical ``event/{gw}/live`` data leaves one
staged row; only the raw listing still shows every capture.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fplt.cli import main
from fplt.data.audit import (
    CHECK_COPIES,
    CHECK_LIVE_GWS,
    CHECK_LIVE_PER_GW,
    RAW_EVENT_LIVE_RELATIVE,
    check_capture_rates,
    check_copies,
    load_raw_event_live,
    raw_event_live_stamps,
    run_audit,
    write_raw_event_live,
)
from fplt.data.store import DataStore
from fplt.schemas.data_audit import RawEventLiveStampSchema
from fplt.settings import get_settings
from tests.unit.test_data_audit import (
    NOW,
    SEASON,
    _bootstrap,
    _by,
    _config,
    _write_event_live_rows,
)

_LOOP = [NOW - timedelta(minutes=15 * i) for i in range(96)]


def _path(gw: int, at: datetime, name: str = "event_live.json.gz") -> str:
    stamp = at.strftime("%Y-%m-%dT%H-%M-%SZ")
    return f"fpl_api/season={SEASON}/event_live/gw={gw}/captured_at={stamp}/{name}"


def _collapsed_loop_store(root: Path) -> DataStore:
    """A #609-style loop after D2: 96 identical captures stage as one row."""
    store = DataStore(root)
    _bootstrap(store, [NOW - timedelta(hours=12 * k) for k in range(6)])
    _write_event_live_rows(store, [(12, at, 1) for at in _LOOP])
    assert store.read("player_fixture_stats").height == 1
    return store


def test_raw_stamps_parse_dedupe_and_ignore_other_paths() -> None:
    at = datetime(2026, 12, 10, 9, 15, tzinfo=UTC)
    stamps = raw_event_live_stamps(
        [
            _path(12, at),
            _path(12, at, "other.json.gz"),  # same capture dir
            _path(11, at - timedelta(hours=1)),
            f"fpl_api/season={SEASON}/bootstrap_static/captured_at=2026-12-10T09-15-00Z/x",
            "football_data/season=2026-27/captured_at=2026-12-01/E0.csv",
            f"fpl_api/season={SEASON}/event_live/gw=x/captured_at=bad/e.json.gz",
        ]
    )
    RawEventLiveStampSchema.validate(stamps)
    assert stamps.rows() == [
        (SEASON, 11, at - timedelta(hours=1)),
        (SEASON, 12, at),
    ]
    assert stamps.schema["available_at"] == pl.Datetime("us", "UTC")
    assert raw_event_live_stamps([]).is_empty()


def test_listing_round_trips_under_status(tmp_path: Path) -> None:
    assert load_raw_event_live(tmp_path) is None
    stamps = raw_event_live_stamps([_path(12, NOW)])
    path = write_raw_event_live(tmp_path, stamps)
    assert path == tmp_path / RAW_EVENT_LIVE_RELATIVE
    loaded = load_raw_event_live(tmp_path)
    assert loaded is not None
    assert loaded.equals(stamps)


def test_collapsed_loop_hidden_from_staged_but_caught_from_raw(tmp_path: Path) -> None:
    """Regression for the D2 audit blind spot."""
    store = _collapsed_loop_store(tmp_path)
    cfg = _config()
    staged = run_audit(store, now=NOW, config=cfg)
    assert _by(staged, CHECK_COPIES, "player_fixture_stats")["status"] == "ok"
    assert _by(staged, CHECK_LIVE_PER_GW, "player_fixture_stats")["status"] == "ok"

    raw = raw_event_live_stamps([_path(12, at) for at in _LOOP])
    report = run_audit(store, now=NOW, config=cfg, raw_live=raw)
    copies = _by(report, CHECK_COPIES, "player_fixture_stats")
    assert copies["status"] == "fail"
    assert copies["metric"] == 96.0
    assert "gw12" in copies["detail"]
    per_gw = _by(report, CHECK_LIVE_PER_GW, "player_fixture_stats")
    assert per_gw["status"] == "fail"
    assert per_gw["metric"] >= 48.0  # the loop spans two UTC days
    assert _by(report, CHECK_LIVE_GWS, "player_fixture_stats")["metric"] == 1.0


def test_raw_counts_respect_the_window(tmp_path: Path) -> None:
    store = _collapsed_loop_store(tmp_path)
    old = [NOW - timedelta(days=5, minutes=15 * i) for i in range(96)]
    raw = raw_event_live_stamps(
        [_path(12, at) for at in old] + [_path(12, NOW - timedelta(hours=2))]
    )
    cfg = _config()
    (copies,) = [
        f
        for f in check_copies(store, cfg, NOW, raw)
        if f.table == "player_fixture_stats"
    ]
    assert (copies.metric, copies.status) == (1.0, "ok")
    rates = check_capture_rates(store, cfg, NOW, raw)
    assert {f.check: f.metric for f in rates if f.table == "player_fixture_stats"} == {
        CHECK_LIVE_PER_GW: 1.0,
        CHECK_LIVE_GWS: 1.0,
    }


def test_empty_raw_window_reports_zero(tmp_path: Path) -> None:
    store = _collapsed_loop_store(tmp_path)
    raw = raw_event_live_stamps([])
    (copies,) = [
        f
        for f in check_copies(store, _config(), NOW, raw)
        if f.table == "player_fixture_stats"
    ]
    assert copies.season is None
    assert copies.metric == 0.0
    assert "no fpl_api captures" in copies.detail


@pytest.fixture
def fresh_settings(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("FPLT_NTFY_URL", raising=False)
    get_settings.cache_clear()
    yield None
    get_settings.cache_clear()


def test_cli_uses_the_listing_curate_wrote(
    tmp_path: Path, fresh_settings: object, capsys: pytest.CaptureFixture[str]
) -> None:
    _collapsed_loop_store(tmp_path)
    argv = ["data", "audit", "--data-dir", str(tmp_path), "--now", NOW.isoformat()]
    main(argv)
    assert "using staged stamps" in capsys.readouterr().out
    write_raw_event_live(
        tmp_path, raw_event_live_stamps([_path(12, at) for at in _LOOP])
    )
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 1
    out = capsys.readouterr().out
    assert "using staged stamps" not in out
    assert "FAIL copies_per_key player_fixture_stats" in out
