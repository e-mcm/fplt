"""Curated-store audit checks (#609): copies, capture rate, available_at."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pandera.errors as pa_errors
import polars as pl
import pytest
from pydantic import ValidationError

from fplt.data.audit import (
    CHECK_BOOTSTRAP_RATE,
    CHECK_COPIES,
    CHECK_FUTURE,
    CHECK_LIVE_GWS,
    CHECK_LIVE_PER_GW,
    CHECK_NULLS,
    CHECK_UTC,
    AuditFinding,
    DataAuditConfig,
    Threshold,
    audit_frame,
    check_available_at,
    check_capture_rates,
    check_copies,
    default_data_audit_path,
    load_data_audit_config,
    run_audit,
    staged_tables,
    worst_status,
)
from fplt.data.store import DataStore
from fplt.schemas.data_audit import DataAuditSchema
from fplt.schemas.staged import POLARS_SCHEMAS
from tests.builders import add_recaptured_history, uncollapsed_writes

NOW = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)
SEASON = "2026-27"


def _config(**overrides: Any) -> DataAuditConfig:
    base: dict[str, Any] = {
        "ignore_before": None,
        "copies_window_hours": 24,
        "copies_default": {"warn": 30, "fail": 60},
        "copies": {"player_fixture_stats": {"warn": 2, "fail": 4}},
        "capture_window_days": 3,
        "bootstrap_captures_per_day": {"warn": 30, "fail": 60},
        "event_live_captures_per_gw_day": {"warn": 1, "fail": 3},
        "event_live_gws_per_day": {"warn": 3, "fail": 6},
        "max_future_skew_minutes": 15,
    }
    base.update(overrides)
    return DataAuditConfig.model_validate(base)


def _bootstrap(store: DataStore, stamps: list[datetime], season: str = SEASON) -> None:
    rows = [(gw, at) for at in stamps for gw in (1, 2)]
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season] * len(rows),
                "gw": [gw for gw, _ in rows],
                "deadline_time": [NOW] * len(rows),
                "finished": [True] * len(rows),
                "data_checked": [True] * len(rows),
                "available_at": [at for _, at in rows],
                "source": ["fpl_api"] * len(rows),
            }
        ),
    )


def _event_live(store: DataStore, captures: list[tuple[int, datetime]]) -> None:
    # Identical copies model pre-D2 stores; staging now collapses them.
    rows = [(gw, at, player) for gw, at in captures for player in (1, 2, 3)]
    with uncollapsed_writes():
        _write_event_live_rows(store, rows)


def _write_event_live_rows(
    store: DataStore, rows: list[tuple[int, datetime, int]]
) -> None:
    store.write(
        "player_fixture_stats",
        pl.DataFrame(
            {
                "season": [SEASON] * len(rows),
                "gw": [gw for gw, _, _ in rows],
                "player_key": [player for _, _, player in rows],
                "fixture_id": [100 + gw for gw, _, _ in rows],
                "minutes": [90] * len(rows),
                "total_points": [2] * len(rows),
                "available_at": [at for _, at, _ in rows],
                "source": ["fpl_api"] * len(rows),
            }
        ),
    )


def _clean_store(root: Path) -> DataStore:
    """Post-#619 cadence: bootstrap every 12h; event_live once per GW per day."""
    store = DataStore(root)
    _bootstrap(store, [NOW - timedelta(hours=12 * k) for k in range(6)])
    _event_live(
        store,
        [
            (11, NOW - timedelta(hours=30)),
            (11, NOW - timedelta(hours=6)),
            (12, NOW - timedelta(hours=2)),
        ],
    )
    return store


def _recaptured_store(root: Path) -> DataStore:
    """The #609 bug: bootstrap and every checked GW re-fetched every 15 min."""
    store = DataStore(root)
    stamps = [NOW - timedelta(minutes=15 * i) for i in range(96)]
    _bootstrap(store, stamps)
    _event_live(store, [(gw, at) for at in stamps for gw in range(1, 13)])
    return store


def _by(report: pl.DataFrame, check: str, table: str) -> dict[str, Any]:
    rows = report.filter((pl.col("check") == check) & (pl.col("table") == table))
    assert rows.height == 1
    return rows.row(0, named=True)


def _write_raw_gameweeks(store: DataStore, available_at: pl.Series | None) -> None:
    frame = pl.DataFrame(
        {
            "season": [SEASON],
            "gw": [1],
            "deadline_time": [NOW],
            "finished": [True],
            "data_checked": [True],
            "source": ["fpl_api"],
        }
    )
    if available_at is not None:
        frame = frame.with_columns(available_at)
    path = store.path("gameweeks")
    path.parent.mkdir(parents=True)
    frame.write_parquet(path)


# --- config ---------------------------------------------------------------


def test_repo_config_loads_and_lists_known_tables() -> None:
    cfg = load_data_audit_config()
    assert default_data_audit_path().name == "data_audit.yaml"
    assert cfg.copies["player_fixture_stats"].fail < cfg.copies_default.fail
    assert cfg.ignore_before == datetime(2026, 12, 4, 15, 0, tzinfo=UTC)
    # The #609 bug rate (every 15 min) must fail every capture-rate check.
    assert cfg.bootstrap_captures_per_day.status(96) == "fail"
    assert cfg.event_live_captures_per_gw_day.status(96) == "fail"
    assert cfg.copies["player_fixture_stats"].status(96) == "fail"


def test_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="data audit config not found"):
        load_data_audit_config(tmp_path / "nope.yaml")


def test_config_non_mapping_raises(tmp_path: Path) -> None:
    path = tmp_path / "audit.yaml"
    path.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must contain a mapping"):
        load_data_audit_config(path)


def test_threshold_fail_below_warn_rejected() -> None:
    with pytest.raises(ValidationError, match="must be >= warn"):
        Threshold(warn=5, fail=2)


def test_threshold_negative_rejected() -> None:
    with pytest.raises(ValidationError):
        Threshold(warn=-1, fail=2)


def test_threshold_status_bounds_are_exclusive() -> None:
    threshold = Threshold(warn=2, fail=4)
    assert [threshold.status(v) for v in (0, 2, 2.5, 4, 4.1)] == [
        "ok",
        "ok",
        "warn",
        "warn",
        "fail",
    ]


def test_config_unknown_copies_table_rejected() -> None:
    with pytest.raises(ValidationError, match="unknown tables"):
        _config(copies={"not_a_table": {"warn": 1, "fail": 2}})


def test_config_naive_ignore_before_rejected() -> None:
    with pytest.raises(ValidationError, match="UTC offset"):
        _config(ignore_before="2026-12-04T15:00:00")


def test_config_extra_key_rejected() -> None:
    with pytest.raises(ValidationError):
        _config(surprise=1)


def test_ignore_before_converted_to_utc() -> None:
    cfg = _config(ignore_before="2026-12-04T16:00:00+01:00")
    assert cfg.ignore_before == datetime(2026, 12, 4, 15, 0, tzinfo=UTC)


def test_window_start_never_before_ignore_before() -> None:
    later = NOW - timedelta(hours=1)
    assert _config().window_start(NOW, timedelta(days=1)) == NOW - timedelta(days=1)
    cfg = _config(ignore_before=later)
    assert cfg.window_start(NOW, timedelta(days=1)) == later
    early = _config(ignore_before=NOW - timedelta(days=9))
    assert early.window_start(NOW, timedelta(days=1)) == NOW - timedelta(days=1)


# --- whole audit ----------------------------------------------------------


def test_clean_store_is_ok(tmp_path: Path) -> None:
    report = run_audit(_clean_store(tmp_path), now=NOW, config=_config())
    DataAuditSchema.validate(report)
    assert worst_status(report) == "ok"
    assert set(report["status"]) == {"ok"}
    assert _by(report, CHECK_COPIES, "gameweeks")["metric"] == 2.0
    assert _by(report, CHECK_COPIES, "player_fixture_stats")["metric"] == 1.0
    assert _by(report, CHECK_BOOTSTRAP_RATE, "gameweeks")["metric"] == 2.0
    assert _by(report, CHECK_LIVE_PER_GW, "player_fixture_stats")["metric"] == 1.0
    assert _by(report, CHECK_LIVE_GWS, "player_fixture_stats")["metric"] == 2.0
    assert set(report["available_at"]) == {NOW}


def test_recapture_bug_fails_copies_and_capture_rates(tmp_path: Path) -> None:
    report = run_audit(_recaptured_store(tmp_path), now=NOW, config=_config())
    assert worst_status(report) == "fail"
    copies = _by(report, CHECK_COPIES, "player_fixture_stats")
    assert copies["metric"] == 96.0
    assert copies["season"] == SEASON
    assert copies["status"] == "fail"
    assert _by(report, CHECK_COPIES, "gameweeks")["status"] == "fail"
    boot = _by(report, CHECK_BOOTSTRAP_RATE, "gameweeks")
    assert boot["metric"] == 49.0  # 12:00 back to 00:00 on the audit day
    assert boot["status"] == "warn"
    per_gw = _by(report, CHECK_LIVE_PER_GW, "player_fixture_stats")
    assert per_gw["status"] == "fail"
    assert "gw1" in per_gw["detail"]
    assert "2026-12-09=47" in per_gw["detail"]
    gws = _by(report, CHECK_LIVE_GWS, "player_fixture_stats")
    assert gws["metric"] == 12.0
    assert gws["status"] == "fail"


def test_warn_level_recapture(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _bootstrap(store, [NOW - timedelta(minutes=15 * i) for i in range(40)])
    report = run_audit(store, now=NOW, config=_config())
    assert _by(report, CHECK_COPIES, "gameweeks")["status"] == "warn"
    assert _by(report, CHECK_BOOTSTRAP_RATE, "gameweeks")["metric"] == 40.0
    assert worst_status(report) == "warn"


def test_builder_recapture_history_fails_inside_window(tmp_path: Path) -> None:
    store = add_recaptured_history(DataStore(tmp_path))
    now = datetime(2023, 8, 1, tzinfo=UTC) + timedelta(days=61, hours=2)
    findings = check_copies(store, _config(), now)
    (only,) = findings
    assert only.season == "2023-24"
    assert only.metric == 5.0  # GW6 copied five times in the last day
    assert only.status == "fail"


def test_old_duplicates_outside_window_are_ok(tmp_path: Path) -> None:
    store = add_recaptured_history(DataStore(tmp_path))
    (only,) = check_copies(store, _config(), NOW)
    assert only.season is None
    assert only.metric == 0.0
    assert only.status == "ok"
    assert "no rows" in only.detail


def test_duplicates_before_ignore_before_are_ok(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    stamps = [NOW - timedelta(minutes=15 * i) for i in range(96)]
    _bootstrap(store, stamps)
    _event_live(store, [(12, at) for at in stamps])
    assert worst_status(run_audit(store, now=NOW, config=_config())) == "fail"
    cfg = _config(ignore_before=NOW - timedelta(minutes=10))
    report = run_audit(store, now=NOW, config=cfg)
    assert worst_status(report) == "ok"
    # Only the NOW stamp is after ignore_before.
    assert _by(report, CHECK_COPIES, "player_fixture_stats")["metric"] == 1.0
    assert _by(report, CHECK_BOOTSTRAP_RATE, "gameweeks")["metric"] == 1.0


def test_rows_after_audit_time_do_not_count(tmp_path: Path) -> None:
    store = _recaptured_store(tmp_path)
    earlier = NOW - timedelta(days=5)
    report = run_audit(store, now=earlier, config=_config())
    assert _by(report, CHECK_COPIES, "gameweeks")["metric"] == 0.0
    assert _by(report, CHECK_BOOTSTRAP_RATE, "gameweeks")["season"] is None


def test_copies_reported_per_season(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _bootstrap(store, [NOW - timedelta(hours=1)], season="2025-26")
    _bootstrap(store, [NOW - timedelta(hours=1), NOW - timedelta(hours=2)])
    findings = check_copies(store, _config(), NOW)
    assert [(f.season, f.metric) for f in findings] == [
        ("2025-26", 1.0),
        (SEASON, 2.0),
    ]


def test_capture_rates_ignore_non_fpl_api_rows(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [SEASON],
                "gw": [1],
                "deadline_time": [NOW],
                "finished": [True],
                "data_checked": [True],
                "available_at": [NOW - timedelta(hours=1)],
                "source": ["vaastav"],
            }
        ),
    )
    findings = check_capture_rates(store, _config(), NOW)
    assert [f.check for f in findings] == [
        CHECK_BOOTSTRAP_RATE,
        CHECK_LIVE_PER_GW,
        CHECK_LIVE_GWS,
    ]
    assert all(f.metric == 0.0 and "no fpl_api captures" in f.detail for f in findings)


def test_empty_store_reports_only_capture_rates(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert staged_tables(store) == []
    report = run_audit(store, now=NOW, config=_config())
    assert report["check"].to_list() == [
        CHECK_BOOTSTRAP_RATE,
        CHECK_LIVE_PER_GW,
        CHECK_LIVE_GWS,
    ]
    assert worst_status(report) == "ok"


def test_run_audit_defaults_now_and_repo_config(tmp_path: Path) -> None:
    report = run_audit(_clean_store(tmp_path))
    stamp = report["available_at"][0]
    assert abs(datetime.now(UTC) - stamp) < timedelta(minutes=5)


def test_run_audit_rejects_naive_now(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        run_audit(DataStore(tmp_path), now=datetime(2026, 12, 10), config=_config())


def test_run_audit_converts_now_to_utc(tmp_path: Path) -> None:
    from zoneinfo import ZoneInfo

    local = NOW.astimezone(ZoneInfo("Asia/Singapore"))
    report = run_audit(_clean_store(tmp_path), now=local, config=_config())
    assert report["available_at"][0] == NOW


# --- available_at sanity --------------------------------------------------


def test_future_available_at_fails(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _bootstrap(store, [NOW + timedelta(hours=1)])
    future = _by(run_audit(store, now=NOW, config=_config()), CHECK_FUTURE, "gameweeks")
    assert future["metric"] == 60.0
    assert future["status"] == "fail"


def test_small_clock_skew_is_ok(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _bootstrap(store, [NOW + timedelta(minutes=10)])
    findings = check_available_at(store, _config(), NOW)
    future = next(f for f in findings if f.check == CHECK_FUTURE)
    assert future.metric == pytest.approx(10.0)
    assert future.status == "ok"


def test_null_available_at_fails(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    nulls = pl.Series("available_at", [None], dtype=pl.Datetime("us", "UTC"))
    _write_raw_gameweeks(store, nulls)
    findings = {f.check: f for f in check_available_at(store, _config(), NOW)}
    assert findings[CHECK_NULLS].metric == 1.0
    assert findings[CHECK_NULLS].status == "fail"
    assert findings[CHECK_FUTURE].metric == 0.0
    assert findings[CHECK_UTC].status == "ok"


def test_naive_available_at_warns(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    naive = pl.Series("available_at", [datetime(2026, 12, 10, 11)])
    _write_raw_gameweeks(store, naive)
    findings = {f.check: f for f in check_available_at(store, _config(), NOW)}
    assert findings[CHECK_UTC].metric == 1.0
    assert findings[CHECK_UTC].status == "warn"


def test_non_utc_available_at_fails(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    london = pl.Series("available_at", [NOW]).dt.convert_time_zone("Europe/London")
    _write_raw_gameweeks(store, london)
    findings = {f.check: f for f in check_available_at(store, _config(), NOW)}
    assert findings[CHECK_UTC].metric == 2.0
    assert findings[CHECK_UTC].status == "fail"
    assert "Europe/London" in findings[CHECK_UTC].detail


def test_missing_available_at_column_fails(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _write_raw_gameweeks(store, None)
    findings = {f.check: f for f in check_available_at(store, _config(), NOW)}
    assert findings[CHECK_UTC].status == "fail"
    assert findings[CHECK_NULLS].status == "fail"


# --- report frame / schema ------------------------------------------------


def test_worst_status_orders_fail_over_warn() -> None:
    def frame(*statuses: str) -> pl.DataFrame:
        findings = [
            AuditFinding(
                CHECK_COPIES,
                f"t{i}",
                None,
                {"ok": 0.0, "warn": 1.5, "fail": 9.0}[s],
                Threshold(warn=1, fail=2),
                "",
            )
            for i, s in enumerate(statuses)
        ]
        return audit_frame(findings, NOW)

    assert worst_status(frame("ok", "ok")) == "ok"
    assert worst_status(frame("ok", "warn")) == "warn"
    assert worst_status(frame("warn", "fail", "ok")) == "fail"


def test_audit_frame_empty_is_typed() -> None:
    frame = audit_frame([], NOW)
    assert frame.is_empty()
    assert frame.schema["available_at"] == pl.Datetime("us", "UTC")
    assert worst_status(frame) == "ok"


def test_schema_rejects_unknown_status() -> None:
    frame = audit_frame(
        [AuditFinding(CHECK_COPIES, "t", None, 0.0, Threshold(warn=1, fail=2), "")],
        NOW,
    ).with_columns(status=pl.lit("broken"))
    with pytest.raises(pa_errors.SchemaError):
        DataAuditSchema.validate(frame)


def test_schema_rejects_duplicate_check_rows() -> None:
    threshold = Threshold(warn=1, fail=2)
    finding = AuditFinding(CHECK_COPIES, "t", SEASON, 0.0, threshold, "")
    with pytest.raises(pa_errors.SchemaError):
        audit_frame([finding, finding], NOW)


def test_report_schema_matches_polars_schema(tmp_path: Path) -> None:
    report = run_audit(_clean_store(tmp_path), now=NOW, config=_config())
    assert list(report.columns) == list(DataAuditSchema.to_schema().columns)
    assert "gameweeks" in POLARS_SCHEMAS
