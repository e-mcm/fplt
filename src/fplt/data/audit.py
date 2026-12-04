"""Daily audit of the staged / curated store (#609).

A snapshot bug re-captured bootstrap and every checked ``event/{gw}/live``
on each 15-minute run for two weeks before anyone noticed. These checks flag
that class of problem within a day: copies per logical key, capture cadence
and ``available_at`` sanity. This is ops tooling over ``DataStore`` (like
``fplt.data.capture_gates`` and ``fplt.automation.curate``), never model or
feature code. Thresholds: ``configs/ops/data_audit.yaml``. Report rows:
``DataAuditSchema``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.data.store import DataStore
from fplt.schemas.data_audit import DataAuditSchema, RawEventLiveStampSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.staged import TABLE_KEYS
from fplt.utils.frames import require_dataframe

_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ops" / "data_audit.yaml"
)
CHECK_COPIES = "copies_per_key"
CHECK_BOOTSTRAP_RATE = "bootstrap_captures_per_day"
CHECK_LIVE_PER_GW = "event_live_captures_per_gw_day"
CHECK_LIVE_GWS = "event_live_gws_per_day"
CHECK_NULLS = "available_at_nulls"
CHECK_FUTURE = "available_at_future"
CHECK_UTC = "available_at_utc"
#: Local copy of curate's raw ``event_live`` listing (derived, rewritten).
RAW_EVENT_LIVE_RELATIVE = Path("status") / "data_audit" / "raw_event_live.parquet"
_RAW_LIVE_RE = re.compile(
    r"fpl_api/season=([^/]+)/event_live/gw=([0-9]+)/"
    r"captured_at=([0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}-[0-9]{2}-[0-9]{2}Z)(?:/|$)"
)
_RAW_LIVE_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "available_at": pl.Datetime(time_zone="UTC"),
}
_REPORT_SCHEMA: dict[str, pl.DataType] = {
    "check": pl.Utf8(),
    "table": pl.Utf8(),
    "season": pl.Utf8(),
    "metric": pl.Float64(),
    "warn_threshold": pl.Float64(),
    "fail_threshold": pl.Float64(),
    "status": pl.Utf8(),
    "detail": pl.Utf8(),
    "available_at": pl.Datetime(time_zone="UTC"),
    "schema_version": pl.Int64(),
}


class Threshold(BaseModel):
    """Warn / fail bounds: a metric above ``warn`` warns, above ``fail`` fails."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    warn: float = Field(ge=0)
    fail: float = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> Threshold:
        if self.fail < self.warn:
            raise ValueError(f"fail ({self.fail}) must be >= warn ({self.warn})")
        return self

    def status(self, metric: float) -> str:
        """Return ``ok``, ``warn`` or ``fail`` for ``metric``."""
        if metric > self.fail:
            return "fail"
        if metric > self.warn:
            return "warn"
        return "ok"


_ANY_FAILS = Threshold(warn=0, fail=0)
# available_at zone codes: 0 = UTC, 1 = naive (readers assume UTC), 2 = other.
_ZONE_THRESHOLD = Threshold(warn=0, fail=1)


class DataAuditConfig(BaseModel):
    """Thresholds and windows for the curated-store audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ignore_before: datetime | None = None
    copies_window_hours: int = Field(ge=1)
    copies_default: Threshold
    copies: dict[str, Threshold] = Field(default_factory=dict)
    capture_window_days: int = Field(ge=1)
    bootstrap_captures_per_day: Threshold
    event_live_captures_per_gw_day: Threshold
    event_live_gws_per_day: Threshold
    max_future_skew_minutes: int = Field(ge=0)

    @field_validator("ignore_before")
    @classmethod
    def _aware(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("ignore_before must carry a UTC offset")
        return value.astimezone(UTC)

    @field_validator("copies")
    @classmethod
    def _known_tables(cls, value: dict[str, Threshold]) -> dict[str, Threshold]:
        unknown = sorted(set(value) - set(TABLE_KEYS))
        if unknown:
            raise ValueError(f"copies lists unknown tables: {unknown}")
        return value

    def window_start(self, now: datetime, span: timedelta) -> datetime:
        """Start of a window ending at ``now``, never before ``ignore_before``."""
        start = now - span
        if self.ignore_before is not None and self.ignore_before > start:
            return self.ignore_before
        return start


@dataclass(frozen=True)
class AuditFinding:
    """One check result before it becomes a ``DataAuditSchema`` row."""

    check: str
    table: str
    season: str | None
    metric: float
    threshold: Threshold
    detail: str

    @property
    def status(self) -> str:
        """``ok`` / ``warn`` / ``fail`` from the threshold."""
        return self.threshold.status(self.metric)


def default_data_audit_path() -> Path:
    """Return the repo-root path to ``configs/ops/data_audit.yaml``."""
    return _DEFAULT_PATH


def load_data_audit_config(path: Path | None = None) -> DataAuditConfig:
    """Load audit thresholds from YAML (default ``configs/ops/data_audit.yaml``).

    Raises:
        FileNotFoundError: The config file does not exist.
        ValueError: The file is not a mapping.
        pydantic.ValidationError: A threshold or window is invalid.
    """
    source = default_data_audit_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"data audit config not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return DataAuditConfig.model_validate(cast(dict[str, Any], loaded))


def raw_event_live_stamps(paths: Iterable[str]) -> pl.DataFrame:
    """Distinct ``event_live`` captures in a raw listing (``RawEventLiveStampSchema``).

    Args:
        paths: Object paths relative to ``raw/`` (curate's live listing); other
            sources and malformed paths are ignored.

    Returns:
        One row per ``(season, gw, captured_at)``, sorted.
    """
    rows: set[tuple[str, int, datetime]] = set()
    for path in paths:
        match = _RAW_LIVE_RE.search(path)
        if match is None:
            continue
        season, gw, stamp = match.groups()
        at = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%SZ").replace(tzinfo=UTC)
        rows.add((season, int(gw), at))
    frame = pl.DataFrame(sorted(rows), schema=_RAW_LIVE_SCHEMA, orient="row")
    checked = require_dataframe(RawEventLiveStampSchema.validate(frame))
    return checked.with_columns(pl.col("available_at").dt.replace_time_zone("UTC"))


def write_raw_event_live(data_dir: Path, stamps: pl.DataFrame) -> Path:
    """Write ``stamps`` (``RawEventLiveStampSchema``) for ``fplt data audit``."""
    RawEventLiveStampSchema.validate(stamps)
    path = data_dir / RAW_EVENT_LIVE_RELATIVE
    path.parent.mkdir(parents=True, exist_ok=True)
    stamps.write_parquet(path)
    return path


def load_raw_event_live(data_dir: Path) -> pl.DataFrame | None:
    """Raw ``event_live`` stamps curate listed, or ``None`` when not written."""
    path = data_dir / RAW_EVENT_LIVE_RELATIVE
    if not path.is_file():
        return None
    return pl.read_parquet(path)


def staged_tables(store: DataStore) -> list[str]:
    """Staged tables that exist on disk, in ``TABLE_KEYS`` order."""
    return [name for name in TABLE_KEYS if store.path(name).exists()]


def _in_window(start: datetime, now: datetime) -> pl.Expr:
    at = pl.col("available_at")
    return (at > start) & (at <= now)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%MZ")


def check_copies(
    store: DataStore,
    config: DataAuditConfig,
    now: datetime,
    raw_live: pl.DataFrame | None = None,
) -> list[AuditFinding]:
    """Rows ÷ distinct logical key per table and season over the recent window.

    The logical key is the table's ``TABLE_KEYS`` without ``available_at``.
    Only rows with ``available_at`` in ``(start, now]`` count, so duplicates
    from before ``ignore_before`` (or older than the window) never fire.

    Staging collapses unchanged ``player_fixture_stats`` copies (D2), so with
    ``raw_live`` (``RawEventLiveStampSchema``) that table's metric is the most
    raw ``event_live`` captures of one GW in the window instead: each capture
    used to stage one copy of every row, so it is the pre-D2 copy count.
    """
    start = config.window_start(now, timedelta(hours=config.copies_window_hours))
    findings: list[AuditFinding] = []
    for table in staged_tables(store):
        keys = [column for column in TABLE_KEYS[table] if column != "available_at"]
        threshold = config.copies.get(table, config.copies_default)
        if raw_live is not None and table == "player_fixture_stats":
            findings.extend(
                _season_max(
                    _raw_window(raw_live, start, now)
                    .group_by("season", "gw")
                    .agg(n=pl.col("available_at").n_unique(), day=pl.col("day").max()),
                    check=CHECK_COPIES,
                    table=table,
                    threshold=threshold,
                    start=start,
                )
            )
            continue
        counts = (
            store.table(table)
            .filter(_in_window(start, now))
            .group_by("season")
            .agg(rows=pl.len(), keys=pl.struct(keys).n_unique())
            .sort("season")
            .collect()
        )
        if counts.is_empty():
            detail = f"no rows with available_at in ({_stamp(start)}, {_stamp(now)}]"
            findings.append(
                AuditFinding(CHECK_COPIES, table, None, 0.0, threshold, detail)
            )
        for season, rows, n_keys in counts.iter_rows():
            detail = f"{rows} rows / {n_keys} keys since {_stamp(start)}"
            findings.append(
                AuditFinding(
                    CHECK_COPIES, table, season, rows / n_keys, threshold, detail
                )
            )
    return findings


def _raw_window(raw_live: pl.DataFrame, start: datetime, now: datetime) -> pl.DataFrame:
    return (
        raw_live.filter(_in_window(start, now))
        .select("season", "gw", "available_at")
        .with_columns(day=pl.col("available_at").dt.date())
    )


def _fpl_api_stamps(
    store: DataStore, table: str, start: datetime, now: datetime
) -> pl.DataFrame:
    return (
        store.table(table)
        .filter((pl.col("source") == "fpl_api") & _in_window(start, now))
        .select("season", "gw", "available_at")
        .unique()
        .with_columns(day=pl.col("available_at").dt.date())
        .collect()
    )


def _season_max(
    counts: pl.DataFrame,
    *,
    check: str,
    table: str,
    threshold: Threshold,
    start: datetime,
) -> list[AuditFinding]:
    """One finding per season: the worst count, plus the per-day maxima."""
    if counts.is_empty():
        detail = f"no fpl_api captures since {_stamp(start)}"
        return [AuditFinding(check, table, None, 0.0, threshold, detail)]
    findings: list[AuditFinding] = []
    for (season,), group in counts.sort("season").group_by(
        "season", maintain_order=True
    ):
        order = ["n", "day", *(["gw"] if "gw" in group.columns else [])]
        ranked = group.sort(order, descending=[True] + [False] * (len(order) - 1))
        worst = ranked.row(0, named=True)
        where = f" gw{worst['gw']}" if "gw" in group.columns else ""
        daily = group.group_by("day").agg(pl.col("n").max()).sort("day")
        per_day = ", ".join(f"{day}={n}" for day, n in daily.iter_rows())
        detail = f"max {worst['n']} on {worst['day']}{where}; per day: {per_day}"
        findings.append(
            AuditFinding(
                check, table, str(season), float(worst["n"]), threshold, detail
            )
        )
    return findings


def check_capture_rates(
    store: DataStore,
    config: DataAuditConfig,
    now: datetime,
    raw_live: pl.DataFrame | None = None,
) -> list[AuditFinding]:
    """Raw capture cadence from distinct fpl_api ``available_at`` stamps per day.

    Staged rows keep ``available_at = captured_at``, so distinct stamps in
    ``gameweeks`` count bootstrap captures. ``event/{gw}/live`` captures come
    from ``raw_live`` (curate's bucket listing, ``RawEventLiveStampSchema``)
    when given: staging collapses unchanged ``player_fixture_stats`` copies
    (D2), so staged stamps only show captures that changed a value. Without it
    the staged stamps are the fallback (the curate runner's local ``raw/``
    only holds the captures one incremental build pulled).
    """
    start = config.window_start(now, timedelta(days=config.capture_window_days))
    boot = _fpl_api_stamps(store, "gameweeks", start, now)
    live = (
        _fpl_api_stamps(store, "player_fixture_stats", start, now)
        if raw_live is None
        else _raw_window(raw_live, start, now)
    )
    n_stamps = pl.col("available_at").n_unique().alias("n")
    return [
        *_season_max(
            boot.group_by("season", "day").agg(n_stamps),
            check=CHECK_BOOTSTRAP_RATE,
            table="gameweeks",
            threshold=config.bootstrap_captures_per_day,
            start=start,
        ),
        *_season_max(
            live.group_by("season", "day", "gw").agg(n_stamps),
            check=CHECK_LIVE_PER_GW,
            table="player_fixture_stats",
            threshold=config.event_live_captures_per_gw_day,
            start=start,
        ),
        *_season_max(
            live.group_by("season", "day").agg(pl.col("gw").n_unique().alias("n")),
            check=CHECK_LIVE_GWS,
            table="player_fixture_stats",
            threshold=config.event_live_gws_per_day,
            start=start,
        ),
    ]


def _zone_code(dtype: pl.DataType | None) -> float:
    if not isinstance(dtype, pl.Datetime):
        return 2.0
    if dtype.time_zone == "UTC":
        return 0.0
    return 1.0 if dtype.time_zone is None else 2.0


def check_available_at(
    store: DataStore, config: DataAuditConfig, now: datetime
) -> list[AuditFinding]:
    """Null, future and non-UTC ``available_at`` over each whole staged table.

    The zone is read from the parquet schema: ``DataStore.table`` already
    re-labels naive stamps as UTC, which would hide the problem.
    """
    skew = float(config.max_future_skew_minutes)
    future = Threshold(warn=skew, fail=skew)
    findings: list[AuditFinding] = []
    for table in staged_tables(store):
        dtype = pl.read_parquet_schema(store.path(table)).get("available_at")
        findings.append(
            AuditFinding(
                CHECK_UTC,
                table,
                None,
                _zone_code(dtype),
                _ZONE_THRESHOLD,
                f"parquet dtype {dtype}",
            )
        )
        nulls, latest = (
            store.table(table)
            .select(
                nulls=pl.col("available_at").null_count(),
                latest=pl.col("available_at").max(),
            )
            .collect()
            .row(0)
        )
        findings.append(
            AuditFinding(
                CHECK_NULLS, table, None, float(nulls), _ANY_FAILS, f"{nulls} nulls"
            )
        )
        ahead = 0.0
        if isinstance(latest, datetime):
            ahead = max(0.0, (latest - now).total_seconds() / 60)
        detail = f"max available_at {latest}; audit time {_stamp(now)}"
        findings.append(AuditFinding(CHECK_FUTURE, table, None, ahead, future, detail))
    return findings


def audit_frame(findings: list[AuditFinding], available_at: datetime) -> pl.DataFrame:
    """Build a validated ``DataAuditSchema`` frame from findings."""
    rows = [
        {
            "check": item.check,
            "table": item.table,
            "season": item.season,
            "metric": float(item.metric),
            "warn_threshold": item.threshold.warn,
            "fail_threshold": item.threshold.fail,
            "status": item.status,
            "detail": item.detail,
            "available_at": available_at,
            "schema_version": SCHEMA_VERSION,
        }
        for item in findings
    ]
    frame = pl.DataFrame(rows, schema=_REPORT_SCHEMA)
    checked = require_dataframe(DataAuditSchema.validate(frame))
    # pandera's coerce drops the zone; stamps are UTC by construction.
    return checked.with_columns(pl.col("available_at").dt.replace_time_zone("UTC"))


def run_audit(
    store: DataStore,
    *,
    now: datetime | None = None,
    config: DataAuditConfig | None = None,
    raw_live: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Run every audit check and return a ``DataAuditSchema`` report.

    Args:
        store: Staged store to audit (after ``fplt data curate`` it holds the
            latest build).
        now: Audit time that windows end at (default: current UTC time).
        config: Thresholds (default: ``configs/ops/data_audit.yaml``).
        raw_live: Raw ``event_live`` capture stamps
            (``RawEventLiveStampSchema``, from ``load_raw_event_live``); the
            ``player_fixture_stats`` checks count these instead of staged rows.

    Returns:
        One ``DataAuditSchema`` row per check result.

    Raises:
        ValueError: ``now`` is naive.
    """
    moment = datetime.now(UTC) if now is None else now
    if moment.tzinfo is None:
        raise ValueError("audit time must be timezone-aware")
    moment = moment.astimezone(UTC)
    cfg = load_data_audit_config() if config is None else config
    findings = [
        *check_copies(store, cfg, moment, raw_live),
        *check_capture_rates(store, cfg, moment, raw_live),
        *check_available_at(store, cfg, moment),
    ]
    return audit_frame(findings, moment)


def worst_status(report: pl.DataFrame) -> str:
    """Return the most severe status in a ``DataAuditSchema`` report."""
    statuses = set(report["status"].to_list())
    for status in ("fail", "warn"):
        if status in statuses:
            return status
    return "ok"
