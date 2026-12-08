"""Required-input coverage gate for production lines (A0 / B1).

Curate checks each curated build against the staged tables production
decision lines read (``tables_for_slate``). Before this a missing table only
logged a warning, so production ran without ``match_odds``, injuries and
lineups for weeks while the evaluated model had them. Now a missing or
too-small table is never silent: ``status/curated/input_coverage.json``
(``InputCoverageStatus``) records per-table rows and ``degraded``, and one
ntfy fires when the missing set changes. Keys and side sources may
legitimately be absent, so the default is degraded + alert; ``on_missing:
fail`` in ``configs/ops/input_coverage.yaml`` also fails the curate job.
This is ops tooling (like ``fplt.automation.curate``), never model code.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast
from urllib.request import Request

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fplt.automation.notify import notify
from fplt.automation.runbook import PRODUCTION_INPUTS_MISSING
from fplt.data.remote import Remote, push_replace
from fplt.schemas.manifests import (
    BuildManifest,
    InputCoverage,
    InputCoverageStatus,
    TableCoverage,
)
from fplt.schemas.staged import STAGED_SCHEMAS

logger = logging.getLogger(__name__)

_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ops" / "input_coverage.yaml"
)
STATUS_RELATIVE = "status/curated/input_coverage.json"
_Post = Callable[[Request], object]


class InputCoverageError(RuntimeError):
    """A production line's required input is missing and ``on_missing: fail``."""


class InputCoverageConfig(BaseModel):
    """Thresholds for the production input gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    on_missing: Literal["degraded", "fail"] = "degraded"
    default_min_rows: int = Field(default=1, ge=1)
    min_rows: dict[str, int] = Field(default_factory=dict)
    extra_required: list[str] = Field(default_factory=list)

    @field_validator("min_rows")
    @classmethod
    def _known_min_rows(cls, value: dict[str, int]) -> dict[str, int]:
        _require_known(list(value))
        if any(rows < 1 for rows in value.values()):
            raise ValueError("min_rows values must be >= 1")
        return value

    @field_validator("extra_required")
    @classmethod
    def _known_extra(cls, value: list[str]) -> list[str]:
        _require_known(value)
        return sorted(set(value))


def _require_known(names: Sequence[str]) -> None:
    unknown = sorted(set(names) - set(STAGED_SCHEMAS))
    if unknown:
        raise ValueError(f"unknown staged tables: {unknown}")


def default_input_coverage_path() -> Path:
    """Return the repo-root path to ``configs/ops/input_coverage.yaml``."""
    return _DEFAULT_PATH


def load_input_coverage_config(path: Path | None = None) -> InputCoverageConfig:
    """Load the gate config (default ``configs/ops/input_coverage.yaml``).

    Raises:
        FileNotFoundError: The config file does not exist.
        ValueError: The file is not a mapping.
        pydantic.ValidationError: A field is invalid.
    """
    source = default_input_coverage_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"input coverage config not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return InputCoverageConfig.model_validate(cast(dict[str, Any], loaded))


def compute_input_coverage(
    rows: Mapping[str, int],
    required: set[str] | frozenset[str],
    config: InputCoverageConfig,
) -> InputCoverage:
    """Per-table coverage of ``required`` plus ``extra_required`` in a build.

    Args:
        rows: ``{table: rows}`` of the build; absent tables count as 0.
        required: Tables production decision lines read.
        config: Gate thresholds.

    Returns:
        ``InputCoverage`` with one entry per required table.
    """
    tables = {
        name: TableCoverage(
            rows=int(rows.get(name, 0)),
            min_rows=config.min_rows.get(name, config.default_min_rows),
        )
        for name in sorted(set(required) | set(config.extra_required))
    }
    return InputCoverage.from_tables(tables)


def should_alert(previous: InputCoverageStatus | None, coverage: InputCoverage) -> bool:
    """True when ``coverage`` is degraded and its missing set changed.

    The previous status file is the alert-once state, so a degraded build
    alerts once per new missing set, not on every 15-minute curate run.
    """
    before = previous.coverage.missing if previous is not None else []
    return coverage.degraded and coverage.missing != before


def format_coverage_alert(build_id: str, coverage: InputCoverage) -> str:
    """Alert body: one line per missing table with rows vs ``min_rows``."""
    lines = [
        f"curated build {build_id} is DEGRADED for production lines: "
        f"{len(coverage.missing)} required input(s) missing",
    ]
    for name in coverage.missing:
        entry = coverage.tables[name]
        lines.append(f"- {name}: rows={entry.rows} (min {entry.min_rows})")
    lines.append("Live runs fall back without these; see the runbook for sources.")
    return "\n".join(lines)


def status_path(data_dir: Path) -> Path:
    """Local ``status/curated/input_coverage.json``."""
    return data_dir / STATUS_RELATIVE


def load_coverage_status(data_dir: Path) -> InputCoverageStatus | None:
    """Load the local coverage status, or ``None`` when absent."""
    path = status_path(data_dir)
    if not path.is_file():
        return None
    return InputCoverageStatus.model_validate_json(path.read_text(encoding="utf-8"))


def write_coverage_status(data_dir: Path, status: InputCoverageStatus) -> Path:
    """Write ``status/curated/input_coverage.json`` (mutable overwrite)."""
    path = status_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(status.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def production_required_tables() -> set[str]:
    """Tables production decision lines read.

    A spec that declares ``data_sources`` reads only those tables (a read
    outside them raises, design §5.2), plus the planner / outcomes set.
    ``required_tables`` also counts each kind's ``can_read``, which names
    tables no live build has (Understat, ``competition_fixtures``), so with
    ``on_missing: fail`` every build would fail. A spec that declares
    nothing keeps ``required_tables``.
    """
    from fplt.automation.production import load_production_ops
    from fplt.models.data_sources import resolved_data_sources
    from fplt.models.spec import load_model_specs
    from fplt.store.fingerprint import PLANNER_AND_OUTCOME_TABLES, required_tables

    specs = load_model_specs()
    tables: set[str] = set()
    for name in {line.spec for line in load_production_ops().decision_lines()}:
        declared = set(resolved_data_sources(specs[name]))
        if declared:
            tables |= declared | PLANNER_AND_OUTCOME_TABLES
        else:
            tables |= required_tables(specs[name])
    return tables


def check_build_inputs(
    data_dir: Path,
    manifest: BuildManifest,
    *,
    ntfy_url: str | None,
    remote: Remote | None = None,
    config: InputCoverageConfig | None = None,
    required: set[str] | None = None,
    now: datetime | None = None,
    post: _Post | None = None,
) -> InputCoverageStatus | None:
    """Gate ``manifest`` on production inputs; record, alert once, maybe raise.

    Args:
        data_dir: Local data root (status file lives under ``status/``).
        manifest: Curated build just produced.
        ntfy_url: ntfy topic for the degraded alert (``None`` sends nothing).
        remote: Data-bucket remote to push the status file to (``None`` keeps
            it local).
        config: Gate thresholds (default: committed YAML).
        required: Required tables (default: ``production_required_tables``).
        now: Status timestamp (default: UTC now).
        post: HTTP fake for tests.

    Returns:
        The status written, or ``None`` when the required set could not be
        computed (logged; diagnostics never fail curate on their own).

    Raises:
        InputCoverageError: Degraded and ``on_missing: fail``.
    """
    cfg = load_input_coverage_config() if config is None else config
    if required is None:
        try:
            required = production_required_tables()
        except Exception:  # noqa: BLE001 - a broken spec must not block curate
            logger.warning("curate: could not compute required tables", exc_info=True)
            return None
    rows = {name: entry.rows for name, entry in manifest.tables.items()}
    coverage = compute_input_coverage(rows, required, cfg)
    previous = load_coverage_status(data_dir)
    status = InputCoverageStatus(
        build_id=manifest.build_id,
        checked_at=now if now is not None else datetime.now(UTC),
        on_missing=cfg.on_missing,
        coverage=coverage,
    )
    if coverage.degraded:
        logger.warning(
            "curate: build %s is DEGRADED; lacks %d table(s) required by "
            "production lines: %s",
            manifest.build_id,
            len(coverage.missing),
            ", ".join(coverage.missing),
        )
    if should_alert(previous, coverage):
        notify(
            ntfy_url,
            "fplt production inputs missing",
            format_coverage_alert(manifest.build_id, coverage),
            post=post,
            runbook_anchor=PRODUCTION_INPUTS_MISSING,
        )
    changed = previous is None or (
        previous.build_id != status.build_id or previous.coverage != coverage
    )
    if changed:
        path = write_coverage_status(data_dir, status)
        if remote is not None and remote.kind == "data":
            push_replace(remote, path, STATUS_RELATIVE)
    if coverage.degraded and cfg.on_missing == "fail":
        raise InputCoverageError(
            f"build {manifest.build_id} lacks required inputs: "
            + ", ".join(coverage.missing)
        )
    return status
