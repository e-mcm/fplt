"""Latest-per-key reads of staged snapshot tables for ad-hoc analysis.

Staged tables append a full copy of every row at each capture (15 minutes
near deadlines), so a raw read holds hundreds of identical rows per key. Models
never see this: ``PITView.latest`` keeps the newest row per key at the cutoff.
This module gives analysts the same rule without re-deriving each table's key:

- ``latest_rows`` returns one table as a polars frame.
- ``register_snapshot_views`` adds DuckDB views for ``fplt sql``: ``<table>``
  (latest row per key) and ``<table>_history`` (every snapshot), both lazy over
  the parquet file and limited to ``available_at <= cutoff`` when one is given.

Tables come from the latest local curated build when there is one (what
official runs record), otherwise from ``staged/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import polars as pl

from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS, TABLE_KEYS
from fplt.store.builds import (
    CuratedBuildSource,
    latest_build_id,
    load_build_manifest,
    table_sha_path,
)
from fplt.types import GWKey

SNAPSHOT_TABLES: tuple[str, ...] = tuple(TABLE_KEYS)


def entity_keys(name: str) -> list[str]:
    """Key columns that identify one entity of a staged table across snapshots.

    Args:
        name: Staged table name.

    Returns:
        ``TABLE_KEYS[name]`` without ``available_at``.

    Raises:
        KeyError: ``name`` is not a staged table.
    """
    try:
        keys = TABLE_KEYS[name]
    except KeyError:
        raise KeyError(f"unknown staged table {name!r}") from None
    return [key for key in keys if key != "available_at"]


@dataclass(frozen=True)
class SnapshotSource:
    """Where snapshot tables are read from: one curated build, else ``staged/``."""

    data_dir: Path
    build_id: str | None

    @property
    def label(self) -> str:
        """Human-readable origin, e.g. ``build=abc123…`` or ``staged``."""
        return f"build={self.build_id[:12]}" if self.build_id else "staged"

    def frame(self, name: str) -> pl.LazyFrame:
        """Lazy, schema-typed scan of ``name`` (empty when the table is absent)."""
        if self.build_id is not None:
            return CuratedBuildSource.load(self.data_dir, self.build_id).table(name)
        return DataStore(self.data_dir).table(name)

    def path(self, name: str) -> Path | None:
        """Parquet file backing ``name``, or ``None`` when absent locally."""
        if self.build_id is not None:
            manifest = load_build_manifest(self.data_dir, self.build_id)
            entry = manifest.tables.get(name)
            if entry is None:
                return None
            path = table_sha_path(self.data_dir, name, entry.sha)
        else:
            path = DataStore(self.data_dir).path(name)
        return path if path.is_file() else None

    def deadline(self, gw: GWKey) -> datetime:
        """Deadline of ``gw`` from this source's ``gameweeks`` table."""
        if self.build_id is not None:
            return CuratedBuildSource.load(self.data_dir, self.build_id).deadline(gw)
        return DataStore(self.data_dir).deadline(gw)


def snapshot_source(data_dir: Path, build_id: str | None = None) -> SnapshotSource:
    """Pick the source: ``build_id``, else the latest local build, else staged."""
    chosen = build_id if build_id is not None else latest_build_id(data_dir)
    return SnapshotSource(data_dir=data_dir, build_id=chosen)


def resolve_cutoff(
    source: SnapshotSource,
    *,
    as_of: GWKey | None = None,
    at: datetime | None = None,
) -> datetime | None:
    """Visibility cutoff: ``as_of``'s deadline, ``at``, or ``None`` (everything).

    Raises:
        ValueError: Both ``as_of`` and ``at`` are given.
        KeyError: ``as_of`` is not in the source's ``gameweeks``.
    """
    if as_of is not None and at is not None:
        raise ValueError("give at most one of as_of and at")
    if as_of is not None:
        return source.deadline(as_of)
    if at is not None and at.tzinfo is None:
        return at.replace(tzinfo=UTC)
    return at


def latest_rows(
    name: str,
    data_dir: Path,
    *,
    as_of: GWKey | None = None,
    at: datetime | None = None,
    build_id: str | None = None,
) -> pl.DataFrame:
    """Newest visible row per entity of a staged table.

    Same rule as ``PITView.latest(name, entity_keys(name))``: drop rows with
    ``available_at`` after the cutoff, then keep the last per key.

    Args:
        name: Staged table name (``SNAPSHOT_TABLES``).
        data_dir: Local data root.
        as_of: Cut off at this gameweek's deadline (what models saw).
        at: Cut off at this instant (naive means UTC).
        build_id: Read this curated build instead of the default source.

    Returns:
        Rows with the columns of ``STAGED_SCHEMAS[name]``, one per entity.

    Raises:
        KeyError: Unknown table, or ``as_of`` missing from ``gameweeks``.
        ValueError: Both ``as_of`` and ``at`` are given.
    """
    keys = entity_keys(name)
    source = snapshot_source(data_dir, build_id)
    cutoff = resolve_cutoff(source, as_of=as_of, at=at)
    frame = source.frame(name)
    if cutoff is not None:
        frame = frame.filter(pl.col("available_at") <= cutoff)
    return (
        frame.sort("available_at")
        .unique(subset=keys, keep="last", maintain_order=True)
        .collect()
    )


def register_snapshot_views(
    con: duckdb.DuckDBPyConnection,
    source: SnapshotSource,
    cutoff: datetime | None,
) -> list[str]:
    """Create ``<table>`` and ``<table>_history`` views for every staged table.

    Views read the parquet lazily, so opening ``fplt sql`` stays cheap. A table
    missing locally gets empty typed views so queries still bind.

    Args:
        con: Open DuckDB connection. Its time zone is set to UTC.
        source: Where tables are read from.
        cutoff: Hide rows with ``available_at`` after this instant.

    Returns:
        The view names created.
    """
    con.execute("SET TimeZone = 'UTC'")
    names: list[str] = []
    for table in SNAPSHOT_TABLES:
        history = f"{table}_history"
        path = source.path(table)
        if path is None:
            con.register(f"_{table}_empty", pl.DataFrame(schema=POLARS_SCHEMAS[table]))
            scan = f"SELECT * FROM _{table}_empty"
        else:
            quoted = str(path).replace("'", "''")
            scan = f"SELECT * FROM read_parquet('{quoted}')"
        if cutoff is not None:
            stamp = cutoff.astimezone(UTC).isoformat()
            scan += f" WHERE available_at <= TIMESTAMPTZ '{stamp}'"
        keys = ", ".join(entity_keys(table))
        # Identifiers come from TABLE_KEYS and paths are quote-escaped.
        con.execute(f"CREATE OR REPLACE VIEW {history} AS {scan}")  # noqa: S608
        con.execute(
            f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM {history} "  # noqa: S608
            f"QUALIFY row_number() OVER (PARTITION BY {keys} "
            "ORDER BY available_at DESC) = 1"
        )
        names.extend([table, history])
    return names


def parse_as_of(text: str) -> GWKey:
    """Parse ``SEASON:GW`` (e.g. ``2026-27:13``) into a ``GWKey``.

    Raises:
        ValueError: The text is not ``<season>:<gw>`` with a gameweek in 1..38.
    """
    season, sep, gw = text.partition(":")
    if not sep or not season or not gw.isdigit():
        raise ValueError(f"expected SEASON:GW such as 2026-27:13, got {text!r}")
    return GWKey(season, int(gw))
