"""Parquet store for derived tables. Writes are validated and never edited in place."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import pandera.polars as pa
import polars as pl

from fplt.schemas.staged import (
    COLLAPSE_UNCHANGED_KEYS,
    POLARS_SCHEMAS,
    SOURCE_PRECEDENCE,
    SOURCE_PRECEDENCE_KEEPS_EARLIER,
    STAGED_SCHEMAS,
    TABLE_KEYS,
    entity_key,
)
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.locked_io import update_parquet


def _naive_datetime_exprs(schema: pl.Schema) -> list[pl.Expr]:
    """Columns whose clock time should be read as UTC."""
    return [
        pl.col(name).dt.replace_time_zone("UTC")
        for name, dtype in schema.items()
        if isinstance(dtype, pl.Datetime) and dtype.time_zone is None
    ]


def _ensure_utc(frame: pl.LazyFrame) -> pl.LazyFrame:
    """Parquet round-trips drop the UTC zone. Put it back before comparisons."""
    exprs = _naive_datetime_exprs(frame.collect_schema())
    if not exprs:
        return frame
    return frame.with_columns(exprs)


def _ensure_utc_eager(frame: pl.DataFrame) -> pl.DataFrame:
    """Same as ``_ensure_utc`` on a frame that is already collected."""
    exprs = _naive_datetime_exprs(frame.schema)
    if not exprs:
        return frame
    return frame.with_columns(exprs)


def _default_for(dtype: pl.DataType, *, nullable: bool = False) -> object:
    if nullable:
        return None
    if dtype == pl.Utf8:
        return ""
    if dtype == pl.Boolean:
        return False
    if dtype == pl.Float64:
        return 0.0
    if dtype == pl.Int64:
        return 0
    return None


def _nullable_columns(name: str) -> set[str]:
    schema = STAGED_SCHEMAS[name].to_schema()
    return {column for column, info in schema.columns.items() if info.nullable}


def _with_schema_columns(frame: pl.DataFrame, name: str) -> pl.DataFrame:
    """Add missing staged columns (schema widen) before pandera validation."""
    wanted = POLARS_SCHEMAS[name]
    nullable = _nullable_columns(name)
    extras: list[pl.Expr] = []
    for column, dtype in wanted.items():
        if column not in frame.columns:
            extras.append(
                pl.lit(_default_for(dtype, nullable=column in nullable))
                .cast(dtype)
                .alias(column)
            )
    filled = frame.with_columns(extras) if extras else frame
    return filled.select(list(wanted))


def collapse_unchanged(frame: pl.DataFrame, entity_keys: Sequence[str]) -> pl.DataFrame:
    """Drop snapshot copies whose values equal the previous copy of the entity.

    Rows are ordered by ``entity_keys`` then ``available_at``. A row survives
    when it is the first of its entity or any non-key column differs from the
    row before it (nulls compare equal to nulls). So identical restaged copies
    collapse to the earliest ``available_at``, while a correction, and a later
    revert to earlier values, each stay as their own row: the latest row
    visible at any as-of time has the same values as before collapsing.

    Args:
        frame: Staged rows with ``entity_keys`` and ``available_at``.
        entity_keys: Columns naming one entity (e.g. one player-fixture).

    Returns:
        The collapsed frame, sorted by ``entity_keys`` and ``available_at``.
    """
    keys = list(entity_keys)
    ordered = frame.sort([*keys, "available_at"])
    if ordered.height < 2:
        return ordered
    values = [c for c in ordered.columns if c not in (*keys, "available_at")]
    keep = pl.int_range(pl.len()).over(keys) == 0
    for column in values:
        keep = keep | pl.col(column).ne_missing(pl.col(column).shift(1).over(keys))
    return ordered.filter(keep)


def prefer_sources(
    frame: pl.DataFrame,
    entity_keys: Sequence[str],
    sources: Sequence[str],
    *,
    table: str,
    keep_earlier: bool = False,
) -> pl.DataFrame:
    """Keep, per entity, only the rows of its most preferred ``source``.

    Applied to the whole table at every write, so the result does not depend
    on which source was staged first (incremental and full curate agree).

    Args:
        frame: Staged rows with ``entity_keys``, ``source`` and (with
            ``keep_earlier``) ``available_at``.
        entity_keys: Columns naming one entity (e.g. one player and GW).
        sources: Sources in preference order, most preferred first.
        table: Staged table name, for the error message.
        keep_earlier: Keep a less preferred source's rows that are earlier
            than the entity's first row from every source preferred to it
            (``SOURCE_PRECEDENCE_KEEPS_EARLIER``). The preferred source then
            wins from its first row onward, and the history before it stays.

    Returns:
        ``frame`` without the rows another, preferred source also staged.

    Raises:
        ValueError: A row's ``source`` is not in ``sources``.
    """
    unknown = sorted(set(frame["source"].unique().to_list()) - set(sources))
    if unknown:
        raise ValueError(
            f"{table}: source(s) {unknown} have no precedence in {list(sources)}"
        )
    rank = pl.col("source").replace_strict(
        list(sources), list(range(len(sources))), return_dtype=pl.Int64
    )
    keys = list(entity_keys)
    ranked = frame.with_columns(rank.alias("_rank"))
    if not keep_earlier:
        return ranked.filter(pl.col("_rank") == pl.col("_rank").min().over(keys)).drop(
            "_rank"
        )
    for preferred in range(len(sources) - 1):
        # A dropped row is always less preferred than ``preferred``, so the
        # first rows of the sources checked later are not affected.
        first = (
            pl.col("available_at").filter(pl.col("_rank") == preferred).min().over(keys)
        )
        ranked = ranked.filter(
            (pl.col("_rank") <= preferred)
            | first.is_null()
            | (pl.col("available_at") < first)
        )
    return ranked.drop("_rank")


class DataStore:
    """Read and append staged parquet under ``root/staged``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, name: str) -> Path:
        """Parquet path for a staged table."""
        return self.root / "staged" / name / "part.parquet"

    def write(self, name: str, frame: pl.DataFrame) -> pl.DataFrame:
        """Validate ``frame``, append it, and collapse exact key duplicates.

        ``frame`` itself must be unique on the table's grain (``TABLE_KEYS``,
        the schema's ``Config.unique``); a key already stored is replaced by
        the new row. Tables in ``SOURCE_PRECEDENCE`` then keep only the
        preferred source's rows per entity (from its first row onward for
        tables in ``SOURCE_PRECEDENCE_KEEPS_EARLIER``). Tables in
        ``COLLAPSE_UNCHANGED_KEYS`` also drop restaged copies whose values
        match the previous copy of the same entity (D2).

        Raises:
            pandera.errors.SchemaError: ``frame`` fails its staged schema,
                including two rows with one grain key.
        """
        schema = STAGED_SCHEMAS[name]
        # The batch is already eager, so the UTC repair is a column cast.
        # Pandera coerce can drop that zone; put it back on the eager frame
        # before the append. Stored parquet is repaired the same way.
        checked = _ensure_utc_eager(_with_schema_columns(frame, name))
        checked = schema.validate(checked)
        checked = require_dataframe(checked)
        order = list(POLARS_SCHEMAS[name])
        checked = _ensure_utc_eager(checked).select(order)
        keys = TABLE_KEYS[name]
        sources = SOURCE_PRECEDENCE.get(name)
        entity = COLLAPSE_UNCHANGED_KEYS.get(name)
        incoming = checked

        def merge(stored: pl.DataFrame | None) -> pl.DataFrame:
            rows = incoming
            if stored is not None:
                existing = _ensure_utc_eager(stored)
                existing = _with_schema_columns(existing, name).select(order)
                rows = pl.concat([existing, rows], how="vertical_relaxed")
            rows = rows.unique(subset=keys, keep="last").sort(keys)
            if sources is not None:
                rows = prefer_sources(
                    rows,
                    entity_key(name),
                    sources,
                    table=name,
                    keep_earlier=name in SOURCE_PRECEDENCE_KEEPS_EARLIER,
                )
            if entity is not None:
                rows = collapse_unchanged(rows, entity).sort(keys)
            return rows

        # Locked + atomic: concurrent stagers never drop each other's rows.
        return update_parquet(self.path(name), merge)

    def table(self, name: str) -> pl.LazyFrame:
        """Lazy scan of a staged table. Missing tables are empty and typed."""
        path = self.path(name)
        wanted = POLARS_SCHEMAS[name]
        if not path.exists():
            return pl.DataFrame(schema=wanted).lazy()
        frame = _ensure_utc(pl.scan_parquet(path))
        present = set(frame.collect_schema().names())
        nullable = _nullable_columns(name)
        extras = [
            pl.lit(_default_for(dtype, nullable=column in nullable))
            .cast(dtype)
            .alias(column)
            for column, dtype in wanted.items()
            if column not in present
        ]
        if extras:
            frame = frame.with_columns(extras)
        return frame.select(list(wanted))

    def read(self, name: str) -> pl.DataFrame:
        """Collect a staged table."""
        return self.table(name).collect()

    def deadline(self, gw: GWKey) -> datetime:
        """Deadline of ``gw`` from the latest visible gameweeks row."""
        frame = (
            self.table("gameweeks")
            .filter((pl.col("season") == gw.season) & (pl.col("gw") == gw.gw))
            .sort("available_at")
            .collect()
        )
        if frame.is_empty():
            raise KeyError(f"no gameweek {gw.season} gw{gw.gw}")
        value = frame["deadline_time"][-1]
        if not isinstance(value, datetime):
            raise TypeError(f"deadline_time for {gw} is {type(value)}")
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


def validate_table(name: str, frame: pl.DataFrame) -> pl.DataFrame:
    """Validate ``frame`` against the staged schema for ``name``."""
    schema: type[pa.DataFrameModel] = STAGED_SCHEMAS[name]
    checked = schema.validate(frame)
    checked = require_dataframe(checked)
    return checked
