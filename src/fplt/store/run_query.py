"""Query the remote run catalogs of ``fplt-data`` / ``fplt-lab`` (``fplt data runs``).

Each bucket's ``catalog/`` (``runs.parquet`` plus ``inbox/run=*.parquet``) is
rewritten in place, so it is copied to a scratch dir and read with
``read_runs_catalog`` (which already dedupes compacted vs inbox rows). Read
only: nothing is pushed. Pulling the selected runs reuses
``fplt.store.pull_official.pull_run`` (``fplt data pull --run``).
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import polars as pl

from fplt.data.remote import Remote, RemoteError, pull, r2_credentials_complete
from fplt.schemas.catalog import CATALOG_RUN_COLUMNS, RemoteRunSchema
from fplt.settings import Settings, get_settings
from fplt.store.catalog import read_runs_catalog
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

BucketChoice = Literal["data", "lab", "both"]
LATEST_GROUP = ("spec_label", "as_of_season", "horizon")
_R2_VARS = "FPLT_R2_ACCOUNT_ID, FPLT_R2_ACCESS_KEY_ID, FPLT_R2_SECRET_ACCESS_KEY"
_TABLE = {
    "run_id": pl.col("run_id"),
    "bucket": pl.col("bucket"),
    "spec_label": pl.col("spec_label"),
    "season": pl.col("as_of_season"),
    "n_as_of": pl.col("n_as_of"),
    "horizon": pl.col("horizon"),
    "code_sha": pl.col("code_sha").str.slice(0, 8),
    "started_at": pl.col("started_at").dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    "purpose": pl.col("purpose"),
}


@dataclass(frozen=True)
class RunQuery:
    """Filters for ``query_runs``; ``None`` means "any".

    Attributes:
        run_type: Exact ``run_type`` (``predict``, ``plan``, ``eval`` …).
        spec_label: Exact ``spec_label``.
        model_id: Exact ``model_id``.
        season: Exact ``as_of_season``.
        kind: Exact ``kind`` (``official``, ``adhoc``, ``experiment`` …).
        status: Exact ``status`` (default ``succeeded``).
        min_n_as_of: Keep runs with ``n_as_of`` at or above this.
        min_horizon: Keep runs with ``horizon`` at or above this.
        purpose: Literal substring of ``purpose``.
        latest: Keep only the newest run per ``LATEST_GROUP``.
    """

    run_type: str | None = None
    spec_label: str | None = None
    model_id: str | None = None
    season: str | None = None
    kind: str | None = None
    status: str | None = "succeeded"
    min_n_as_of: int | None = None
    min_horizon: int | None = None
    purpose: str | None = None
    latest: bool = False


def require_catalog_remotes(
    bucket: BucketChoice, settings: Settings | None = None
) -> list[Remote]:
    """Build the remotes for ``bucket`` (data first); fail naming missing env.

    Args:
        bucket: ``data``, ``lab`` or ``both``.
        settings: Process settings; defaults to ``get_settings()``.

    Returns:
        One or two remotes, data before lab, distinct targets.

    Raises:
        RemoteError: A chosen bucket name or the ``FPLT_R2_*`` credentials are
            unset (no soft skip).
    """
    cfg = settings if settings is not None else get_settings()
    names = {"data": cfg.data_bucket, "lab": cfg.lab_bucket}
    wanted = ["data", "lab"] if bucket == "both" else [bucket]
    if not all(names[k] for k in wanted) or not r2_credentials_complete(cfg):
        need = " and ".join(f"FPLT_{k.upper()}_BUCKET" for k in wanted)
        raise RemoteError(
            f"fplt data runs --bucket {bucket} requires {need} and {_R2_VARS}"
        )
    remotes: list[Remote] = []
    for key in wanted:
        remote = Remote.from_settings(cfg, bucket=names[key])
        if remote is None:  # pragma: no cover - guarded by the checks above
            raise RemoteError(f"fplt data runs: bucket {names[key]!r} unusable")
        if remote.target not in {r.target for r in remotes}:
            remotes.append(remote)
    return remotes


def read_remote_runs(remotes: Sequence[Remote]) -> pl.DataFrame:
    """Read and union the run catalogs of ``remotes``, tagged with ``bucket``.

    A bucket with no ``catalog/`` contributes no rows (logged at WARNING). A
    run listed in several buckets keeps the row from the earliest remote.

    Args:
        remotes: Bucket remotes to read, in priority order (read only).

    Returns:
        ``RemoteRunSchema`` frame, unsorted.

    Raises:
        RemoteError: A catalog copy failed for a reason other than absence.
    """
    frames: list[pl.DataFrame] = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, remote in enumerate(remotes):
            root = Path(tmp) / str(i)
            try:
                pull(remote, "catalog", root / "catalog")
            except RemoteError as exc:
                if "not found" not in str(exc).lower():
                    raise
                logger.warning("no catalog/ in %s; skipping", remote.target)
                continue
            catalog = read_runs_catalog(root)
            frames.append(catalog.with_columns(bucket=pl.lit(remote.kind)))
    if frames:
        merged = pl.concat(frames, how="vertical_relaxed").unique(
            subset=["run_id"], keep="first", maintain_order=True
        )
    else:
        merged = pl.DataFrame(schema={**CATALOG_RUN_COLUMNS, "bucket": pl.Utf8()})
    return require_dataframe(RemoteRunSchema.validate(merged))


def filter_runs(runs: pl.DataFrame, query: RunQuery) -> pl.DataFrame:
    """Apply ``query`` to ``RemoteRunSchema`` rows; newest ``started_at`` first.

    Args:
        runs: ``RemoteRunSchema`` frame (e.g. from ``read_remote_runs``).
        query: Filters; ``latest`` keeps the newest run per ``LATEST_GROUP``.

    Returns:
        ``RemoteRunSchema`` frame sorted by ``started_at`` then ``run_id``,
        both descending.
    """
    equal = {
        "run_type": query.run_type,
        "spec_label": query.spec_label,
        "model_id": query.model_id,
        "as_of_season": query.season,
        "kind": query.kind,
        "status": query.status,
    }
    exprs = [pl.col(col) == value for col, value in equal.items() if value is not None]
    if query.min_n_as_of is not None:
        exprs.append(pl.col("n_as_of") >= query.min_n_as_of)
    if query.min_horizon is not None:
        exprs.append(pl.col("horizon") >= query.min_horizon)
    if query.purpose is not None:
        exprs.append(pl.col("purpose").str.contains(query.purpose, literal=True))
    out = runs.filter(*exprs) if exprs else runs
    out = out.sort(["started_at", "run_id"], descending=True)
    if query.latest:
        out = out.unique(subset=list(LATEST_GROUP), keep="first", maintain_order=True)
    return require_dataframe(RemoteRunSchema.validate(out))


def query_runs(remotes: Sequence[Remote], query: RunQuery) -> pl.DataFrame:
    """Read the remote catalogs and return the runs matching ``query``.

    Args:
        remotes: Bucket remotes (``require_catalog_remotes``), read only.
        query: Filters.

    Returns:
        ``RemoteRunSchema`` frame, newest first.

    Raises:
        RemoteError: A catalog copy failed.
    """
    return filter_runs(read_remote_runs(remotes), query)


def format_runs_table(runs: pl.DataFrame) -> str:
    """Render ``RemoteRunSchema`` rows as an aligned plain-text table.

    Args:
        runs: ``RemoteRunSchema`` frame.

    Returns:
        Header plus one line per run (``code_sha`` cut to 8 chars).
    """
    cells = runs.select(**_TABLE).cast(pl.Utf8).fill_null("")
    rows = [list(_TABLE), *(list(r) for r in cells.iter_rows())]
    widths = [max(len(row[i]) for row in rows) for i in range(len(_TABLE))]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(row, widths, strict=True)).rstrip()
        for row in rows
    )
