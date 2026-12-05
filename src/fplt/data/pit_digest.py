"""Content digests of the tables a ``PITView`` exposes at its cutoff.

The component cache keys a fit on these digests instead of the curated
``build_id`` (B6 follow-up). A new build lands every few hours, but the rows
visible at a past deadline rarely change, so fits on historical deadlines stay
valid across builds. Digests are read through the view itself, so they cover
exactly what a component can see (cutoff, season window) and nothing else.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Hashable, Iterable
from datetime import datetime

import polars as pl

from fplt.data.pit import PITView

# Per-process memo: (source identity, cutoff, table) → digest. Sources are
# treated as immutable for the life of the process (curated builds are
# content-addressed; experiments never write staged tables while fitting).
_MEMO: dict[tuple[Hashable, datetime, str], str] = {}


def frame_digest(frame: pl.DataFrame) -> str:
    """Return a sha256 digest of ``frame`` that ignores row and column order.

    Each row is hashed with polars ``hash_rows`` (fixed seed) over the columns
    in sorted order, and the row hashes are summed (wrapping ``UInt64``), so a
    permutation of rows or columns gives the same digest while duplicate rows
    still count. Column names, dtypes and the row count are hashed too.
    ``hash_rows`` is only stable within one polars version; the cache key
    also carries ``lockfile_hash``, so a polars upgrade misses, never collides.

    Args:
        frame: Any polars frame.

    Returns:
        64-character lowercase hex digest.
    """
    columns = sorted(frame.columns)
    ordered = frame.select(columns)
    total = int(ordered.hash_rows(seed=0).sum()) if ordered.height else 0
    payload = {
        "schema": [[name, str(ordered.schema[name])] for name in columns],
        "rows": ordered.height,
        "row_hash_sum": total,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


def _visible(view: PITView, name: str) -> pl.DataFrame:
    frame = view.table(name)
    if name == "match_odds":
        # Closing-proxy lines are readable past the cutoff
        # (``PITView.closing_proxy_match_odds``), so they count as visible.
        late = view.closing_proxy_match_odds().filter(
            pl.col("available_at") > view.cutoff
        )
        frame = pl.concat([frame, late])
    return frame.collect()


def pit_table_digest(view: PITView, name: str) -> str:
    """Digest of one table as ``view`` exposes it, memoised per process.

    Covers rows with ``available_at`` at or before ``view.cutoff`` (inside the
    view's season window), plus closing-proxy ``match_odds`` rows, which
    ``PITView.closing_proxy_match_odds`` exposes regardless of the cutoff.

    Args:
        view: Point-in-time view at one deadline.
        name: Staged table name.

    Returns:
        ``frame_digest`` of the visible rows.
    """
    key = (view.cache_identity, view.cutoff, name)
    digest = _MEMO.get(key)
    if digest is None:
        digest = frame_digest(_visible(view, name))
        _MEMO[key] = digest
    return digest


def pit_inputs_digest(view: PITView, tables: Iterable[str]) -> str:
    """Combined digest of ``tables`` as visible in ``view`` (component-cache key).

    Args:
        view: Point-in-time view at one deadline.
        tables: Staged tables the component may read.

    Returns:
        64-character lowercase hex digest over the cutoff and each table's
        ``pit_table_digest``, in sorted table order.
    """
    payload = {
        "cutoff": view.cutoff.isoformat(),
        "tables": {name: pit_table_digest(view, name) for name in sorted(set(tables))},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()
