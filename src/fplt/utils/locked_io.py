"""Locked, atomic read-modify-write for shared local parquet files.

Some local ledgers (``ledger/decisions``, ``ledger/chip_windows``) are one
parquet that every run reads, merges into and rewrites. Without a lock two
runs sharing a data dir silently drop each other's rows; without an atomic
replace a failed write leaves a corrupt file. ``update_parquet`` holds an
exclusive ``flock`` for the whole read-merge-write and replaces the file
only after the new copy is complete. Lock files live in the system temp
directory, keyed by the target's absolute path, so data directories (which
get synced to R2) never hold lock files. That serialises processes on one
machine, which is the scope of a local data dir. POSIX only (Linux / macOS).
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import polars as pl

__all__ = ["file_lock", "lock_path_for", "update_parquet", "write_parquet_atomic"]


def lock_path_for(path: Path) -> Path:
    """Return the lock file guarding ``path`` (outside any data directory).

    Args:
        path: The protected file.

    Returns:
        ``<tempdir>/fplt-locks/<sha256 of the absolute path>.lock``.
    """
    digest = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    return Path(tempfile.gettempdir()) / "fplt-locks" / f"{digest}.lock"


@contextmanager
def file_lock(path: Path) -> Iterator[None]:
    """Hold an exclusive lock for ``path`` until the ``with`` block ends.

    Args:
        path: The file being protected; its parent is created if missing.

    Yields:
        Nothing; the lock is held for the ``with`` block and released after.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = lock_path_for(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def write_parquet_atomic(frame: pl.DataFrame, path: Path) -> None:
    """Write ``frame`` to ``path`` so readers never see a partial file.

    Writes a temporary sibling, then ``os.replace``s it over ``path``. On
    failure the temporary file is removed and ``path`` is left untouched.

    Args:
        frame: Rows to write.
        path: Destination parquet; its parent is created if missing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        frame.write_parquet(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def update_parquet(
    path: Path, merge: Callable[[pl.DataFrame | None], pl.DataFrame]
) -> pl.DataFrame:
    """Read, merge and rewrite ``path`` under an exclusive lock, atomically.

    Args:
        path: Shared parquet file (may not exist yet).
        merge: Gets the current rows (``None`` when the file is missing) and
            returns the full frame to store.

    Returns:
        The frame that was written.
    """
    with file_lock(path):
        existing = pl.read_parquet(path) if path.exists() else None
        merged = merge(existing)
        write_parquet_atomic(merged, path)
    return merged
