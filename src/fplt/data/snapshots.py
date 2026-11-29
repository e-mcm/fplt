"""Copy gzipped snapshots into the local data dir from the R2 data bucket.

``fetch_raw`` pulls from R2 via ``fplt.data.remote``. The orphan ``snapshots``
git branch is a frozen read-only archive and is no longer a fetch source.
Nothing here rewrites a file that is already on disk.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from fplt.data.remote import Remote, pull
from fplt.settings import Settings, get_settings

RawSource = Literal["auto", "bucket"]

logger = logging.getLogger(__name__)

_NO_BUCKET_MSG = (
    "fetch_raw requires FPLT_DATA_BUCKET (settings.data_bucket); "
    "the snapshots git branch is a frozen archive and is no longer a fetch source"
)
_NO_CREDS_MSG = (
    "fetch_raw requires complete R2 credentials "
    "(r2_account_id, r2_access_key_id, r2_secret_access_key); "
    "the snapshots git branch is a frozen archive and is no longer a fetch source"
)


class SnapshotFetchError(RuntimeError):
    """The data bucket could not be read for a raw fetch."""


def fetch_raw(
    dest: Path,
    settings: Settings | None = None,
    *,
    source: RawSource = "auto",
) -> list[Path]:
    """Copy new raw captures into ``dest`` from the R2 data bucket.

    ``source="auto"`` is equivalent to ``source="bucket"``: both require
    ``settings.data_bucket`` and complete R2 credentials.

    Args:
        dest: Directory that corresponds to ``$FPLT_DATA_DIR/raw``.
        settings: Process settings (R2 credentials / bucket). Defaults to
            ``get_settings()``.
        source: ``auto`` or ``bucket`` (identical behaviour).

    Returns:
        Paths that were newly written. Files already present are left untouched.

    Raises:
        SnapshotFetchError: No data bucket is configured, or R2 credentials are
            incomplete off main (``Remote.from_settings`` returned ``None``).
        RemoteError: An rclone pull against the bucket failed, or credentials
            are incomplete on ``main``.
        ValueError: ``source`` is not one of ``auto`` / ``bucket``.
    """
    cfg = get_settings() if settings is None else settings
    if source not in ("auto", "bucket"):
        raise ValueError(f"source must be 'auto' or 'bucket'; got {source!r}")
    if not cfg.data_bucket:
        raise SnapshotFetchError(_NO_BUCKET_MSG)
    r2 = Remote.from_settings(cfg)
    if r2 is None:
        raise SnapshotFetchError(_NO_CREDS_MSG)
    return pull(r2, "raw", dest)


def is_football_data_raw(path: Path) -> bool:
    """Return whether ``path`` sits under a ``football_data`` raw prefix."""
    return "football_data" in path.parts


__all__ = [
    "RawSource",
    "SnapshotFetchError",
    "fetch_raw",
    "is_football_data_raw",
]
