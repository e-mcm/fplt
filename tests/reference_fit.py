"""Copy a staged store so a test can change one table.

The reference league stays module-scoped and unread. A test that mutates
rows copies it first. Order-independence and save/load tests still fit a
fresh model; this helper only copies tables.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from fplt.data.store import DataStore


def copy_store(source: DataStore, dest: Path) -> DataStore:
    """Copy ``source`` staged tables into a new store at ``dest``.

    Args:
        source: Store to copy.
        dest: Data directory. Created if needed. Must not already hold ``staged/``.

    Returns:
        A store rooted at ``dest``.

    Raises:
        FileExistsError: ``dest/staged`` already exists.
    """
    staged = dest / "staged"
    if staged.exists():
        raise FileExistsError(staged)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source.root / "staged", staged)
    return DataStore(dest)
