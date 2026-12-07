"""Unit tests for ``fplt.utils.locked_io``."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fplt.utils.locked_io import (
    file_lock,
    lock_path_for,
    update_parquet,
    write_parquet_atomic,
)


def test_update_parquet_creates_then_merges(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "part.parquet"
    seen: list[pl.DataFrame | None] = []

    def add(value: int):
        def merge(existing: pl.DataFrame | None) -> pl.DataFrame:
            seen.append(existing)
            new = pl.DataFrame({"x": [value]})
            return new if existing is None else pl.concat([existing, new])

        return merge

    first = update_parquet(path, add(1))
    second = update_parquet(path, add(2))
    assert seen[0] is None
    assert first["x"].to_list() == [1]
    assert second["x"].to_list() == [1, 2]
    assert pl.read_parquet(path)["x"].to_list() == [1, 2]
    assert lock_path_for(path).exists()
    assert sorted(item.name for item in path.parent.iterdir()) == ["part.parquet"]
    assert not list(path.parent.glob(".*.tmp"))


def test_write_parquet_atomic_cleans_up_after_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "part.parquet"
    write_parquet_atomic(pl.DataFrame({"x": [1]}), path)

    def broken(
        self: pl.DataFrame, file: object, *args: object, **kwargs: object
    ) -> None:
        Path(str(file)).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", broken)
    with pytest.raises(OSError, match="disk full"):
        write_parquet_atomic(pl.DataFrame({"x": [2]}), path)
    monkeypatch.undo()
    assert pl.read_parquet(path)["x"].to_list() == [1]
    assert not list(tmp_path.glob(".*.tmp"))


def test_file_lock_is_reentrant_across_sequential_uses(tmp_path: Path) -> None:
    path = tmp_path / "missing_dir" / "f.parquet"
    with file_lock(path):
        assert path.parent.is_dir()
    with file_lock(path):
        pass


def test_lock_path_is_stable_and_distinct_per_file(tmp_path: Path) -> None:
    a = tmp_path / "a.parquet"
    assert lock_path_for(a) == lock_path_for(tmp_path / "x" / ".." / "a.parquet")
    assert lock_path_for(a) != lock_path_for(tmp_path / "b.parquet")
