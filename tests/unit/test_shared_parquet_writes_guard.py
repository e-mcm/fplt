"""Kind guard (workflow): no unlocked read-modify-write of a shared parquet.

A function that reads a parquet path and writes the same path back races
with any other run sharing the data dir and can corrupt the file on a
failed write. Such updates must go through ``fplt.utils.locked_io``.
"""

from __future__ import annotations

import ast
from pathlib import Path

from tests.source_scan import FpltSourceScan, parquet_function_names

SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"
_ALLOWED = {SRC / "utils" / "locked_io.py"}


def unlocked_read_modify_writes(source: str) -> list[str]:
    """Return function names that read and rewrite the same parquet variable."""
    return parquet_function_names(ast.parse(source))


def test_guard_detects_the_unlocked_pattern() -> None:
    bad = (
        "def f(path):\n"
        "    old = pl.read_parquet(path)\n"
        "    pl.concat([old, new]).write_parquet(path)\n"
    )
    assert unlocked_read_modify_writes(bad) == ["f"]
    assert (
        unlocked_read_modify_writes(
            "def g(path, other):\n    pl.read_parquet(other).write_parquet(path)\n"
        )
        == []
    )


def test_guard_counts_a_nested_read_and_write_for_both_functions() -> None:
    """A nested call is visible to the outer function, as ``ast.walk`` was."""
    src = (
        "def outer(path):\n"
        "    def inner():\n"
        "        pl.read_parquet(path)\n"
        "    pl.DataFrame().write_parquet(path)\n"
    )
    assert unlocked_read_modify_writes(src) == ["outer"]
    both = (
        "def outer(path):\n"
        "    def inner(path):\n"
        "        pl.read_parquet(path)\n"
        "        pl.write_parquet(path)\n"
    )
    assert unlocked_read_modify_writes(both) == ["outer", "inner"]


def test_no_unlocked_read_modify_write_of_a_parquet_in_src(
    fplt_source_scan: FpltSourceScan,
) -> None:
    offenders = [
        f"{path.relative_to(SRC)}::{name}"
        for path, name in fplt_source_scan.parquet_hits
        if path not in _ALLOWED
    ]
    assert offenders == [], f"use fplt.utils.locked_io.update_parquet: {offenders}"
