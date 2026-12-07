"""Kind guard (workflow): no unlocked read-modify-write of a shared parquet.

A function that reads a parquet path and writes the same path back races
with any other run sharing the data dir and can corrupt the file on a
failed write. Such updates must go through ``fplt.utils.locked_io``.
"""

from __future__ import annotations

import ast
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"
_ALLOWED = {SRC / "utils" / "locked_io.py"}


def _first_arg_names(func: ast.AST, method: str) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        callee = node.func
        called = callee.attr if isinstance(callee, ast.Attribute) else None
        if called == method and isinstance(node.args[0], ast.Name):
            names.add(node.args[0].id)
    return names


def unlocked_read_modify_writes(source: str) -> list[str]:
    """Return function names that read and rewrite the same parquet variable."""
    found: list[str] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            reads = _first_arg_names(node, "read_parquet")
            writes = _first_arg_names(node, "write_parquet")
            if reads & writes:
                found.append(node.name)
    return found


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


def test_no_unlocked_read_modify_write_of_a_parquet_in_src() -> None:
    offenders = [
        f"{path.relative_to(SRC)}::{name}"
        for path in sorted(SRC.rglob("*.py"))
        if path not in _ALLOWED
        for name in unlocked_read_modify_writes(path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"use fplt.utils.locked_io.update_parquet: {offenders}"
