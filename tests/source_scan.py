"""One parse and one walk of ``src/fplt`` shared by the source-scan guards.

Each guard used to rglob and ``ast.parse`` the tree itself. The session
fixture :func:`fplt_source_scan` walks every module once and keeps the
hits; the tests assert their own rule on that result.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src" / "fplt"
_NOTIFY_PY = _SRC / "automation" / "notify.py"
_COMP_OR_FOR = (
    ast.ListComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.DictComp,
    ast.For,
)


def memoize[T](fn: Callable[..., T]) -> Callable[..., T]:
    """Cache ``fn`` on its arguments so a lint's CLI reuses one directory scan."""
    cache: dict[tuple[Any, ...], T] = {}

    def wrapped(*args: Any, **kwargs: Any) -> T:
        key = (args, tuple(kwargs.items()))
        if key not in cache:
            cache[key] = fn(*args, **kwargs)
        return cache[key]

    return wrapped


@dataclass(frozen=True)
class NotifySite:
    """A module that calls ``notify`` or ``notify_recommendation``."""

    path: Path
    text: str
    call_names: frozenset[str | None]


@dataclass(frozen=True)
class FpltSourceScan:
    """Hits from one walk of ``src/fplt``, for each guard to assert on.

    Attributes:
        parquet_hits: ``(path, function)`` that read and rewrite one parquet
            variable, including the locked-io allowlist. Order is preorder.
        results_hits: ``(path relative to src/fplt, function)`` mixing
            ``finished`` and ``data_checked``.
        join_counts: Unvalidated polars joins per ``(rel, qualname)``.
        silent_default_counts: Silent defaults on identity or target columns
            per ``(rel, qualname, kind)``.
        gw_hits: ``(rel, function)`` with a raw gameweek-window expansion.
        print_calls: ``(rel, lineno)`` of every ``print(`` call, in walk order.
        notify_sites: Notify call sites, sorted by path. Excludes ``notify.py``.
        anchor_args: ``(path:lineno, value)`` of each ``runbook_anchor=`` keyword.
        module_texts: Source of every module, in sorted path order.
    """

    parquet_hits: tuple[tuple[Path, str], ...]
    results_hits: frozenset[tuple[str, str]]
    join_counts: dict[tuple[str, str], int]
    silent_default_counts: dict[tuple[str, str, str], int]
    gw_hits: frozenset[tuple[str, str]]
    print_calls: tuple[tuple[str, int], ...]
    notify_sites: tuple[NotifySite, ...]
    anchor_args: tuple[tuple[str, ast.expr], ...]
    module_texts: tuple[str, ...]


def _call_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _note_parquet(node: ast.Call, reads: set[str], writes: set[str]) -> None:
    """Record a ``read_parquet`` / ``write_parquet`` whose first arg is a name."""
    if not node.args:
        return
    callee = node.func
    called = callee.attr if isinstance(callee, ast.Attribute) else None
    if not isinstance(node.args[0], ast.Name):
        return
    if called == "read_parquet":
        reads.add(node.args[0].id)
    elif called == "write_parquet":
        writes.add(node.args[0].id)


def _noop_call(_node: ast.Call) -> bool:
    return False


def _noop_node(_node: ast.AST) -> bool:
    return False


def _no_defaults(_node: ast.AST) -> list[tuple[ast.AST, str]]:
    return []


def parquet_function_names(tree: ast.AST) -> list[str]:
    """Return functions that read and rewrite the same parquet variable.

    A call inside a nested function counts for every enclosing function, matching
    ``ast.walk`` of the outer function. Names are in preorder. Snippets go through
    the same walk as the repo scan.
    """
    parquet: list[tuple[Path, str]] = []
    _scan_tree(
        _SRC / "_snippet.py",
        "",
        tree,
        needs_validate=_noop_call,
        is_gw_range=_noop_call,
        is_gw_offset=_noop_node,
        is_finished_or_checked=_noop_node,
        silent_defaults=_no_defaults,
        parquet=parquet,
        results=set(),
        joins={},
        defaults={},
        gw=set(),
        prints=[],
        notify=[],
        anchors=[],
    )
    return [name for _path, name in parquet]


def _scan_tree(
    path: Path,
    text: str,
    tree: ast.AST,
    *,
    needs_validate: Callable[[ast.Call], bool],
    is_gw_range: Callable[[ast.Call], bool],
    is_gw_offset: Callable[[ast.AST], bool],
    is_finished_or_checked: Callable[[ast.AST], bool],
    silent_defaults: Callable[[ast.AST], list[tuple[ast.AST, str]]],
    parquet: list[tuple[Path, str]],
    results: set[tuple[str, str]],
    joins: dict[tuple[str, str], int],
    defaults: dict[tuple[str, str, str], int],
    gw: set[tuple[str, str]],
    prints: list[tuple[str, int]],
    notify: list[NotifySite],
    anchors: list[tuple[str, ast.expr]],
) -> None:
    rel = path.relative_to(_SRC).as_posix()
    scope: list[str] = []
    func_stack: list[str] = []
    call_names: set[str | None] = set()
    saw_notify = False
    seen_defaults: set[int] = set()
    # (name, reads, writes). Sets are filled as the body is walked; preorder.
    parquet_funcs: list[tuple[str, set[str], set[str]]] = []

    def func_name() -> str:
        return func_stack[-1] if func_stack else "<module>"

    def walk(
        node: ast.AST,
        skip_results: bool,
        reads: set[str] | None,
        writes: set[str] | None,
    ) -> None:
        nonlocal saw_notify
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            local_reads: set[str] = set()
            local_writes: set[str] = set()
            parquet_funcs.append((node.name, local_reads, local_writes))
            func_stack.append(node.name)
            scope.append(node.name)
            for child in ast.iter_child_nodes(node):
                walk(child, skip_results, local_reads, local_writes)
            scope.pop()
            func_stack.pop()
            if reads is not None and writes is not None:
                reads.update(local_reads)
                writes.update(local_writes)
            return
        if isinstance(node, ast.ClassDef):
            scope.append(node.name)
            for child in ast.iter_child_nodes(node):
                walk(child, skip_results, reads, writes)
            scope.pop()
            return
        for flagged, kind in silent_defaults(node):
            if id(flagged) not in seen_defaults:
                seen_defaults.add(id(flagged))
                key = (rel, ".".join(scope) or "<module>", kind)
                defaults[key] = defaults.get(key, 0) + 1
        if isinstance(node, ast.Call):
            if reads is not None and writes is not None:
                _note_parquet(node, reads, writes)
            if needs_validate(node):
                key = (rel, ".".join(scope) or "<module>")
                joins[key] = joins.get(key, 0) + 1
            called = _call_name(node)
            call_names.add(called)
            if called in {"notify", "notify_recommendation"}:
                saw_notify = True
            if isinstance(node.func, ast.Name) and node.func.id == "print":
                prints.append((rel, node.lineno))
            if is_gw_range(node):
                gw.add((rel, func_name()))
            for keyword in node.keywords:
                if keyword.arg == "runbook_anchor":
                    where = f"{path.relative_to(_ROOT)}:{node.lineno}"
                    anchors.append((where, keyword.value))
        elif isinstance(node, _COMP_OR_FOR) and is_gw_offset(node):
            gw.add((rel, func_name()))
        elif (
            not skip_results
            and isinstance(node, ast.BinOp | ast.BoolOp)
            and is_finished_or_checked(node)
        ):
            results.add((rel, func_name()))
            skip_results = True
        for child in ast.iter_child_nodes(node):
            walk(child, skip_results, reads, writes)

    walk(tree, False, None, None)
    parquet.extend(
        (path, name) for name, reads, writes in parquet_funcs if reads & writes
    )
    if saw_notify and path != _NOTIFY_PY:
        notify.append(NotifySite(path, text, frozenset(call_names)))


def scan_fplt() -> FpltSourceScan:
    """Parse ``src/fplt`` once and collect every source-scan guard's hits."""
    from tests.unit.test_gameweek_window_guard import (
        _is_gw_offset_expansion,
        _is_gw_range,
    )
    from tests.unit.test_join_validate_guard import _needs_validate
    from tests.unit.test_results_final_guard import _is_finished_or_checked
    from tests.unit.test_silent_default_guard import _silent_defaults

    parquet: list[tuple[Path, str]] = []
    results: set[tuple[str, str]] = set()
    joins: dict[tuple[str, str], int] = {}
    defaults: dict[tuple[str, str, str], int] = {}
    gw: set[tuple[str, str]] = set()
    prints: list[tuple[str, int]] = []
    notify: list[NotifySite] = []
    anchors: list[tuple[str, ast.expr]] = []
    texts: list[str] = []
    for path in sorted(_SRC.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text, filename=str(path))
        texts.append(text)
        _scan_tree(
            path,
            text,
            tree,
            needs_validate=_needs_validate,
            is_gw_range=_is_gw_range,
            is_gw_offset=_is_gw_offset_expansion,
            is_finished_or_checked=_is_finished_or_checked,
            silent_defaults=_silent_defaults,
            parquet=parquet,
            results=results,
            joins=joins,
            defaults=defaults,
            gw=gw,
            prints=prints,
            notify=notify,
            anchors=anchors,
        )
    notify.sort(key=lambda site: site.path)
    return FpltSourceScan(
        parquet_hits=tuple(parquet),
        results_hits=frozenset(results),
        join_counts=joins,
        silent_default_counts=defaults,
        gw_hits=frozenset(gw),
        print_calls=tuple(prints),
        notify_sites=tuple(notify),
        anchor_args=tuple(anchors),
        module_texts=tuple(texts),
    )
