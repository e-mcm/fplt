"""Guard: gameweek results count as final only once ``data_checked``.

AGENTS.md §6: results are final only after ``events[].data_checked``.
``scripts/snapshot.py`` captures ``event/{gw}/live`` (the only source of
current-season ``player_fixture_stats``) only for checked GWs, so code that
treats ``finished | data_checked`` as "results are in" breaks for the hours a
GW is finished but unchecked. The history guard did exactly that and blocked
every ops tick in that window. New code must filter on ``data_checked``; the
allowlist holds the uses that read no results.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"

# (path relative to src/fplt, enclosing function) -> why it is safe.
_ALLOWED = {
    ("store/fingerprint.py", "last_completed_gw"): (
        "fit-fingerprint key: a finished GW only triggers a refit, reads no stats"
    ),
}


def _mentions(node: ast.AST, column: str) -> bool:
    return any(
        isinstance(sub, ast.Constant) and sub.value == column for sub in ast.walk(node)
    )


def _is_finished_or_checked(node: ast.AST) -> bool:
    """``a | b`` / ``a or b`` mixing the ``finished`` and ``data_checked`` columns."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        sides = [node.left, node.right]
    elif isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or):
        sides = node.values
    else:
        return False
    finished = any(_mentions(side, "finished") for side in sides)
    checked = any(_mentions(side, "data_checked") for side in sides)
    return finished and checked


def _violations(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(_SRC).as_posix()
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, func: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            func = node.name
        if _is_finished_or_checked(node):
            found.append((rel, func))
            return
        for child in ast.iter_child_nodes(node):
            visit(child, func)

    visit(tree, "<module>")
    return found


def test_results_final_filters_use_data_checked() -> None:
    found = {hit for path in sorted(_SRC.rglob("*.py")) for hit in _violations(path)}
    unexpected = sorted(found - set(_ALLOWED))
    assert not unexpected, (
        "a GW's results are final only once data_checked; filter on "
        f"data_checked, not finished | data_checked: {unexpected}"
    )
    stale = sorted(set(_ALLOWED) - found)
    assert not stale, f"allowlist entries no longer match code: {stale}"


def _expr(code: str) -> ast.AST:
    return ast.parse(code, mode="eval").body


def test_guard_flags_finished_or_checked() -> None:
    assert _is_finished_or_checked(_expr('pl.col("finished") | pl.col("data_checked")'))
    assert _is_finished_or_checked(
        _expr('(pl.col("season") == s) & pl.col("finished") | pl.col("data_checked")')
    )
    assert _is_finished_or_checked(_expr('row["finished"] or row["data_checked"]'))
    assert not _is_finished_or_checked(_expr('pl.col("data_checked")'))
    assert not _is_finished_or_checked(
        _expr('pl.col("finished") | pl.col("postponed")')
    )
    assert not _is_finished_or_checked(_expr('pl.col("finished") & ok'))
