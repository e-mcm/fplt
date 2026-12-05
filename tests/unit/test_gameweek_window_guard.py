"""Guard: GW windows are expanded through ``fplt.data.pit`` helpers only.

Blank gameweeks (2022-23 GW7: every fixture postponed) have no staged
``gameweeks`` row, so ``PITData.view`` raises ``KeyError`` for them. Every
crash so far came from a fresh ``range(from_gw, to_gw + 1)`` expansion that
skipped the filter. New code must call ``PITData.window`` /
``gameweek_window`` / ``staged_as_ofs`` instead; the allowlist below holds the
few expansions that never read a deadline.
"""

from __future__ import annotations

import ast
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"

# (path relative to src/fplt, enclosing function) -> why it is safe.
_ALLOWED = {
    ("data/pit.py", "gameweek_window"): "the helper itself",
    ("backtest/component_experiment.py", "as_ofs"): (
        "nominal ParsedWindow keys; callers filter via staged_as_ofs"
    ),
    ("backtest/promote_eval.py", "_confirm_protocol"): "window overlap check",
    ("backtest/exp_decide.py", "_window_gws"): "window overlap set",
    ("backtest/inert.py", "sample_gws"): (
        "ints fed to produce_ledger, which filters through PITData.window"
    ),
    ("automation/post_gw_inputs.py", "fetch_gw_context"): (
        "entry picks per GW from the FPL API; a blank GW's 404 is skipped"
    ),
    ("automation/post_gw_lines.py", "line_decision_history"): (
        "reads write-once plan pointers; a missing GW returns None"
    ),
    ("optimise/chip_scheduler.py", "_apply_force_play_packing"): (
        "chip-window target GWs from fixtures; no deadline lookup"
    ),
    ("optimise/chip_scheduler.py", "windows_from_opportunities"): (
        "chip-window target GWs from fixtures; no deadline lookup"
    ),
    ("store/points_pmf.py", "run_points_pmf_memory_bench"): (
        "synthetic keys for a memory benchmark; no store"
    ),
}


def _is_gw_range(node: ast.Call) -> bool:
    """``range(...)`` whose bounds mention a GW (``to_gw``, ``key.gw`` ...)."""
    if not (isinstance(node.func, ast.Name) and node.func.id == "range"):
        return False
    return any("gw" in ast.unparse(arg) for arg in node.args)


def _violations(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(_SRC).as_posix()
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, func: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            func = node.name
        if isinstance(node, ast.Call) and _is_gw_range(node):
            found.append((rel, func))
        for child in ast.iter_child_nodes(node):
            visit(child, func)

    visit(tree, "<module>")
    return found


def test_gw_range_expansions_go_through_pit_helpers() -> None:
    found = {hit for path in sorted(_SRC.rglob("*.py")) for hit in _violations(path)}
    unexpected = sorted(found - set(_ALLOWED))
    assert not unexpected, (
        "expand GW windows with PITData.window / gameweek_window / "
        f"staged_as_ofs (blank gameweeks have no deadline): {unexpected}"
    )
    stale = sorted(set(_ALLOWED) - found)
    assert not stale, f"allowlist entries no longer match code: {stale}"


def _call(code: str) -> ast.Call:
    node = ast.parse(code, mode="eval").body
    assert isinstance(node, ast.Call)
    return node


def test_guard_flags_a_raw_expansion() -> None:
    assert _is_gw_range(_call("range(from_gw, to_gw + 1)"))
    assert _is_gw_range(_call("range(1, key.gw + 1)"))
    assert not _is_gw_range(_call("range(1, cap + 1)"))
    assert not _is_gw_range(_call("len(to_gw)"))
