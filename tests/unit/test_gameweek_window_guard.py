"""Guard: GW windows are expanded through ``fplt.data.pit`` helpers only.

Blank gameweeks (2022-23 GW7: every fixture postponed) have no staged
``gameweeks`` row, so ``PITData.view`` raises ``KeyError`` for them. Every
crash so far came from a fresh ``range(from_gw, to_gw + 1)`` expansion that
skipped the filter. New code must call ``PITData.window`` /
``gameweek_window`` / ``staged_as_ofs`` instead; the allowlist below holds the
few expansions that never read a deadline.

Forecast and plan horizons are calendar *targets*, not deadlines: they come
from ``horizon_gameweeks`` (H=3 at GW3 is ``[3, 4, 5]`` even when GW4 is
blank). ``run_plan`` once expanded that by hand as
``[gameweek + offset for offset in range(horizon)]`` and then treated the
blank GW4 as missing predictions, so the guard also flags the offset style
(a loop over ``range(...)`` that adds its variable to a GW named ``gw`` or
``gameweek``).
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

_SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"

# (path relative to src/fplt, enclosing function) -> why it is safe.
_ALLOWED = {
    ("data/pit.py", "gameweek_window"): "the helper itself",
    ("data/pit.py", "horizon_gameweeks"): "the horizon-target helper itself",
    ("backtest/component_experiment.py", "as_ofs"): (
        "nominal ParsedWindow keys; callers filter via staged_as_ofs"
    ),
    ("backtest/eval_spec.py", "_confirm_protocol"): "window overlap check",
    ("backtest/exp_decide.py", "_window_gws"): "window overlap set",
    ("backtest/inert.py", "sample_gws"): (
        "ints fed to produce_ledger, which filters through PITData.window"
    ),
    ("automation/post_gw_inputs.py", "fetch_gw_context"): (
        "entry picks per GW from the FPL API; a blank GW's 404 is skipped"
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


# Offset base: ``gw`` anywhere (``as_of.gw``) or the word ``gameweek``; not
# ``gameweeks``, which names a list.
_GW = re.compile(r"gw|\bgameweek\b")


def _is_range(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "range"
    )


def _is_gw_range(node: ast.Call) -> bool:
    """``range(...)`` whose bounds mention a GW (``to_gw``, ``key.gw`` ...)."""
    if not _is_range(node):
        return False
    return any("gw" in ast.unparse(arg) for arg in node.args)


def _adds_gw_offset(nodes: list[ast.AST], offsets: set[str]) -> bool:
    """Whether ``nodes`` contain ``<gw expr> + <offset>`` for a loop variable."""
    for root in nodes:
        for node in ast.walk(root):
            if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)):
                continue
            for var, other in ((node.left, node.right), (node.right, node.left)):
                if (
                    isinstance(var, ast.Name)
                    and var.id in offsets
                    and _GW.search(ast.unparse(other))
                ):
                    return True
    return False


def _is_gw_offset_expansion(node: ast.AST) -> bool:
    """A comprehension / ``for`` over ``range(...)`` adding its variable to a GW.

    Catches ``[gameweek + offset for offset in range(horizon)]`` and
    ``for offset in range(steps): gw = as_of.gw + offset``.
    """
    if isinstance(node, ast.ListComp | ast.SetComp | ast.GeneratorExp):
        body: list[ast.AST] = [node.elt]
    elif isinstance(node, ast.DictComp):
        body = [node.key, node.value]
    elif isinstance(node, ast.For) and _is_range(node.iter):
        offsets = {n.id for n in ast.walk(node.target) if isinstance(n, ast.Name)}
        return _adds_gw_offset(list(node.body), offsets)
    else:
        return False
    for generator in node.generators:
        if not _is_range(generator.iter):
            continue
        offsets = {n.id for n in ast.walk(generator.target) if isinstance(n, ast.Name)}
        if _adds_gw_offset([*body, *generator.ifs], offsets):
            return True
    return False


def _violations(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(_SRC).as_posix()
    found: list[tuple[str, str]] = []

    def visit(node: ast.AST, func: str) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            func = node.name
        if (isinstance(node, ast.Call) and _is_gw_range(node)) or (
            _is_gw_offset_expansion(node)
        ):
            found.append((rel, func))
        for child in ast.iter_child_nodes(node):
            visit(child, func)

    visit(tree, "<module>")
    return found


def test_gw_range_expansions_go_through_pit_helpers() -> None:
    found = {hit for path in sorted(_SRC.rglob("*.py")) for hit in _violations(path)}
    unexpected = sorted(found - set(_ALLOWED))
    assert not unexpected, (
        "expand deadlines with PITData.window / gameweek_window / "
        "staged_as_ofs (blank gameweeks have no deadline) and forecast / plan "
        f"targets with horizon_gameweeks: {unexpected}"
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


def _flags(code: str) -> bool:
    return any(_is_gw_offset_expansion(node) for node in ast.walk(ast.parse(code)))


def test_guard_flags_an_offset_expansion() -> None:
    """Regression: ``run_plan``'s hand-built horizon slipped past the guard."""
    flagged = [
        "w = [gameweek + offset for offset in range(horizon) if gameweek + o <= 38]",
        "w = [GWKey(s, as_of.gw + i) for i in range(n_gws)]",
        "w = {offset + key.gw for offset in range(3)}",
        "w = sum(1 for offset in range(h) if gameweek + offset <= 38)",
        "w = {gw + k: k for k in range(h)}",
        "for offset in range(steps):\n    gw = as_of.gw + offset",
    ]
    for code in flagged:
        assert _flags(code), code
    clean = [
        "w = [step + offset for offset in range(horizon)]",
        "w = [gameweek + offset for offset in offsets]",
        "w = [gameweek for offset in range(horizon)]",
        "for offset in range(steps):\n    total = total + offset",
        "for gw in gws:\n    x = gw + 1",
        "w = f(gameweek)",
    ]
    for code in clean:
        assert not _flags(code), code
