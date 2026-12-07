"""Kind guard: the loop's sameness checks ignore data_sources (bug kind meaning).

Owner decision 2026-12-07: keep-mint dedup, no-op and inert arms, duplicate
proposals and eval-to-proposal matching compare ``behaviour_hash`` /
``behaviour_pipeline_hash``, never ``spec_hash``, ``pipeline_hash`` or
``model_id``. Each remaining exact-identity reference in the loop modules is
listed below with the reason it must stay exact. The allowlist only shrinks.
"""

from __future__ import annotations

import ast
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SCANNED = [
    *sorted((_REPO / "src/fplt/loop").rglob("*.py")),
    _REPO / "src/fplt/models/spec_patch.py",
]
_EXACT_NAMES = frozenset({"spec_hash", "pipeline_hash"})
_EXACT_ATTRS = frozenset({"spec_hash", "pipeline_hash", "model_id"})

# (module, function) -> why the reference stays exact.
_ALLOWED: dict[tuple[str, str], str] = {
    ("loop/context.py", "format_context_md"): "displays the run identity",
    ("loop/context.py", "_pipeline_section"): "records the run identity",
    ("loop/ideas.py", "resolve_proposal_hashes"): (
        "stored register pipeline_hashes (follow-up: owner call on the field)"
    ),
    ("loop/keep_mint.py", "proposal_arm_patch"): (
        "mint fidelity: the minted spec carries the arm's exact model_id"
    ),
    ("loop/post_gw_drivers.py", "residual_panel"): "model_id is a data key",
    ("loop/post_gw_drivers.py", "error_attribution_driver"): "model_id is a data key",
    ("loop/proposal_submit.py", "resolve_proposal_arms"): "arm run identity",
    ("loop/proposal_submit.py", "submit_proposal"): "submission manifest identity",
    ("models/spec_patch.py", "mint_patched_arm"): (
        "mint fidelity: the written file must hash exactly like the arm"
    ),
}


def _exact_references(
    path: Path, root: Path = _REPO / "src/fplt"
) -> set[tuple[str, str]]:
    """Return ``(module, function)`` for each exact-identity reference."""
    module = path.relative_to(root).as_posix()
    found: set[tuple[str, str]] = set()

    def walk(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = function
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                name = child.name
            if (
                isinstance(child, ast.Name)
                and child.id in _EXACT_NAMES
                and isinstance(child.ctx, ast.Load)
            ) or (isinstance(child, ast.Attribute) and child.attr in _EXACT_ATTRS):
                found.add((module, name))
            walk(child, name)

    walk(ast.parse(path.read_text(encoding="utf-8")), "<module>")
    return found


def test_loop_identity_checks_use_the_behaviour_hash() -> None:
    found = set().union(*(_exact_references(path) for path in _SCANNED))
    assert sorted(found - set(_ALLOWED)) == []
    assert sorted(set(_ALLOWED) - found) == [], "drop stale allowlist entries"


def test_guard_sees_names_and_attributes(tmp_path: Path) -> None:
    """The scanner flags calls and attribute reads, but not the helper."""
    loop = tmp_path / "src/fplt/loop"
    loop.mkdir(parents=True)
    source = loop / "demo.py"
    source.write_text(
        "def same(a, b):\n"
        "    return spec_hash(a) == spec_hash(b)\n"
        "def ids(a, b):\n"
        "    return a.model_id == b.model_id\n"
        "def fine(a, b):\n"
        "    return behaviour_hash(a) == behaviour_hash(b)\n",
        encoding="utf-8",
    )
    assert _exact_references(source, tmp_path / "src/fplt") == {
        ("loop/demo.py", "same"),
        ("loop/demo.py", "ids"),
    }
