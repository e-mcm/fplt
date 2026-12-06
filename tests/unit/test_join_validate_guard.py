"""Guard: polars joins declare their cardinality with ``validate=``.

A lookup join whose right side is not unique on the key fans rows out
silently (#62, #115, #379, #552, #565, #609). ``validate="m:1"`` (or
``"1:1"``, ``"1:m"``, ``"m:m"``) makes polars raise instead. Every join in
``src/fplt`` must pass it; ``join_validate_allowlist.txt`` holds the joins
that predate this guard and must only shrink.

Rule, applied with ``ast`` to every call ``<receiver>.join(...)``:

1. Skip receivers that are never polars frames: a str literal or f-string
   (``", ".join(xs)``) and the modules ``os.path``, ``posixpath``,
   ``ntpath``, ``path``, ``shlex`` and the type ``str`` (``str.join(sep,
   xs)``).
2. Skip calls that pass ``validate=``.
3. Skip cross joins (``how="cross"`` as a literal). They have no key, and
   polars accepts any ``validate`` value on them and ignores it.
4. Flag calls with any keyword only polars ``join`` takes (``on``,
   ``left_on``, ``right_on``, ``how``, ``suffix``, ``coalesce``,
   ``nulls_equal``, ``join_nulls``, ``maintain_order``, ``build_side``,
   ``allow_parallel``, ``force_parallel``) or a ``**kwargs`` splat (it may
   hide the join keys; spell ``validate=`` out).
5. Otherwise flag only calls with two or more positional arguments
   (``df.join(other, "key")``). ``str.join`` takes one positional and
   ``Thread.join`` takes none; a polars join with one positional and no
   ``on`` raises, so it cannot be working code.

Not covered: ``join_asof`` (nearest-key join; polars has no ``validate``
for it, and ``by`` groups are many-to-one by design), ``join_where``
(inequality join; no ``validate`` either), and ``Path.joinpath`` (a
different attribute name). Known misses: ``getattr(df, "join")(...)`` and a
non-literal ``how`` that is ``"cross"`` at runtime (flagged; allowlist it).
"""

from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src" / "fplt"
_ALLOWLIST = Path(__file__).with_name("join_validate_allowlist.txt")

_POLARS_ONLY_KWARGS = frozenset(
    {
        "on",
        "left_on",
        "right_on",
        "how",
        "suffix",
        "coalesce",
        "nulls_equal",
        "join_nulls",
        "maintain_order",
        "build_side",
        "allow_parallel",
        "force_parallel",
    }
)
_NOT_POLARS_RECEIVERS = frozenset(
    {"os.path", "posixpath", "ntpath", "path", "shlex", "str"}
)

Key = tuple[str, str]


def _is_cross(node: ast.Call) -> bool:
    return any(
        kw.arg == "how"
        and isinstance(kw.value, ast.Constant)
        and kw.value.value == "cross"
        for kw in node.keywords
    )


def _needs_validate(node: ast.Call) -> bool:
    """Whether ``node`` is a polars ``join`` without ``validate=``."""
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "join"):
        return False
    receiver = func.value
    if isinstance(receiver, ast.JoinedStr) or (
        isinstance(receiver, ast.Constant) and isinstance(receiver.value, str)
    ):
        return False
    if ast.unparse(receiver) in _NOT_POLARS_RECEIVERS:
        return False
    kwargs = {kw.arg for kw in node.keywords}
    if "validate" in kwargs or _is_cross(node):
        return False
    if kwargs & _POLARS_ONLY_KWARGS or None in kwargs:
        return True
    return len(node.args) >= 2


def _scan(source: str, rel: str) -> Counter[Key]:
    """Count unvalidated joins per ``(rel, enclosing qualname)``."""
    found: Counter[Key] = Counter()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        if isinstance(node, ast.Call) and _needs_validate(node):
            found[(rel, ".".join(scope) or "<module>")] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), ())
    return found


def _load_allowlist(text: str) -> dict[Key, int]:
    """Parse ``<path>::<qualname> <count>`` lines; ``#`` starts a comment."""
    allowed: dict[Key, int] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        entry, _, count = line.rpartition(" ")
        rel, sep, qualname = entry.strip().partition("::")
        if not sep or not count.isdigit() or int(count) < 1:
            raise ValueError(f"line {lineno}: expected '<path>::<qualname> <n>'")
        if (rel, qualname) in allowed:
            raise ValueError(f"line {lineno}: duplicate entry {entry.strip()}")
        allowed[(rel, qualname)] = int(count)
    return allowed


def _format(key: Key, count: int) -> str:
    return f"{key[0]}::{key[1]} {count}"


def _problems(found: Counter[Key], allowed: dict[Key, int]) -> list[str]:
    """Explain every mismatch between scanned joins and the allowlist."""
    problems: list[str] = []
    for key in sorted(found.keys() | allowed.keys()):
        have, limit = found.get(key, 0), allowed.get(key, 0)
        if have > limit:
            problems.append(
                f"{key[0]} {key[1]}: {have} join(s) without validate=, "
                f"{limit} allowed. Pass validate='m:1' (or '1:1', '1:m', 'm:m')."
            )
        elif have < limit:
            fix = f"lower it to '{_format(key, have)}'" if have else "remove it"
            problems.append(
                f"{key[0]} {key[1]}: allowlist says {limit}, code has {have}. "
                f"In {_ALLOWLIST.name}, {fix}."
            )
    return problems


def test_polars_joins_pass_validate() -> None:
    found: Counter[Key] = Counter()
    for path in sorted(_SRC.rglob("*.py")):
        rel = path.relative_to(_SRC).as_posix()
        found.update(_scan(path.read_text(encoding="utf-8"), rel))
    problems = _problems(found, _load_allowlist(_ALLOWLIST.read_text("utf-8")))
    assert not problems, "\n".join(problems)


def _needs(code: str) -> bool:
    node = ast.parse(code, mode="eval").body
    assert isinstance(node, ast.Call)
    return _needs_validate(node)


@pytest.mark.parametrize(
    "code",
    [
        'left.join(right, on="k", how="left")',
        'left.lazy().join(right.lazy(), on=["a", "b"])',
        'left.join(right, left_on="a", right_on="b")',
        'left.join(right, "k")',
        'left.join(right, "k", "left")',
        "left.join(right, **opts)",
        'pl.DataFrame.join(left, right, on="k")',
        "left.join(right, on='k', how=how)",
    ],
)
def test_rule_flags_polars_joins(code: str) -> None:
    assert _needs(code)


@pytest.mark.parametrize(
    "code",
    [
        '", ".join(names)',
        'f"{sep}".join(names)',
        "sep.join(names)",
        "sep.join(x for x in names)",
        "str.join(sep, names)",
        "os.path.join(root, name)",
        "posixpath.join(a, b, c)",
        "shlex.join(cmd)",
        "thread.join(timeout=5)",
        "proc.join()",
        "root.joinpath(a, b)",
        'left.join_asof(right, on="t", by="k")',
        'left.join_where(right, pl.col("a") < pl.col("b"))',
        'left.join(right, on="k", how="left", validate="m:1")',
        'left.join(right, how="cross")',
    ],
)
def test_rule_skips_non_polars_and_validated_joins(code: str) -> None:
    assert not _needs(code)


_SOURCE = """
import polars as pl

def top(a, b):
    return a.join(b, on="k").join(b, on="j", validate="m:1")

class Loader:
    def load(self, a, b):
        label = ", ".join(["x", "y"])
        def inner():
            return a.join(b, on="k")
        return a.join(b, on="k", how="left"), inner, label

FRAME = pl.DataFrame().join(pl.DataFrame(), on="k")
"""


def test_scan_keys_by_qualname_and_counts() -> None:
    assert _scan(_SOURCE, "m.py") == Counter(
        {
            ("m.py", "top"): 1,
            ("m.py", "Loader.load"): 1,
            ("m.py", "Loader.load.inner"): 1,
            ("m.py", "<module>"): 1,
        }
    )


def test_problems_accepts_matching_allowlist() -> None:
    found = _scan(_SOURCE, "m.py")
    assert _problems(found, dict(found)) == []


def test_problems_flags_new_join() -> None:
    (problem,) = _problems(Counter({("m.py", "f"): 1}), {})
    assert "m.py f: 1 join(s) without validate=, 0 allowed" in problem


def test_problems_flags_count_above_allowlist() -> None:
    (problem,) = _problems(Counter({("m.py", "f"): 3}), {("m.py", "f"): 2})
    assert "3 join(s) without validate=, 2 allowed" in problem


def test_problems_asks_to_lower_shrunk_entry() -> None:
    (problem,) = _problems(Counter({("m.py", "f"): 1}), {("m.py", "f"): 2})
    assert "lower it to 'm.py::f 1'" in problem


def test_problems_asks_to_remove_stale_entry() -> None:
    (problem,) = _problems(Counter(), {("m.py", "gone"): 1})
    assert "allowlist says 1, code has 0" in problem
    assert "remove it" in problem


def test_load_allowlist_parses_entries_and_comments() -> None:
    text = "# header\n\ndata/pit.py::PITView.table 2  # why\nui/app.py::<module> 1\n"
    assert _load_allowlist(text) == {
        ("data/pit.py", "PITView.table"): 2,
        ("ui/app.py", "<module>"): 1,
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("data/pit.py PITView.table 2", "expected"),
        ("data/pit.py::f", "expected"),
        ("data/pit.py::f 0", "expected"),
        ("a.py::f 1\na.py::f 2", "duplicate entry a.py::f"),
    ],
)
def test_load_allowlist_rejects_bad_lines(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load_allowlist(text)
