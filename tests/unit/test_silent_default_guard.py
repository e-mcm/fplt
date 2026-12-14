"""Guard: no silent default on an identity or target column (``meaning``).

A default on a club key, a position, a price or realised minutes hides a
failed join: the row keeps a plausible value and nothing raises. Examples:
``fill_null(0)`` on a club key, ``replace_strict(default=0.0)`` on a scoring
rate, missing minutes scored as played, position ``"MID"`` for an unknown
player. Code in ``src/fplt`` must raise a named error instead (AGENTS.md
"Fail loudly"). ``silent_default_allowlist.txt`` holds the defaults that
predate this guard, each with a reason, and must only shrink.

A name is *watched* when one of its ``_``-separated tokens is an identity
(``player``, ``element``, ``team``, ``club``, ``opponent``, ``fixture``,
``gw``, ``gameweek``, ``event``, ``position``, ``pos``) or a target
(``points``, ``pts``, ``minutes``, ``mins``, ``goals``, ``assists``,
``price``, ``cost``), or when it is exactly ``id``, ``code`` or ``value``.

Rule, applied with ``ast``. Each hit has a kind:

``fill_null``
    ``<expr>.fill_null(x)`` where ``x`` is not a bool literal and either
    ``<expr>`` references a watched column (``pl.col("minutes")``,
    ``frame["minutes"]``), or the filled expression is named as one further
    up the same method chain (``.alias("minutes")``) or by the keyword it is
    passed as (``with_columns(minutes=...)``).
``replace_strict``
    ``<expr>.replace_strict(..., default=x)`` under the same column test.
    ``default=None`` counts: the unknown key becomes a null, not an error.
``get``
    ``mapping.get(key, x)`` or ``mapping.get(key, default=x)`` where ``x``
    is not ``None`` or an empty container literal, and either ``key``
    contains a watched string (``row.get("minutes", 0)``) or the mapping is
    named for a watched value (``positions.get(player, "MID")``,
    ``team_code.get(side, side)``, ``element_to_player.get(el, el)``).
    Mapping names use a narrower token set (see ``_MAPPING_TOKENS``):
    ``fixtures_by_team.get(key, 0)`` is a count, not a missing identity.
``or``
    ``row.get("minutes") or 0`` and ``row["minutes"] or 0``: a watched
    string key with a constant after ``or``.
``helper``
    ``_as_int(row.get("GW"), 0)`` or ``_as_int(..., default=0)``: a coercion
    helper (``_as_int``, ``_to_float``, ``safe_int``, ...) given a default
    for a value read with a watched string.

Known misses: ``pl.coalesce(col, pl.lit(x))``, ``when(col.is_null())``,
``x if x is not None else 0``, ``dict.setdefault``, ``fill_nan``, a default
hidden inside a helper's own signature (``def _as_int(value, default=0)``
called without one), and a column name held in a variable.
"""

from __future__ import annotations

import ast
import re
from collections import Counter
from pathlib import Path

import pytest

from tests.source_scan import FpltSourceScan

_ALLOWLIST = Path(__file__).with_name("silent_default_allowlist.txt")

_IDENTITY_TOKENS = frozenset(
    {
        "player",
        "element",
        "team",
        "club",
        "opponent",
        "fixture",
        "gw",
        "gameweek",
        "event",
        "position",
        "pos",
    }
)
_TARGET_TOKENS = frozenset(
    {"points", "pts", "minutes", "mins", "goals", "assists", "price", "cost"}
)
_COLUMN_TOKENS = _IDENTITY_TOKENS | _TARGET_TOKENS
_EXACT_COLUMNS = frozenset({"id", "code", "value"})
# A mapping is named for what it returns: ``positions``, ``team_code``.
_MAPPING_TOKENS = _TARGET_TOKENS | frozenset(
    {"position", "positions", "pos", "prices", "costs", "code", "codes", "key", "keys"}
)
# ``a_to_b`` returns ``b``: ``element_to_player``.
_MAPS_TO = frozenset({"player", "team", "element", "fixture"})
_HELPER = re.compile(r"_?(as|to|safe|opt|coerce)_?(int|float|str)\w*")
_KINDS = frozenset({"fill_null", "replace_strict", "get", "or", "helper"})

Key = tuple[str, str, str]


def _tokens(name: str) -> list[str]:
    return [token for token in re.split(r"[^a-z0-9]+", name.lower()) if token]


def _watched_column(name: str) -> bool:
    return name in _EXACT_COLUMNS or not _COLUMN_TOKENS.isdisjoint(_tokens(name))


def _watched_mapping(name: str) -> bool:
    tokens = _tokens(name)
    if not _MAPPING_TOKENS.isdisjoint(tokens):
        return True
    return "to" in tokens[:-1] and tokens[-1] in _MAPS_TO


def _strings(node: ast.AST) -> list[str]:
    return [
        sub.value
        for sub in ast.walk(node)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
    ]


def _has_watched_string(node: ast.AST) -> bool:
    return any(_watched_column(text) for text in _strings(node))


def _column_refs(node: ast.AST) -> list[str]:
    """Strings in ``col(...)`` arguments and ``[...]`` subscripts under ``node``."""
    refs: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Subscript):
            refs.extend(_strings(sub.slice))
        elif isinstance(sub, ast.Call):
            func = sub.func
            name = func.attr if isinstance(func, ast.Attribute) else None
            if isinstance(func, ast.Name):
                name = func.id
            if name == "col":
                for arg in sub.args:
                    refs.extend(_strings(arg))
    return refs


def _keyword(node: ast.Call, name: str) -> ast.expr | None:
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def _fill_kind(node: ast.AST) -> str | None:
    """``fill_null`` / ``replace_strict`` when ``node`` sets a default."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
        return None
    attr = node.func.attr
    if attr == "fill_null":
        value = node.args[0] if node.args else _keyword(node, "value")
        is_bool = isinstance(value, ast.Constant) and isinstance(value.value, bool)
        return None if is_bool else "fill_null"
    if attr == "replace_strict" and _keyword(node, "default") is not None:
        return "replace_strict"
    return None


def _named_fills(node: ast.AST) -> list[ast.Call]:
    """Fill calls on the method chain of a watched ``alias`` or keyword."""
    exprs: list[ast.expr] = []
    if isinstance(node, ast.Call):
        func = node.func
        if (
            isinstance(func, ast.Attribute)
            and func.attr == "alias"
            and node.args
            and _has_watched_string(node.args[0])
        ):
            exprs.append(func.value)
        exprs.extend(
            kw.value for kw in node.keywords if kw.arg and _watched_column(kw.arg)
        )
    fills: list[ast.Call] = []
    for expr in exprs:
        link: ast.AST = expr
        while isinstance(link, ast.Call) and isinstance(link.func, ast.Attribute):
            if _fill_kind(link) is not None:
                fills.append(link)
            link = link.func.value
    return fills


def _is_empty_default(node: ast.expr) -> bool:
    """``None`` and empty container literals are not a made-up value."""
    if isinstance(node, ast.Constant):
        return node.value is None
    if isinstance(node, ast.Dict):
        return not node.keys
    if isinstance(node, ast.List | ast.Tuple | ast.Set):
        return not node.elts
    return False


def _get_default(node: ast.Call) -> ast.expr | None:
    """The default of a ``mapping.get(key, default)`` call, if it passes one."""
    func = node.func
    if not (isinstance(func, ast.Attribute) and func.attr == "get" and node.args):
        return None
    if len(node.args) == 2:
        return node.args[1]
    return _keyword(node, "default")


def _is_get_default(node: ast.Call) -> bool:
    default = _get_default(node)
    if default is None or _is_empty_default(default):
        return False
    if _has_watched_string(node.args[0]):
        return True
    assert isinstance(node.func, ast.Attribute)
    mapping = node.func.value
    if isinstance(mapping, ast.Name):
        return _watched_mapping(mapping.id)
    return isinstance(mapping, ast.Attribute) and _watched_mapping(mapping.attr)


def _is_or_default(node: ast.AST) -> bool:
    if not (isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)):
        return False
    last = node.values[-1]
    if isinstance(last, ast.UnaryOp):
        last = last.operand
    if not isinstance(last, ast.Constant) or last.value is None:
        return False
    for value in node.values[:-1]:
        if isinstance(value, ast.Subscript) and _has_watched_string(value.slice):
            return True
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr == "get"
            and value.args
            and _has_watched_string(value.args[0])
        ):
            return True
    return False


def _is_helper_default(node: ast.Call) -> bool:
    func = node.func
    name = func.attr if isinstance(func, ast.Attribute) else None
    if isinstance(func, ast.Name):
        name = func.id
    if name is None or not _HELPER.fullmatch(name) or not node.args:
        return False
    default = _keyword(node, "default")
    if default is None and len(node.args) >= 2:
        second = node.args[1]
        if isinstance(second, ast.UnaryOp):
            second = second.operand
        if isinstance(second, ast.Constant) and not isinstance(second.value, str):
            default = second
    return default is not None and _has_watched_string(node.args[0])


def _silent_defaults(node: ast.AST) -> list[tuple[ast.AST, str]]:
    """Return ``(flagged node, kind)`` for the defaults ``node`` introduces.

    A fill reached through a watched ``alias`` is reported from the
    ``alias`` call, so the same fill can come back from two nodes. The
    caller dedupes on the flagged node's identity.
    """
    hits: list[tuple[ast.AST, str]] = []
    if _is_or_default(node):
        hits.append((node, "or"))
    if not isinstance(node, ast.Call):
        return hits
    kind = _fill_kind(node)
    if kind is not None:
        assert isinstance(node.func, ast.Attribute)
        if any(_watched_column(ref) for ref in _column_refs(node.func.value)):
            hits.append((node, kind))
    for fill in _named_fills(node):
        named_kind = _fill_kind(fill)
        assert named_kind is not None
        hits.append((fill, named_kind))
    if _is_get_default(node):
        hits.append((node, "get"))
    if _is_helper_default(node):
        hits.append((node, "helper"))
    return hits


def _scan(source: str, rel: str) -> Counter[Key]:
    """Count silent defaults per ``(rel, enclosing qualname, kind)``."""
    found: Counter[Key] = Counter()
    seen: set[int] = set()

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            scope = (*scope, node.name)
        for flagged, kind in _silent_defaults(node):
            if id(flagged) not in seen:
                seen.add(id(flagged))
                found[(rel, ".".join(scope) or "<module>", kind)] += 1
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(ast.parse(source), ())
    return found


def _load_allowlist(text: str) -> dict[Key, int]:
    """Parse ``<path>::<qualname> <kind> <count>  # <reason>`` lines.

    A line starting with ``#`` is a comment. Every entry needs a reason.
    """
    allowed: dict[Key, int] = {}
    for lineno, raw in enumerate(text.splitlines(), start=1):
        body, _, reason = raw.partition("#")
        if not body.strip():
            continue
        parts = body.split()
        rel, sep, qualname = parts[0].partition("::")
        if len(parts) != 3 or not sep or parts[1] not in _KINDS:
            raise ValueError(
                f"line {lineno}: expected '<path>::<qualname> <kind> <n>  # <reason>'"
            )
        if not parts[2].isdigit() or int(parts[2]) < 1:
            raise ValueError(f"line {lineno}: count must be a positive integer")
        if not reason.strip():
            raise ValueError(f"line {lineno}: entry needs a '# <reason>'")
        key = (rel, qualname, parts[1])
        if key in allowed:
            raise ValueError(f"line {lineno}: duplicate entry {parts[0]} {parts[1]}")
        allowed[key] = int(parts[2])
    return allowed


def _format(key: Key, count: int) -> str:
    return f"{key[0]}::{key[1]} {key[2]} {count}"


def _problems(found: Counter[Key], allowed: dict[Key, int]) -> list[str]:
    """Explain every mismatch between scanned defaults and the allowlist."""
    problems: list[str] = []
    for key in sorted(found.keys() | allowed.keys()):
        have, limit = found.get(key, 0), allowed.get(key, 0)
        if have > limit:
            problems.append(
                f"{key[0]} {key[1]}: {have} silent {key[2]} default(s) on an "
                f"identity or target column, {limit} allowed. Raise a named "
                "error that says which table / season / GW / player is missing."
            )
        elif have < limit:
            fix = f"lower it to '{_format(key, have)}'" if have else "remove it"
            problems.append(
                f"{key[0]} {key[1]} {key[2]}: allowlist says {limit}, code has "
                f"{have}. In {_ALLOWLIST.name}, {fix}."
            )
    return problems


def test_no_silent_default_on_identity_or_target(
    fplt_source_scan: FpltSourceScan,
) -> None:
    found: Counter[Key] = Counter(fplt_source_scan.silent_default_counts)
    problems = _problems(found, _load_allowlist(_ALLOWLIST.read_text("utf-8")))
    assert not problems, "\n".join(problems)


def _kinds(code: str) -> list[str]:
    return sorted(key[2] for key in _scan(code, "m.py").elements())


@pytest.mark.parametrize(
    ("code", "kinds"),
    [
        ('pl.col("team_key").fill_null(0)', ["fill_null"]),
        ('pl.col("position").fill_null("MID")', ["fill_null"]),
        ('frame["actual_minutes"].fill_null(0)', ["fill_null"]),
        ('(pl.col("price") / 10).fill_null(value=5.0)', ["fill_null"]),
        ('col("total_points").cast(pl.Int64).fill_null(0)', ["fill_null"]),
        ('pl.col("raw").fill_null(0).alias("minutes")', ["fill_null"]),
        ('pl.col("raw").fill_null(0).cast(pl.Int64).alias("gw")', ["fill_null"]),
        ('df.with_columns(price=pl.col("raw").fill_null(50))', ["fill_null"]),
        ('pl.col("minutes").fill_null(0).alias("minutes")', ["fill_null"]),
        ('pl.col("price").fill_null(strategy="forward")', ["fill_null"]),
        (
            'pl.col("player_key").replace_strict(rates, default=0.0)',
            ["replace_strict"],
        ),
        ('pl.col("position").replace_strict(m, default=None)', ["replace_strict"]),
        (
            'pl.col("k").replace_strict(m, default=0).alias("price")',
            ["replace_strict"],
        ),
        ('stats.get("minutes", 0)', ["get"]),
        ('row.get("now_cost", default=50)', ["get"]),
        ('event.get("id", -1)', ["get"]),
        ('positions.get(player, "MID")', ["get"]),
        ('self._position.get(player, "UNK")', ["get"]),
        ("team_code.get(side, side)", ["get"]),
        ("element_to_player.get(element_id, element_id)", ["get"]),
        ("prices.get(key, 50)", ["get"]),
        ('row.get("minutes") or 0', ["or"]),
        ('row["position"] or "MID"', ["or"]),
        ('row.get("team_id") or -1', ["or"]),
        ('row.get("goals", 0) or 0', ["get", "or"]),
        ('_as_int(row.get("GW"), 0)', ["helper"]),
        ('_as_int(row.get("fixture"), -1)', ["helper"]),
        ('_as_float(row["value"], default=0.0)', ["helper"]),
        ('utils.safe_int(row.get("minutes"), default=0)', ["helper"]),
    ],
)
def test_rule_flags_silent_defaults(code: str, kinds: list[str]) -> None:
    assert _kinds(code) == kinds


@pytest.mark.parametrize(
    "code",
    [
        'pl.col("xpts").fill_null(0.0)',
        '(pl.col("team_key") == pl.col("team_h_key")).fill_null(False)',
        'pl.col("checked").fill_null(False).alias("actual_pts")',
        'frame.join(other, on="player_key", validate="m:1")["xpts"].fill_null(0.0)',
        'pl.when(pl.col("raw").fill_null(0) > 1).then(1).alias("minutes")',
        'pl.col("position").replace_strict(order)',
        'pl.col("web_name").replace_strict(names, default="?")',
        'stats.get("minutes")',
        'stats.get("minutes", None)',
        'by_fixture.get("fixture_id", {})',
        "self.by_team.get(key, [])",
        "mins_by.get(fid, ())",
        'element.get("web_name", "")',
        "fixtures_by_team.get((gw, team), 0)",
        "club_counts.get(team, 0)",
        "team_xpts.get((gw, team), 0.0)",
        "get(key, 0)",
        'row.get("web_name") or "?"',
        'row.get("minutes") or other',
        'row.get("minutes") or None',
        'row["minutes"] and 0',
        '_as_int(row.get("GW"))',
        '_as_str(row.get("player_id"), "player_id")',
        '_as_int(row.get("shots"), 0)',
        'parse(row.get("GW"), 0)',
        "_as_int()",
    ],
)
def test_rule_skips_other_defaults(code: str) -> None:
    assert _kinds(code) == []


_SOURCE = """
import polars as pl

def top(frame, row):
    mins = row.get("minutes") or 0
    return frame.with_columns(pl.col("team_key").fill_null(0)), mins

class Loader:
    def load(self, frame, positions):
        def inner(key):
            return positions.get(key, "MID")
        filled = frame.with_columns(
            pl.col("price").fill_null(50),
            pl.col("raw").fill_null(0).alias("minutes"),
        )
        return filled, inner

ORDER = pl.col("position").replace_strict({"GK": 0}, default=9)
"""


def test_scan_keys_by_qualname_kind_and_counts() -> None:
    assert _scan(_SOURCE, "m.py") == Counter(
        {
            ("m.py", "top", "or"): 1,
            ("m.py", "top", "fill_null"): 1,
            ("m.py", "Loader.load", "fill_null"): 2,
            ("m.py", "Loader.load.inner", "get"): 1,
            ("m.py", "<module>", "replace_strict"): 1,
        }
    )


def test_problems_accepts_matching_allowlist() -> None:
    found = _scan(_SOURCE, "m.py")
    assert _problems(found, dict(found)) == []


def test_problems_flags_new_default() -> None:
    (problem,) = _problems(Counter({("m.py", "f", "get"): 1}), {})
    assert "m.py f: 1 silent get default(s)" in problem
    assert "0 allowed" in problem


def test_problems_flags_count_above_allowlist() -> None:
    key = ("m.py", "f", "fill_null")
    (problem,) = _problems(Counter({key: 3}), {key: 2})
    assert "3 silent fill_null default(s)" in problem
    assert "2 allowed" in problem


def test_problems_asks_to_lower_shrunk_entry() -> None:
    key = ("m.py", "f", "or")
    (problem,) = _problems(Counter({key: 1}), {key: 2})
    assert "lower it to 'm.py::f or 1'" in problem


def test_problems_asks_to_remove_stale_entry() -> None:
    (problem,) = _problems(Counter(), {("m.py", "gone", "helper"): 1})
    assert "allowlist says 1, code has 0" in problem
    assert "remove it" in problem


def test_load_allowlist_parses_entries_and_comments() -> None:
    text = (
        "# header\n\n"
        "data/pit.py::PITView.table fill_null 2  # why\n"
        "ui/app.py::<module> get 1 # display only\n"
    )
    assert _load_allowlist(text) == {
        ("data/pit.py", "PITView.table", "fill_null"): 2,
        ("ui/app.py", "<module>", "get"): 1,
    }


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("data/pit.py f get 2  # why", "expected"),
        ("data/pit.py::f 2  # why", "expected"),
        ("data/pit.py::f coalesce 1  # why", "expected"),
        ("data/pit.py::f get 0  # why", "count must be"),
        ("data/pit.py::f get x  # why", "count must be"),
        ("data/pit.py::f get 1", "needs a '# <reason>'"),
        ("data/pit.py::f get 1  #  ", "needs a '# <reason>'"),
        ("a.py::f get 1  # why\na.py::f get 2  # why", "duplicate entry a.py::f get"),
    ],
)
def test_load_allowlist_rejects_bad_lines(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _load_allowlist(text)
