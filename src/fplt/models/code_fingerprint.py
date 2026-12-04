"""Per-component code fingerprints for the component output cache (B6a).

A cached component fit is only stale when code that can change the fit
changes. Keying the cache on the repo ``code_sha`` invalidated every fit on any
commit (docs, workflows, an unrelated model). ``component_code_fingerprint``
instead hashes the source of the component's module plus every ``fplt``
module it imports at module level, transitively.

What is followed: ``import fplt.x`` / ``from fplt.x import y`` (and relative
imports) at module level, including inside module-level ``if`` / ``try``
blocks, except ``if TYPE_CHECKING:`` bodies. ``from pkg import mod`` follows
``pkg.mod`` when it is a module. What is not followed: imports inside function
bodies (lazy imports). A component whose fit behaviour depends on a lazily
imported ``fplt`` module must import it at module level so the fingerprint
sees it. Third-party code is covered by ``lockfile_hash`` in the cache key and
input data by ``build_id``.
"""

from __future__ import annotations

import ast
import hashlib
from collections.abc import Iterable, Iterator
from functools import cache
from pathlib import Path

import fplt
from fplt.models.spec import get_component, registered_components

_ROOT_PACKAGE = "fplt"


def _package_root() -> Path:
    """Directory that holds the ``fplt`` package sources."""
    return Path(fplt.__file__).resolve().parent


def module_source_path(module: str, *, root: Path | None = None) -> Path | None:
    """Return the source file for an ``fplt`` module, or ``None`` if absent.

    Args:
        module: Dotted module name starting with ``fplt``.
        root: Package directory override (tests); defaults to ``fplt``'s.

    Returns:
        ``<pkg>/__init__.py`` for a package, ``<mod>.py`` for a module, else
        ``None`` (e.g. a name imported from a module rather than a submodule).
    """
    parts = module.split(".")
    if parts[0] != _ROOT_PACKAGE:
        return None
    base = (root if root is not None else _package_root()).joinpath(*parts[1:])
    init = base / "__init__.py"
    if init.is_file():
        return init
    single = base.with_suffix(".py")
    if single.is_file():
        return single
    return None


def _is_type_checking(test: ast.expr) -> bool:
    if isinstance(test, ast.Name):
        return test.id == "TYPE_CHECKING"
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _module_level_imports(
    stmts: Iterable[ast.stmt],
) -> Iterator[ast.Import | ast.ImportFrom]:
    """Yield import statements executed at import time (not in functions)."""
    for stmt in stmts:
        if isinstance(stmt, ast.Import | ast.ImportFrom):
            yield stmt
        elif isinstance(stmt, ast.If):
            if not _is_type_checking(stmt.test):
                yield from _module_level_imports(stmt.body)
            yield from _module_level_imports(stmt.orelse)
        elif isinstance(stmt, ast.Try):
            yield from _module_level_imports(stmt.body)
            for handler in stmt.handlers:
                yield from _module_level_imports(handler.body)
            yield from _module_level_imports(stmt.orelse)
            yield from _module_level_imports(stmt.finalbody)


def _is_fplt(name: str) -> bool:
    return name == _ROOT_PACKAGE or name.startswith(_ROOT_PACKAGE + ".")


def direct_fplt_imports(
    module: str, source: str, *, is_package: bool, root: Path | None = None
) -> set[str]:
    """Return ``fplt`` modules that ``source`` imports at module level.

    Args:
        module: Dotted name of the module whose ``source`` this is.
        source: Python source text.
        is_package: ``source`` is a package ``__init__.py`` (affects
            relative-import resolution).
        root: Package directory override (tests).

    Returns:
        Dotted module names (only ones with a source file are followed later).
    """
    package = module if is_package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in _module_level_imports(ast.parse(source).body):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names if _is_fplt(alias.name))
            continue
        if node.level:
            parts = package.split(".")
            keep = len(parts) - node.level + 1
            target = ".".join([*parts[:keep], *([node.module] if node.module else [])])
        else:
            target = node.module or ""
        if not _is_fplt(target):
            continue
        found.add(target)
        for alias in node.names:
            sub = f"{target}.{alias.name}"
            if module_source_path(sub, root=root) is not None:
                found.add(sub)
    return found


def module_import_closure(module: str, *, root: Path | None = None) -> dict[str, Path]:
    """Return ``module`` plus its transitive module-level ``fplt`` imports.

    Args:
        module: Dotted ``fplt`` module name.
        root: Package directory override (tests).

    Returns:
        Module name to source path, for every module in the closure.

    Raises:
        ModuleNotFoundError: ``module`` itself has no source file.
    """
    if module_source_path(module, root=root) is None:
        raise ModuleNotFoundError(f"no fplt source for module {module!r}")
    seen: dict[str, Path] = {}
    stack = [module]
    while stack:
        name = stack.pop()
        if name in seen:
            continue
        path = module_source_path(name, root=root)
        if path is None:
            continue
        seen[name] = path
        stack.extend(
            direct_fplt_imports(
                name,
                path.read_text(encoding="utf-8"),
                is_package=path.name == "__init__.py",
                root=root,
            )
        )
    return seen


def code_fingerprint(modules: Iterable[str], *, root: Path | None = None) -> str:
    """Sha256 over the sources of the union of ``modules``' import closures.

    Args:
        modules: Dotted ``fplt`` module names.
        root: Package directory override (tests).

    Returns:
        64-character lowercase hex digest; independent of ``modules`` order.
    """
    closure: dict[str, Path] = {}
    for module in modules:
        closure.update(module_import_closure(module, root=root))
    digest = hashlib.sha256()
    for name in sorted(closure):
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(hashlib.sha256(closure[name].read_bytes()).digest())
    return digest.hexdigest()


@cache
def component_code_fingerprint(kind: str) -> str:
    """Code fingerprint of the registered component class for ``kind``.

    Cached per process: sources do not change while a run is executing.

    Args:
        kind: Registered component kind (``fplt.models.spec.get_component``).

    Returns:
        ``code_fingerprint`` of the class's defining module.

    Raises:
        KeyError: ``kind`` is not a registered component.
    """
    return code_fingerprint([get_component(kind).__module__])


def registered_components_fingerprint() -> str:
    """Digest of every registered component kind's code fingerprint.

    The GHA ``experiment.yml`` cache key (B6b): it changes when any
    component's code closure changes. Entries inside the cache are still
    addressed per component, so restoring an older set is safe; only the
    changed components miss.

    Returns:
        64-character lowercase hex digest over sorted ``kind=fingerprint``.
    """
    # Importing the layered predictor registers every component kind.
    import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]

    lines = [
        f"{kind}={component_code_fingerprint(kind)}" for kind in registered_components()
    ]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


__all__ = [
    "code_fingerprint",
    "component_code_fingerprint",
    "direct_fplt_imports",
    "module_import_closure",
    "module_source_path",
    "registered_components_fingerprint",
]
