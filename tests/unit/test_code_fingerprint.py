"""Per-component code fingerprints for the component cache (B6a)."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from pathlib import Path

import pytest

import fplt.models.code_fingerprint as fp_module
import fplt.models.spec as spec_module
from fplt.models.code_fingerprint import (
    code_fingerprint,
    component_code_fingerprint,
    direct_fplt_imports,
    external_code_fingerprint,
    model_code_fingerprint,
    module_import_closure,
    module_source_path,
    registered_components_fingerprint,
    spec_code_fingerprint,
)
from fplt.models.spec import ModelSpec


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def fake_pkg(tmp_path: Path) -> Path:
    """A tiny ``fplt`` tree exercising every import form the walker handles."""
    root = tmp_path / "fplt"
    _write(root, "__init__.py", "")
    _write(
        root,
        "comp/__init__.py",
        "from . import helper\n",
    )
    _write(
        root,
        "comp/model.py",
        "from __future__ import annotations\n"
        "import json\n"
        "from typing import TYPE_CHECKING\n"
        "import fplt.util\n"
        "from fplt.comp import helper\n"
        "from .sibling import thing\n"
        "from ..shared import value\n"
        "try:\n"
        "    from fplt.optional import x\n"
        "except ImportError:\n"
        "    from fplt.fallback import y\n"
        "else:\n"
        "    pass\n"
        "finally:\n"
        "    pass\n"
        "if TYPE_CHECKING:\n"
        "    from fplt.typing_only import Z\n"
        "else:\n"
        "    from fplt.runtime_branch import W\n"
        "if True:\n"
        "    from fplt.conditional import V\n"
        "def fit():\n"
        "    from fplt.lazy import L\n"
        "    return L\n",
    )
    for name in (
        "util.py",
        "comp/helper.py",
        "comp/sibling.py",
        "shared.py",
        "optional.py",
        "fallback.py",
        "typing_only.py",
        "runtime_branch.py",
        "conditional.py",
        "lazy.py",
    ):
        _write(root, name, f"# {name}\n")
    return root


def test_closure_follows_module_level_imports_only(fake_pkg: Path) -> None:
    closure = module_import_closure("fplt.comp.model", root=fake_pkg)
    assert set(closure) == {
        "fplt.comp.model",
        "fplt.util",
        "fplt.comp",
        "fplt.comp.helper",
        "fplt.comp.sibling",
        "fplt.shared",
        "fplt.optional",
        "fplt.fallback",
        "fplt.runtime_branch",
        "fplt.conditional",
    }
    assert closure["fplt.comp"] == fake_pkg / "comp" / "__init__.py"


def test_fingerprint_tracks_closure_sources_not_lazy_imports(fake_pkg: Path) -> None:
    before = code_fingerprint(["fplt.comp.model"], root=fake_pkg)
    assert len(before) == 64
    (fake_pkg / "lazy.py").write_text("# edited\n", encoding="utf-8")
    (fake_pkg / "typing_only.py").write_text("# edited\n", encoding="utf-8")
    assert code_fingerprint(["fplt.comp.model"], root=fake_pkg) == before
    (fake_pkg / "shared.py").write_text("value = 2\n", encoding="utf-8")
    assert code_fingerprint(["fplt.comp.model"], root=fake_pkg) != before


def test_fingerprint_is_order_independent(fake_pkg: Path) -> None:
    a = code_fingerprint(["fplt.util", "fplt.shared"], root=fake_pkg)
    b = code_fingerprint(["fplt.shared", "fplt.util"], root=fake_pkg)
    assert a == b


def test_package_init_relative_import_resolves_inside_package(fake_pkg: Path) -> None:
    found = direct_fplt_imports(
        "fplt.comp",
        "from . import helper\nfrom .missing import nope\n",
        is_package=True,
        root=fake_pkg,
    )
    assert found == {"fplt.comp", "fplt.comp.helper", "fplt.comp.missing"}


def test_module_source_path_edges(fake_pkg: Path) -> None:
    assert module_source_path("json", root=fake_pkg) is None
    assert module_source_path("fplt.nope", root=fake_pkg) is None
    assert module_source_path("fplt", root=fake_pkg) == fake_pkg / "__init__.py"
    with pytest.raises(ModuleNotFoundError, match="fplt.nope"):
        module_import_closure("fplt.nope", root=fake_pkg)


def test_real_component_fingerprints_are_stable_and_distinct() -> None:
    dc = component_code_fingerprint("dixon_coles")
    assert dc == component_code_fingerprint("dixon_coles")
    assert len(dc) == 64
    assert dc != component_code_fingerprint("empirical_minutes_v2")
    closure = module_import_closure("fplt.models.components.score.dixon_coles")
    assert "fplt.models.components.minutes.empirical_v2" not in closure
    with pytest.raises(KeyError):
        component_code_fingerprint("not_a_component")


def test_registered_components_fingerprint_is_deterministic() -> None:
    first = registered_components_fingerprint()
    assert first == registered_components_fingerprint()
    assert len(first) == 64


class _ExternalMinutes:
    """A component defined outside ``fplt`` (like ``test_isotonic_minutes``)."""


def test_component_registered_outside_fplt_is_fingerprinted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression (#639 CI): a test-module component broke the registry walk.

    ``registered_components_fingerprint`` raised ``ModuleNotFoundError: no fplt
    source for module 'test_isotonic_minutes'`` once a test had registered a
    component class from its own module. Such kinds now fingerprint from
    their own file and are left out of the shipped-code key.
    """
    baseline = registered_components_fingerprint()
    kind = "b6a_external_minutes_regression"
    monkeypatch.setitem(spec_module._COMPONENTS, kind, _ExternalMinutes)
    component_code_fingerprint.cache_clear()
    try:
        assert _ExternalMinutes.__module__ != "fplt"
        assert not _ExternalMinutes.__module__.startswith("fplt.")
        first = component_code_fingerprint(kind)
        assert len(first) == 64
        assert first == external_code_fingerprint(
            _ExternalMinutes.__module__, Path(__file__)
        )
        assert registered_components_fingerprint() == baseline
    finally:
        component_code_fingerprint.cache_clear()


def test_external_fingerprint_tracks_file_and_fplt_imports(tmp_path: Path) -> None:
    path = tmp_path / "plugin_comp.py"
    path.write_text("from fplt.types import GWKey\nimport json\n", encoding="utf-8")
    first = external_code_fingerprint("plugin_comp", path)
    assert first == external_code_fingerprint("plugin_comp", path)
    assert first != external_code_fingerprint("other_name", path)
    path.write_text("from fplt.types import GWKey\nimport json\nX = 1\n")
    assert external_code_fingerprint("plugin_comp", path) != first
    no_fplt = tmp_path / "bare.py"
    no_fplt.write_text("import json\n", encoding="utf-8")
    assert len(external_code_fingerprint("bare", no_fplt)) == 64


def test_external_component_without_source_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ghost = type("Ghost", (), {"__module__": "no_such_module_b6a"})
    monkeypatch.setitem(spec_module._COMPONENTS, "b6a_ghost", ghost)
    monkeypatch.setitem(spec_module._COMPONENTS, "b6a_nofile", _ExternalMinutes)
    component_code_fingerprint.cache_clear()
    try:
        with pytest.raises(ModuleNotFoundError, match="b6a_ghost"):
            component_code_fingerprint("b6a_ghost")
        monkeypatch.setattr(inspect, "getsourcefile", lambda _obj: None)
        with pytest.raises(ModuleNotFoundError, match="b6a_nofile"):
            component_code_fingerprint("b6a_nofile")
    finally:
        component_code_fingerprint.cache_clear()


def test_real_model_fingerprints_are_stable_and_distinct() -> None:
    import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]

    rolling = model_code_fingerprint("rolling_mean")
    assert rolling == model_code_fingerprint("rolling_mean")
    assert rolling == code_fingerprint(["fplt.models.baselines.rolling_mean"])
    assert rolling != model_code_fingerprint("ep_next")
    with pytest.raises(KeyError):
        model_code_fingerprint("not_a_model")


def test_external_model_without_source_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ghost = type("Ghost", (), {"__module__": "no_such_module_ledger"})
    monkeypatch.setitem(spec_module._REGISTRY, "ledger_ghost", ghost)
    model_code_fingerprint.cache_clear()
    try:
        with pytest.raises(ModuleNotFoundError, match="model 'ledger_ghost'"):
            model_code_fingerprint("ledger_ghost")
    finally:
        model_code_fingerprint.cache_clear()


def test_spec_code_fingerprint_walks_tree_and_both_registries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fps = {"top": "t1", "slot": "s1", "both": "b1"}
    monkeypatch.setitem(spec_module._REGISTRY, "top", _ExternalMinutes)
    monkeypatch.setitem(spec_module._REGISTRY, "both", _ExternalMinutes)
    monkeypatch.setitem(spec_module._COMPONENTS, "slot", _ExternalMinutes)
    monkeypatch.setitem(spec_module._COMPONENTS, "both", _ExternalMinutes)
    calls: list[tuple[str, str]] = []

    def fake(role: str) -> Callable[[str], str]:
        def lookup(kind: str) -> str:
            calls.append((role, kind))
            return fps[kind] + role

        return lookup

    monkeypatch.setattr(fp_module, "model_code_fingerprint", fake("model"))
    monkeypatch.setattr(fp_module, "component_code_fingerprint", fake("component"))
    leaf = ModelSpec(name="leaf", kind="both")
    spec = ModelSpec(
        name="arm",
        kind="top",
        components={"a": ModelSpec(name="a", kind="slot", components={"b": leaf})},
    )
    first = spec_code_fingerprint(spec)
    assert len(first) == 64
    assert sorted(set(calls)) == [
        ("component", "both"),
        ("component", "slot"),
        ("model", "both"),
        ("model", "top"),
    ]
    # Name changes are not code changes.
    renamed = spec.model_copy(update={"name": "other"})
    assert spec_code_fingerprint(renamed) == first
    # A kind used twice in the tree counts once.
    twice = spec.model_copy(update={"components": {**spec.components, "c": leaf}})
    assert spec_code_fingerprint(twice) == first

    fps["both"] = "b2"  # a deeply nested kind's code moved
    assert spec_code_fingerprint(spec) != first
    fps["both"] = "b1"
    assert spec_code_fingerprint(spec) == first

    with_mods = spec_code_fingerprint(spec, modules=["fplt.types", "fplt.settings"])
    assert with_mods != first
    assert with_mods == spec_code_fingerprint(
        spec, modules=("fplt.settings", "fplt.types", "fplt.types")
    )

    unknown = ModelSpec(
        name="arm", kind="top", components={"x": ModelSpec(name="x", kind="nope")}
    )
    with pytest.raises(KeyError, match="'nope'"):
        spec_code_fingerprint(unknown)
