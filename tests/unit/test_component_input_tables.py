"""Components read only the tables their cache key hashes (B6 follow-up).

The component cache keys a fit on the content of ``component_input_tables``
at the deadline, so a component that reads an undeclared table could get a
stale hit. This fits every configured layered-slot component on the
synthetic league through a recording view and checks its reads.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import polars as pl

import fplt.models.composite  # noqa: F401 — registers dc_layered + components
from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.models.spec import (
    ModelSpec,
    get_component,
    load_model_specs,
    registered_components,
)
from fplt.store.fingerprint import component_input_tables
from fplt.types import GWKey
from tests.builders import build_league

_AS_OF = GWKey("2024-25", 1)


class _RecordingSource:
    """``TableSource`` that remembers every table name asked for."""

    def __init__(self, inner: DataStore) -> None:
        self.inner = inner
        self.seen: set[str] = set()

    def table(self, name: str) -> pl.LazyFrame:
        self.seen.add(name)
        return self.inner.table(name)

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


def _slot_components() -> list[tuple[str, ModelSpec]]:
    """Distinct component specs used as layered slots in ``configs/models``."""
    kinds = set(registered_components())
    seen: set[str] = set()
    out: list[tuple[str, ModelSpec]] = []
    for name, spec in sorted(load_model_specs().items()):
        for slot, component in sorted(spec.components.items()):
            ident = component.model_dump_json()
            if component.kind not in kinds or ident in seen:
                continue
            seen.add(ident)
            out.append((f"{name}.{slot}", component))
    return out


def test_layered_components_read_only_declared_tables(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    cutoff = store.deadline(_AS_OF)
    components = _slot_components()
    assert len(components) > 10
    undeclared: dict[str, list[str]] = {}
    for label, component in components:
        source = _RecordingSource(store)
        view = PITView(as_of=_AS_OF, cutoff=cutoff, _source=source)
        get_component(component.kind)(component).fit(view)
        extra = source.seen - component_input_tables(component)
        if extra:
            undeclared[label] = sorted(extra)
    assert undeclared == {}
