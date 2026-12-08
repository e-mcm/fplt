"""F4 coverage gate (design §5.2): every spec raises when a declared source goes.

Kind guard for step 30. Each spec in ``configs/models`` is built on the D1
tiny world (``gw3_checked``, with every declared side source staged by
``add_declared_sources``). Then each declared side table with a floor for
the phase is emptied in turn. The wrapped ``fit`` / ``predict`` must raise
``MissingDataError`` naming that table, before the method body runs, so no
model can fit or predict on a missing source. ``gameweeks``, ``fixtures``
and ``players`` are left alone: they define the expected entities.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl
import pytest

from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.models.data_sources import resolved_data_sources
from fplt.models.spec import get_component, get_model
from fplt.types import GWKey
from tests.builders import add_declared_sources
from tests.contracts.test_predictors import (
    _declares_unstaged_column,  # pyright: ignore[reportPrivateUsage]
)
from tests.contracts.test_read_sets import (
    _AS_OF,  # pyright: ignore[reportPrivateUsage]
    _MODEL_KINDS,  # pyright: ignore[reportPrivateUsage]
    _SPECS,  # pyright: ignore[reportPrivateUsage]
    _asked,  # pyright: ignore[reportPrivateUsage]
    _contract_ready,  # pyright: ignore[reportPrivateUsage]
)
from tests.tiny_world import build_tiny_world, write_tiny_world_staged

_SCHEDULE = frozenset({"gameweeks", "fixtures", "players"})


class _Without:
    """``TableSource`` with one table emptied (its schema kept)."""

    def __init__(self, inner: DataStore, dropped: str) -> None:
        self.inner = inner
        self.dropped = dropped

    def table(self, name: str) -> pl.LazyFrame:
        frame = self.inner.table(name)
        return frame.limit(0) if name == self.dropped else frame

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


def _cases() -> list[Any]:
    """One case per spec, declared side table and phase with a floor."""
    cases: list[Any] = []
    for name in sorted(_SPECS):
        spec = _SPECS[name]
        if _declares_unstaged_column(spec):
            continue  # raises on player_injuries whatever is dropped
        for table, source in resolved_data_sources(spec).items():
            if table in _SCHEDULE:
                continue
            floors = {"fit": source.train_coverage, "predict": source.predict_coverage}
            cases.extend(
                pytest.param(name, table, phase, id=f"{name}-{table}-{phase}")
                for phase, floor in floors.items()
                if floor is not None
            )
    return cases


@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """The D1 tiny world with every declared source, staged once per worker."""
    store = DataStore(tmp_path_factory.mktemp("tiny_world"))
    write_tiny_world_staged(store, build_tiny_world(gw3_checked=True))
    return add_declared_sources(store)


@pytest.mark.parametrize(("name", "table", "phase"), _cases())
def test_a_missing_declared_source_raises_naming_it(
    name: str, table: str, phase: str, tiny_store: DataStore
) -> None:
    spec = _contract_ready(_SPECS[name])
    cls = get_model(spec.kind) if spec.kind in _MODEL_KINDS else None
    model = (cls or get_component(spec.kind))(spec)
    view = PITView(
        as_of=_AS_OF,
        cutoff=tiny_store.deadline(_AS_OF),
        _source=_Without(tiny_store, table),
    )
    call = (
        (lambda: model.fit(view))
        if phase == "fit"
        else (lambda: model.predict(view, _asked(spec, tiny_store)))
    )
    with pytest.raises(MissingDataError) as caught:
        call()
    assert caught.value.table == table


def test_every_side_table_is_guarded_somewhere() -> None:
    """The cases above reach each side table some spec declares."""
    declared = {
        table
        for spec in _SPECS.values()
        if not _declares_unstaged_column(spec)
        for table in resolved_data_sources(spec)
    }
    guarded = {case.values[1] for case in _cases()}
    assert guarded == declared - _SCHEDULE
