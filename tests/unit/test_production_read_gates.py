"""The F6 read gates leave the layered production specs' model inputs unchanged.

Owner decision 2026-12-07 (design §5.2): the layered production specs stop
reading ``understat_player_matches`` (involvement ``use_understat: false``)
and ``competition_fixtures`` (minutes ``use_competition_fixtures: false``),
which no curated build has. On the D1 tiny world, which lacks both tables as
the live build does, turning both gates off stops the reads and leaves the
involvement weights and minutes PMFs the simulator samples from unchanged.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, get_component, get_model, load_model_specs
from fplt.models.universe import player_fixtures
from fplt.store.fingerprint import ensure_kinds_registered
from fplt.types import GWKey
from tests.contracts.test_predictors import (
    _with_contract_params,  # pyright: ignore[reportPrivateUsage]
)
from tests.tiny_world import (
    BLANK_GW,
    DOUBLE_GW,
    TINY_SEASON,
    TINY_TICK_GW,
    build_tiny_world,
    write_tiny_world_staged,
)

ensure_kinds_registered()

_AS_OF = GWKey(TINY_SEASON, TINY_TICK_GW)
_HORIZON = [GWKey(TINY_SEASON, gw) for gw in (TINY_TICK_GW, BLANK_GW, DOUBLE_GW)]
_GATED = {"understat_player_matches", "competition_fixtures"}


class _Recording:
    """``TableSource`` that remembers every table name asked for."""

    def __init__(self, inner: DataStore) -> None:
        self.inner = inner
        self.seen: set[str] = set()

    def table(self, name: str) -> pl.LazyFrame:
        self.seen.add(name)
        return self.inner.table(name)

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


def _with_params(spec: ModelSpec, **params: Any) -> ModelSpec:
    return spec.model_copy(update={"params": {**spec.params, **params}})


def _gated(spec: ModelSpec) -> ModelSpec:
    """``spec`` with both F6 read gates off."""
    minutes = spec.components["minutes"]
    base = _with_params(minutes.components["base"], use_competition_fixtures=False)
    involvement = _with_params(spec.components["involvement"], use_understat=False)
    return spec.model_copy(
        update={
            "components": {
                **spec.components,
                "involvement": involvement,
                "minutes": minutes.model_copy(
                    update={"components": {**minutes.components, "base": base}}
                ),
            }
        }
    )


def _view(source: _Recording | DataStore, store: DataStore) -> PITView:
    return PITView(as_of=_AS_OF, cutoff=store.deadline(_AS_OF), _source=source)


def _reads(spec: ModelSpec, store: DataStore) -> set[str]:
    source = _Recording(store)
    model = get_model(spec.kind)(spec)
    model.fit(_view(source, store))
    model.predict(_view(source, store), _HORIZON)
    return source.seen


def _slot_outputs(
    spec: ModelSpec, store: DataStore, asked: pl.DataFrame
) -> tuple[pl.DataFrame, Any]:
    """The involvement frame and minutes PMF the simulator gets for ``spec``."""
    view = _view(store, store)
    out: list[Any] = []
    for slot in ("involvement", "minutes"):
        child = spec.components[slot]
        model = get_component(child.kind)(child)
        model.fit(view)
        out.append(model.predict(view, asked))
    return out[0], out[1]


@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    store = DataStore(tmp_path_factory.mktemp("tiny_world"))
    world = build_tiny_world()
    assert not _GATED & set(world.staged)  # like every curated build
    write_tiny_world_staged(store, world)
    return store


@pytest.mark.slow
@pytest.mark.parametrize(
    "name", ["dc_layered_lgbm_minutes_v3", "dc_layered_lgbm_crowd_v2"]
)
def test_gates_stop_the_reads(name: str, tiny_store: DataStore) -> None:
    spec = _with_contract_params(load_model_specs()[name])
    seen = _reads(spec, tiny_store)
    gated_seen = _reads(_gated(spec), tiny_store)
    assert seen & _GATED == _GATED
    assert seen - gated_seen == _GATED


@pytest.mark.parametrize(
    "name", ["dc_layered_lgbm_minutes_v3", "dc_layered_lgbm_crowd_v2"]
)
def test_gates_leave_the_simulator_inputs_unchanged(
    name: str, tiny_store: DataStore
) -> None:
    """Same involvement weights and minutes PMFs with the gates off.

    The points frame itself is not compared: the Monte Carlo seed comes from
    ``model_id`` (``seed_for``), which any spec change moves.
    """
    spec = load_model_specs()[name]
    asked = (
        player_fixtures(_view(tiny_store, tiny_store), _HORIZON)
        .select("player_key", "fixture_id")
        .sort("player_key", "fixture_id")
    )
    involvement, minutes = _slot_outputs(spec, tiny_store, asked)
    gated_involvement, gated_minutes = _slot_outputs(_gated(spec), tiny_store, asked)
    assert involvement.height > 0
    keys = ["player_key", "fixture_id"]
    assert_frame_equal(involvement.sort(keys), gated_involvement.sort(keys))
    assert_frame_equal(minutes.keys, gated_minutes.keys)
    np.testing.assert_array_equal(minutes.pmf, gated_minutes.pmf)
