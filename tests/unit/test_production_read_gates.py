"""The F6 read gates leave the layered production specs' model inputs unchanged.

Owner decision 2026-12-07 (design §5.2): the layered production specs stop
reading ``understat_player_matches`` (involvement ``use_understat: false``)
and ``competition_fixtures`` (minutes ``use_competition_fixtures: false``),
which no curated build has. Their F1 move (step 28) turned both gates off, so
the frozen pre-F1 spec (``tests/fixtures/pre_f1_specs``) is the gates-on arm.
On the D1 tiny world, which lacks both tables as the live build does, the live
spec skips both reads and the simulator gets the same involvement weights and
minutes PMFs.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, get_component, get_model, load_model_specs
from fplt.models.spec_identity import spec_hash, without_data_sources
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
_PRE_F1_SPECS = Path(__file__).resolve().parents[1] / "fixtures" / "pre_f1_specs"
_PRODUCTION = ["dc_layered_lgbm_minutes_v3", "dc_layered_lgbm_crowd_v2"]


@pytest.fixture(autouse=True)
def _no_coverage_check(skip_coverage_check: None) -> None:
    """Compare reads and slot outputs, not F4 coverage.

    The tiny world leaves out the gated tables on purpose (like every curated
    build), and its FPL xG is null, so the pre-F1 specs would raise.
    """
    del skip_coverage_check


def _pre_f1(name: str) -> ModelSpec:
    """The production spec as frozen before its F1 move (gates on)."""
    path = _PRE_F1_SPECS / f"{name}.json"
    return ModelSpec.model_validate_json(path.read_text(encoding="utf-8"))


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


@pytest.mark.parametrize("name", _PRODUCTION)
def test_the_f1_move_is_the_two_gates(name: str) -> None:
    """Apart from its data_sources, the live spec is the frozen one gated."""
    live = without_data_sources(load_model_specs()[name])
    assert spec_hash(live) == spec_hash(_gated(_pre_f1(name)))
    assert spec_hash(live) != spec_hash(_pre_f1(name))


@pytest.mark.slow
@pytest.mark.parametrize("name", _PRODUCTION)
def test_gates_stop_the_reads(name: str, tiny_store: DataStore) -> None:
    seen = _reads(_with_contract_params(_pre_f1(name)), tiny_store)
    gated_seen = _reads(_with_contract_params(load_model_specs()[name]), tiny_store)
    assert seen & _GATED == _GATED
    assert seen - gated_seen == _GATED


@pytest.mark.parametrize("name", _PRODUCTION)
def test_gates_leave_the_simulator_inputs_unchanged(
    name: str, tiny_store: DataStore
) -> None:
    """Same involvement weights and minutes PMFs with the gates off.

    The points frame itself is not compared: the Monte Carlo seed comes from
    ``model_id`` (``seed_for``), which any spec change moves.
    """
    asked = (
        player_fixtures(_view(tiny_store, tiny_store), _HORIZON)
        .select("player_key", "fixture_id")
        .sort("player_key", "fixture_id")
    )
    involvement, minutes = _slot_outputs(_pre_f1(name), tiny_store, asked)
    gated_involvement, gated_minutes = _slot_outputs(
        load_model_specs()[name], tiny_store, asked
    )
    assert involvement.height > 0
    keys = ["player_key", "fixture_id"]
    assert_frame_equal(involvement.sort(keys), gated_involvement.sort(keys))
    assert_frame_equal(minutes.keys, gated_minutes.keys)
    np.testing.assert_array_equal(minutes.pmf, gated_minutes.pmf)
