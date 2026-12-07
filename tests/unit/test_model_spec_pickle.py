"""ModelSpec pickles saved before a field existed still load (ops-tick 2026-12-07)."""

from __future__ import annotations

import pickle

import pytest

from fplt.models.data_sources import resolved_data_sources
from fplt.models.spec import ModelSpec
from fplt.models.spec_identity import spec_hash


def _spec() -> ModelSpec:
    child = ModelSpec(name="score", kind="dixon_coles", params={"xi": 0.002})
    return ModelSpec(name="layered", kind="dc_layered", components={"score": child})


def _pickle_without(spec: ModelSpec, field: str) -> bytes:
    """Pickle ``spec`` as a build from before ``field`` existed would have."""
    for node in (spec, *spec.components.values()):
        object.__getattribute__(node, "__dict__").pop(field)
    return pickle.dumps(spec)


def test_pre_data_sources_pickle_loads_and_scopes() -> None:
    expected = spec_hash(_spec())
    loaded = pickle.loads(_pickle_without(_spec(), "data_sources"))
    assert loaded.data_sources == {}
    assert loaded.components["score"].data_sources == {}
    # Raised AttributeError before the fix (ops-tick predict, 2026-12-07).
    assert resolved_data_sources(loaded) == {}
    assert spec_hash(loaded) == expected
    assert loaded.model_id == _spec().model_id


def test_current_pickle_round_trips_unchanged() -> None:
    spec = _spec()
    assert pickle.loads(pickle.dumps(spec)) == spec


def test_pickle_without_a_required_field_raises() -> None:
    with pytest.raises(TypeError, match="required field 'kind'"):
        pickle.loads(_pickle_without(_spec(), "kind"))


def test_only_identity_fields_are_required() -> None:
    """Kind guard: a new ModelSpec field needs a default, so old pickles fill it."""
    required = {n for n, f in ModelSpec.model_fields.items() if f.is_required()}
    assert required == {"name", "kind"}
