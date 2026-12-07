"""Stage B8: spec_hash, registry.lock pin, specs/sha= store."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import BaseModel, ConfigDict

from fplt.models.component_params import (
    HASH_BASELINE_FIELDS,
    PARAM_SCHEMA_VERSIONS,
    PARAMS_BY_KIND,
    InvolvementXgV2Params,
    param_schema_version,
    params_for_hash,
    resolve_component_params,
)
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import (
    SPEC_HASH_VERSION,
    behaviour_hash,
    canonical_spec_json,
    check_registry_lock,
    drop_new_defaults,
    duplicate_hash_groups,
    load_registry_lock,
    load_resolved_spec,
    registry_hashes,
    resolved_spec_payload,
    spec_hash,
    spec_store_path,
    without_data_sources,
    write_registry_lock,
    write_resolved_spec,
)

# Known aliases: same resolved model under different released names.
# Update deliberately when an alias is retired or a new alias appears.
_KNOWN_ALIAS_GROUPS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"dc_layered_cs_v1", "dc_layered_defcon_rate_v1", "dc_layered_v4"}),
        frozenset({"dc_layered_nocs_v1", "dc_layered_v3"}),
    }
)


def test_spec_hash_excludes_name_and_fills_component_defaults() -> None:
    sparse = ModelSpec(
        name="a",
        kind="involvement_xg",
        params={"window": 10, "xg_blend": 0.7},
    )
    renamed = sparse.model_copy(update={"name": "b"})
    assert spec_hash(sparse) == spec_hash(renamed)
    payload = resolved_spec_payload(sparse)
    assert "name" not in payload
    assert payload["params"]["shrinkage"] == 5.0
    assert payload["params"]["use_penalties_order"] is True
    assert "name" not in payload["components"]


def test_nested_component_names_excluded_from_hash() -> None:
    left = ModelSpec(
        name="layered_a",
        kind="dc_layered",
        params={"n_sims": 100},
        components={
            "involvement": ModelSpec(
                name="inv_a",
                kind="involvement_xg",
                params={"xg_blend": 0.5},
            )
        },
    )
    right = left.model_copy(
        update={
            "name": "layered_b",
            "components": {
                "involvement": ModelSpec(
                    name="inv_b",
                    kind="involvement_xg",
                    params={"xg_blend": 0.5},
                )
            },
        }
    )
    assert spec_hash(left) == spec_hash(right)
    nested = resolved_spec_payload(left)["components"]["involvement"]
    assert "name" not in nested
    assert nested["params"]["window"] == 10


def test_specs_store_is_content_addressed_and_write_once(tmp_path: Path) -> None:
    spec = ModelSpec(name="demo", kind="involvement_shares", params={"window": 8})
    digest = spec_hash(spec)
    path = write_resolved_spec(tmp_path, spec)
    assert path == spec_store_path(tmp_path, digest)
    assert path.is_file()
    loaded = load_resolved_spec(tmp_path, digest)
    assert loaded == resolved_spec_payload(spec)
    assert "name" not in loaded
    # Identical rewrite is fine.
    assert write_resolved_spec(tmp_path, spec) == path
    # Collision with different content refuses.
    path.write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(FileExistsError, match="collision"):
        write_resolved_spec(tmp_path, spec)


def test_registry_lock_pins_every_registered_name() -> None:
    check_registry_lock()
    live = registry_hashes()
    pinned = load_registry_lock()
    assert live == pinned
    assert len(live) == len(load_model_specs())


def test_duplicate_hashes_are_flagged_as_known_aliases() -> None:
    groups = duplicate_hash_groups(registry_hashes())
    found = frozenset(frozenset(names) for names in groups.values())
    assert found == _KNOWN_ALIAS_GROUPS


def _nodes(spec: ModelSpec) -> list[ModelSpec]:
    return [
        node for child in spec.components.values() for node in (child, *_nodes(child))
    ]


def test_inline_nodes_equal_the_standalone_spec_they_copy() -> None:
    """A node that copies a registered spec copies its data_sources too.

    Kind guard for bug kind ``meaning``: when only one copy declared its
    sources, a swap onto the copy stopped hashing like the registered spec,
    so keep-mint dedup and component swaps missed it (F1, step 28).
    """
    specs = load_model_specs()
    drifted = sorted(
        f"{name}: {node.name}"
        for name, spec in specs.items()
        for node in _nodes(spec)
        if (standalone := specs.get(node.name)) is not None
        and standalone.kind == node.kind
        and spec_hash(without_data_sources(standalone))
        == spec_hash(without_data_sources(node))
        and spec_hash(standalone) != spec_hash(node)
    )
    assert drifted == []


def test_behaviour_hash_ignores_data_sources_but_not_params() -> None:
    """Owner decision 2026-12-07: declarations never change predictions."""
    v4 = load_model_specs()["dc_layered_v4"]
    bare = without_data_sources(v4)
    assert spec_hash(bare) != spec_hash(v4)
    assert behaviour_hash(v4) == behaviour_hash(bare) == spec_hash(bare)
    minutes = v4.components["minutes"]
    tweaked = minutes.model_copy(
        update={"params": {**minutes.params, "logistic_blend": 0.123}}
    )
    other = v4.model_copy(update={"components": {**v4.components, "minutes": tweaked}})
    assert behaviour_hash(other) != behaviour_hash(v4)


def test_check_registry_lock_detects_drift(tmp_path: Path) -> None:
    specs = {
        "keep": ModelSpec(name="keep", kind="involvement_shares", params={}),
        "change_me": ModelSpec(
            name="change_me", kind="involvement_shares", params={"window": 3}
        ),
    }
    lock_path = tmp_path / "registry.lock.yaml"
    write_registry_lock(lock_path, specs=specs)
    drifted = {
        "keep": specs["keep"],
        "change_me": ModelSpec(
            name="change_me", kind="involvement_shares", params={"window": 9}
        ),
    }
    with pytest.raises(AssertionError, match="drifted"):
        check_registry_lock(specs=drifted, lock_path=lock_path)


def test_load_model_specs_skips_registry_lock(tmp_path: Path) -> None:
    (tmp_path / "rolling.yaml").write_text(
        "name: rolling_mean_v1\nkind: rolling_mean\nparams:\n  window: 5\n",
        encoding="utf-8",
    )
    lock = {
        "schema_version": 1,
        "hashes": {"rolling_mean_v1": "a" * 64},
    }
    (tmp_path / "registry.lock.yaml").write_text(yaml.safe_dump(lock), encoding="utf-8")
    loaded = load_model_specs(tmp_path)
    assert list(loaded) == ["rolling_mean_v1"]


def test_write_predict_run_persists_specs_store(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from fplt.models.predictions import empty_predictions
    from fplt.store.runs import write_predict_run
    from fplt.types import GWKey

    spec = load_model_specs()["rolling_mean_v1"]
    digest = spec_hash(spec)
    write_predict_run(
        tmp_path,
        spec=spec,
        as_of=GWKey(season="2024-25", gw=1),
        deadline_utc=datetime(2024, 8, 16, 17, 30, tzinfo=UTC),
        horizon=1,
        frame=empty_predictions(),
    )
    assert spec_store_path(tmp_path, digest).is_file()
    assert load_resolved_spec(tmp_path, digest)["kind"] == "rolling_mean"


# --- spec_hash v2 (B3a) ------------------------------------------------------


def _v1_payload(spec: ModelSpec) -> dict[str, Any]:
    """Hash scheme v1, frozen here: every typed default filled, name dropped.

    "Every typed default" means the fields a kind had when v2 landed (its
    ``HASH_BASELINE_FIELDS``); params added since did not exist under v1.
    """
    dump: dict[str, Any] = spec.model_dump(mode="json")
    dump.pop("name", None)
    kind = str(dump["kind"])
    if kind in PARAMS_BY_KIND:
        resolved = resolve_component_params(kind, dict(dump["params"]))
        if kind in HASH_BASELINE_FIELDS:
            resolved = {
                k: v for k, v in resolved.items() if k in HASH_BASELINE_FIELDS[kind]
            }
        dump["params"] = resolved
    dump["components"] = {
        slot: _v1_payload(ModelSpec.model_validate(child))
        for slot, child in dict(dump["components"]).items()
    }
    return dump


def _v1_hash(spec: ModelSpec) -> str:
    return hashlib.sha256(canonical_spec_json(_v1_payload(spec)).encode()).hexdigest()


def _predates_v2(spec: ModelSpec) -> bool:
    """True when every typed kind in ``spec`` existed when hash v2 landed.

    A typed kind registered after v2 has no ``HASH_BASELINE_FIELDS`` entry
    and hashes only its non-default params (design §5.2), so v1 and v2
    differ for specs that use one; their lock entries are v2-only. Likewise
    a spec that sets a param added to a kind after v2 to a non-default value.
    """
    kind = spec.kind
    if kind in PARAMS_BY_KIND and kind not in HASH_BASELINE_FIELDS:
        return False
    if (
        kind in HASH_BASELINE_FIELDS
        and not set(params_for_hash(kind, dict(spec.params)))
        <= HASH_BASELINE_FIELDS[kind]
    ):
        return False
    return all(_predates_v2(child) for child in spec.components.values())


def test_spec_hash_v2_reproduces_v1_for_every_registered_spec() -> None:
    """v2 equals v1 on every pre-v2 spec, so no locked hash can move."""
    specs = {n: s for n, s in load_model_specs().items() if _predates_v2(s)}
    assert {n: spec_hash(s) for n, s in specs.items()} == {
        n: _v1_hash(s) for n, s in specs.items()
    }


def test_spec_hash_v2_reproduces_every_lock_entry() -> None:
    """Each lock entry, checked one by one against the v2 hash and v1 hash."""
    specs = load_model_specs()
    lock = load_registry_lock()
    assert lock
    for name, digest in lock.items():
        assert spec_hash(specs[name]) == digest, name
        if _predates_v2(specs[name]):
            assert _v1_hash(specs[name]) == digest, name
    assert SPEC_HASH_VERSION == 2


def test_post_v2_kinds_hash_only_non_default_params() -> None:
    """``isotonic_minutes`` (after v2) writes no params at their default."""
    specs = load_model_specs()
    spec = specs["isotonic_minutes_v1"]
    assert not _predates_v2(spec)
    assert _predates_v2(specs["dc_layered_v4"])
    payload = resolved_spec_payload(spec)
    assert payload["params"] == {}
    assert spec_hash(spec) != _v1_hash(spec)


def test_post_v2_param_set_off_default_is_v2_only() -> None:
    """``defcon_minutes_source`` came after v2: only specs that set it move."""
    specs = load_model_specs()
    assert _predates_v2(specs["other_player_defcon_rate_v1"])
    for name in ("other_player_defcon_rate_v2", "dc_layered_defcon_minutes_v1"):
        assert not _predates_v2(specs[name]), name
        assert spec_hash(specs[name]) != _v1_hash(specs[name]), name
    payload = resolved_spec_payload(specs["other_player_defcon_rate_v2"])
    assert payload["params"]["defcon_minutes_source"] == "empirical"
    plain = resolved_spec_payload(specs["other_player_defcon_rate_v1"])
    assert "defcon_minutes_source" not in plain["params"]


class _InvolvementWithNewParam(InvolvementXgV2Params):
    """``involvement_xg_v2`` plus a param added after hash v2 (default off)."""

    new_toggle: bool = False


def test_new_default_off_param_does_not_drift_hashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = load_model_specs()
    before = registry_hashes(specs)
    monkeypatch.setitem(PARAMS_BY_KIND, "involvement_xg_v2", _InvolvementWithNewParam)
    assert registry_hashes(specs) == before
    check_registry_lock(specs=specs)
    leaf = ModelSpec(name="x", kind="involvement_xg_v2", params={"new_toggle": True})
    plain = ModelSpec(name="x", kind="involvement_xg_v2")
    explicit_default = ModelSpec(
        name="x", kind="involvement_xg_v2", params={"new_toggle": False}
    )
    assert spec_hash(leaf) != spec_hash(plain)
    assert spec_hash(explicit_default) == spec_hash(plain)
    payload = resolved_spec_payload(leaf)
    assert payload["params"]["new_toggle"] is True
    assert "new_toggle" not in resolved_spec_payload(plain)["params"]


class _BrandNewKindParams(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    alpha: float = 1.0
    beta: int = 3


def test_kind_without_baseline_hashes_only_non_default_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(PARAMS_BY_KIND, "brand_new_kind", _BrandNewKindParams)
    bare = ModelSpec(name="a", kind="brand_new_kind")
    tuned = ModelSpec(name="b", kind="brand_new_kind", params={"beta": 4})
    assert resolved_spec_payload(bare)["params"] == {}
    assert resolved_spec_payload(tuned)["params"] == {"beta": 4}
    same = ModelSpec(name="c", kind="brand_new_kind", params={"alpha": 1.0})
    assert spec_hash(same) == spec_hash(bare)


def test_param_schema_version_bump_changes_hash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = load_model_specs()["dc_layered_v4"]
    before = spec_hash(spec)
    assert param_schema_version("empirical_minutes_v2") == 1
    monkeypatch.setitem(PARAM_SCHEMA_VERSIONS, "empirical_minutes_v2", 2)
    after = spec_hash(spec)
    assert after != before
    minutes = resolved_spec_payload(spec)["components"]["minutes"]
    assert minutes["params_schema"] == 2
    assert "params_schema" not in resolved_spec_payload(spec)["components"]["score"]


def test_drop_new_defaults_keeps_baseline_and_non_defaults() -> None:
    dump = {"a": 1, "b": 2, "c": 3, "d": 4}
    defaults = {"a": 1, "b": 2, "c": 0}
    assert drop_new_defaults(dump, defaults, frozenset({"a"})) == {
        "a": 1,
        "c": 3,
        "d": 4,
    }


def test_hash_baseline_fields_cover_typed_kinds() -> None:
    """Baseline sets list only real fields (no typo can hide a param)."""
    for kind, fields in HASH_BASELINE_FIELDS.items():
        model = PARAMS_BY_KIND[kind]
        assert fields <= set(model.model_fields), kind
