"""F2 kind capability: ``can_read`` / ``must_read`` on every registered class.

``can_read`` replaced the per-kind table that used to live in
``fplt.store.fingerprint`` (sequencing #26). The old table and the old
``required_tables`` / ``component_input_tables`` are frozen here so every
spec in ``configs/models`` (and every node in its tree) is shown to resolve
to exactly the same tables as before, apart from one recorded change: the
score kinds' ``competition_fixtures`` (see ``_SCORE``).
"""

from __future__ import annotations

from typing import Any, ClassVar, cast

import pytest

from fplt.models.spec import (
    ModelSpec,
    get_component,
    get_model,
    kind_class,
    load_model_specs,
    register_component,
    register_model,
    registered_components,
    registered_kinds,
)
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.store.fingerprint import (
    PLANNER_AND_OUTCOME_TABLES,
    component_input_tables,
    ensure_features_registered,
    ensure_kinds_registered,
    required_tables,
)

_DC_LAYERED = frozenset(
    {
        "players",
        "teams",
        "gameweeks",
        "fixtures",
        "player_status",
        "player_fixture_stats",
        "understat_player_matches",
        "understat_team_matches",
        "match_odds",
        "player_injuries",
        "competition_fixtures",
        "predicted_lineups",
    }
)
_MINUTES_V2 = frozenset(
    {
        "players",
        "fixtures",
        "player_status",
        "player_fixture_stats",
        "gameweeks",
        "player_injuries",
        "competition_fixtures",
        "predicted_lineups",
    }
)
_BASE4 = frozenset({"players", "fixtures", "player_status", "player_fixture_stats"})
_XG = _BASE4 | {"understat_player_matches"}
# Since F3: the Dixon-Coles schedule covariates read competition_fixtures,
# which the old table left out (the read-set contract test found it).
_SCORE = frozenset(
    {
        "fixtures",
        "players",
        "match_odds",
        "player_fixture_stats",
        "teams",
        "competition_fixtures",
    }
)

# ``fplt.store.fingerprint._KIND_INPUT_TABLES`` as it was before F2 (#26).
_OLD_KIND_INPUT_TABLES: dict[str, frozenset[str]] = {
    "rolling_mean": frozenset({"player_fixture_stats", "players", "fixtures"}),
    "ep_next": frozenset({"player_status", "players", "fixtures"}),
    "openfpl": _BASE4 | {"understat_player_matches", "understat_team_matches"},
    "dc_layered": _DC_LAYERED,
    "dc_layered_anchored": _DC_LAYERED,
    "dc_layered_anchored_tilt": _DC_LAYERED,
    "dixon_coles": _SCORE,
    "dixon_coles_twoscale": _SCORE,
    "empirical_minutes": _BASE4,
    "empirical_minutes_v2": _MINUTES_V2,
    "empirical_minutes_v3": _MINUTES_V2,
    "bench_minutes": _MINUTES_V2,
    "isotonic_minutes": frozenset({"gameweeks", "player_fixture_stats"}),
    "lgbm_minutes": _BASE4,
    # Post-F2 kind, listed with what it declares so its layered spec compares.
    "tabicl_minutes": _BASE4,
    "tabicl_direct": _BASE4,
    "involvement_xg": _XG,
    "involvement_xg_gamma": _XG,
    "involvement_xg_v2": _XG,
    "other_player": _BASE4,
    "forecast_combine": frozenset({"players", "fixtures"}),
    "stacked_gbm": frozenset({"players", "fixtures", "player_fixture_stats"}),
}


def _nodes(spec: ModelSpec) -> list[ModelSpec]:
    out = [spec]
    for child in spec.components.values():
        out.extend(_nodes(child))
    return out


def _old_required_tables(spec: ModelSpec) -> set[str]:
    from fplt.features.registry import get_feature

    ensure_features_registered()
    tables = set(PLANNER_AND_OUTCOME_TABLES)
    for item in _nodes(spec):
        tables |= set(_OLD_KIND_INPUT_TABLES.get(item.kind, frozenset()))
        for feature_id in item.features:
            name, version = feature_id.split("@", maxsplit=1)
            tables |= set(get_feature(name, int(version)).inputs)
    return tables


def _old_component_input_tables(spec: ModelSpec) -> set[str]:
    if all(item.kind in _OLD_KIND_INPUT_TABLES for item in _nodes(spec)):
        return _old_required_tables(spec)
    return set(STAGED_SCHEMAS)


def test_tables_match_pre_f2_for_every_spec_node() -> None:
    """required_tables / component_input_tables did not move for any spec."""
    specs = load_model_specs()
    assert len(specs) > 50
    checked = 0
    for name, spec in sorted(specs.items()):
        for node in _nodes(spec):
            label = f"{name}:{node.name}"
            assert required_tables(node) == _old_required_tables(node), label
            assert component_input_tables(node) == _old_component_input_tables(node), (
                label
            )
            checked += 1
    assert checked > len(specs)


def test_pre_f2_kinds_keep_every_table_fallback() -> None:
    """A kind outside the old table still hashes every staged table."""
    spec = load_model_specs()["lgbm_direct_v2"]
    assert spec.kind not in _OLD_KIND_INPUT_TABLES
    assert component_input_tables(spec) == set(STAGED_SCHEMAS)
    assert required_tables(spec) == _old_required_tables(spec)


def test_unregistered_kind_adds_no_tables_and_hashes_everything() -> None:
    spec = ModelSpec(name="ghost", kind="f2_unregistered_kind")
    assert required_tables(spec) == set(PLANNER_AND_OUTCOME_TABLES)
    assert component_input_tables(spec) == set(STAGED_SCHEMAS)


def test_declared_kind_unions_can_read() -> None:
    spec = ModelSpec(name="rm", kind="rolling_mean")
    assert required_tables(spec) == set(PLANNER_AND_OUTCOME_TABLES) | set(
        get_model("rolling_mean").can_read
    )
    assert component_input_tables(spec) == required_tables(spec)


def _shipped_kinds() -> list[str]:
    """Kinds whose class ships in ``fplt`` (other tests register stubs)."""
    ensure_kinds_registered()
    kinds = set(registered_kinds()) | set(registered_components())
    return sorted(k for k in kinds if kind_class(k).__module__.startswith("fplt."))


def test_every_registered_class_declares_staged_capability() -> None:
    kinds = _shipped_kinds()
    assert set(_OLD_KIND_INPUT_TABLES) <= set(kinds)
    for kind in kinds:
        cls = kind_class(kind)
        can_read: object = cls.can_read
        must_read: object = cls.must_read
        assert isinstance(can_read, frozenset), kind
        assert isinstance(must_read, frozenset), kind
        assert set(cast(frozenset[str], can_read)) <= set(STAGED_SCHEMAS), kind
        assert must_read <= can_read, kind


def test_can_read_matches_old_table_for_declared_kinds() -> None:
    for kind, tables in _OLD_KIND_INPUT_TABLES.items():
        assert kind_class(kind).can_read == tables, kind


def test_kind_class_finds_models_and_components() -> None:
    ensure_kinds_registered()
    assert kind_class("dc_layered") is get_model("dc_layered")
    assert kind_class("dixon_coles") is get_component("dixon_coles")
    with pytest.raises(KeyError, match="f2_nope"):
        kind_class("f2_nope")


class _NoCapability:
    pass


class _ListCapability:
    can_read: ClassVar[Any] = ["players"]


class _NonStrCapability:
    can_read: ClassVar[Any] = frozenset({1})


class _BadMustRead:
    can_read: ClassVar[frozenset[str]] = frozenset({"players"})
    must_read: ClassVar[Any] = {"players"}


@pytest.mark.parametrize(
    "cls", [_NoCapability, _ListCapability, _NonStrCapability, _BadMustRead]
)
@pytest.mark.parametrize("register", [register_model, register_component])
def test_registration_requires_capability(cls: type[Any], register: Any) -> None:
    with pytest.raises(TypeError, match="ClassVar\\[frozenset\\[str\\]\\]"):
        register("f2_bad_kind")(cls)
    with pytest.raises(KeyError):
        kind_class("f2_bad_kind")


def test_registration_defaults_must_read_to_empty() -> None:
    class _CanReadOnly:
        can_read: ClassVar[frozenset[str]] = frozenset({"players"})

    from fplt.models import spec as spec_module

    try:
        assert register_component("f2_can_read_only")(_CanReadOnly) is _CanReadOnly
    finally:
        spec_module._COMPONENTS.pop("f2_can_read_only", None)  # pyright: ignore[reportPrivateUsage]
