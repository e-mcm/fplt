"""F1 ``data_sources``: shape, identity and F2 spec validation (#27)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from fplt.models.baselines.rolling_mean import RollingMeanPredictor
from fplt.models.data_sources import (
    DataSourcesError,
    resolved_data_sources,
    validate_data_sources,
)
from fplt.models.spec import (
    DataSource,
    ModelSpec,
    declares_data_sources,
    load_model_specs,
)
from fplt.models.spec_identity import (
    resolved_spec_payload,
    spec_hash,
    without_data_sources,
)

_PFS = {"columns": ["minutes", "total_points"], "train_coverage": 0.95}


def _rolling(**sources: dict[str, Any]) -> ModelSpec:
    return ModelSpec(name="rm", kind="rolling_mean", data_sources=sources)


# --- DataSource shape --------------------------------------------------------


def test_data_source_needs_a_phase() -> None:
    with pytest.raises(ValidationError, match="train_coverage or predict_coverage"):
        DataSource(columns=["minutes"])
    assert DataSource(columns=["minutes"], predict_coverage=1.0).train_coverage is None


@pytest.mark.parametrize("floor", [0.0, -0.1, 1.01])
def test_data_source_floors_are_in_unit_interval(floor: float) -> None:
    with pytest.raises(ValidationError):
        DataSource(columns=["minutes"], train_coverage=floor)


def test_data_source_forbids_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        DataSource.model_validate(
            {"columns": ["minutes"], "train_coverage": 0.9, "coverage": 1.0}
        )


# --- identity ----------------------------------------------------------------


def test_empty_data_sources_are_not_dumped_so_ids_do_not_move() -> None:
    specs = load_model_specs()
    for name, declared in specs.items():
        spec = without_data_sources(declared)
        assert not declares_data_sources(spec), name
        assert "data_sources" not in spec.model_dump_json(), name
        assert "data_sources" not in resolved_spec_payload(spec), name


def test_declaring_data_sources_moves_spec_hash_and_model_id() -> None:
    plain = ModelSpec(name="rm", kind="rolling_mean")
    declared = _rolling(player_fixture_stats=_PFS)
    assert spec_hash(declared) != spec_hash(plain)
    assert declared.model_id != plain.model_id
    payload = resolved_spec_payload(declared)
    assert payload["data_sources"]["player_fixture_stats"]["columns"] == [
        "minutes",
        "total_points",
    ]
    assert ModelSpec.model_validate(declared.model_dump(mode="json")) == declared


def test_component_data_sources_move_the_parent_hash() -> None:
    child = ModelSpec(name="c", kind="empirical_minutes")
    parent = ModelSpec(name="p", kind="dc_layered", components={"minutes": child})
    declared_child = child.model_copy(
        update={"data_sources": {"player_fixture_stats": DataSource(**_PFS)}}
    )
    moved = parent.model_copy(update={"components": {"minutes": declared_child}})
    assert not declares_data_sources(parent)
    assert declares_data_sources(moved)
    assert spec_hash(moved) != spec_hash(parent)
    assert moved.model_id != parent.model_id
    assert "data_sources" in resolved_spec_payload(moved)["components"]["minutes"]


# --- validation --------------------------------------------------------------


def test_valid_declaration_passes() -> None:
    validate_data_sources(
        _rolling(
            player_fixture_stats=_PFS,
            players={"columns": ["position"], "predict_coverage": 1.0},
        )
    )


def test_undeclared_nodes_are_not_checked() -> None:
    """Only declaring nodes are checked until the F1 migration lands."""
    validate_data_sources(ModelSpec(name="x", kind="f2_not_registered"))
    parent = ModelSpec(
        name="p",
        kind="dc_layered",
        components={"minutes": ModelSpec(name="c", kind="f2_not_registered")},
        data_sources={"players": DataSource(columns=["position"], train_coverage=1)},
    )
    validate_data_sources(parent)


def test_unregistered_kind_raises() -> None:
    spec = ModelSpec(name="x", kind="f2_not_registered", data_sources={"players": _PFS})
    with pytest.raises(DataSourcesError, match="not registered"):
        validate_data_sources(spec)


def test_unknown_table_raises() -> None:
    with pytest.raises(DataSourcesError, match="not staged tables"):
        validate_data_sources(_rolling(not_a_table=_PFS))


def test_table_outside_can_read_raises() -> None:
    with pytest.raises(DataSourcesError, match="outside the kind's can_read"):
        validate_data_sources(
            _rolling(match_odds={"columns": ["fixture_id"], "train_coverage": 1})
        )


def test_feature_inputs_extend_capability_and_must_be_declared() -> None:
    transfers = {"columns": ["player_key"], "train_coverage": 0.5}
    universe = {"columns": ["season"], "predict_coverage": 1}
    spec = ModelSpec(
        name="rm",
        kind="rolling_mean",
        features=["crowd_transfers@1"],
        data_sources={
            "player_fixture_stats": _PFS,
            "player_transfers": transfers,
            "players": universe,
            "fixtures": universe,
        },
    )
    validate_data_sources(spec)
    missing = spec.model_copy(
        update={
            "data_sources": {
                name: source
                for name, source in spec.data_sources.items()
                if name != "player_transfers"
            }
        }
    )
    with pytest.raises(DataSourcesError, match=r"must declare \['player_transfers'\]"):
        validate_data_sources(missing)


def test_must_read_must_be_declared(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        RollingMeanPredictor, "must_read", frozenset({"player_fixture_stats"})
    )
    with pytest.raises(DataSourcesError, match="must_read"):
        validate_data_sources(
            _rolling(players={"columns": ["position"], "train_coverage": 1})
        )
    validate_data_sources(_rolling(player_fixture_stats=_PFS))


def test_unknown_column_raises() -> None:
    bad = {"columns": ["minutes", "nope"], "train_coverage": 1}
    with pytest.raises(
        DataSourcesError, match=r"player_fixture_stats has no columns \['nope'\]"
    ):
        validate_data_sources(_rolling(player_fixture_stats=bad))


def test_component_nodes_are_checked() -> None:
    child = ModelSpec(
        name="c",
        kind="empirical_minutes",
        data_sources={
            "match_odds": DataSource(columns=["fixture_id"], train_coverage=1)
        },
    )
    parent = ModelSpec(name="p", kind="dc_layered", components={"minutes": child})
    with pytest.raises(DataSourcesError, match="'c'"):
        validate_data_sources(parent)


# --- resolution --------------------------------------------------------------


def test_resolved_sources_union_columns_and_take_stricter_floors() -> None:
    child = ModelSpec(
        name="c",
        kind="empirical_minutes",
        data_sources={
            "player_fixture_stats": DataSource(
                columns=["starts", "minutes"], train_coverage=0.9
            ),
            "player_status": DataSource(
                columns=["chance_of_playing"], predict_coverage=0.8
            ),
        },
    )
    parent = ModelSpec(
        name="p",
        kind="dc_layered",
        components={"minutes": child},
        data_sources={
            "player_fixture_stats": DataSource(
                columns=["total_points", "minutes"],
                train_coverage=0.95,
                predict_coverage=0.7,
            ),
            "players": DataSource(columns=["web_name", "position"], train_coverage=1),
        },
    )
    merged = resolved_data_sources(parent)
    assert list(merged) == ["player_fixture_stats", "player_status", "players"]
    pfs = merged["player_fixture_stats"]
    assert pfs.columns == ["minutes", "starts", "total_points"]
    assert pfs.train_coverage == 0.95
    assert pfs.predict_coverage == 0.7
    assert merged["player_status"].train_coverage is None
    assert merged["player_status"].predict_coverage == 0.8
    assert merged["players"].columns == ["position", "web_name"]


def test_resolved_floor_keeps_the_set_side_when_one_is_none() -> None:
    child = ModelSpec(
        name="c",
        kind="empirical_minutes",
        data_sources={"players": DataSource(columns=["position"], train_coverage=0.6)},
    )
    parent = ModelSpec(
        name="p",
        kind="dc_layered",
        components={"minutes": child},
        data_sources={"players": DataSource(columns=["position"], predict_coverage=1)},
    )
    merged = resolved_data_sources(parent)["players"]
    assert (merged.train_coverage, merged.predict_coverage) == (0.6, 1.0)


def test_resolved_sources_empty_for_undeclared_spec() -> None:
    spec = without_data_sources(load_model_specs()["dc_layered_v4"])
    assert resolved_data_sources(spec) == {}


# --- load time ---------------------------------------------------------------


def _write(folder: Path, body: str) -> None:
    (folder / "rm.yaml").write_text(body, encoding="utf-8")


def test_load_model_specs_validates_declared_sources(tmp_path: Path) -> None:
    _write(
        tmp_path,
        "name: rm_declared\nkind: rolling_mean\ndata_sources:\n"
        "  player_fixture_stats: {columns: [minutes], train_coverage: 0.9}\n",
    )
    spec = load_model_specs(tmp_path)["rm_declared"]
    assert spec.data_sources["player_fixture_stats"].train_coverage == 0.9
    _write(
        tmp_path,
        "name: rm_declared\nkind: rolling_mean\ndata_sources:\n"
        "  match_odds: {columns: [fixture_id], train_coverage: 0.9}\n",
    )
    with pytest.raises(DataSourcesError, match="match_odds"):
        load_model_specs(tmp_path)


def test_data_sources_error_is_a_value_error() -> None:
    assert issubclass(DataSourcesError, ValueError)
