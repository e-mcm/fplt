"""F1 ``model_id`` alias map: loader, ``canonical_model_id`` and the lock check."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fplt.models.spec import DataSource, ModelSpec, load_model_specs
from fplt.models.spec_identity import (
    ModelIdAlias,
    canonical_model_id,
    check_model_id_aliases,
    default_model_id_aliases_path,
    expected_model_id_alias,
    load_model_id_aliases,
    load_registry_lock,
    registry_hashes,
    spec_hash,
    without_data_sources,
    write_registry_lock,
)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_PRE_F1_LOCK = _FIXTURES / "registry_pre_f1.lock.yaml"
# Frozen pre-F1 specs whose F1 move also changed params (owner decision
# 2026-12-07: the production read gates move with their data_sources).
_PRE_F1_SPECS = _FIXTURES / "pre_f1_specs"


def _pre_f1_specs() -> dict[str, ModelSpec]:
    return {
        path.stem: ModelSpec.model_validate_json(path.read_text(encoding="utf-8"))
        for path in sorted(_PRE_F1_SPECS.glob("*.json"))
    }


_SOURCES = {"player_fixture_stats": DataSource(columns=["minutes"], train_coverage=1)}


def _plain() -> dict[str, ModelSpec]:
    return {
        "keep": ModelSpec(name="keep", kind="rolling_mean", params={"window": 3}),
        "move": ModelSpec(
            name="move",
            kind="dc_layered",
            components={"minutes": ModelSpec(name="m", kind="empirical_minutes")},
        ),
    }


def _moved() -> dict[str, ModelSpec]:
    specs = _plain()
    move = specs["move"]
    minutes = move.components["minutes"].model_copy(update={"data_sources": _SOURCES})
    specs["move"] = move.model_copy(
        update={"data_sources": _SOURCES, "components": {"minutes": minutes}}
    )
    return specs


def _write_aliases(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text(
        yaml.safe_dump({"schema_version": 1, "aliases": rows}), encoding="utf-8"
    )
    return path


def _migrated(tmp_path: Path) -> tuple[dict[str, ModelSpec], Path, dict[str, Any]]:
    """Moved specs, a rewritten lock, and the exact alias row for ``move``."""
    specs = _moved()
    lock = write_registry_lock(tmp_path / "registry.lock.yaml", specs=specs)
    return specs, lock, expected_model_id_alias("move", specs["move"]).model_dump()


def test_committed_alias_map_loads() -> None:
    assert default_model_id_aliases_path().name == "model_id_aliases.yaml"
    names = [row.name for row in load_model_id_aliases()]
    assert names
    assert set(names) <= set(load_model_specs())


def test_committed_aliases_match_registry_and_pre_f1_lock() -> None:
    """The lock may move a hash only through an exact alias row."""
    check_model_id_aliases(
        baseline=load_registry_lock(_PRE_F1_LOCK), pre_f1_specs=_pre_f1_specs()
    )


def test_frozen_pre_f1_specs_are_the_pre_f1_lock_entries() -> None:
    frozen = _pre_f1_specs()
    before = load_registry_lock(_PRE_F1_LOCK)
    assert sorted(frozen) == ["dc_layered_lgbm_crowd_v2", "dc_layered_lgbm_minutes_v3"]
    for name, spec in frozen.items():
        assert spec.name == name
        assert not spec.data_sources
        assert spec_hash(spec) == before[name], name


def test_pre_f1_spec_accepts_a_move_that_also_changes_params(tmp_path: Path) -> None:
    plain = _plain()
    specs = _moved()
    move = specs["move"]
    specs["move"] = move.model_copy(update={"params": {"n_sims": 7}})
    lock = write_registry_lock(tmp_path / "registry.lock.yaml", specs=specs)
    row = expected_model_id_alias("move", specs["move"], pre_f1=plain["move"])
    assert (row.old_model_id, row.old_spec_hash) == (
        plain["move"].model_id,
        spec_hash(plain["move"]),
    )
    aliases = _write_aliases(tmp_path / "aliases.yaml", [row.model_dump()])
    kwargs: dict[str, Any] = {
        "specs": specs,
        "lock_path": lock,
        "aliases_path": aliases,
        "baseline": registry_hashes(plain),
    }
    check_model_id_aliases(**kwargs, pre_f1_specs={"move": plain["move"]})
    # Without the frozen spec the row's old side is not the data_sources-only
    # rollback, so the row is rejected and the baseline pair is unrecorded.
    with pytest.raises(AssertionError, match="alias 'move' must be"):
        check_model_id_aliases(**kwargs)


def test_pre_f1_lock_fixture_matches_the_lock_for_unmoved_names() -> None:
    before = load_registry_lock(_PRE_F1_LOCK)
    aliased = {row.name for row in load_model_id_aliases()}
    now = load_registry_lock()
    assert {n: d for n, d in now.items() if n in before and n not in aliased} == {
        n: d for n, d in before.items() if n in now and n not in aliased
    }


def test_load_model_specs_skips_alias_map(tmp_path: Path) -> None:
    (tmp_path / "rm.yaml").write_text("name: rm\nkind: rolling_mean\n", "utf-8")
    _write_aliases(tmp_path / "model_id_aliases.yaml", [])
    assert list(load_model_specs(tmp_path)) == ["rm"]


def test_without_data_sources_restores_pre_move_identity() -> None:
    plain, moved = _plain()["move"], _moved()["move"]
    assert spec_hash(moved) != spec_hash(plain)
    restored = without_data_sources(moved)
    assert spec_hash(restored) == spec_hash(plain)
    assert restored.model_id == plain.model_id
    row = expected_model_id_alias("move", moved)
    assert (row.old_model_id, row.old_spec_hash) == (plain.model_id, spec_hash(plain))
    assert (row.new_model_id, row.new_spec_hash) == (moved.model_id, spec_hash(moved))


def test_exact_alias_row_accepts_the_move(tmp_path: Path) -> None:
    specs, lock, row = _migrated(tmp_path)
    aliases = _write_aliases(tmp_path / "aliases.yaml", [row])
    baseline = registry_hashes(_plain())
    check_model_id_aliases(
        specs=specs, lock_path=lock, aliases_path=aliases, baseline=baseline
    )


def test_move_without_alias_row_fails(tmp_path: Path) -> None:
    specs, lock, _ = _migrated(tmp_path)
    aliases = _write_aliases(tmp_path / "aliases.yaml", [])
    check_model_id_aliases(specs=specs, lock_path=lock, aliases_path=aliases)
    with pytest.raises(AssertionError, match="'move' moved without an alias row"):
        check_model_id_aliases(
            specs=specs,
            lock_path=lock,
            aliases_path=aliases,
            baseline=registry_hashes(_plain()),
        )


@pytest.mark.parametrize(
    "field", ["old_model_id", "old_spec_hash", "new_model_id", "new_spec_hash"]
)
def test_edited_alias_row_fails(tmp_path: Path, field: str) -> None:
    specs, lock, row = _migrated(tmp_path)
    flipped = "0" if row[field][-1] != "0" else "1"
    row[field] = row[field][:-1] + flipped
    aliases = _write_aliases(tmp_path / "aliases.yaml", [row])
    with pytest.raises(AssertionError, match="alias 'move' must be"):
        check_model_id_aliases(specs=specs, lock_path=lock, aliases_path=aliases)


def test_lock_must_pin_the_new_hash(tmp_path: Path) -> None:
    specs, _, row = _migrated(tmp_path)
    stale = write_registry_lock(tmp_path / "stale.lock.yaml", specs=_plain())
    aliases = _write_aliases(tmp_path / "aliases.yaml", [row])
    with pytest.raises(AssertionError, match="lock must pin 'move'"):
        check_model_id_aliases(specs=specs, lock_path=stale, aliases_path=aliases)


def test_alias_for_unknown_spec_fails(tmp_path: Path) -> None:
    specs, lock, row = _migrated(tmp_path)
    aliases = _write_aliases(tmp_path / "aliases.yaml", [{**row, "name": "gone"}])
    with pytest.raises(AssertionError, match="'gone' names no registered spec"):
        check_model_id_aliases(specs=specs, lock_path=lock, aliases_path=aliases)


def test_baseline_names_without_a_spec_are_skipped(tmp_path: Path) -> None:
    specs, lock, row = _migrated(tmp_path)
    aliases = _write_aliases(tmp_path / "aliases.yaml", [row])
    baseline = {**registry_hashes(_plain()), "retired": "f" * 64}
    check_model_id_aliases(
        specs=specs, lock_path=lock, aliases_path=aliases, baseline=baseline
    )


# --- loader ------------------------------------------------------------------


@pytest.mark.parametrize("body", ["[]\n", "aliases: {}\n", "schema_version: 1\n"])
def test_loader_requires_an_aliases_list(tmp_path: Path, body: str) -> None:
    path = tmp_path / "aliases.yaml"
    path.write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="aliases list"):
        load_model_id_aliases(path)


def _row(name: str, seed: str) -> dict[str, str]:
    return {
        "name": name,
        "old_model_id": seed * 16,
        "old_spec_hash": seed * 64,
        "new_model_id": "e" * 16,
        "new_spec_hash": "e" * 64,
    }


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([_row("a", "a"), _row("a", "b")], "name appears twice"),
        ([_row("a", "a"), _row("b", "a")], "old_model_id appears twice"),
        (
            [
                _row("a", "a"),
                {
                    **_row("b", "b"),
                    "old_spec_hash": "a" * 64,
                    "new_spec_hash": "f" * 64,
                },
            ],
            "maps to two new spec_hashes",
        ),
        ([_row("a", "e")], "'a' did not move"),
        ([{**_row("a", "a"), "new_spec_hash": "a" * 64}], "'a' did not move"),
    ],
)
def test_loader_rejects_bad_rows(
    tmp_path: Path, rows: list[dict[str, str]], match: str
) -> None:
    path = _write_aliases(tmp_path / "aliases.yaml", rows)
    with pytest.raises(ValueError, match=match):
        load_model_id_aliases(path)


def test_known_aliases_share_an_old_spec_hash_and_move_together(
    tmp_path: Path,
) -> None:
    """Names that hashed alike before F1 keep one old -> new hash mapping."""
    rows = [_row("a", "a"), {**_row("b", "b"), "old_spec_hash": "a" * 64}]
    loaded = load_model_id_aliases(_write_aliases(tmp_path / "aliases.yaml", rows))
    assert [row.name for row in loaded] == ["a", "b"]
    assert canonical_model_id("a" * 64, loaded) == "e" * 64
    assert canonical_model_id("b" * 16, loaded) == "e" * 16


@pytest.mark.parametrize(
    "bad",
    [
        {"old_model_id": "A" * 16},
        {"old_spec_hash": "a" * 63},
        {"name": ""},
        {"extra": "x"},
    ],
)
def test_alias_row_shape_is_strict(bad: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        ModelIdAlias.model_validate({**_row("a", "a"), **bad})


# --- canonical_model_id ------------------------------------------------------


def test_canonical_model_id_resolves_old_ids_and_hashes() -> None:
    rows = [ModelIdAlias.model_validate(_row("a", "a"))]
    assert canonical_model_id("a" * 16, rows) == "e" * 16
    assert canonical_model_id("a" * 64, rows) == "e" * 64
    assert canonical_model_id("e" * 16, rows) == "e" * 16
    assert canonical_model_id("b" * 16, rows) == "b" * 16


def test_canonical_model_id_defaults_to_committed_map() -> None:
    assert canonical_model_id("0123456789abcdef") == "0123456789abcdef"
