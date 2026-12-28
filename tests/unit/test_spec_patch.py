"""Patched ModelSpec arms (B3c): deterministic names, materialise, mint."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fplt.models import spec_patch as spec_patch_mod
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import (
    check_registry_lock,
    default_registry_lock_path,
    load_registry_lock,
    render_registry_lock,
    spec_hash,
)
from fplt.models.spec_patch import (
    SpecPatch,
    SpecPatchError,
    expand_patch,
    is_patched_name,
    materialise_patch,
    mint_patched_arm,
    patched_spec_name,
    render_minted_spec,
)
from tests.spec_files import hand_written_specs_with

_PATH = "components.involvement.params.penalty_bonus"


def test_expand_patch_nests_dotted_keys() -> None:
    assert expand_patch({"a.b.c": 1, "a.d": 2, "e": {"f": 3}}) == {
        "a": {"b": {"c": 1}, "d": 2},
        "e": {"f": 3},
    }


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"a..b": 1}, "empty path segment"),
        ({"a": 1, "a.b": 2}, "conflicts with a leaf"),
        ({"a.b": 1, "a": {"b": 2}}, "more than once"),
    ],
)
def test_expand_patch_rejects_bad_keys(patch: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        expand_patch(patch)


def test_patched_name_is_deterministic_and_spelling_independent() -> None:
    dotted = patched_spec_name("dc_layered_v4", {_PATH: 0.0})
    nested = patched_spec_name(
        "dc_layered_v4",
        {"components": {"involvement": {"params": {"penalty_bonus": 0.0}}}},
    )
    assert dotted == nested
    assert dotted.startswith("dc_layered_v4__p")
    assert is_patched_name(dotted)
    assert patched_spec_name("dc_layered_v4", {_PATH: 0.1}) != dotted
    assert patched_spec_name("dc_layered_v3", {_PATH: 0.0}) != dotted
    assert not is_patched_name("dc_layered_v4")
    assert not is_patched_name("x__pnothex12345")
    assert not is_patched_name("__p0123456789ab")


def test_spec_patch_validation() -> None:
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.0})
    assert arm.name == patched_spec_name("dc_layered_v4", {_PATH: 0.0})
    with pytest.raises(ValueError, match="itself a patched arm"):
        SpecPatch(base=arm.name, patch={_PATH: 0.1})
    with pytest.raises(ValueError, match="may not set"):
        SpecPatch(base="dc_layered_v4", patch={"name": "x"})
    with pytest.raises(ValueError, match="at least 1 item"):
        SpecPatch(base="dc_layered_v4", patch={})


def test_materialise_patch_builds_arm_in_memory() -> None:
    specs = load_model_specs()
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.0})
    model = materialise_patch(arm, specs)
    base = specs["dc_layered_v4"]
    assert model.name == arm.name
    assert model.components["involvement"].params["penalty_bonus"] == 0.0
    assert model.components["score"] == base.components["score"]
    assert spec_hash(model) != spec_hash(base)
    # Same patch → same identity (artifact path / seed_for use model_id).
    again = materialise_patch(
        SpecPatch(base="dc_layered_v4", patch={_PATH: 0.0}), specs
    )
    assert again.model_id == model.model_id
    assert spec_hash(again) == spec_hash(model)


def test_materialise_patch_equals_registered_fork_hash() -> None:
    """A patch reproducing a registered fork has that fork's spec_hash."""
    specs = load_model_specs()
    fork = specs["dc_layered_pen_dose_0_v1"]
    base = specs["dc_layered_pen_fallback_v1"]
    assert fork.components["involvement"].params["penalty_bonus"] == 0.0
    arm = SpecPatch(base=base.name, patch={_PATH: 0.0})
    assert spec_hash(materialise_patch(arm, specs)) == spec_hash(fork)


def test_materialise_patch_errors() -> None:
    specs = load_model_specs()
    with pytest.raises(SpecPatchError, match="not found"):
        materialise_patch(SpecPatch(base="nope", patch={_PATH: 0.0}), specs)
    with pytest.raises(SpecPatchError, match="no-op"):
        materialise_patch(SpecPatch(base="dc_layered_v4", patch={_PATH: 0.3}), specs)
    # A declaration-only patch predicts the same (owner decision 2026-12-07).
    sources = "components.score.data_sources.match_odds.predict_coverage"
    with pytest.raises(SpecPatchError, match="no-op"):
        materialise_patch(SpecPatch(base="dc_layered_v4", patch={sources: 0.95}), specs)
    with pytest.raises(SpecPatchError, match="invalid"):
        materialise_patch(SpecPatch(base="dc_layered_v4", patch={_PATH: "lots"}), specs)
    with pytest.raises(SpecPatchError, match="invalid"):
        materialise_patch(
            SpecPatch(
                base="dc_layered_v4",
                patch={"components.involvement.params.not_a_param": 1},
            ),
            specs,
        )


def test_render_minted_spec_round_trips(tmp_path: Path) -> None:
    specs = load_model_specs()
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.0})
    text = render_minted_spec(arm, "dc_layered_pen0_minted_v1")
    body = yaml.safe_load(text)
    assert body["extends"] == "dc_layered_v4"
    models = _copy_models(tmp_path / "models")
    (models / "dc_layered_pen0_minted_v1.yaml").write_text(text, encoding="utf-8")
    minted = load_model_specs(models)["dc_layered_pen0_minted_v1"]
    assert spec_hash(minted) == spec_hash(materialise_patch(arm, specs))
    with pytest.raises(SpecPatchError, match="plain spec name"):
        render_minted_spec(arm, arm.name)
    with pytest.raises(SpecPatchError, match="plain spec name"):
        render_minted_spec(arm, "")


def _copy_models(dest: Path) -> Path:
    src = default_registry_lock_path().parent
    dest.mkdir()
    for path in src.glob("*.yaml"):
        (dest / path.name).write_text(path.read_text(encoding="utf-8"))
    return dest


def test_committed_lock_renders_byte_for_byte() -> None:
    """Minting rewrites the lock via render; existing lines must not move."""
    lock = default_registry_lock_path()
    assert render_registry_lock(load_registry_lock(lock)) == lock.read_text(
        encoding="utf-8"
    )


def test_mint_patched_arm_writes_spec_and_lock(tmp_path: Path) -> None:
    models = _copy_models(tmp_path / "models")
    lock = models / "registry.lock.yaml"
    before = load_registry_lock(lock)
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.05})
    minted = mint_patched_arm(arm, "dc_layered_pen005_v1", models_dir=models)
    assert minted.spec_path == models / "dc_layered_pen005_v1.yaml"
    after = load_registry_lock(lock)
    assert {k: v for k, v in after.items() if k != "dc_layered_pen005_v1"} == before
    assert after["dc_layered_pen005_v1"] == minted.spec_hash
    specs = load_model_specs(models)
    assert minted.spec_hash == spec_hash(materialise_patch(arm, specs))
    check_registry_lock(specs=specs, lock_path=lock)
    with pytest.raises(FileExistsError):
        mint_patched_arm(arm, "dc_layered_pen005_v1", models_dir=models)


def test_minting_a_flagged_arm_trips_no_spec_file_guard(tmp_path: Path) -> None:
    """Regression (workflow): CI failed on every challenger that kept a flag.

    The ``club_as_of_match`` guards listed the files allowed to set it, so a
    minted winner that inherits the flag failed them on its own branch.
    """
    flag = "club_as_of_match"
    models = _copy_models(tmp_path / "models")
    before = hand_written_specs_with(flag, models)
    assert "dc_layered_lgbm_minutes_v4.yaml" in before
    arm = SpecPatch(
        base="dc_layered_v4", patch={f"components.minutes.params.{flag}": True}
    )
    minted = mint_patched_arm(arm, "dc_layered_v4_k0", models_dir=models)
    assert flag in minted.spec_path.read_text(encoding="utf-8")
    assert hand_written_specs_with(flag, models) == before


def test_mint_patched_arm_refuses_existing_file(tmp_path: Path) -> None:
    models = _copy_models(tmp_path / "models")
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.05})
    (models / "fresh_v1.yaml.txt").write_text("x", encoding="utf-8")
    target = models / "fresh_v1.yaml"
    target.write_text("name: other\nkind: rolling_mean\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        mint_patched_arm(arm, "fresh_v1", models_dir=models)


def test_mint_patched_arm_rolls_back_on_hash_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models = _copy_models(tmp_path / "models")
    lock_text = (models / "registry.lock.yaml").read_text(encoding="utf-8")
    arm = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.05})
    monkeypatch.setattr(
        spec_patch_mod,
        "render_minted_spec",
        lambda _patch, name: f"name: {name}\nextends: dc_layered_v3\noverrides: {{}}\n",
    )
    with pytest.raises(SpecPatchError, match="not pinned"):
        mint_patched_arm(arm, "mismatch_v1", models_dir=models)
    assert not (models / "mismatch_v1.yaml").exists()
    assert (models / "registry.lock.yaml").read_text(encoding="utf-8") == lock_text
