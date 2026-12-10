"""Model specs load from YAML and record their identity once."""

import json
import subprocess
from pathlib import Path

import pytest
import yaml

from fplt.models.spec import (
    ModelSpec,
    _installed_package_version,  # pyright: ignore[reportPrivateUsage]
    _package_version,  # pyright: ignore[reportPrivateUsage]
    _parse_spec_yaml,  # pyright: ignore[reportPrivateUsage]
    artifact_dir,
    deep_merge,
    git_sha,
    load_model_specs,
    save_spec,
)
from fplt.models.spec_identity import canonical_model_id, without_data_sources
from fplt.types import GWKey

# Extends-fork model_ids for package 0.1.0 (parent dc_layered_v4 params).
# Update when intentional parent param changes land (e.g. calibrate_chance_flags).
# FDB-267: forks retargeted from pre-CS v3 → v4; resolved hashes track parent.
_FORK_MODEL_IDS = {
    "dc_layered_nopens_v1": "a7cda12921319ff7",
    "dc_layered_nodefcon_v1": "e6d154082f36a186",
    "dc_layered_odds_v1": "1f2f8ec99771e82c",
    "dc_layered_nocs_v1": "d5459f59f887fc2a",
}
_PRE_DEFCON_RATE_V2_MODEL_ID = "b12aad1575ff0d34"
_PRE_CS_V3_MODEL_ID = "30367a901721a5d6"


def test_loaded_spec_matches_the_object_and_includes_package_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = load_model_specs()["rolling_mean_v1"]
    assert spec.kind == "rolling_mean"
    assert spec.params["window"] == 5
    built = ModelSpec(
        name="rolling_mean_v1",
        kind="rolling_mean",
        params={"window": 5},
        data_sources=spec.data_sources,
    )
    original = spec.model_id
    assert original == built.model_id
    monkeypatch.setattr("fplt.models.spec._package_version", lambda: "9.9.9")
    assert spec.model_id != original


def test_load_rejects_a_duplicate_name(tmp_path: Path) -> None:
    body = "name: same\nkind: rolling_mean\n"
    (tmp_path / "a.yaml").write_text(body, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(body, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_model_specs(tmp_path)


def test_load_rejects_a_file_that_is_not_a_mapping(tmp_path: Path) -> None:
    (tmp_path / "notes.yaml").write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_model_specs(tmp_path)


def test_package_version_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """``load_model_specs`` / ``model_id`` must not stat package metadata per call."""
    from fplt.models import spec as spec_module

    calls = {"n": 0}
    real = spec_module.version

    def counting(name: str) -> str:
        calls["n"] += 1
        return real(name)

    _installed_package_version.cache_clear()
    monkeypatch.setattr("fplt.models.spec.version", counting)
    assert _package_version() == _package_version() == real("fplt")
    assert calls["n"] == 1
    info = _installed_package_version.cache_info()
    assert (info.misses, info.hits) == (1, 1)


def test_repeated_loads_parse_each_file_once(tmp_path: Path) -> None:
    # Re-parsing every YAML on each call made load_model_specs ~90% of
    # experiment test time (pytest suite 664s -> 1718s nightly).
    (tmp_path / "a.yaml").write_text("name: a\nkind: rolling_mean\n", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("name: b\nkind: rolling_mean\n", encoding="utf-8")
    _parse_spec_yaml.cache_clear()
    for _ in range(3):
        assert set(load_model_specs(tmp_path)) == {"a", "b"}
    info = _parse_spec_yaml.cache_info()
    assert (info.misses, info.hits) == (2, 4)


def test_cached_parse_is_not_shared_with_loaded_specs(tmp_path: Path) -> None:
    body = "name: a\nkind: rolling_mean\nparams:\n  nested:\n    window: 5\n"
    (tmp_path / "a.yaml").write_text(body, encoding="utf-8")
    first = load_model_specs(tmp_path)["a"]
    first.params["nested"]["window"] = 99
    assert load_model_specs(tmp_path)["a"].params["nested"] == {"window": 5}


def test_an_edited_file_is_parsed_again(tmp_path: Path) -> None:
    path = tmp_path / "a.yaml"
    path.write_text("name: a\nkind: rolling_mean\n", encoding="utf-8")
    assert load_model_specs(tmp_path)["a"].params == {}
    path.write_text(
        "name: a\nkind: rolling_mean\nparams:\n  window: 3\n", encoding="utf-8"
    )
    assert load_model_specs(tmp_path)["a"].params == {"window": 3}


def test_libyaml_parse_matches_safe_load_on_every_spec() -> None:
    folder = Path(__file__).resolve().parents[2] / "configs" / "models"
    paths = sorted(folder.glob("*.yaml"))
    assert paths
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert _parse_spec_yaml(text) == yaml.safe_load(text), path.name


def test_load_missing_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_specs(tmp_path / "missing")


def test_nested_component_round_trips(tmp_path: Path) -> None:
    (tmp_path / "layered.yaml").write_text(
        "\n".join(
            [
                "name: layered",
                "kind: composite",
                "components:",
                "  score:",
                "    name: dc",
                "    kind: dixon_coles",
                "    params:",
                "      rho: -0.05",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    spec = load_model_specs(tmp_path)["layered"]
    assert spec.components["score"].params["rho"] == -0.05
    assert spec.components["score"].model_id != spec.model_id


def test_save_spec_writes_identity_once(tmp_path: Path) -> None:
    spec = ModelSpec(name="rolling_mean_v1", kind="rolling_mean", params={"window": 5})
    as_of = GWKey("2024-25", 2)
    dest = save_spec(tmp_path, spec, as_of)
    assert dest == artifact_dir(tmp_path, spec, as_of)
    assert dest.name == "as_of=2024-25_gw02"
    written = json.loads((dest / "spec.json").read_text(encoding="utf-8"))
    assert written["name"] == "rolling_mean_v1"
    assert (dest / "git_sha.txt").read_text(encoding="utf-8").strip() == git_sha()
    with pytest.raises(FileExistsError):
        save_spec(tmp_path, spec, as_of)


def test_git_sha_is_unknown_when_git_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        raise subprocess.CalledProcessError(1, "git")

    monkeypatch.setattr("fplt.models.spec.subprocess.run", _fail)
    assert git_sha() == "unknown"


def test_git_sha_is_unknown_when_output_is_blank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _blank(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["git"], returncode=0, stdout="\n")

    monkeypatch.setattr("fplt.models.spec.subprocess.run", _blank)
    assert git_sha() == "unknown"


def test_deep_merge_nested_dicts_and_replaces_lists() -> None:
    merged = deep_merge(
        {"a": 1, "nested": {"x": 1, "y": 2}, "items": [1, 2]},
        {"nested": {"y": 9, "z": 3}, "items": [3], "b": 2},
    )
    assert merged == {
        "a": 1,
        "nested": {"x": 1, "y": 9, "z": 3},
        "items": [3],
        "b": 2,
    }
    # Base is not mutated via shared nested refs from the override.
    override = {"nested": {"y": 0}}
    deep_merge({"nested": {"y": 1}}, override)
    assert override == {"nested": {"y": 0}}


def test_deep_merge_replaces_when_kind_changes() -> None:
    """Swapping a component kind must not leak the parent's params."""
    merged = deep_merge(
        {
            "components": {
                "involvement": {
                    "name": "involvement_xg_v1",
                    "kind": "involvement_xg",
                    "params": {"window": 10, "xg_blend": 0.7},
                }
            }
        },
        {
            "components": {
                "involvement": {
                    "name": "involvement_shares_v1",
                    "kind": "involvement_shares",
                    "params": {"window": 10, "shrinkage": 5},
                }
            }
        },
    )
    assert merged["components"]["involvement"] == {
        "name": "involvement_shares_v1",
        "kind": "involvement_shares",
        "params": {"window": 10, "shrinkage": 5},
    }


def test_shares_fork_does_not_keep_xg_blend() -> None:
    """``dc_layered_shares_v2`` swaps kind; parent ``xg_blend`` must not remain."""
    shares = load_model_specs()["dc_layered_shares_v2"].components["involvement"]
    assert shares.kind == "involvement_shares"
    assert "xg_blend" not in shares.params


def test_extends_forks_preserve_pre_migration_model_ids() -> None:
    specs = load_model_specs()
    for name, expected in _FORK_MODEL_IDS.items():
        # F1 (step 28) moved the ids; each old id is the alias of the new one.
        assert without_data_sources(specs[name]).model_id == expected, name
        assert canonical_model_id(expected) == specs[name].model_id, name


def test_dc_layered_v2_keeps_pre_defcon_rate_model_id() -> None:
    """Boards from before 4d715b5 used this hash under the name dc_layered_v2."""
    specs = load_model_specs()
    v2 = specs["dc_layered_v2"]
    # F1 (step 28) moved the id; the old hash is the alias of the new one.
    assert without_data_sources(v2).model_id == _PRE_DEFCON_RATE_V2_MODEL_ID
    assert canonical_model_id(_PRE_DEFCON_RATE_V2_MODEL_ID) == v2.model_id
    assert specs["dc_layered_v3"].model_id != _PRE_DEFCON_RATE_V2_MODEL_ID
    assert specs["dc_layered_v3"].components["other"].params["defcon_mode"] == "rate"


def test_dc_layered_v3_keeps_pre_cs_model_id() -> None:
    """CS keep audits used this hash under the name dc_layered_v3 (FDB-267)."""
    specs = load_model_specs()
    v3 = specs["dc_layered_v3"]
    # F1 (step 28) moved the id; the old hash is the alias of the new one.
    assert without_data_sources(v3).model_id == _PRE_CS_V3_MODEL_ID
    assert canonical_model_id(_PRE_CS_V3_MODEL_ID) == v3.model_id
    v3_score = specs["dc_layered_v3"].components["score"]
    assert "market_cs_strength" not in v3_score.params
    assert specs["dc_layered_v4"].model_id != _PRE_CS_V3_MODEL_ID
    v4_score = specs["dc_layered_v4"].components["score"]
    assert v4_score.params["market_cs_strength"] == 0.5


def test_extends_forks_match_manual_full_merge() -> None:
    specs = load_model_specs()
    parent = specs["dc_layered_v4"].model_dump(mode="json")
    expected = {
        "dc_layered_nopens_v1": deep_merge(
            parent,
            {
                "name": "dc_layered_nopens_v1",
                "components": {
                    "involvement": {
                        "name": "involvement_xg_nopens_v1",
                        "params": {"use_penalties_order": False},
                    }
                },
            },
        ),
        "dc_layered_nodefcon_v1": deep_merge(
            parent,
            {
                "name": "dc_layered_nodefcon_v1",
                "components": {
                    "other": {
                        "name": "other_player_nodefcon_v1",
                        "params": {"use_defensive_contribution": False},
                    }
                },
            },
        ),
        "dc_layered_odds_v1": deep_merge(
            parent,
            {
                "name": "dc_layered_odds_v1",
                "components": {
                    "score": {
                        "name": "dixon_coles_odds_v1",
                        "params": {"market_prior_strength": 1.0},
                    }
                },
            },
        ),
        "dc_layered_nocs_v1": deep_merge(
            parent,
            {
                "name": "dc_layered_nocs_v1",
                "components": {
                    "score": {
                        "name": "dixon_coles_v2",
                        "params": {"market_cs_strength": 0.0},
                    }
                },
            },
        ),
    }
    # Written out in full in F1 (step 28): the lever slot's data_sources leave
    # out reads the lever turns off; everything else must match the merge.
    lever_slot = {"dc_layered_nopens_v1": "involvement", "dc_layered_nocs_v1": "score"}
    for name, raw in expected.items():
        want, got = ModelSpec.model_validate(raw), specs[name]
        if name in lever_slot:
            assert got.data_sources == want.data_sources
            for slot, child in got.components.items():
                if slot != lever_slot[name]:
                    assert child == want.components[slot]
            want, got = without_data_sources(want), without_data_sources(got)
        assert got.model_dump(mode="json") == want.model_dump(mode="json")


def test_load_resolves_extends_in_a_custom_directory(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "base",
                "kind": "rolling_mean",
                "params": {"window": 5, "extra": 1},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "fork.yaml").write_text(
        yaml.safe_dump(
            {
                "name": "fork",
                "extends": "base",
                "overrides": {"params": {"window": 7}},
            }
        ),
        encoding="utf-8",
    )
    specs = load_model_specs(tmp_path)
    assert specs["fork"].params == {"window": 7, "extra": 1}
    assert specs["fork"].kind == "rolling_mean"
    assert specs["base"].params["window"] == 5


def test_load_rejects_missing_extends_target(tmp_path: Path) -> None:
    (tmp_path / "fork.yaml").write_text(
        "name: fork\nextends: missing\noverrides: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="extends target"):
        load_model_specs(tmp_path)


def test_load_resolves_multi_level_extends_chain(tmp_path: Path) -> None:
    (tmp_path / "a_leaf.yaml").write_text(
        "name: leaf\nextends: mid\noverrides:\n  params:\n    window: 9\n  seed: 3\n",
        encoding="utf-8",
    )
    (tmp_path / "b_mid.yaml").write_text(
        "name: mid\nextends: base\noverrides:\n  params:\n    window: 7\n"
        "    extra: 2\n",
        encoding="utf-8",
    )
    (tmp_path / "c_base.yaml").write_text(
        "name: base\nkind: rolling_mean\nparams:\n  window: 5\n  keep: 1\n",
        encoding="utf-8",
    )
    specs = load_model_specs(tmp_path)
    assert specs["base"].params == {"window": 5, "keep": 1}
    assert specs["mid"].params == {"window": 7, "extra": 2, "keep": 1}
    assert specs["leaf"].params == {"window": 9, "extra": 2, "keep": 1}
    assert specs["leaf"].seed == 3
    assert specs["leaf"].kind == "rolling_mean"
    # A chain resolves to the same spec as a full copy (model_id identity).
    full = ModelSpec(
        name="leaf",
        kind="rolling_mean",
        params={"window": 9, "extra": 2, "keep": 1},
        seed=3,
    )
    assert specs["leaf"].model_id == full.model_id


def test_load_rejects_extends_cycle(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(
        "name: a\nextends: b\noverrides: {}\n", encoding="utf-8"
    )
    (tmp_path / "b.yaml").write_text(
        "name: b\nextends: c\noverrides: {}\n", encoding="utf-8"
    )
    (tmp_path / "c.yaml").write_text(
        "name: c\nextends: a\noverrides: {}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"extends cycle \(a -> b -> c -> a\)"):
        load_model_specs(tmp_path)


def test_load_rejects_self_extends(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(
        "name: a\nextends: a\noverrides: {}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"extends cycle \(a -> a\)"):
        load_model_specs(tmp_path)


def test_load_reports_missing_target_deep_in_chain(tmp_path: Path) -> None:
    (tmp_path / "leaf.yaml").write_text(
        "name: leaf\nextends: mid\noverrides: {}\n", encoding="utf-8"
    )
    (tmp_path / "mid.yaml").write_text(
        "name: mid\nextends: gone\noverrides: {}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match=r"mid\.yaml: extends target 'gone'"):
        load_model_specs(tmp_path)


def test_load_rejects_bad_parent_overrides_in_chain(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "name: base\nkind: rolling_mean\n", encoding="utf-8"
    )
    (tmp_path / "mid.yaml").write_text(
        "name: mid\nextends: base\noverrides: [1]\n", encoding="utf-8"
    )
    (tmp_path / "leaf.yaml").write_text(
        "name: leaf\nextends: mid\noverrides: {}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="overrides must be a mapping"):
        load_model_specs(tmp_path)


def test_load_rejects_overrides_without_extends(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text(
        "name: bad\nkind: rolling_mean\noverrides:\n  params:\n    window: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overrides.*extends"):
        load_model_specs(tmp_path)


def test_load_rejects_unexpected_keys_on_extends_fork(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "name: base\nkind: rolling_mean\n",
        encoding="utf-8",
    )
    (tmp_path / "fork.yaml").write_text(
        "name: fork\nextends: base\nkind: rolling_mean\noverrides: {}\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="unexpected keys"):
        load_model_specs(tmp_path)


def test_load_rejects_empty_name(tmp_path: Path) -> None:
    (tmp_path / "bad.yaml").write_text(
        "name: ''\nkind: rolling_mean\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty string name"):
        load_model_specs(tmp_path)


def test_loader_does_not_import_omegaconf() -> None:
    import fplt.models.spec as spec_mod

    assert not hasattr(spec_mod, "OmegaConf")
    assert "omegaconf" not in dir(spec_mod)


def test_stacked_gbm_members_expand_like_forecast_combine(tmp_path: Path) -> None:
    (tmp_path / "base.yaml").write_text(
        "name: base\nkind: rolling_mean\nparams:\n  window: 5\n", encoding="utf-8"
    )
    (tmp_path / "stack.yaml").write_text(
        "name: stack\nkind: stacked_gbm\nparams:\n  members: [base]\n  stack_gws: 2\n",
        encoding="utf-8",
    )
    spec = load_model_specs(tmp_path)["stack"]
    assert list(spec.components) == ["base"]
    assert spec.params == {"stack_gws": 2}


@pytest.mark.parametrize(
    ("member_kind", "match"),
    [("stacked_gbm", "cannot be stacked_gbm"), ("forecast_combine", "cannot be")],
)
def test_ensemble_members_cannot_be_ensembles(
    tmp_path: Path, member_kind: str, match: str
) -> None:
    (tmp_path / "inner.yaml").write_text(
        f"name: inner\nkind: {member_kind}\ncomponents:\n"
        "  x: {name: x, kind: rolling_mean}\n",
        encoding="utf-8",
    )
    (tmp_path / "outer.yaml").write_text(
        "name: outer\nkind: stacked_gbm\nparams:\n  members: [inner]\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        load_model_specs(tmp_path)


def test_stacked_gbm_without_members_or_components_is_rejected(
    tmp_path: Path,
) -> None:
    (tmp_path / "outer.yaml").write_text(
        "name: outer\nkind: stacked_gbm\nparams: {}\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="stacked_gbm needs params.members"):
        load_model_specs(tmp_path)
