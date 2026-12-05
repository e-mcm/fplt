"""EvalSpec arms as in-memory patches (B3c): load, submit, stage 1, mint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from fplt.backtest.exp_run import (
    run_experiment,
    treatment_patches_from_eval,
    validate_eval_spec,
)
from fplt.backtest.promote_eval import (
    EvalSpec,
    eval_spec_models,
    plan_promote_eval,
    preflight_promote_eval,
)
from fplt.cli import main
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import load_registry_lock, spec_hash
from fplt.models.spec_patch import SpecPatch, materialise_patch, patched_spec_name
from fplt.store.experiment_submit import load_eval_ref
from fplt.store.experiments import load_experiment_manifest
from tests.unit.test_exp_run import _league, _skip_structural_checks, _write_eval

_BLEND = "components.minutes.params.logistic_blend"
_PATCH = {"base": "dc_layered_v4", "patch": {_BLEND: 0.8}}
_NAME = patched_spec_name("dc_layered_v4", {_BLEND: 0.8})
_DOSE09 = {"base": "dc_layered_v4", "patch": {_BLEND: 0.9}}
_DOSE09_NAME = patched_spec_name("dc_layered_v4", {_BLEND: 0.9})


def _patched_eval(folder: Path, name: str = "patched_stage1", **extra: Any) -> Path:
    path = _write_eval(folder, name=name)
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["treatment"] = _PATCH
    payload.update(extra)
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_inline_patch_becomes_deterministic_name(tmp_path: Path) -> None:
    folder = tmp_path / "evals"
    folder.mkdir()
    _patched_eval(
        folder,
        dose_arms=[{"base": "dc_layered_v4", "patch": {_BLEND: 0.9}}],
        baselines=["dc_layered_v3"],
    )
    spec = load_eval_ref("patched_stage1", evals_dir=folder)
    dose = patched_spec_name("dc_layered_v4", {_BLEND: 0.9})
    assert spec.treatment == _NAME
    assert spec.dose_arms == [dose]
    assert spec.baselines == ["dc_layered_v3"]
    assert set(spec.patched_arms) == {_NAME, dose}
    # A dump round-trips to the same spec (eval_spec_hash stays stable).
    again = EvalSpec.model_validate(spec.model_dump(mode="json"))
    assert again == spec
    models = eval_spec_models(spec)
    assert models[_NAME].components["minutes"].params["logistic_blend"] == 0.8
    assert models["dc_layered_v3"] == load_model_specs()["dc_layered_v3"]
    patches, labels = treatment_patches_from_eval(spec)
    assert labels == ["treatment", dose, "dc_layered_v3"]
    assert patches[0]["model"] == models[_NAME]
    assert patches[2] == {"model": "dc_layered_v3"}


def _base_payload(tmp_path: Path) -> dict[str, Any]:
    folder = tmp_path / "evals"
    folder.mkdir(exist_ok=True)
    return yaml.safe_load(_write_eval(folder, name="base").read_text())


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (
            lambda p: p.update(
                patched_arms={"wrong__p000000000000": _PATCH}, treatment=_PATCH
            ),
            "does not match its patch",
        ),
        (
            lambda p: p.update(patched_arms={_NAME: _PATCH}),
            "not treatment or an arm",
        ),
        (
            lambda p: p.update(
                control=_NAME, treatment="dc_layered_v2", dose_arms=[_PATCH]
            ),
            "control must be a registered ModelSpec",
        ),
    ],
)
def test_patched_arms_consistency_errors(
    tmp_path: Path, mutate: Any, match: str
) -> None:
    payload = _base_payload(tmp_path)
    mutate(payload)
    with pytest.raises(ValueError, match=match):
        EvalSpec.model_validate(payload)


def test_non_mapping_inputs_pass_through_validation(tmp_path: Path) -> None:
    payload = _base_payload(tmp_path)
    payload["patched_arms"] = ["bad"]
    with pytest.raises(ValueError, match="valid dictionary"):
        EvalSpec.model_validate(payload)
    with pytest.raises(ValueError, match="valid dictionary"):
        EvalSpec.model_validate("not a mapping")


def test_promote_eval_plan_warns_and_preflight_fails_on_patched_arms(
    tmp_path: Path,
) -> None:
    folder = tmp_path / "evals"
    folder.mkdir()
    _patched_eval(folder)
    spec = load_eval_ref("patched_stage1", evals_dir=folder)
    plan = plan_promote_eval(spec)
    assert any("fplt exp run" in w for w in plan.warnings)
    assert not any("not found" in w for w in plan.warnings)
    preflight = preflight_promote_eval(
        spec, plan, data_dir=tmp_path / "data", allow_dirty=True
    )
    assert not preflight.ok
    assert any("fplt spec mint" in f for f in preflight.failures)


def test_unmaterialisable_patch_reported(tmp_path: Path) -> None:
    folder = tmp_path / "evals"
    folder.mkdir()
    _patched_eval(
        folder, name="noop", treatment={"base": "dc_layered_v4", "patch": {_BLEND: 0.5}}
    )
    spec = load_eval_ref("noop", evals_dir=folder)
    plan = plan_promote_eval(spec)
    assert any("no-op" in w for w in plan.warnings)
    preflight = preflight_promote_eval(
        spec, plan, data_dir=tmp_path / "data", allow_dirty=True
    )
    assert any("no-op" in f for f in preflight.failures)


def test_validate_eval_spec_materialises_patched_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--validate-only`` resolves a patched arm and rejects a no-op patch."""
    folder = tmp_path / "evals"
    folder.mkdir()
    _patched_eval(folder)
    _skip_structural_checks(monkeypatch)
    assert validate_eval_spec(load_eval_ref("patched_stage1", evals_dir=folder)) == (
        "minutes"
    )
    _patched_eval(
        folder, name="noop", treatment={"base": "dc_layered_v4", "patch": {_BLEND: 0.5}}
    )
    with pytest.raises(ValueError, match="no-op"):
        validate_eval_spec(load_eval_ref("noop", evals_dir=folder))


def test_exp_run_patched_treatment_e2e(tmp_path: Path) -> None:
    """A patched arm submits, screens and records like a registered spec."""
    data_dir = _league(tmp_path)
    folder = tmp_path / "evals"
    folder.mkdir()
    _patched_eval(folder)
    result = run_experiment(
        data_dir,
        "patched_stage1",
        evals_dir=folder,
        batch_id="batch_20261129T020000Z_patchd",
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_patched",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    treatment = next(a for a in manifest.arms if a.arm == "treatment")
    arm = materialise_patch(
        SpecPatch(base="dc_layered_v4", patch={_BLEND: 0.8}), load_model_specs()
    )
    assert treatment.spec_label == _NAME
    assert treatment.spec_hash == spec_hash(arm)
    stage2 = result.arm_models["treatment"]
    assert stage2.components["minutes"].params["logistic_blend"] == 0.8
    assert stage2.params["n_sims"] == 40
    assert set(result.arm_metrics["arm"].unique()) == {"control", "treatment"}


def _copy_models(dest: Path) -> Path:
    dest.mkdir()
    src = Path(load_model_specs.__code__.co_filename).resolve().parents[3]
    for path in (src / "configs" / "models").glob("*.yaml"):
        (dest / path.name).write_text(path.read_text(encoding="utf-8"))
    return dest


def test_cli_spec_mint(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "evals"
    folder.mkdir()
    path = _patched_eval(folder)
    models = _copy_models(tmp_path / "models")
    main(
        [
            "spec",
            "mint",
            str(path),
            "--name",
            "dc_layered_blend08_v1",
            "--models-dir",
            str(models),
        ]
    )
    out = capsys.readouterr().out
    assert f"spec={models / 'dc_layered_blend08_v1.yaml'}" in out
    lock = load_registry_lock(models / "registry.lock.yaml")
    minted = load_model_specs(models)["dc_layered_blend08_v1"]
    assert lock["dc_layered_blend08_v1"] == spec_hash(minted)
    with pytest.raises(SystemExit) as excinfo:
        main(["spec", "mint", str(path), "--name", "x_v1", "--arm", "dc_layered_v3"])
    assert excinfo.value.code == 1
    assert "not a patched arm" in capsys.readouterr().err
    # A baseline is readout only: never minted, patched or not.
    based = _patched_eval(folder, name="with_baseline", baselines=[_DOSE09])
    argv = ["spec", "mint", str(based), "--name", "x_v1", "--arm", _DOSE09_NAME]
    with pytest.raises(SystemExit) as excinfo:
        main(argv)
    assert excinfo.value.code == 1
    assert "baselines are never minted" in capsys.readouterr().err
    with pytest.raises(SystemExit) as excinfo:
        main(["spec"])
    assert excinfo.value.code == 2
