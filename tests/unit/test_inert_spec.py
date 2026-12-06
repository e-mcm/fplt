"""Arms that resolve to the control's ModelSpec are refused before compute (E3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fplt.backtest.eval_spec import eval_spec_models, load_eval_spec
from fplt.backtest.exp_run import run_experiment, validate_eval_spec
from fplt.backtest.inert_spec import (
    InertSpecDiffError,
    identical_arm_failures,
    require_distinct_arms,
)
from fplt.backtest.promote_eval import plan_promote_eval, preflight_promote_eval
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.store.experiment_submit import load_eval_ref
from tests.unit.test_exp_run import _write_eval

_SPECS = load_model_specs()


def _alias(name: str, of: str = "dc_layered_v4") -> ModelSpec:
    """A differently named ModelSpec with the same resolved content."""
    return _SPECS[of].model_copy(update={"name": name})


def _spec(tmp_path: Path):  # noqa: ANN202 - test helper
    folder = tmp_path / "evals"
    folder.mkdir(exist_ok=True)
    _write_eval(folder, name="alias_ab")
    return load_eval_ref("alias_ab", evals_dir=folder)


def _models(**arms: ModelSpec) -> dict[str, ModelSpec]:
    return {"dc_layered_v4": _SPECS["dc_layered_v4"], **arms}


def test_distinct_treatment_passes(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    models = _models(dc_layered_v2=_SPECS["dc_layered_v2"])
    assert identical_arm_failures(spec, models) == []
    require_distinct_arms(spec, models)


def test_alias_treatment_is_refused(tmp_path: Path) -> None:
    # Same content under another name: the schema's name check lets it through.
    spec = _spec(tmp_path)
    models = _models(dc_layered_v2=_alias("dc_layered_v2"))
    failures = identical_arm_failures(spec, models)
    assert len(failures) == 1
    assert failures[0].startswith(
        "arm 'dc_layered_v2' resolves to the control 'dc_layered_v4' (spec_hash "
    )
    with pytest.raises(InertSpecDiffError) as excinfo:
        require_distinct_arms(spec, models)
    message = str(excinfo.value)
    assert "EvalSpec 'alias_ab' is inert before compute" in message
    assert "kind: refactor" in message
    assert isinstance(excinfo.value, ValueError)


def test_dose_arm_is_checked_but_baseline_is_not(tmp_path: Path) -> None:
    spec = _spec(tmp_path).model_copy(
        update={"dose_arms": ["dose_alias"], "baselines": ["base_alias"]}
    )
    models = _models(
        dc_layered_v2=_SPECS["dc_layered_v2"],
        dose_alias=_alias("dose_alias"),
        base_alias=_alias("base_alias"),
    )
    failures = identical_arm_failures(spec, models)
    assert [f.split(" resolves")[0] for f in failures] == ["arm 'dose_alias'"]


def test_missing_models_are_left_to_the_caller(tmp_path: Path) -> None:
    spec = _spec(tmp_path)
    assert identical_arm_failures(spec, {}) == []
    assert identical_arm_failures(spec, _models()) == []


def test_refactor_compares_one_spec_and_is_not_refused() -> None:
    spec = load_eval_spec("example_refactor_no_behaviour")
    assert spec.kind == "refactor"
    assert spec.control == spec.treatment
    models = eval_spec_models(spec)
    assert identical_arm_failures(spec, models) == []
    require_distinct_arms(spec, models)


def _patch_models(monkeypatch: pytest.MonkeyPatch, target: str) -> None:
    def fake(spec: Any, **_kw: Any) -> dict[str, ModelSpec]:
        return _models(dc_layered_v2=_alias("dc_layered_v2"))

    monkeypatch.setattr(target, fake)


def test_run_experiment_refuses_before_power_or_submit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_models(monkeypatch, "fplt.backtest.exp_run.eval_spec_models")

    def no_power(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("inert arms must fail before the power gate")

    monkeypatch.setattr("fplt.backtest.exp_run.eval_window_estimator", no_power)
    data_dir = tmp_path / "data"
    with pytest.raises(InertSpecDiffError):
        run_experiment(data_dir, _spec(tmp_path))
    assert not (data_dir / "experiments").exists()


def test_validate_eval_spec_refuses_inert_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_models(monkeypatch, "fplt.backtest.exp_run.eval_spec_models")
    monkeypatch.setattr(
        "fplt.backtest.eval_structure.structural_eval_failures", lambda spec: []
    )
    with pytest.raises(InertSpecDiffError):
        validate_eval_spec(_spec(tmp_path))


def test_promote_eval_preflight_fails_inert_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_models(monkeypatch, "fplt.backtest.promote_eval.eval_spec_models")
    spec = _spec(tmp_path)
    preflight = preflight_promote_eval(
        spec, plan_promote_eval(spec), data_dir=tmp_path / "data", allow_dirty=True
    )
    assert not preflight.ok
    assert any("resolves to the control" in f for f in preflight.failures)
