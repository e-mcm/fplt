"""Underpowered or unestimated gates fail before any compute (E1 / E2 / E4)."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.eval_spec import EvalSpec
from fplt.backtest.exp_run import run_experiment
from fplt.backtest.power import PowerEstimate
from fplt.backtest.power_gate import (
    GatePowerCheck,
    NoPowerEstimateError,
    UnderpoweredExperimentError,
    eval_window_estimator,
    gate_power_failures,
    require_gate_power,
)
from fplt.store.experiment_submit import load_eval_ref
from fplt.store.experiments import hash_eval_spec_payload


def _estimate(metric: str, detectable: float) -> PowerEstimate:
    return PowerEstimate(
        metric=metric,
        source="paired",
        n_gw=19,
        sd_diff=0.01,
        se=0.0023,
        detectable_effect=detectable,
        alpha=0.05,
        power=0.8,
    )


def _estimator(**detectable: float):  # noqa: ANN202 - test helper
    calls: list[str] = []

    def estimate_for(metric: str) -> PowerEstimate | None:
        calls.append(metric)
        value = detectable.get(metric)
        return None if value is None else _estimate(metric, value)

    estimate_for.calls = calls  # type: ignore[attr-defined]
    return estimate_for


def _gate(**extra: object) -> EvalGateSpec:
    payload: dict[str, object] = {
        "metric": "rmse",
        "min_effect": 0.002,
        "guardrails": [
            {"metric": "log_60", "max_worsening": 0.001},
            {"metric": "brier_60", "max_worsening": 0.01},
        ],
    }
    payload.update(extra)
    return EvalGateSpec.model_validate(payload)


def _spec(tmp_path: Path, gate: dict[str, object] | None) -> EvalSpec:
    payload: dict[str, object] = {
        "name": "underpowered_ab",
        "kind": "config",
        "question": "Does the lever help?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "allow_multi_lever": True,
            "slot": "minutes",
            "diff": ["components.minutes.params.logistic_blend"],
        },
        "control": "dc_layered_v4",
        "treatment": "dc_layered_v2",
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 19,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {"min_coverage": 0.5},
    }
    if gate is not None:
        payload["gate"] = gate
    path = tmp_path / "underpowered_ab.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return load_eval_ref(str(path))


def test_resolvable_gate_has_no_failures() -> None:
    estimate_for = _estimator(rmse=0.001, log_60=0.0005, brier_60=0.005)
    assert gate_power_failures(_gate(), estimate_for) == GatePowerCheck()
    assert estimate_for.calls == ["rmse", "log_60", "brier_60"]  # type: ignore[attr-defined]


def test_min_effect_and_guardrail_below_detectable_both_fail() -> None:
    # min_effect 0.002 < detectable 0.004; log_60 margin 0.001 < 0.003;
    # brier_60 margin 0.01 >= 0.004 resolves.
    check = gate_power_failures(
        _gate(), _estimator(rmse=0.004, log_60=0.003, brier_60=0.004)
    )
    assert check.unestimated == ()
    failures = check.messages()
    assert len(failures) == 2
    assert failures[0].startswith("gate min_effect 0.002 is below the detectable")
    assert failures[1].startswith("guardrail log_60 max_worsening 0.001 is below")


def test_zero_min_effect_skips_the_primary() -> None:
    estimate_for = _estimator(rmse=1.0, log_60=0.0001, brier_60=0.0001)
    assert gate_power_failures(_gate(min_effect=0.0), estimate_for) == GatePowerCheck()
    assert "rmse" not in estimate_for.calls  # type: ignore[attr-defined]


def test_metric_without_estimate_is_unestimated_not_skipped() -> None:
    # E2: no earlier runs for rmse / brier_60 used to pass silently.
    check = gate_power_failures(_gate(), _estimator(log_60=0.0005))
    assert check.underpowered == ()
    assert check.unestimated == ("rmse", "brier_60")
    assert check.messages() == [
        "no rmse power estimate on this window (no earlier backtest run of the "
        "control)",
        "no brier_60 power estimate on this window (no earlier backtest run of "
        "the control)",
    ]


def test_zero_min_effect_without_guardrails_needs_no_estimate() -> None:
    estimate_for = _estimator()
    assert gate_power_failures(_gate(min_effect=0.0, guardrails=[]), estimate_for) == (
        GatePowerCheck()
    )
    assert estimate_for.calls == []  # type: ignore[attr-defined]


def test_require_gate_power_raises_without_override(tmp_path: Path) -> None:
    spec = _spec(tmp_path, _gate().model_dump())
    with pytest.raises(UnderpoweredExperimentError) as excinfo:
        require_gate_power(spec, _estimator(rmse=0.01, log_60=0.0001, brier_60=0.001))
    assert not isinstance(excinfo.value, NoPowerEstimateError)
    message = str(excinfo.value)
    assert "'underpowered_ab' cannot pass its gate" in message
    assert "gate min_effect 0.002" in message
    assert "allow_underpowered" in message
    assert isinstance(excinfo.value, ValueError)  # CLI exits 1 on ValueError


def test_require_gate_power_accepts_override_and_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    gate = _gate(allow_underpowered="one season only; exploratory").model_dump()
    spec = _spec(tmp_path, gate)
    with caplog.at_level(logging.WARNING, logger="fplt.backtest.power_gate"):
        failures = require_gate_power(spec, _estimator(rmse=0.01))
    # rmse is unresolvable; log_60 / brier_60 have no estimate.
    assert len(failures) == 3
    assert failures[0].startswith("gate min_effect 0.002")
    assert failures[1].startswith("no log_60 power estimate")
    assert "one season only; exploratory" in caplog.text
    assert "capped at inconclusive" in caplog.text


def test_require_gate_power_refuses_a_window_without_estimate(tmp_path: Path) -> None:
    spec = _spec(tmp_path, _gate().model_dump())
    with pytest.raises(NoPowerEstimateError) as excinfo:
        require_gate_power(spec, _estimator(rmse=0.01))
    message = str(excinfo.value)
    assert "'underpowered_ab' has no power estimate on its window" in message
    assert "gate min_effect 0.002" in message  # resolvable failures still listed
    assert "no log_60 power estimate" in message
    assert (
        "`fplt backtest --season 2024-25 --from-gw 1 --to-gw 19 "
        "--models dc_layered_v4`" in message
    )
    assert "gate.allow_underpowered" in message
    assert "FPLT_LAB_BUCKET set the run is pushed to fplt-lab" in message
    assert isinstance(excinfo.value, UnderpoweredExperimentError)


def test_estimate_hint_names_one_backtest_per_window_season(tmp_path: Path) -> None:
    spec = _spec(tmp_path, _gate().model_dump())
    window = spec.window.model_copy(update={"seasons": ["2023-24", "2024-25"]})
    with pytest.raises(NoPowerEstimateError) as excinfo:
        require_gate_power(spec.model_copy(update={"window": window}), _estimator())
    message = str(excinfo.value)
    assert "--season 2023-24 --from-gw 1 --to-gw 19" in message
    assert "--season 2024-25 --from-gw 1 --to-gw 19" in message


def test_require_gate_power_passes_without_gate_or_failures(tmp_path: Path) -> None:
    assert require_gate_power(_spec(tmp_path, None), _estimator()) == []
    spec = _spec(tmp_path, _gate().model_dump())
    resolvable = _estimator(rmse=0.0001, log_60=0.0001, brier_60=0.001)
    assert require_gate_power(spec, resolvable) == []


def test_allow_underpowered_needs_a_reason() -> None:
    assert _gate().allow_underpowered is None
    with pytest.raises(ValidationError):
        _gate(allow_underpowered="")


def test_eval_window_estimator_reads_the_spec_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake(data_dir: Path, **kwargs: object) -> PowerEstimate:
        seen.update(kwargs, data_dir=data_dir)
        return _estimate(str(kwargs["metric"]), 0.01)

    monkeypatch.setattr("fplt.backtest.power_gate.window_power_estimate", fake)
    spec = _spec(tmp_path, _gate(alpha=0.1).model_dump())
    estimate = eval_window_estimator(spec, tmp_path)("log_60")
    assert estimate is not None
    assert estimate.metric == "log_60"
    assert seen["control"] == "dc_layered_v4"
    assert seen["treatment"] == "dc_layered_v2"
    assert (seen["seasons"], seen["from_gw"], seen["to_gw"]) == (["2024-25"], 1, 19)
    assert seen["alpha"] == 0.1
    assert seen["power"] == 0.8
    assert seen["data_dir"] == tmp_path


def test_eval_window_estimator_defaults_alpha_and_survives_read_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    alphas: list[object] = []

    def broken(data_dir: Path, **kwargs: object) -> PowerEstimate:
        alphas.append(kwargs["alpha"])
        raise OSError("ledger unreadable")

    monkeypatch.setattr("fplt.backtest.power_gate.window_power_estimate", broken)
    estimate_for = eval_window_estimator(_spec(tmp_path, None), tmp_path)
    with caplog.at_level(logging.WARNING, logger="fplt.backtest.power_gate"):
        assert estimate_for("rmse") is None
    assert alphas == [0.05]
    assert "ledger unreadable" in caplog.text


def test_run_experiment_refuses_a_window_without_estimate_before_submitting(
    tmp_path: Path,
) -> None:
    # Real estimator over an empty data dir: no runs catalog, no estimate.
    spec = _spec(tmp_path, _gate().model_dump())
    data_dir = tmp_path / "data"
    with pytest.raises(NoPowerEstimateError):
        run_experiment(data_dir, spec)
    assert not (data_dir / "experiments").exists()


def test_run_experiment_refuses_an_underpowered_gate_before_submitting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "fplt.backtest.exp_run.eval_window_estimator",
        lambda spec, data_dir: _estimator(rmse=0.01),
    )
    spec = _spec(tmp_path, _gate().model_dump())
    data_dir = tmp_path / "data"
    with pytest.raises(UnderpoweredExperimentError):
        run_experiment(data_dir, spec)
    assert not (data_dir / "experiments").exists()


# Hash of ``_spec(tmp_path, _gate().model_dump())`` computed on the code
# before ``allow_underpowered`` existed. Regression: adding the field changed
# every gated spec's eval_spec_hash, which breaks resume / dedupe of existing
# experiments.
_PRE_FIELD_HASH = "d7490929f90cb8766a71c5377507a100408bcc6fb34f1e59f7235581ad66405d"


def test_unset_override_keeps_the_eval_spec_hash(tmp_path: Path) -> None:
    gate = _gate()
    assert "allow_underpowered" not in gate.model_dump(mode="json")
    spec = _spec(tmp_path, gate.model_dump(mode="json"))
    assert hash_eval_spec_payload(spec.model_dump(mode="json")) == _PRE_FIELD_HASH


def test_set_override_is_dumped_and_changes_the_hash(tmp_path: Path) -> None:
    gate = _gate(allow_underpowered="exploratory")
    assert gate.model_dump(mode="json")["allow_underpowered"] == "exploratory"
    spec = _spec(tmp_path, gate.model_dump(mode="json"))
    assert hash_eval_spec_payload(spec.model_dump(mode="json")) != _PRE_FIELD_HASH
