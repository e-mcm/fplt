"""Pre-registered numeric gates on EvalSpecs (FDB-73 / model review B5)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from pydantic import ValidationError

from fplt.backtest.compare import CompareResult, CompareRun
from fplt.backtest.eval_gate import (
    GATE_METRICS,
    EvalGateSpec,
    GateGuardrail,
    decide_gate,
    gate_series,
    guardrail_outcome,
)
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.intervals import per_gw_losses
from fplt.backtest.metrics import overall_summary
from fplt.backtest.power import detectable_effect
from fplt.backtest.promote_eval import (
    EvalSpec,
    PreflightResult,
    _gate_paragraph,
    _gate_power_warning,
    _guardrail_power_warnings,
    _prediction_deltas,
    _window_power,
    execute_promote_eval,
    gate_verdict,
    load_eval_spec,
    plan_promote_eval,
)
from fplt.models.spec import ModelSpec
from tests.unit.eval_fixtures import load_fixture_eval

# --- per-GW event losses ----------------------------------------------------


def _ledger(model_id: str = "m", gws: int = 2, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    n = 6 * gws
    return pl.DataFrame(
        {
            "model_id": [model_id] * n,
            "horizon": [1] * n,
            "target_season": ["2024-25"] * n,
            "target_gw": [g for g in range(1, gws + 1) for _ in range(6)],
            "player_key": list(range(n)),
            "position": ["MID"] * n,
            "xpts": rng.uniform(0, 8, n).tolist(),
            "p_played": rng.uniform(0.05, 0.95, n).tolist(),
            "p_60": rng.uniform(0.05, 0.9, n).tolist(),
            "p_goal": rng.uniform(0.0, 0.6, n).tolist(),
            "p_assist": rng.uniform(0.0, 0.5, n).tolist(),
            "p_cs": rng.uniform(0.0, 0.5, n).tolist(),
            "p_haul": rng.uniform(0.0, 0.3, n).tolist(),
            "actual_pts": rng.integers(0, 15, n).tolist(),
            "actual_minutes": rng.choice([0, 30, 60, 90], n).tolist(),
            "actual_goals": rng.integers(0, 2, n).tolist(),
            "actual_assists": rng.integers(0, 2, n).tolist(),
            "actual_cs": rng.integers(0, 2, n).tolist(),
        }
    )


@pytest.mark.parametrize(
    "metric",
    [m for m in GATE_METRICS if m.startswith(("brier_", "log_"))],
)
def test_per_gw_event_losses_match_summarise(metric: str) -> None:
    """Each GW's event loss equals ``overall_summary`` on that GW alone."""
    ledger = _ledger(gws=3)
    losses = per_gw_losses(ledger, model_id="m", metric=metric)  # type: ignore[arg-type]
    assert losses["target_gw"].to_list() == [1, 2, 3]
    for row in losses.iter_rows(named=True):
        one = ledger.filter(pl.col("target_gw") == row["target_gw"])
        expected = overall_summary(one).to_dicts()[0][metric]
        assert row["loss"] == pytest.approx(expected)


def test_per_gw_event_losses_skip_missing_columns_and_nulls() -> None:
    ledger = _ledger()
    assert per_gw_losses(
        ledger.drop("p_goal"), model_id="m", metric="brier_goal"
    ).is_empty()
    no_minutes = ledger.with_columns(
        pl.lit(None, dtype=pl.Int64).alias("actual_minutes")
    )
    assert per_gw_losses(no_minutes, model_id="m", metric="log_played").is_empty()
    with pytest.raises(ValueError, match="unknown metric"):
        per_gw_losses(ledger, model_id="m", metric="brier_nope")  # type: ignore[arg-type]


# --- schema -----------------------------------------------------------------


def test_gate_spec_defaults_and_metrics() -> None:
    gate = EvalGateSpec(
        metric="log_goal",
        min_effect=0.001,
        guardrails=[GateGuardrail(metric="rmse", max_worsening=0.002)],
    )
    assert gate.metrics() == ("log_goal", "rmse")
    assert gate.suite == "prediction"
    assert EvalGateSpec().metric == "rmse"


@pytest.mark.parametrize(
    ("payload", "match"),
    [
        ({"metric": "mean_rps"}, "has no per-GW series"),
        ({"metric": "spearman", "direction": "lower"}, "contradicts"),
        ({"metric": "rmse", "min_effect": -0.1}, "greater than or equal"),
        ({"metric": "rmse", "alpha": 0.5}, "less than 0.5"),
        ({"metric": "rmse", "min_gws": 1}, "greater than or equal to 2"),
        (
            {"metric": "rmse", "guardrails": [{"metric": "rmse", "max_worsening": 1}]},
            "cannot also be a guardrail",
        ),
        (
            {
                "metric": "rmse",
                "guardrails": [
                    {"metric": "mae", "max_worsening": 1},
                    {"metric": "mae", "max_worsening": 2},
                ],
            },
            "must be unique",
        ),
        (
            {"metric": "rmse", "guardrails": [{"metric": "mae", "max_worsening": 0}]},
            "greater than 0",
        ),
        ({"metric": "rmse", "suite": "decisions"}, "prediction"),
    ],
)
def test_gate_spec_rejects_bad_payloads(payload: dict[str, Any], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        EvalGateSpec.model_validate(payload)


def _spec_payload(**overrides: Any) -> dict[str, Any]:
    spec = load_fixture_eval("penalty_bonus_0_ab")
    data = spec.model_dump(mode="json")
    data.update(overrides)
    return data


def test_eval_spec_gate_round_trip_and_hash_stability() -> None:
    spec = load_fixture_eval("penalty_bonus_0_ab")
    assert spec.gate is None
    assert "gate" not in spec.model_dump(mode="json")
    gated = EvalSpec.model_validate(
        _spec_payload(gate={"metric": "log_goal", "min_effect": 0.001})
    )
    assert gated.gate is not None
    dumped = gated.model_dump(mode="json")
    assert dumped["gate"]["metric"] == "log_goal"
    assert EvalSpec.model_validate(dumped) == gated


def test_eval_spec_gate_needs_prediction_and_no_equivalence() -> None:
    with pytest.raises(ValidationError, match="needs suites.prediction"):
        EvalSpec.model_validate(
            _spec_payload(
                gate={"metric": "rmse"},
                suites={"prediction": False, "components": True},
            )
        )
    refactor = load_eval_spec("example_refactor_no_behaviour").model_dump(mode="json")
    with pytest.raises(ValidationError, match="decides by equivalence"):
        EvalSpec.model_validate({**refactor, "gate": {"metric": "rmse"}})


def test_structural_preflight_flags_a_gate_the_window_cannot_decide() -> None:
    gated = EvalSpec.model_validate(
        _spec_payload(gate={"metric": "rmse", "min_gws": 60})
    )
    failures = structural_eval_failures(gated, check_holdout=False)
    assert any("gate needs >= 60 paired GWs" in f for f in failures)
    fine = EvalSpec.model_validate(_spec_payload(gate={"metric": "rmse"}))
    assert not any(f.startswith("gate:") for f in structural_eval_failures(fine))


# --- decision ---------------------------------------------------------------


def _series(mean: float, n: int = 30, sd: float = 0.01, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    return (mean + rng.normal(0.0, sd, n)).tolist()


def test_keep_when_clear_and_large_enough() -> None:
    gate = EvalGateSpec(metric="rmse", min_effect=0.01)
    out = decide_gate(gate, _series(0.05), {}, min_gws=8, bootstrap_reps=200)
    assert out.verdict == "keep"
    assert out.mean == pytest.approx(0.05, abs=0.01)
    assert out.n_gw == 30
    assert "clears 0" in out.reason
    payload = out.to_dict()
    json.dumps(payload)
    assert payload["primary"]["n_gw"] == 30


def test_drop_when_confidently_below_min_effect() -> None:
    gate = EvalGateSpec(metric="rmse", min_effect=0.05)
    out = decide_gate(gate, _series(0.0, sd=0.005), {}, min_gws=8, bootstrap_reps=200)
    assert out.verdict == "drop"
    assert "below min_effect" in out.reason


def test_inconclusive_when_noisy_or_short_or_small() -> None:
    gate = EvalGateSpec(metric="rmse", min_effect=0.0)
    noisy = decide_gate(gate, _series(0.0, sd=0.05), {}, min_gws=8, bootstrap_reps=200)
    assert noisy.verdict == "inconclusive"
    assert "includes 0" in noisy.reason
    short = decide_gate(gate, [0.1, 0.2], {}, min_gws=8)
    assert short.verdict == "inconclusive"
    assert short.mean is None
    assert "< 8 required" in short.reason
    own = EvalGateSpec(metric="rmse", min_gws=2)
    assert decide_gate(own, _series(0.05, n=3), {}, min_gws=8).n_gw == 3
    # Superior but below a small min_effect that the CI does not rule out.
    small = EvalGateSpec(metric="rmse", min_effect=0.052)
    mid = decide_gate(small, _series(0.05, sd=0.01), {}, min_gws=8, bootstrap_reps=200)
    assert mid.verdict == "inconclusive"
    assert "< min_effect" in mid.reason


def test_guardrails_block_keep_or_drop() -> None:
    gate = EvalGateSpec(
        metric="log_goal",
        min_effect=0.0,
        guardrails=[GateGuardrail(metric="rmse", max_worsening=0.01)],
    )
    primary = _series(0.05)
    ok = decide_gate(gate, primary, {"rmse": _series(0.0, sd=0.001)}, min_gws=8)
    assert ok.verdict == "keep"
    assert ok.guardrails[0].status == "pass"
    bad = decide_gate(gate, primary, {"rmse": _series(-0.1, sd=0.001)}, min_gws=8)
    assert bad.verdict == "drop"
    assert "guardrail" in bad.reason
    unsure = decide_gate(gate, primary, {"rmse": _series(-0.01, sd=0.02)}, min_gws=8)
    assert unsure.verdict == "inconclusive"
    assert "unresolved" in unsure.reason
    missing = decide_gate(gate, primary, {}, min_gws=8)
    assert missing.guardrails[0].status == "inconclusive"
    assert missing.verdict == "inconclusive"


def test_guardrail_outcome_statuses_and_alpha() -> None:
    worse = guardrail_outcome("log_60", 0.001, _series(-0.04, sd=0.002))
    assert worse.status == "fail"
    assert worse.metric == "log_60"
    assert worse.max_worsening == 0.001
    assert guardrail_outcome("log_60", 0.001, _series(0.0, sd=1e-5)).status == "pass"
    unclear = guardrail_outcome("log_60", 0.001, _series(0.0, sd=0.05))
    assert unclear.status == "inconclusive"
    short = guardrail_outcome("log_60", 0.001, [0.1])
    assert (short.status, short.detail["n_gw"]) == ("inconclusive", 1)
    # alpha sets the interval width: a borderline series passes only loosely.
    edge = _series(0.0005, sd=0.004, seed=3)
    strict = guardrail_outcome("log_60", 0.001, edge, alpha=0.001)
    loose = guardrail_outcome("log_60", 0.001, edge, alpha=0.4)
    assert (loose.status, strict.status) == ("pass", "inconclusive")


@given(
    mean=st.floats(min_value=-0.1, max_value=0.1),
    sd=st.floats(min_value=0.001, max_value=0.1),
    min_effect=st.floats(min_value=0.0, max_value=0.05),
    seed=st.integers(min_value=0, max_value=1000),
)
def test_gate_decision_properties(
    mean: float, sd: float, min_effect: float, seed: int
) -> None:
    """keep needs a CI above 0 and a mean >= min_effect; drop a CI below it."""
    gate = EvalGateSpec(metric="rmse", min_effect=min_effect)
    out = decide_gate(
        gate, _series(mean, n=12, sd=sd, seed=seed), {}, min_gws=8, bootstrap_reps=100
    )
    lows = [out.primary["hac_ci"][0], out.primary["bootstrap_ci"][0]]
    highs = [out.primary["hac_ci"][1], out.primary["bootstrap_ci"][1]]
    if out.verdict == "keep":
        assert out.mean is not None
        assert out.mean >= min_effect
        assert all(lo > 0 for lo in lows)
    if out.verdict == "drop":
        assert all(hi < min_effect for hi in highs)


def test_gate_series_orients_every_metric() -> None:
    control = _ledger("c", gws=4, seed=1)
    treatment = control.with_columns(
        pl.lit("t").alias("model_id"),
        pl.col("actual_pts").cast(pl.Float64).alias("xpts"),  # perfect xPts
    )
    series = gate_series(
        pl.concat([control, treatment]),
        control_id="c",
        treatment_id="t",
        metrics=("rmse", "spearman", "brier_goal"),
    )
    assert len(series["rmse"]) == 4
    assert all(d > 0 for d in series["rmse"])  # treatment better → positive
    assert all(d >= 0 for d in series["spearman"])
    assert series["brier_goal"] == pytest.approx([0.0] * 4)


# --- promote-eval wiring ----------------------------------------------------


def _gated_spec(**gate: Any) -> EvalSpec:
    return EvalSpec.model_validate(_spec_payload(gate={"metric": "rmse", **gate}))


def test_gate_verdict_rules() -> None:
    spec = _gated_spec()
    applied = {"gate": {"verdict": "keep", "reason": "r", "n_gw": 30}}
    assert gate_verdict(spec, PreflightResult(ok=True), applied) == "keep"
    forced = PreflightResult(ok=True, force_inconclusive=True)
    assert gate_verdict(spec, forced, applied) == "inconclusive"
    assert gate_verdict(spec, PreflightResult(ok=True), {}) == "inconclusive"
    assert gate_verdict(spec, PreflightResult(ok=True), None) == "inconclusive"
    ungated = load_fixture_eval("penalty_bonus_0_ab")
    assert gate_verdict(ungated, PreflightResult(ok=True), applied) == "inconclusive"


def test_gate_paragraph_text() -> None:
    gate = EvalGateSpec(
        metric="log_goal",
        min_effect=0.001,
        guardrails=[GateGuardrail(metric="rmse", max_worsening=0.002)],
    )
    text = _gate_paragraph(gate, "drop", {"n_gw": 38, "reason": "too small"})
    assert "Pre-registered gate: log_goal (min_effect 0.001, alpha 0.05" in text
    assert "guardrails rmse max_worsening 0.002" in text
    assert "Auto-verdict **drop** on 38 paired GWs: too small" in text
    assert "could not be applied" in _gate_paragraph(gate, "inconclusive", None)


def _compare(cid: str, tid: str) -> CompareResult:
    summary = pl.DataFrame(
        {
            "model_name": ["c", "t"],
            "mode": ["walk_forward", "walk_forward"],
            "horizon": [1, 1],
            "rmse": [1.2, 1.0],
        }
    )
    del cid, tid
    return CompareResult(
        season="2024-25",
        test_from_gw=1,
        test_to_gw=12,
        fit_gw=1,
        seasons_back=4,
        modes=("walk_forward",),
        runs=(
            CompareRun(model_name="c", mode="walk_forward", spec=_CTRL),
            CompareRun(model_name="t", mode="walk_forward", spec=_TRT),
        ),
        summary=summary,
        detail=pl.DataFrame(),
        output_dir=Path("/tmp/compare-out"),
    )


_CTRL = ModelSpec(name="c", kind="dc_layered", params={"tag": "c"})
_TRT = ModelSpec(name="t", kind="dc_layered", params={"tag": "t"})


def test_prediction_deltas_applies_the_gate(tmp_path: Path) -> None:
    control = _ledger(_CTRL.model_id, gws=12, seed=3)
    treatment = control.with_columns(
        pl.lit(_TRT.model_id).alias("model_id"),
        (pl.col("xpts") * 0.5 + pl.col("actual_pts").cast(pl.Float64) * 0.5).alias(
            "xpts"
        ),
    )
    gate = EvalGateSpec(metric="rmse", min_effect=0.0)
    with (
        patch(
            "fplt.backtest.promote_eval.read_predictions",
            return_value=pl.concat([control, treatment]),
        ),
        patch(
            "fplt.backtest.promote_eval.filter_decision_pool",
            side_effect=lambda frame, store: frame,
        ),
    ):
        deltas = _prediction_deltas(
            _compare(_CTRL.model_id, _TRT.model_id),
            "c",
            "t",
            data_dir=tmp_path,
            gate=gate,
        )
    assert deltas["gate"]["verdict"] == "keep"
    assert deltas["gate"]["n_gw"] == 12


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_execute_uses_the_gate_verdict_and_exit_code(tmp_path: Path) -> None:
    from tests.unit.test_inert_wiring import _FakeCompare
    from tests.unit.test_promote_eval import _seed_pens_store

    _seed_pens_store(tmp_path, order=1)
    base = load_eval_spec("pens_order_involvement_ab")
    spec = EvalSpec.model_validate(
        {**base.model_dump(mode="json"), "gate": {"metric": "rmse", "min_gws": 2}}
    )
    drop = {"gate": {"verdict": "drop", "reason": "guardrail(s) ['mae']", "n_gw": 9}}
    out = tmp_path / "out"
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch(
            "fplt.backtest.promote_eval._run_components",
            return_value=(None, None, None),
        ),
        patch("fplt.backtest.promote_eval.compare_models", return_value=_FakeCompare()),
        patch("fplt.backtest.promote_eval._inert_full_window", return_value=None),
        patch("fplt.backtest.promote_eval._prediction_deltas", return_value=drop),
        patch("fplt.backtest.promote_eval._folds_from_compare", return_value=[]),
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    assert result.verdict == "drop"
    assert result.exit_code == 1
    assert "Auto-verdict **drop** on 9 paired GWs" in result.recommendation
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "drop"
    assert summary["deltas"]["gate"]["verdict"] == "drop"


# --- power estimate in the gate's units -------------------------------------

_POWER = detectable_effect([0.01, -0.02, 0.03, 0.0], n_gw=38, metric="log_goal")


def _example_gated(**gate: Any) -> EvalSpec:
    spec = load_eval_spec("example_model_lgbm_vs_rolling")
    return spec.model_copy(update={"gate": EvalGateSpec(metric="log_goal", **gate)})


def test_window_power_uses_the_gate_metric_and_alpha(tmp_path: Path) -> None:
    spec = _example_gated(alpha=0.1)
    plan = plan_promote_eval(spec, dry_run=True)
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER
    ) as called:
        assert _window_power(spec, plan, tmp_path) == _POWER
    assert called.call_args.kwargs["metric"] == "log_goal"
    assert called.call_args.kwargs["alpha"] == 0.1
    ungated = spec.model_copy(update={"gate": None})
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER
    ) as called:
        _window_power(ungated, plan, tmp_path)
    assert called.call_args.kwargs["metric"] == "rmse"
    assert called.call_args.kwargs["alpha"] == 0.05


def test_gate_power_warning_rules() -> None:
    detectable = _POWER.detectable_effect
    small = _example_gated(min_effect=detectable / 10)
    warning = _gate_power_warning(small, _POWER)
    assert warning is not None
    assert f"gate min_effect {detectable / 10:g} is below" in warning
    assert _gate_power_warning(small, None) is None
    assert _gate_power_warning(_example_gated(min_effect=0.0), _POWER) is None
    assert _gate_power_warning(_example_gated(min_effect=detectable), _POWER) is None
    assert _gate_power_warning(small.model_copy(update={"gate": None}), _POWER) is None


def test_window_power_metric_override_keeps_gate_alpha(tmp_path: Path) -> None:
    spec = _example_gated(alpha=0.1)
    plan = plan_promote_eval(spec, dry_run=True)
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER
    ) as called:
        _window_power(spec, plan, tmp_path, metric_override="log_60")
    assert called.call_args.kwargs["metric"] == "log_60"
    assert called.call_args.kwargs["alpha"] == 0.1


def _guarded(*margins: float) -> EvalSpec:
    rails = [
        GateGuardrail(metric=m, max_worsening=w)
        for m, w in zip(("log_60", "log_haul"), margins, strict=False)
    ]
    return _example_gated(guardrails=rails)


def test_guardrail_power_warnings_flag_unresolvable_margins(tmp_path: Path) -> None:
    detectable = _POWER.detectable_effect
    spec = _guarded(detectable / 10, detectable * 2)
    plan = plan_promote_eval(spec, dry_run=True)
    with patch(
        "fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER
    ) as called:
        warnings = _guardrail_power_warnings(spec, plan, tmp_path)
    # One estimate per guardrail metric; only the tight margin warns.
    assert [c.kwargs["metric"] for c in called.call_args_list] == [
        "log_60",
        "log_haul",
    ]
    assert len(warnings) == 1
    assert f"max_worsening {detectable / 10:g} is below" in warnings[0]


def test_guardrail_power_warnings_skip_cases(tmp_path: Path) -> None:
    spec = _guarded(_POWER.detectable_effect / 10)
    plan = plan_promote_eval(spec, dry_run=True)
    with patch("fplt.backtest.promote_eval.window_power_estimate", return_value=None):
        assert _guardrail_power_warnings(spec, plan, tmp_path) == []
    ungated = spec.model_copy(update={"gate": None})
    assert _guardrail_power_warnings(ungated, plan, tmp_path) == []
    equivalence = spec.model_copy(update={"kind": "equivalence"})
    assert _guardrail_power_warnings(equivalence, plan, tmp_path) == []


def test_dry_run_warns_when_guardrail_margin_is_unresolvable(tmp_path: Path) -> None:
    spec = _guarded(_POWER.detectable_effect / 10)
    with patch("fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
        )
    assert result.exit_code == 0
    assert "most likely stay unresolved" in result.recommendation
    assert any("most likely stay unresolved" in w for w in result.preflight.warnings)


def test_dry_run_warns_when_min_effect_is_undetectable(tmp_path: Path) -> None:
    spec = _example_gated(min_effect=_POWER.detectable_effect / 10)
    with patch("fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
        )
    assert result.exit_code == 0
    assert "structural preflight warnings:" in result.recommendation
    assert "most likely end inconclusive" in result.recommendation
    assert any("gate min_effect" in w for w in result.preflight.warnings)


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_preflight_warns_when_min_effect_is_undetectable(tmp_path: Path) -> None:
    from fplt.backtest.inert import InertSpec
    from tests.unit.test_promote_eval import _seed_pens_store

    _seed_pens_store(tmp_path, order=None, source="vaastav")
    loaded = load_eval_spec("pens_order_involvement_ab")
    spec = loaded.model_copy(
        update={
            "gates": loaded.gates.model_copy(
                update={"inert": InertSpec(enabled=False)}
            ),
            "gate": EvalGateSpec(
                metric="log_goal",
                min_effect=_POWER.detectable_effect / 10,
                guardrails=[
                    GateGuardrail(
                        metric="log_60", max_worsening=_POWER.detectable_effect / 10
                    )
                ],
            ),
        }
    )
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch("fplt.backtest.promote_eval.window_power_estimate", return_value=_POWER),
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=tmp_path / "o"
        )
    assert result.preflight.power == _POWER
    assert any("gate min_effect" in w for w in result.preflight.warnings)
    assert any("most likely stay unresolved" in w for w in result.preflight.warnings)
