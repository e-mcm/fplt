"""Combination arm: bench-appearance minutes plus match-conditioned other."""

from __future__ import annotations

from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import gate_screen_metric
from fplt.backtest.promote_eval import load_eval_spec, parse_screen_metric
from fplt.models.spec import load_model_specs

_COMBO = "dc_layered_bench_match_other_v1"
_EVAL = "bench_minutes_match_other_ab"


def test_combo_is_production_with_both_single_lever_components() -> None:
    specs = load_model_specs()
    production = specs["dc_layered_v4_native"]
    combo = specs[_COMBO]
    bench = specs["dc_layered_bench_minutes_v1"]
    match_other = specs["dc_layered_match_other_v1"]
    # Production params (native MC, hard_starters on) are unchanged.
    assert combo.params == production.params
    assert combo.params["mc_backend"] == "native"
    assert combo.params["hard_starters"] is True
    # Each changed slot is exactly the single-lever treatment's component.
    assert combo.components["minutes"] == bench.components["minutes"]
    assert combo.components["minutes"] == specs["bench_minutes_v1"]
    assert combo.components["other"] == match_other.components["other"]
    assert combo.components["other"] == specs["other_match_conditioned_v1"]
    for slot in ("score", "involvement"):
        assert combo.components[slot] == production.components[slot]
    assert combo.kind == production.kind


def test_combo_eval_spec_is_a_flagged_multi_lever_with_matching_screen() -> None:
    spec = load_eval_spec(_EVAL)
    assert spec.control == "dc_layered_v4_native"
    assert spec.treatment == _COMBO
    assert spec.arms == ["dc_layered_bench_minutes_v1", "dc_layered_match_other_v1"]
    assert spec.change.allow_multi_lever is True
    assert "Multi-lever on purpose" in spec.change.notes
    # Standard holdout protocol: develop on 2024-25, holdout 2025-26.
    window = spec.window
    assert (window.seasons, window.from_gw, window.to_gw) == (["2024-25"], 1, 38)
    assert spec.protocol is None
    assert "2025-26 holdout" in window.note
    assert structural_eval_failures(spec) == []
    # Pre-registered RMSE gate with distribution guardrails.
    gate = spec.gate
    assert gate is not None
    assert gate.metric == "rmse"
    assert {g.metric: g.max_worsening for g in gate.guardrails} == {
        "log_haul": 0.002,
        "log_60": 0.001,
    }
    # The declared screen is the one the gate implies.
    assert spec.screen_metric is not None
    assert parse_screen_metric(spec.screen_metric) == gate_screen_metric(gate)


def test_combo_eval_spec_arms_resolve_to_registered_specs() -> None:
    spec = load_eval_spec(_EVAL)
    specs = load_model_specs()
    for name in (spec.control, spec.treatment, *spec.arms):
        assert name in specs, name
    assert spec.patched_arms == {}
