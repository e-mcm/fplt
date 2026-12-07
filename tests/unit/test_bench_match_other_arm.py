"""Combination arm: bench-appearance minutes plus match-conditioned other."""

from __future__ import annotations

import fplt.models.components.other  # noqa: F401 — registers other components
from fplt.backtest.eval_spec import load_eval_spec, parse_screen_metric
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import gate_screen_metric
from fplt.models.spec import get_component, load_model_specs
from fplt.models.spec_identity import without_data_sources as _undeclared

_COMBO = "dc_layered_bench_match_other_v1"
_EVAL = "bench_minutes_match_other_ab"
_PRODUCTION = "dc_layered_defcon_minutes_v1"


def test_combo_is_production_with_both_single_lever_components() -> None:
    specs = load_model_specs()
    production = specs[_PRODUCTION]
    combo = specs[_COMBO]
    bench = specs["dc_layered_bench_minutes_v1"]
    # Production params (native MC, hard_starters on) are unchanged.
    assert combo.params == production.params
    assert combo.params["mc_backend"] == "native"
    assert combo.params["hard_starters"] is True
    # Minutes is exactly the bench single-lever treatment's component.
    assert combo.components["minutes"] == bench.components["minutes"]
    # Until the composites declare data_sources (F1 step 28), compare
    # the standalone spec without its declarations.
    assert combo.components["minutes"] == _undeclared(specs["bench_minutes_v1"])
    # Other is match-conditioned on production's empirical defcon minutes.
    assert combo.components["other"] == _undeclared(specs["other_match_conditioned_v2"])
    for slot in ("score", "involvement"):
        assert combo.components[slot] == production.components[slot]
    assert combo.kind == production.kind


def test_other_v2_is_v1_on_the_production_defcon_wire() -> None:
    specs = load_model_specs()
    v1 = specs["other_match_conditioned_v1"]
    v2 = specs["other_match_conditioned_v2"]
    assert v2.kind == v1.kind
    assert v2.params == {**v1.params, "defcon_minutes_source": "empirical"}
    # Production's other slot sets the same source on the same baseline.
    production_other = specs[_PRODUCTION].components["other"].params
    assert production_other["defcon_minutes_source"] == "empirical"
    baseline = {k: v for k, v in v2.params.items() if k != "match_shrinkage"}
    assert baseline == production_other
    # The kind passes the param through to its other_player baseline.
    built = get_component("other_match_conditioned")(v2)
    assert built._base._minutes_source == "empirical"
    assert get_component("other_match_conditioned")(v1)._base._minutes_source == (
        "fixed"
    )


def test_combo_eval_spec_is_a_flagged_multi_lever_with_matching_screen() -> None:
    spec = load_eval_spec(_EVAL)
    assert spec.control == _PRODUCTION
    assert spec.treatment == _COMBO
    # Descriptive single-lever arms on an older base: readout only, never
    # selectable at stage 2 (they were selected while listed under arms:).
    assert spec.baselines == [
        "dc_layered_bench_minutes_v1",
        "dc_layered_match_other_v1",
    ]
    assert spec.dose_arms == []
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
    for name in (spec.control, spec.treatment, *spec.extra_arms):
        assert name in specs, name
    assert spec.patched_arms == {}
