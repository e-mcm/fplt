"""The match_other_h1 line: production plus the kept match-conditioned other."""

from __future__ import annotations

from fplt.automation.production import load_production_ops
from fplt.models.component_params import resolve_component_params
from fplt.models.spec import load_model_specs
from fplt.models.spec_patch import materialise_patch
from fplt.store.experiment_submit import load_eval_ref

_SPEC = "dc_layered_lgbm_match_other_v1"
_PARENT = "dc_layered_lgbm_minutes_v4"
_EVAL = "match_other_centred_ab"


def test_spec_is_v4_with_only_the_other_slot_replaced() -> None:
    specs = load_model_specs()
    spec = specs[_SPEC]
    parent = specs[_PARENT]
    assert spec.components["other"] != parent.components["other"]
    undone = spec.model_copy(
        update={
            "name": parent.name,
            "components": {
                **spec.components,
                "other": parent.components["other"],
            },
        }
    )
    assert undone == parent


def test_other_slot_is_the_arm_the_experiment_kept() -> None:
    specs = load_model_specs()
    (patch,) = load_eval_ref(_EVAL).patched_arms.values()
    arm = materialise_patch(patch, specs)
    assert specs[_SPEC].components["other"] == arm.components["other"]


def test_other_slot_keeps_v4_params_and_centres_the_offsets() -> None:
    """Expected points stay v4's only if both hold."""
    specs = load_model_specs()
    other = specs[_SPEC].components["other"]
    base = specs[_PARENT].components["other"]
    extra = {"match_shrinkage", "club_as_of_match", "centre_offsets"}
    mine = resolve_component_params(other.kind, other.params)
    assert mine["centre_offsets"] is True
    assert mine["club_as_of_match"] is True
    assert {k: v for k, v in mine.items() if k not in extra} == (
        resolve_component_params(base.kind, base.params)
    )


def test_line_is_prediction_only_and_leaves_the_decision_slate_alone() -> None:
    ops = load_production_ops(environ={})
    (line,) = [entry for entry in ops.lines if entry.spec == _SPEC]
    assert (line.line, line.role, line.horizon) == (
        "match_other_h1",
        "shadow_predict",
        1,
    )
    assert line not in ops.decision_lines()
    assert _SPEC not in ops.predict_groups()
    assert ops.shadow_predict_groups()[_SPEC] == 1
