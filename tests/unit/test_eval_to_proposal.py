"""EvalSpec → ProposalSpec mechanical conversion (#463 PR2)."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from fplt.backtest.eval_spec import load_eval_spec
from fplt.backtest.exp_run import validate_eval_spec
from fplt.loop.eval_to_proposal import (
    EvalToProposalError,
    convert_eval_file,
    eval_spec_to_proposal,
    intervention_from_eval,
    write_proposal_yaml,
)
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.proposal_run import validate_proposal_ref
from fplt.loop.validate import intervention_stage, validate_proposal
from fplt.models.spec import load_model_specs
from tests.unit.eval_fixtures import FIXTURE_EVALS_DIR, load_fixture_eval

# Layered A/Bs migrated in this PR (no holdout-season screen, single slot).
_MIGRATED: tuple[str, ...] = (
    "crowd_transfers_ab",
    "cs_only_market_lambda_ab",
    "cs_only_player_rmse_ab",
    "dynamic_covariate_ratings_ab",
    "fpl_availability_gate_ab",
    "involvement_xg_vs_shares_ab",
    "lgbm_minutes_hist_ab",
    "match_conditioned_other_ab",
    "minutes_appearance_order_ab",
    "minutes_injury_overlay_ab",
    "minutes_isotonic_ab",
    "minutes_p1p6_keep_ab",
    "penalty_bonus_01_ab",
    "penalty_bonus_0_ab",
    "penalty_event_involvement_ab",
    "penalty_miss_fallback_ab",
    "rate_uncertainty_ab",
    "xg_blend_ab",
)


def test_intervention_prefers_component_swap_for_xg_blend() -> None:
    spec = load_fixture_eval("xg_blend_ab")
    intervention = intervention_from_eval(spec, specs=load_model_specs())
    assert intervention.component_swap is not None
    assert intervention.component_swap.slot == "involvement"
    assert intervention.component_swap.to == "involvement_xg_blend_1_v1"
    assert intervention_stage(intervention) == "component:involvement"


def test_penalty_bonus_leaf_patch_is_component_stage() -> None:
    spec = load_fixture_eval("penalty_bonus_0_ab")
    intervention = intervention_from_eval(spec, specs=load_model_specs())
    assert intervention.patch is not None
    assert list(intervention.patch) == [
        "model.components.involvement.params.penalty_bonus"
    ]
    assert (
        intervention.patch["model.components.involvement.params.penalty_bonus"] == 0.0
    )
    assert intervention_stage(intervention) == "component:involvement"


def test_multi_season_window_keeps_the_full_span() -> None:
    proposal = convert_eval_file("crowd_transfers_ab", evals_dir=FIXTURE_EVALS_DIR)
    assert proposal.windows.primary == "2022-23..2023-24"
    assert proposal.windows.confirm == "2024-25:1-38"


def test_equivalence_and_holdout_screen_refuse() -> None:
    env = load_eval_spec("runtime_deps_equivalence")
    with pytest.raises(EvalToProposalError, match="kind"):
        eval_spec_to_proposal(env)
    defcon = load_eval_spec("defcon_rate_ab")
    with pytest.raises(EvalToProposalError, match="standing holdout"):
        eval_spec_to_proposal(defcon)
    multi = load_eval_spec("bench_minutes_match_other_ab")
    with pytest.raises(EvalToProposalError, match="dose_arms/baselines"):
        eval_spec_to_proposal(multi)


@pytest.mark.parametrize("name", _MIGRATED)
def test_migrated_proposal_yamls_validate(name: str) -> None:
    path = Path("configs/experiments/proposals") / f"{name}.yaml"
    assert path.is_file(), f"missing migrated proposal {path}"
    proposal = load_proposal_spec(path)
    assert proposal.gap_ids == [f"migrated.eval.{name}"]
    assert proposal.rerun_reason is not None
    assert "#463" in proposal.rerun_reason
    stage = intervention_stage(proposal.intervention)
    assert stage.startswith("component:")
    result = validate_proposal(proposal, require_brief=False, spec_name=name)
    assert result.ok, [f"{i.rule}: {i.message}" for i in result.issues]
    assert validate_proposal_ref(str(path)) == stage.split(":", 1)[1]


def test_convert_round_trip_write(tmp_path: Path) -> None:
    proposal = convert_eval_file("xg_blend_ab", evals_dir=FIXTURE_EVALS_DIR)
    out = tmp_path / "xg_blend_ab.yaml"
    write_proposal_yaml(proposal, out)
    loaded = load_proposal_spec(out)
    assert loaded == proposal
    raw = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert raw["base"] == "dc_layered_v4"
    assert "hypothesis" in raw
    assert "intervention" in raw


def test_fixture_eval_still_loads_for_promote_paths() -> None:
    """Historical EvalSpec fixtures keep the EvalSpec loader covered."""
    spec = load_fixture_eval("cs_only_market_lambda_ab")
    slot = validate_eval_spec(spec)
    assert isinstance(slot, str)
    assert slot
