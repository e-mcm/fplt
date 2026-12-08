"""The two-timescale DC challenger spec and its experiment proposal resolve."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered and score kinds
from fplt.automation.production import load_production_ops
from fplt.backtest.component_experiment import model_for_pipeline
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.data.store import DataStore
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.proposal_run import component_slot, run_proposal_experiment
from fplt.loop.proposal_submit import resolve_proposal_arms
from fplt.models.component_params import resolve_component_params
from fplt.models.components.score.dixon_coles_twoscale import TwoScaleMatchScoreModel
from fplt.models.spec import get_component, load_model_specs
from fplt.models.spec_identity import spec_hash
from tests.builders import add_declared_sources, build_league

_ROOT = Path(__file__).resolve().parents[2]
_PROPOSAL = _ROOT / "configs/experiments/proposals/score-protocol-dc-twoscale.yaml"
_SPEC = "dc_layered_v4_twoscale"


def test_challenger_forks_only_the_score_node() -> None:
    specs = load_model_specs()
    parent, fork = specs["dc_layered_v4"], specs[_SPEC]
    assert fork.components["score"].kind == "dixon_coles_twoscale"
    for slot in ("minutes", "involvement", "other"):
        assert fork.components[slot] == parent.components[slot]
    assert fork.params == parent.params
    assert spec_hash(fork) != spec_hash(parent)
    # Production score params carry over (minus the single xi).
    prod = resolve_component_params("dixon_coles", parent.components["score"].params)
    new = resolve_component_params(
        "dixon_coles_twoscale", fork.components["score"].params
    )
    shared = set(prod) - {"xi"}
    assert {key: new[key] for key in shared} == {key: prod[key] for key in shared}
    assert new["xi"] == 0.0
    assert isinstance(
        get_component(fork.components["score"].kind)(fork.components["score"]),
        TwoScaleMatchScoreModel,
    )


def test_challenger_is_not_production() -> None:
    assert load_production_ops().models != [_SPEC]
    assert _SPEC not in load_production_ops().models


def test_proposal_arms_resolve_against_production() -> None:
    proposal = load_proposal_spec(_PROPOSAL)
    assert component_slot(proposal) == "score"
    screening = {proposal.windows.primary, proposal.windows.confirm}
    assert screening == {"2023-24", "2024-25"}
    assert standing_holdout_season() not in screening
    control, treatments = resolve_proposal_arms(proposal)
    assert len(treatments) == 4
    assert len({arm.pipeline_hash for arm in treatments}) == 4
    assert control.pipeline_hash not in {arm.pipeline_hash for arm in treatments}
    control_model = model_for_pipeline(control.pipeline)
    seen: set[tuple[float, float]] = set()
    for arm in treatments:
        assert set(arm.patch) == {"model.components.score"}
        model = model_for_pipeline(arm.pipeline)
        score = model.components["score"]
        assert score.kind == "dixon_coles_twoscale"
        params = resolve_component_params(score.kind, score.params)
        seen.add((params["xi_team"], params["xi_global"]))
        assert params["long_prior_strength"] == 3.0
        # Only the score slot changes; every other slot is production's.
        for slot in ("minutes", "involvement", "other"):
            assert model.components[slot] == control_model.components[slot]
        assert model.params == control_model.params
        # The component actually builds from the arm's params.
        assert isinstance(get_component(score.kind)(score), TwoScaleMatchScoreModel)
    assert seen == {(0.0100, 0.0), (0.0100, 0.0020), (0.0165, 0.0), (0.0165, 0.0020)}


@pytest.mark.parametrize("stage", ["component:score", "season"])
def test_proposal_measures_cover_stage(stage: str) -> None:
    proposal = load_proposal_spec(_PROPOSAL)
    assert stage in {measure.stage for measure in proposal.measures}


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_proposal_runs_stage1_on_the_builder_league(tmp_path: Path) -> None:
    """The real proposal's four arms fit and score end to end (tiny league)."""
    payload = yaml.safe_load(_PROPOSAL.read_text(encoding="utf-8"))
    payload["base"] = "dc_layered_v4"  # python MC; production base needs the wheel
    payload["windows"] = {"primary": "2024-25:1-1"}
    folder = tmp_path / "props"
    folder.mkdir()
    (folder / "twoscale.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    data_dir = tmp_path / "data"
    add_declared_sources(build_league(DataStore(data_dir)))
    result = run_proposal_experiment(
        data_dir,
        "twoscale",
        proposals_dir=folder,
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_twoscale",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert len(result.arm_models) == 5  # control + four treatments
    assert result.arm_metrics["arm"].n_unique() == 5
