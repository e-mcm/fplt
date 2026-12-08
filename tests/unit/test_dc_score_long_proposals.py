"""The long-window score-slot re-run proposals (eval-protocol §1.2) resolve."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered and score kinds
from fplt.backtest.component_experiment import (
    model_for_pipeline,
    parse_component_window,
)
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.data.store import DataStore
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.proposal_run import component_slot, run_proposal_experiment
from fplt.loop.proposal_submit import resolve_proposal_arms
from fplt.loop.validate import validate_proposal
from fplt.models.component_params import resolve_component_params
from fplt.models.spec import get_component
from tests.builders import add_declared_sources, build_league

_ROOT = Path(__file__).resolve().parents[2]
_DIR = _ROOT / "configs/experiments/proposals"
_HALFLIFE = _DIR / "score-protocol-dc-halflife-long.yaml"
_TWOSCALE = _DIR / "score-protocol-dc-twoscale-long.yaml"
_PROPOSALS = [_HALFLIFE, _TWOSCALE]
# Staged seasons only until #606 (design §13.1 amendment) stages 2016-17+.
_DEV_SEASONS = ("2021-22", "2022-23")


@pytest.mark.parametrize("path", _PROPOSALS, ids=lambda p: p.stem)
def test_follows_score_slot_protocol(path: Path) -> None:
    """eval-protocol §1.2: long dev window, 2024-25 confirm, log-loss screen."""
    proposal = load_proposal_spec(path)
    assert component_slot(proposal) == "score"
    assert {m.stage for m in proposal.measures} == {"component:score"}
    stage1 = [g for g in proposal.gates.gates if g.stage == "component:score"]
    assert [g.metric for g in stage1] == ["scoreline_logloss"]
    assert proposal.gates.primary is not None
    assert proposal.gates.primary["metric"] == "scoreline_logloss"
    assert parse_component_window(proposal.windows.primary).seasons == _DEV_SEASONS
    # 2023-24 was this lever's first screening season, so it cannot confirm.
    assert proposal.windows.confirm == "2024-25"
    holdout = standing_holdout_season()
    assert holdout not in _DEV_SEASONS
    assert holdout != proposal.windows.confirm
    assert proposal.rerun_reason


@pytest.mark.parametrize("path", _PROPOSALS, ids=lambda p: p.stem)
def test_passes_validation(path: Path) -> None:
    result = validate_proposal(load_proposal_spec(path), require_brief=False)
    assert result.ok, result.issues


def _score_params(model: object) -> dict[str, object]:
    score = model.components["score"]  # type: ignore[attr-defined]
    return resolve_component_params(score.kind, score.params)


def test_halflife_arms_change_only_xi() -> None:
    proposal = load_proposal_spec(_HALFLIFE)
    control, treatments = resolve_proposal_arms(proposal)
    control_model = model_for_pipeline(control.pipeline)
    control_params = _score_params(control_model)
    assert control_params["xi"] == 0.0065
    xis: list[float] = []
    for arm in treatments:
        model = model_for_pipeline(arm.pipeline)
        params = _score_params(model)
        xis.append(float(params["xi"]))  # type: ignore[arg-type]
        assert {k: v for k, v in params.items() if k != "xi"} == {
            k: v for k, v in control_params.items() if k != "xi"
        }
        for slot in ("minutes", "involvement", "other"):
            assert model.components[slot] == control_model.components[slot]
    assert sorted(xis) == [0.0030, 0.0045, 0.0100, 0.0165, 0.0250]


def test_twoscale_arms_keep_production_score_params() -> None:
    proposal = load_proposal_spec(_TWOSCALE)
    control, treatments = resolve_proposal_arms(proposal)
    control_model = model_for_pipeline(control.pipeline)
    prod = _score_params(control_model)
    assert len({arm.pipeline_hash for arm in treatments}) == 6
    seen: set[tuple[object, object]] = set()
    for arm in treatments:
        assert set(arm.patch) == {"model.components.score"}
        model = model_for_pipeline(arm.pipeline)
        score = model.components["score"]
        assert score.kind == "dixon_coles_twoscale"
        params = _score_params(model)
        shared = set(prod) - {"xi"}
        assert {k: params[k] for k in shared} == {k: prod[k] for k in shared}
        assert params["xi"] == 0.0
        assert params["long_prior_strength"] == 3.0
        seen.add((params["xi_team"], params["xi_global"]))
        for slot in ("minutes", "involvement", "other"):
            assert model.components[slot] == control_model.components[slot]
        get_component(score.kind)(score)  # builds from the arm's params
    assert seen == {
        (team, glob) for team in (0.0065, 0.0100, 0.0165) for glob in (0.0, 0.0020)
    }


@pytest.mark.timeout(120)
@pytest.mark.slow
@pytest.mark.parametrize("path", _PROPOSALS, ids=lambda p: p.stem)
def test_stage1_screens_scoreline_logloss_score_only(
    path: Path, tmp_path: Path
) -> None:
    """End to end on the builder league: score-only, screened on log-loss."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["base"] = "dc_layered_v4"  # python MC; production base needs the wheel
    payload["windows"] = {"primary": "2024-25:1-1"}
    folder = tmp_path / "props"
    folder.mkdir()
    (folder / "long.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    data_dir = tmp_path / "data"
    add_declared_sources(build_league(DataStore(data_dir)))
    result = run_proposal_experiment(
        data_dir,
        "long",
        proposals_dir=folder,
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_long",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    metrics = result.arm_metrics
    # Score-only: component rows only, no prediction-stage (Monte Carlo) rows.
    assert set(metrics["stage"].unique()) == {"components"}
    assert "scoreline_logloss" in set(metrics["metric"].unique())
    assert metrics["arm"].n_unique() == len(result.arm_models)
