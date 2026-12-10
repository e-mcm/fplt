"""EvalSpec → ProposalSpec mechanical conversion (#463 PR2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.eval_spec import (
    ChangeSpec,
    ConfirmWindowSpec,
    EvalSpec,
    GatesSpec,
    KeepIfSpec,
    SuitesSpec,
    WindowSpec,
    load_eval_spec,
)
from fplt.backtest.exp_run import validate_eval_spec
from fplt.loop.eval_to_proposal import (
    EvalToProposalError,
    _gates_for,
    _measures_for,
    confirm_window_to_label,
    convert_eval_file,
    eval_spec_to_proposal,
    eval_window_to_label,
    intervention_from_eval,
    proposal_to_yaml_dict,
    write_proposal_yaml,
)
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.proposal_run import validate_proposal_ref
from fplt.loop.validate import intervention_stage, validate_proposal
from fplt.models.pipeline_patch import UnknownPatchPathError
from fplt.models.pipeline_spec import resolve_pipeline_model
from fplt.models.spec import ModelSpec
from fplt.models.spec_identity import without_data_sources
from fplt.schemas.loop_ideas import (
    ExpectedEffect,
    InterventionSpec,
    MeasureSpec,
    ProposalGates,
    ProposalSpec,
    ProposalWindows,
)
from tests.proposal_inputs import (
    cached_load_proposal_spec,
    cached_model_specs,
    install_shared_parses,
    shared_validator_inputs,
)
from tests.unit.eval_fixtures import FIXTURE_EVALS_DIR, load_fixture_eval


@pytest.fixture(autouse=True)
def _shared_proposal_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse parsed proposal YAML and the model registry across cases."""
    install_shared_parses(monkeypatch)


# Layered A/Bs migrated off configs/evals (no holdout-season screen, single slot).
_MIGRATED: tuple[str, ...] = (
    "crowd_transfers_ab",
    "cs_only_market_lambda_ab",
    "cs_only_player_rmse_ab",
    "dynamic_covariate_ratings_ab",
    "example_data_odds_prior",
    "fpl_availability_gate_ab",
    "involvement_xg_vs_shares_ab",
    "lgbm_minutes_hist_ab",
    "match_conditioned_other_ab",
    "minutes_appearance_order_ab",
    "minutes_gate_relative_ab",
    "minutes_injury_overlay_ab",
    "minutes_isotonic_ab",
    "minutes_p1p6_keep_ab",
    "penalty_bonus_01_ab",
    "penalty_bonus_0_ab",
    "penalty_event_involvement_ab",
    "penalty_miss_fallback_ab",
    "predicted_xi_ab",
    "prematch_1x2_prior_ab",
    "rate_uncertainty_ab",
    "xg_blend_ab",
)


def test_intervention_prefers_component_swap_for_xg_blend() -> None:
    spec = load_fixture_eval("xg_blend_ab")
    intervention = intervention_from_eval(spec, specs=cached_model_specs())
    assert intervention.component_swap is not None
    assert intervention.component_swap.slot == "involvement"
    assert intervention.component_swap.to == "involvement_xg_blend_1_v1"
    assert intervention_stage(intervention) == "component:involvement"


def test_swap_matches_a_registered_node_whatever_its_data_sources() -> None:
    """A treatment node equal to a registered spec but its declarations swaps."""
    loaded = cached_model_specs()
    v4 = loaded["dc_layered_v4"]
    bare = without_data_sources(loaded["isotonic_minutes_v1"])
    specs = {
        **loaded,
        "ctrl": v4.model_copy(update={"name": "ctrl"}),
        "treat": v4.model_copy(
            update={"name": "treat", "components": {**v4.components, "minutes": bare}}
        ),
    }
    with patch(
        "fplt.backtest.component_experiment.resolve_pipeline_model",
        side_effect=lambda pipeline: resolve_pipeline_model(pipeline, specs=specs),
    ):
        intervention = intervention_from_eval(_eval(), specs=specs)
    assert intervention.component_swap is not None
    assert intervention.component_swap.to == "isotonic_minutes_v1"


def test_penalty_bonus_leaf_patch_is_component_stage() -> None:
    spec = load_fixture_eval("penalty_bonus_0_ab")
    intervention = intervention_from_eval(spec, specs=cached_model_specs())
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
    proposal = cached_load_proposal_spec(path)
    assert proposal.gap_ids == [f"migrated.eval.{name}"]
    assert proposal.rerun_reason is not None
    assert "#463" in proposal.rerun_reason
    stage = intervention_stage(proposal.intervention)
    assert stage.startswith("component:")
    shared = shared_validator_inputs()
    result = validate_proposal(
        proposal,
        require_brief=False,
        spec_name=name,
        **shared,
    )
    assert result.ok, [f"{i.rule}: {i.message}" for i in result.issues]
    assert (
        validate_proposal_ref(
            str(path),
            specs=shared["specs"],
            base_loader=shared["base_loader"],
        )
        == stage.split(":", 1)[1]
    )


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


def _layered(
    name: str,
    *,
    components: dict[str, ModelSpec] | None = None,
    **params: Any,
) -> ModelSpec:
    """Minimal layered ModelSpec for converter edge cases."""
    return ModelSpec(
        name=name,
        kind="dc_layered",
        components=components
        or {
            "score": ModelSpec(name="score_a", kind="dixon_coles"),
            "minutes": ModelSpec(name="minutes_a", kind="empirical_minutes_v2"),
        },
        **params,
    )


def _eval(
    *,
    name: str = "demo_ab",
    control: str = "ctrl",
    treatment: str = "treat",
    seasons: list[str] | None = None,
    from_gw: int = 1,
    to_gw: int = 20,
    suites: SuitesSpec | None = None,
    gates: GatesSpec | None = None,
    gate: EvalGateSpec | None = None,
    protocol: str | None = None,
    confirm: ConfirmWindowSpec | None = None,
    screen_metric: str | None = None,
    kind: str = "component",
    slot: str = "minutes",
) -> EvalSpec:
    """Build a validated EvalSpec (or construct when seasons must be empty)."""
    change = ChangeSpec(lever="component_swap", slot=slot, orientation="opt_in")
    window = WindowSpec(
        seasons=seasons or ["2024-25"],
        from_gw=from_gw,
        to_gw=to_gw,
    )
    kwargs: dict[str, Any] = {
        "name": name,
        "kind": kind,
        "question": "Does the lever help?",
        "change": change,
        "control": control,
        "treatment": treatment,
        "window": window,
        "suites": suites or SuitesSpec(prediction=True, components=True),
        "gates": gates or GatesSpec(),
    }
    if gate is not None:
        kwargs["gate"] = gate
    if protocol is not None:
        kwargs["protocol"] = protocol
    if confirm is not None:
        kwargs["confirm_window"] = confirm
    if screen_metric is not None:
        kwargs["screen_metric"] = screen_metric
    return EvalSpec(**kwargs)


def test_eval_window_labels_cover_full_and_partial_spans() -> None:
    full = _eval(seasons=["2024-25"], from_gw=1, to_gw=38)
    assert eval_window_to_label(full) == "2024-25"
    multi_partial = _eval(seasons=["2022-23", "2023-24"], from_gw=1, to_gw=19)
    assert eval_window_to_label(multi_partial) == "2022-23..2023-24:1-19"
    empty = EvalSpec.model_construct(
        name="empty",
        kind="component",
        question="q",
        change=ChangeSpec(lever="component_swap", slot="minutes", orientation="opt_in"),
        control="c",
        treatment="t",
        window=WindowSpec.model_construct(
            seasons=[], from_gw=1, to_gw=1, modes=["walk_forward"]
        ),
        suites=SuitesSpec(),
        gates=GatesSpec(),
    )
    with pytest.raises(EvalToProposalError, match="empty window.seasons"):
        eval_window_to_label(empty)
    confirm = _eval(
        protocol="confirm",
        seasons=["2022-23"],
        from_gw=1,
        to_gw=38,
        confirm=ConfirmWindowSpec(season="2023-24", from_gw=1, to_gw=10),
    )
    assert confirm_window_to_label(confirm) == "2023-24:1-10"
    assert confirm_window_to_label(full) is None


def test_intervention_refuses_identical_unknown_and_multi_slot() -> None:
    specs = {
        "ctrl": _layered("ctrl"),
        "treat": _layered(
            "treat",
            components={
                "score": ModelSpec(name="score_b", kind="dixon_coles"),
                "minutes": ModelSpec(name="minutes_b", kind="empirical_minutes_v2"),
            },
        ),
        "same_minutes": _layered(
            "same_minutes",
            components={
                "score": ModelSpec(name="score_a", kind="dixon_coles"),
                "minutes": ModelSpec(name="minutes_b", kind="empirical_minutes_v2"),
            },
        ),
    }
    identical = EvalSpec.model_construct(
        name="same",
        kind="component",
        question="q",
        change=ChangeSpec(lever="component_swap", slot="minutes", orientation="opt_in"),
        control="ctrl",
        treatment="ctrl",
        window=WindowSpec(seasons=["2024-25"], from_gw=1, to_gw=10),
        suites=SuitesSpec(),
        gates=GatesSpec(),
    )
    with pytest.raises(EvalToProposalError, match="distinct control and treatment"):
        intervention_from_eval(identical, specs=specs)
    missing = _eval(control="ctrl", treatment="missing")
    with pytest.raises(EvalToProposalError, match="unknown ModelSpec"):
        intervention_from_eval(missing, specs=specs)
    multi = _eval(control="ctrl", treatment="treat")
    with pytest.raises(EvalToProposalError, match="single-slot"):
        intervention_from_eval(multi, specs=specs)
    fork = load_eval_spec("example_model_lgbm_vs_rolling")
    with pytest.raises(EvalToProposalError, match="single-slot"):
        intervention_from_eval(fork, specs=cached_model_specs())


def test_intervention_refuses_slot_missing_on_an_arm() -> None:
    control = ModelSpec(name="ctrl", kind="dc_layered")
    treatment = ModelSpec(
        name="treat",
        kind="dc_layered",
        components={
            "minutes": ModelSpec(name="minutes_b", kind="empirical_minutes_v2"),
        },
    )
    specs = {"ctrl": control, "treat": treatment}
    with pytest.raises(EvalToProposalError, match="slot 'minutes' missing"):
        intervention_from_eval(
            _eval(control="ctrl", treatment="treat"),
            specs=specs,
        )


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("swap boom"),
        KeyError("swap"),
        UnknownPatchPathError("model.components.involvement"),
    ],
)
def test_intervention_swap_exception_falls_through_to_leaf(exc: Exception) -> None:
    # xg_blend treatment component name is registered, so the swap arm is tried.
    spec = load_fixture_eval("xg_blend_ab")
    calls = {"n": 0}

    def _side_effect(*_a: object, **_k: object) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise exc
        return True

    with patch(
        "fplt.loop.eval_to_proposal._identity_matches",
        side_effect=_side_effect,
    ):
        intervention = intervention_from_eval(spec, specs=cached_model_specs())
    assert intervention.patch is not None or intervention.component_swap is not None


def test_intervention_leaf_unknown_path_and_inline_paths() -> None:
    control = _layered("ctrl")
    treatment = _layered(
        "treat",
        components={
            "score": ModelSpec(name="score_a", kind="dixon_coles"),
            "minutes": ModelSpec(
                name="minutes_inline_only",
                kind="empirical_minutes_v2",
                params={"predicted_xi": True},
            ),
        },
    )
    specs = {"ctrl": control, "treat": treatment}
    # Leaf drops an unknown path then succeeds on the remainder / inline.
    calls = {"n": 0}
    leaf_key = "model.components.minutes.params.predicted_xi"

    def _leaf_then_ok(
        control_name: str, treatment_name: str, patch: Any, **_: Any
    ) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise UnknownPatchPathError(leaf_key)
        return True

    with patch(
        "fplt.loop.eval_to_proposal._identity_matches",
        side_effect=_leaf_then_ok,
    ):
        intervention = intervention_from_eval(
            _eval(control="ctrl", treatment="treat"),
            specs=specs,
        )
    assert intervention.patch is not None

    # Unknown path not present in working → break, then inline succeeds.
    calls["n"] = 0

    def _bad_path_then_inline(
        control_name: str, treatment_name: str, patch: Any, **_: Any
    ) -> bool:
        calls["n"] += 1
        if calls["n"] == 1:
            raise UnknownPatchPathError("model.components.minutes.params.missing")
        return True

    with patch(
        "fplt.loop.eval_to_proposal._identity_matches",
        side_effect=_bad_path_then_inline,
    ):
        intervention = intervention_from_eval(
            _eval(control="ctrl", treatment="treat"),
            specs=specs,
        )
    assert intervention.patch is not None
    assert "model.components.minutes" in intervention.patch

    # KeyError on leaf → inline raises → conversion error.
    def _key_then_raise(
        control_name: str, treatment_name: str, patch: Any, **_: Any
    ) -> bool:
        keys = [str(k) for k in (patch or {})]
        if any(".params." in key for key in keys):
            raise KeyError("leaf")
        raise ValueError("inline failed")

    with (
        patch(
            "fplt.loop.eval_to_proposal._identity_matches",
            side_effect=_key_then_raise,
        ),
        pytest.raises(EvalToProposalError, match="cannot build component"),
    ):
        intervention_from_eval(
            _eval(control="ctrl", treatment="treat"),
            specs=specs,
        )

    # Inline identity never matches.
    with (
        patch(
            "fplt.loop.eval_to_proposal._identity_matches",
            return_value=False,
        ),
        pytest.raises(EvalToProposalError, match="no identity-preserving"),
    ):
        intervention_from_eval(
            _eval(control="ctrl", treatment="treat"),
            specs=specs,
        )


def test_measures_and_gates_helpers_cover_defaults_and_decisions() -> None:
    bare = _eval(
        suites=SuitesSpec(prediction=False, components=True, decisions=False),
        gates=GatesSpec(keep_if=KeepIfSpec()),
    )
    measures = _measures_for(bare, "minutes")
    assert measures[0].stage == "component:minutes"
    assert measures[0].metrics == ["brier_played", "brier_60"]

    unknown_slot = _measures_for(
        _eval(
            suites=SuitesSpec(prediction=False, components=False, decisions=False),
        ),
        "lineup",
    )
    assert unknown_slot[0].metrics == ["rmse"]

    decisions = _eval(
        suites=SuitesSpec(prediction=False, components=False, decisions=True),
    )
    dec_measures = _measures_for(decisions, "minutes")
    assert dec_measures[0].stage == "season"
    gates = _gates_for(decisions, "minutes", dec_measures)
    assert gates.primary["stage"] == "season"
    assert gates.primary["metric"] == "season_points"

    screened = _eval(
        suites=SuitesSpec(prediction=True, components=True),
        gates=GatesSpec(
            keep_if=KeepIfSpec(
                components_any=["brier_played"],
                prediction_any=["rmse"],
            )
        ),
        screen_metric="components/brier_60",
    )
    screened_measures = _measures_for(screened, "minutes")
    screened_gates = _gates_for(screened, "minutes", screened_measures)
    assert (screened_gates.gates[0].stage, screened_gates.gates[0].metric) == (
        "component:minutes",
        "brier_60",
    )

    # screen_metric identical to the first measure does not duplicate a gate.
    same = _eval(
        suites=SuitesSpec(prediction=True, components=True),
        gates=GatesSpec(
            keep_if=KeepIfSpec(
                components_any=["brier_played"],
                prediction_any=["rmse"],
            )
        ),
        screen_metric="components/brier_played",
        gate=EvalGateSpec(metric="rmse", min_effect=0.02, alpha=0.05),
    )
    same_measures = _measures_for(same, "minutes")
    same_gates = _gates_for(same, "minutes", same_measures)
    assert len(same_gates.gates) == 1
    assert same_gates.primary["stage"] == "prediction"
    assert same_gates.primary["metric"] == "rmse"


def test_screen_metric_gate_and_confirm_conversion() -> None:
    proposal = convert_eval_file(
        "penalty_bonus_0_ab",
        evals_dir=FIXTURE_EVALS_DIR,
        holdout_season="2025-26",
    )
    stages = [(g.stage, g.metric) for g in proposal.gates.gates]
    assert ("prediction", "log_goal") in stages
    assert proposal.windows.primary == "2024-25"

    market = convert_eval_file(
        "cs_only_market_lambda_ab",
        evals_dir=FIXTURE_EVALS_DIR,
        holdout_season="2025-26",
    )
    assert market.windows.primary == "2024-25"
    assert market.measures[0].stage == "component:score"


def test_proposal_yaml_omits_null_rerun_reason() -> None:
    proposal = ProposalSpec(
        hypothesis="h",
        gap_ids=["migrated.eval.demo"],
        base="dc_layered_v4",
        intervention=InterventionSpec(
            patch={"model.components.minutes.params.x": 1},
        ),
        measures=[
            MeasureSpec(stage="prediction", metrics=["rmse"], slices=["MID"]),
        ],
        expected_effect=ExpectedEffect(direction="improve", rough_size=0.01),
        gates=ProposalGates(
            type="superiority",
            primary={"stage": "prediction", "metric": "rmse", "window": "holdout"},
            gates=[],
            alpha=0.05,
            margin=0.01,
        ),
        est_cost_minutes=10,
        windows=ProposalWindows(primary="2024-25", confirm="2024-25:21-38"),
        rerun_reason=None,
    )
    dumped = proposal_to_yaml_dict(proposal)
    assert "rerun_reason" not in dumped
    assert dumped["windows"]["confirm"] == "2024-25:21-38"
    assert dumped["gates"]["margin"] == 0.01
    assert dumped["measures"][0]["slices"] == ["MID"]

    # Non-mapping / non-list dump shapes still return safely.
    with patch.object(
        ProposalSpec,
        "model_dump",
        return_value={
            "windows": "skip",
            "rerun_reason": None,
            "intervention": "skip",
            "gates": "skip",
            "measures": "skip",
        },
    ):
        odd = proposal_to_yaml_dict(proposal)
    assert odd["windows"] == "skip"
    assert "rerun_reason" not in odd


def test_refactor_kind_refused() -> None:
    refactor = load_eval_spec("example_refactor_no_behaviour")
    with pytest.raises(EvalToProposalError, match="kind"):
        eval_spec_to_proposal(refactor)
