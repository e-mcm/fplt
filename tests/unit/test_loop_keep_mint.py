"""Keep → challenger mint PR planning (B4 step 5)."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml

from fplt.cli import main
from fplt.loop.keep_mint import (
    KeepMintPlan,
    keep_mint_pr_body,
    keep_mint_pr_title,
    minted_challenger_name,
    plan_keep_mint,
    proposal_arm_patch,
)
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import check_registry_lock
from fplt.models.spec_patch import (
    SpecPatch,
    is_patched_name,
    mint_patched_arm,
    render_minted_spec,
)
from fplt.schemas.manifests import ExperimentVerdict
from fplt.store.experiments import experiment_dir

_REPO = Path(__file__).resolve().parents[2]
_PATH = "components.involvement.params.penalty_bonus"
_PATCH = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.05})
_DOSE = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.1})
_EXAMPLE = _REPO / "configs" / "evals" / "example_config_dc_v1_vs_v2.yaml"
_PROPOSAL = _REPO / "configs/experiments/proposals/score-protocol-dc-twoscale.yaml"
_BLEND = "model.components.minutes.params.logistic_blend"
_BLEND_PATCH = SpecPatch(
    base="dc_layered_v4", patch={"components.minutes.params.logistic_blend": 0.8}
)
_BLEND_ARM = "dc_layered_v4[minutes.logistic_blend=0.8]"


def _patched_eval(evals: Path, name: str = "pen005_ab") -> Path:
    """Write an EvalSpec whose treatment is the inline ``_PATCH`` arm."""
    evals.mkdir(parents=True, exist_ok=True)
    text = _EXAMPLE.read_text(encoding="utf-8")
    text = text.replace("name: example_config_dc_v1_vs_v2", f"name: {name}")
    text = text.replace("control: dc_layered_v1", "control: dc_layered_v4")
    text = text.replace(
        "treatment: dc_layered_v2",
        f"treatment: {{base: dc_layered_v4, patch: {{{_PATH}: 0.05}}}}",
    )
    path = evals / f"{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _proposal(folder: Path, intervention: dict[str, Any], name: str = "prop") -> Path:
    """Write a proposal on ``dc_layered_v4`` with ``intervention``."""
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "hypothesis": "A stronger logistic blend improves minutes Brier.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": "dc_layered_v4",
        "intervention": intervention,
        "measures": [{"stage": "component:minutes", "metrics": ["brier_60"]}],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {"stage": "season", "metric": "season_points"},
        },
        "est_cost_minutes": 5,
        "windows": {"primary": "2024-25:1-1"},
    }
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_minted_name_is_deterministic_and_patchable() -> None:
    name = minted_challenger_name(_PATCH)
    assert name == minted_challenger_name(
        SpecPatch(
            base="dc_layered_v4",
            patch={"components": {"involvement": {"params": {"penalty_bonus": 0.05}}}},
        )
    )
    digest = _PATCH.name.rpartition("__p")[2]
    assert name == f"dc_layered_v4_k{digest[:8]}"
    assert not is_patched_name(name)
    assert (
        minted_challenger_name(SpecPatch(base="dc_layered_v4", patch={_PATH: 0.1}))
        != name
    )


@pytest.mark.parametrize(
    ("overall", "reason"),
    [
        ("revert", "verdict is revert, not keep"),
        ("inconclusive", "verdict is inconclusive, not keep"),
        (None, "verdict is missing, not keep"),
    ],
)
def test_only_keep_mints(tmp_path: Path, overall: str | None, reason: str) -> None:
    spec = _patched_eval(tmp_path / "evals")
    assert plan_keep_mint(str(spec), "exp_1", overall) == reason


def test_unknown_specs_are_skipped(tmp_path: Path) -> None:
    reason = plan_keep_mint("no-such-eval", "exp_1", "keep", evals_dir=tmp_path)
    assert reason == "no-such-eval is neither an EvalSpec nor a proposal"
    junk = tmp_path / "junk.yaml"
    junk.write_text("name: [unclosed\n", encoding="utf-8")
    assert isinstance(plan_keep_mint(str(junk), "exp_1", "keep"), str)


def test_registered_treatment_needs_no_mint() -> None:
    assert (
        plan_keep_mint(str(_EXAMPLE), "exp_1", "keep")
        == "arm dc_layered_v2 is already a registered ModelSpec"
    )


def test_patched_treatment_plans_a_mint_by_path_or_stem(tmp_path: Path) -> None:
    evals = tmp_path / "evals"
    path = _patched_eval(evals)
    expected = KeepMintPlan(
        experiment_id="exp_1",
        eval_name="pen005_ab",
        arm=_PATCH.name,
        base="dc_layered_v4",
        name=minted_challenger_name(_PATCH),
    )
    assert plan_keep_mint(str(path), "exp_1", "keep") == expected
    assert plan_keep_mint("pen005_ab", "exp_1", "keep", evals_dir=evals) == expected
    assert expected.branch == "challenger/exp_1"


def _dosed_eval(evals: Path) -> Path:
    """``_patched_eval`` plus a patched and a registered dose arm."""
    path = _patched_eval(evals)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    raw["dose_arms"] = [
        {"base": _DOSE.base, "patch": {_PATH: 0.1}},
        "dc_layered_v2",
    ]
    raw["baselines"] = ["dc_layered_v1"]
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("selected", "winner"),
    [("treatment", _PATCH), (_PATCH.name, _PATCH), (_DOSE.name, _DOSE)],
)
def test_eval_keep_mints_the_winning_arm(
    tmp_path: Path, selected: str, winner: SpecPatch
) -> None:
    """Regression: ``penalty_bonus_lgbm_ab`` kept a dose arm, minted the other."""
    plan = plan_keep_mint(
        str(_dosed_eval(tmp_path / "evals")), "exp_1", "keep", arm=selected
    )
    assert isinstance(plan, KeepMintPlan)
    assert (plan.arm, plan.name) == (winner.name, minted_challenger_name(winner))
    assert f"--arm '{winner.name}'" in plan.mint_command
    assert f"**keep** for its arm `{winner.name}`" in keep_mint_pr_body(plan)


@pytest.mark.parametrize(
    ("selected", "reason"),
    [
        (None, "names no winning arm"),
        ("control", "arm 'control' is not a candidate arm"),
        ("dc_layered_v1", "arm 'dc_layered_v1' is not a candidate arm"),
        ("dc_layered_v2", "arm dc_layered_v2 is already a registered ModelSpec"),
    ],
)
def test_eval_keep_without_a_mintable_winner_skips(
    tmp_path: Path, selected: str | None, reason: str
) -> None:
    """Never guess: no winner, a non-candidate or a registered spec mints nothing."""
    plan = plan_keep_mint(
        str(_dosed_eval(tmp_path / "evals")), "exp_1", "keep", arm=selected
    )
    assert isinstance(plan, str)
    assert reason in plan


def test_pr_title_and_body_never_edit_production() -> None:
    plan = KeepMintPlan(
        experiment_id="exp_1",
        eval_name="pen005_ab",
        arm=_PATCH.name,
        base="dc_layered_v4",
        name="dc_layered_v4_kabc12345",
    )
    assert keep_mint_pr_title(plan) == (
        "Mint dc_layered_v4_kabc12345 from keep experiment exp_1"
    )
    body = keep_mint_pr_body(plan)
    assert (
        f"fplt spec mint pen005_ab --arm '{_PATCH.name}' --name dc_layered_v4_kabc12345"
    ) in body
    assert "does **not** touch `configs/ops/production.yaml`" in body
    assert (
        "  - {line: challenger_h3, spec: dc_layered_v4_kabc12345, horizon: 3, "
        "role: candidate, squad_mode: virtual}\n"
    ) in body
    assert "\npromote-eval-run: exp_1\n" in body
    assert "CI does not start on its own for this bot PR" in body
    assert "dispatched `ci.yml` on this branch" in body


def test_planned_name_mints_cleanly(tmp_path: Path) -> None:
    models = tmp_path / "models"
    shutil.copytree(_REPO / "configs" / "models", models)
    plan = plan_keep_mint(str(_patched_eval(tmp_path / "evals")), "exp_1", "keep")
    assert isinstance(plan, KeepMintPlan)
    minted = mint_patched_arm(_PATCH, plan.name, models_dir=models)
    assert minted.spec_path == models / f"{plan.name}.yaml"
    check_registry_lock(
        specs=load_model_specs(models), lock_path=models / "registry.lock.yaml"
    )


def test_cli_challenger_plans_and_writes_body(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = _patched_eval(tmp_path / "evals")
    body = tmp_path / "body.md"
    main(
        [
            "spec",
            "challenger",
            str(spec),
            "--experiment",
            "exp_1",
            "--verdict",
            "keep",
            "--body-out",
            str(body),
        ]
    )
    out = capsys.readouterr().out.splitlines()
    name = minted_challenger_name(_PATCH)
    assert out == [
        f"mint={name}",
        f"arm={_PATCH.name}",
        "branch=challenger/exp_1",
        f"title=Mint {name} from keep experiment exp_1",
    ]
    assert "promote-eval-run: exp_1" in body.read_text(encoding="utf-8")


def test_cli_challenger_reads_verdict_from_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.settings import get_settings

    data = tmp_path / "data"
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    get_settings.cache_clear()
    spec = str(_patched_eval(tmp_path / "evals"))
    try:
        main(["spec", "challenger", spec, "--experiment", "exp_1"])
        assert capsys.readouterr().out == "skip=verdict is missing, not keep\n"
        results = experiment_dir(data, "exp_1") / "results"
        results.mkdir(parents=True)
        verdict = ExperimentVerdict(
            overall="keep", computed_at=datetime(2026, 12, 1, tzinfo=UTC)
        )
        (results / "verdict.json").write_text(
            verdict.model_dump_json(), encoding="utf-8"
        )
        main(["spec", "challenger", spec, "--experiment", "exp_1"])
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert out.startswith(f"mint={minted_challenger_name(_PATCH)}\n")


def test_patched_proposal_arm_keep_plans_a_deterministic_mint(tmp_path: Path) -> None:
    folder = tmp_path / "proposals"
    path = _proposal(folder, {"patch": {_BLEND: 0.8}})
    expected = KeepMintPlan(
        experiment_id="exp_1",
        eval_name=str(path),
        arm=_BLEND_ARM,
        base="dc_layered_v4",
        name=minted_challenger_name(_BLEND_PATCH),
    )
    assert plan_keep_mint(str(path), "exp_1", "keep") == expected
    assert plan_keep_mint(str(path), "exp_1", "keep", arm=_BLEND_ARM) == expected
    by_stem = plan_keep_mint("prop", "exp_1", "keep", proposals_dir=folder)
    assert isinstance(by_stem, KeepMintPlan)
    assert by_stem.name == expected.name
    assert expected.name == f"dc_layered_v4_k{_BLEND_PATCH.name[-12:-4]}"
    assert expected.mint_command == (
        f"fplt spec mint {path} --arm '{_BLEND_ARM}' --name {expected.name}"
    )
    assert f"`{expected.mint_command}`" in keep_mint_pr_body(expected)
    assert plan_keep_mint(str(path), "exp_1", "revert") == (
        "verdict is revert, not keep"
    )


def test_proposal_arm_patch_maps_model_levers_and_swaps(tmp_path: Path) -> None:
    folder = tmp_path / "proposals"
    path = _proposal(folder, {"patch": {_BLEND: 0.8}})
    assert proposal_arm_patch(str(path)) == (_BLEND_ARM, _BLEND_PATCH)
    swap = _proposal(
        folder,
        {"component_swap": {"slot": "minutes", "to": "isotonic_minutes_v1"}},
        name="swap",
    )
    label, patch = proposal_arm_patch(str(swap))
    assert label == "dc_layered_v4[minutes=isotonic_minutes_v1]"
    assert patch.patch["components.minutes"]["name"] == "isotonic_minutes_v1"


def _proposal_base() -> str:
    """Base model the committed sweep proposal resolves to (tracks production)."""
    from fplt.loop.ideas import load_proposal_spec
    from fplt.loop.proposal_submit import resolve_proposal_arms

    control, _ = resolve_proposal_arms(load_proposal_spec(_PROPOSAL))
    return control.pipeline.model_name


def test_sweep_proposal_needs_the_selected_arm() -> None:
    base = _proposal_base()
    labels = [
        f"{base}[score=dc_twoscale_xt{t}_xg{g}]"
        for t in ("0100", "0165")
        for g in ("0000", "0020")
    ]
    reason = plan_keep_mint(str(_PROPOSAL), "exp_1", "keep")
    assert reason == (
        f"proposal arm cannot be minted: 4 treatment arms; pass --arm (one of {labels})"
    )
    plan = plan_keep_mint(str(_PROPOSAL), "exp_1", "keep", arm=labels[-1])
    assert isinstance(plan, KeepMintPlan)
    assert plan.base == base
    assert plan.arm == labels[-1]
    other = plan_keep_mint(str(_PROPOSAL), "exp_1", "keep", arm=labels[0])
    assert isinstance(other, KeepMintPlan)
    assert other.name != plan.name
    missing = plan_keep_mint(str(_PROPOSAL), "exp_1", "keep", arm="nope")
    assert missing == (
        f"proposal arm cannot be minted: arm 'nope' is not a treatment arm "
        f"(one of {labels})"
    )


@pytest.mark.parametrize(
    ("intervention", "reason"),
    [
        (
            {"patch": {"planner.horizon": 5}},
            "proposal arm cannot be minted: lever 'planner.horizon' is outside "
            "the model; mint it by hand",
        ),
        (
            # Same-kind inline node: the pipeline replaces it, a ModelSpec patch
            # would deep-merge, so the minted spec would not be the arm.
            {
                "sweep": {
                    "model.components.score": [
                        {"name": "s", "kind": "dixon_coles", "params": {"xi": 0.01}}
                    ]
                }
            },
            "proposal arm cannot be minted: arm 'dc_layered_v4[score=s]' does "
            "not map onto a ModelSpec patch",
        ),
        # The arm keeps the score's inherited match_odds declaration, which
        # the frozen stack lacks; dedup ignores data_sources (owner decision).
        (
            {"patch": {"model.components.score.params.market_cs_strength": 0.0}},
            "arm dc_layered_v4[score.market_cs_strength=0] is already registered "
            "as dc_layered_v3",
        ),
        (
            {"component_swap": {"slot": "minutes", "to": "isotonic_minutes_v1"}},
            "arm dc_layered_v4[minutes=isotonic_minutes_v1] is already registered "
            "as dc_layered_minutes_isotonic_v1",
        ),
        # Score swaps (bug kind meaning): once the standalone score specs
        # declared data_sources and the tree's inline nodes did not, these
        # arms stopped hashing like the registered spec and were minted again.
        (
            {"component_swap": {"slot": "score", "to": "dixon_coles_covariate_v1"}},
            "arm dc_layered_v4[score=dixon_coles_covariate_v1] is already "
            "registered as dc_layered_covariate_v1",
        ),
        (
            {"component_swap": {"slot": "score", "to": "dixon_coles_cs_v1"}},
            "proposal arm cannot be minted: patch on 'dc_layered_v4' does not "
            "change what the spec predicts (no-op arm)",
        ),
    ],
)
def test_unmintable_or_registered_proposal_arms_skip(
    tmp_path: Path, intervention: dict[str, Any], reason: str
) -> None:
    path = _proposal(tmp_path / "proposals", intervention)
    assert plan_keep_mint(str(path), "exp_1", "keep") == reason


def test_cli_mints_a_proposal_arm_like_the_plan(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    models = tmp_path / "models"
    shutil.copytree(_REPO / "configs" / "models", models)
    path = _proposal(tmp_path / "proposals", {"patch": {_BLEND: 0.8}})
    body = tmp_path / "body.md"
    main(
        [
            "spec",
            "challenger",
            str(path),
            "--experiment",
            "exp_1",
            "--verdict",
            "keep",
            "--arm",
            _BLEND_ARM,
            "--body-out",
            str(body),
        ]
    )
    name = minted_challenger_name(_BLEND_PATCH)
    assert capsys.readouterr().out.splitlines() == [
        f"mint={name}",
        f"arm={_BLEND_ARM}",
        "branch=challenger/exp_1",
        f"title=Mint {name} from keep experiment exp_1",
    ]
    assert f"--arm '{_BLEND_ARM}'" in body.read_text(encoding="utf-8")
    lock = models / "registry.lock.yaml"
    argv = ["spec", "mint", str(path), "--name", name]
    argv += ["--models-dir", str(models), "--lock", str(lock)]
    main([*argv, "--arm", _BLEND_ARM])
    assert capsys.readouterr().out.startswith(f"spec={models / f'{name}.yaml'}\n")
    text = (models / f"{name}.yaml").read_text(encoding="utf-8")
    assert text == render_minted_spec(_BLEND_PATCH, name)
    check_registry_lock(specs=load_model_specs(models), lock_path=lock)
    with pytest.raises(SystemExit) as exited:
        main([*argv, "--arm", "nope"])
    assert exited.value.code == 1
    assert "is not a treatment arm" in capsys.readouterr().err


def test_cli_challenger_reads_selected_arm_from_verdict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.settings import get_settings

    data = tmp_path / "data"
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    get_settings.cache_clear()
    base = _proposal_base()
    labels = [
        f"{base}[score=dc_twoscale_xt0100_xg0000]",
        f"{base}[score=dc_twoscale_xt0165_xg0020]",
    ]
    results = experiment_dir(data, "exp_1") / "results"
    results.mkdir(parents=True)
    try:
        for label in labels:
            verdict = ExperimentVerdict(
                overall="keep",
                computed_at=datetime(2026, 12, 1, tzinfo=UTC),
                selected_arm=label,
            )
            (results / "verdict.json").write_text(
                verdict.model_dump_json(), encoding="utf-8"
            )
            main(["spec", "challenger", str(_PROPOSAL), "--experiment", "exp_1"])
            assert f"\narm={label}\n" in capsys.readouterr().out
    finally:
        get_settings.cache_clear()


def test_cli_spec_without_subcommand_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["spec"])
    assert exited.value.code == 2
    assert "mint|challenger" in capsys.readouterr().err
