"""Keep → challenger mint PR planning (B4 step 5)."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from fplt.cli import main
from fplt.loop.keep_mint import (
    KeepMintPlan,
    keep_mint_pr_body,
    keep_mint_pr_title,
    minted_challenger_name,
    plan_keep_mint,
)
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import check_registry_lock
from fplt.models.spec_patch import SpecPatch, is_patched_name, mint_patched_arm
from fplt.schemas.manifests import ExperimentVerdict
from fplt.store.experiments import experiment_dir

_REPO = Path(__file__).resolve().parents[2]
_PATH = "components.involvement.params.penalty_bonus"
_PATCH = SpecPatch(base="dc_layered_v4", patch={_PATH: 0.05})
_EXAMPLE = _REPO / "configs" / "evals" / "example_config_dc_v1_vs_v2.yaml"
_PROPOSAL = _REPO / "configs/experiments/proposals/2026-27-gw13-dc-twoscale.yaml"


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


def test_proposal_and_unknown_specs_are_skipped(tmp_path: Path) -> None:
    for ref in (str(_PROPOSAL), "no-such-eval"):
        reason = plan_keep_mint(ref, "exp_1", "keep", evals_dir=tmp_path)
        assert reason == f"{ref} is not an EvalSpec; mint proposal arms by hand"
    junk = tmp_path / "junk.yaml"
    junk.write_text("name: [unclosed\n", encoding="utf-8")
    assert isinstance(plan_keep_mint(str(junk), "exp_1", "keep"), str)


def test_registered_treatment_needs_no_mint() -> None:
    assert (
        plan_keep_mint(str(_EXAMPLE), "exp_1", "keep")
        == "treatment dc_layered_v2 is already a registered ModelSpec"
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
    assert "fplt spec mint pen005_ab --name dc_layered_v4_kabc12345" in body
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


def test_cli_spec_without_subcommand_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exited:
        main(["spec"])
    assert exited.value.code == 2
    assert "mint|challenger" in capsys.readouterr().err
