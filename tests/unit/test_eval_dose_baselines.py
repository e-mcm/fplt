"""EvalSpec ``dose_arms`` vs ``baselines``: stage 2 selects only candidates.

Regression for ``bench_minutes_match_other_ab``: its descriptive single-lever
arms (an older base) sat in the one ``arms:`` list, and stage 2 selected
``dc_layered_bench_minutes_v1`` over the treatment. Baselines are now readout
only; dose arms stay selectable.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml

from fplt.backtest.eval_spec import (
    LEGACY_ARMS_MESSAGE,
    EvalSpec,
    compare_arm_names,
    load_eval_spec,
)
from fplt.backtest.exp_decide import all_arms_untested, decide_experiment
from fplt.backtest.exp_run import _screen_from_metrics, run_experiment
from fplt.backtest.two_stage_screening import ArmStageScore, run_two_stage_screen
from fplt.backtest.two_stage_screening import ScreeningConfig as Screening
from fplt.loop.config import LoopConfig
from fplt.models.spec_patch import patched_spec_name
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentManifest,
    ExperimentWindow,
)
from fplt.schemas.two_stage_screening import (
    TWO_STAGE_SCREEN_COLUMNS,
    TwoStageScreenSchema,
)
from fplt.store.experiment_submit import load_eval_ref, submit_batch
from fplt.store.experiments import (
    hash_eval_spec_payload,
    load_experiment_manifest,
    write_experiment_manifest,
)
from tests.experiment_support import stage1_data_copy
from tests.unit.test_exp_run import _by_gw_frame, _metrics_frame, _write_eval

_TS = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
_EXP = "exp_20261205T120000Z_dosebl"
_BLEND = "components.minutes.params.logistic_blend"
_DOSE = patched_spec_name("dc_layered_v4", {_BLEND: 0.9})


def _payload(**extra: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "name": "dose_baseline_demo",
        "kind": "config",
        "question": "Does the stronger blend help?",
        "change": {"lever": "hyperparam", "allow_multi_lever": True, "diff": ["x"]},
        "control": "dc_layered_v4",
        "treatment": "dc_layered_v2",
    }
    payload.update(extra)
    return payload


# --- EvalSpec shape -----------------------------------------------------------


def test_legacy_arms_key_is_rejected_with_the_split_message() -> None:
    with pytest.raises(ValueError, match="'dose_arms:'") as excinfo:
        EvalSpec.model_validate(_payload(arms=["dc_layered_v3"]))
    assert LEGACY_ARMS_MESSAGE in str(excinfo.value)


def test_empty_legacy_arms_is_the_hash_stable_dump_shape() -> None:
    bare = EvalSpec.model_validate(_payload())
    dumped = bare.model_dump(mode="json")
    # Specs without extras dump the pre-split ``arms: []`` so their
    # eval_spec_hash (exp-run resume key) does not move.
    assert dumped["arms"] == []
    assert "dose_arms" not in dumped
    assert "baselines" not in dumped
    assert EvalSpec.model_validate(dumped) == bare
    assert EvalSpec.model_validate(_payload(arms=None)) == bare
    assert bare.extra_arms == []


def test_spec_without_extras_keeps_its_pre_split_hash() -> None:
    # Frozen before the split (main @ 6caa84d7); any drift here re-keys every
    # submitted experiment of a spec without extra arms.
    spec = load_eval_spec("example_config_dc_v1_vs_v2")
    digest = hash_eval_spec_payload(spec.model_dump(mode="json"))
    assert digest == "143da3acc2871b4f61d77ea49339f39de74150c2956e620e83956cab533a407f"


def test_dose_arms_and_baselines_dump_and_order() -> None:
    spec = EvalSpec.model_validate(
        _payload(
            dose_arms=[{"base": "dc_layered_v4", "patch": {_BLEND: 0.9}}],
            baselines=["dc_layered_v3"],
        )
    )
    assert spec.dose_arms == [_DOSE]
    assert spec.baselines == ["dc_layered_v3"]
    assert spec.extra_arms == [_DOSE, "dc_layered_v3"]
    assert set(spec.patched_arms) == {_DOSE}
    assert compare_arm_names(spec) == [
        "dc_layered_v4",
        "dc_layered_v2",
        _DOSE,
        "dc_layered_v3",
    ]
    dumped = spec.model_dump(mode="json")
    assert "arms" not in dumped
    assert EvalSpec.model_validate(dumped) == spec
    patched_baseline = EvalSpec.model_validate(
        _payload(baselines=[{"base": "dc_layered_v4", "patch": {_BLEND: 0.9}}])
    )
    assert patched_baseline.baselines == [_DOSE]
    assert set(patched_baseline.patched_arms) == {_DOSE}


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ({"dose_arms": ["a"], "baselines": ["a"]}, "both dose_arms and baselines"),
        ({"baselines": ["dc_layered_v4"]}, "baselines entry .* duplicates control"),
        ({"baselines": ["dc_layered_v2"]}, "duplicates control or treatment"),
        ({"dose_arms": ["dc_layered_v2"]}, "dose_arms entry .* duplicates"),
        ({"baselines": ["a", "a"]}, "baselines must be unique"),
        ({"dose_arms": ["a", "a"]}, "dose_arms must be unique"),
    ],
)
def test_arm_list_validators(extra: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        EvalSpec.model_validate(_payload(**extra))


def test_equivalence_kinds_reject_baselines() -> None:
    spec = load_eval_spec("example_refactor_no_behaviour")
    payload = {**spec.model_dump(mode="json"), "baselines": ["dc_layered_v3"]}
    with pytest.raises(ValueError, match="leave dose_arms and baselines empty"):
        EvalSpec.model_validate(payload)


@pytest.mark.parametrize(
    ("name", "baselines"),
    [
        (
            "bench_minutes_match_other_ab",
            ["dc_layered_bench_minutes_v1", "dc_layered_match_other_v1"],
        ),
        ("defcon_bucket_minutes_ab", ["dc_layered_defcon_mean_v1"]),
        (
            "minutes_bench_ab",
            ["dc_layered_nohard_v1", "dc_layered_bench_minutes_nohard_v1"],
        ),
        ("stacked_residual_ab", ["lgbm_direct_v2"]),
    ],
)
def test_descriptive_extra_arms_are_baselines(name: str, baselines: list[str]) -> None:
    spec = load_eval_spec(name)
    assert spec.baselines == baselines
    assert spec.dose_arms == []


# --- manifest roles -----------------------------------------------------------


def _arm(name: str, role: str) -> ExperimentArm:
    return ExperimentArm(arm=name, role=role, spec_hash="h" * 16, spec_label=name)  # type: ignore[arg-type]


def _manifest(
    arms: Sequence[ExperimentArm], gates: dict[str, Any]
) -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id=_EXP,
        flavour="ab",
        question="Does the stronger blend help?",
        arms=list(arms),
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=38)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        gates=gates,
        eval_spec="dose_baseline_demo",
        eval_spec_hash="d" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
    )


_ARMS = (
    _arm("control", "control"),
    _arm("treatment", "treatment"),
    _arm("dose_a", "dose"),
    _arm("base_b", "baseline"),
)


def test_readout_only_roles_and_legacy_manifest_load() -> None:
    manifest = _manifest(_ARMS, {})
    assert manifest.readout_only_arms() == frozenset({"base_b"})
    assert [a.readout_only for a in manifest.arms] == [False, False, False, True]
    # A manifest written before ``dose`` existed tags every extra ``baseline``.
    legacy = json.loads(manifest.model_dump_json())
    legacy["arms"][2]["role"] = "baseline"
    loaded = ExperimentManifest.model_validate(legacy)
    assert loaded.readout_only_arms() == frozenset({"dose_a", "base_b"})


def test_submit_tags_dose_and_baseline_roles(tmp_path: Path) -> None:
    spec = EvalSpec.model_validate(
        _payload(dose_arms=["dc_layered_v1"], baselines=["dc_layered_v3"])
    )
    result = submit_batch(
        tmp_path,
        [spec],
        batch_label="roles",
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        build_id=None,
        submitted_at=_TS,
        batch_id="batch_20261205T120000Z_roless",
        host="test",
        submitted_by="test",
    )
    manifest = load_experiment_manifest(tmp_path, result.experiment_ids[0])
    roles = {a.arm: a.role for a in manifest.arms}
    assert roles == {
        "control": "control",
        "treatment": "treatment",
        "dc_layered_v1": "dose",
        "dc_layered_v3": "baseline",
    }


# --- stage 1 screen -----------------------------------------------------------


def test_screen_never_selects_a_readout_arm() -> None:
    scores = [
        ArmStageScore(arm="treatment", effect=0.02, p_value=0.01),
        ArmStageScore(arm="dose_a", effect=0.03, p_value=0.005),
        ArmStageScore(arm="base_b", effect=0.5, p_value=1e-9),
    ]
    screen = run_two_stage_screen(scores, config=Screening(), readout_arms={"base_b"})
    rows = {r["arm"]: r for r in screen.iter_rows(named=True)}
    base = rows["base_b"]
    assert base["stop_reason"] == "baseline"
    assert base["stop_stage"] == "stage1"
    assert base["stage1_effect"] == pytest.approx(0.5)
    assert base["stage1_p"] == pytest.approx(1e-9)
    assert base["stage1_q"] is None
    assert not base["stage1_pass"]
    assert not base["stage2_selected"]
    assert rows["treatment"]["stage2_selected"]
    assert rows["dose_a"]["stage2_selected"]
    # The baseline sits outside the BH family: candidates' q equal a screen
    # without it.
    alone = run_two_stage_screen(scores[:2], config=Screening())
    q_alone = dict(zip(alone["arm"], alone["stage1_q"], strict=True))
    assert rows["dose_a"]["stage1_q"] == pytest.approx(q_alone["dose_a"])
    # A readout arm takes no stage-2 slot from a candidate.
    capped = run_two_stage_screen(
        scores, config=Screening(stage2_cap=1), readout_arms={"base_b"}
    )
    assert capped.filter(pl.col("stage2_selected"))["arm"].to_list() == ["dose_a"]
    with pytest.raises(ValueError, match="readout arms"):
        run_two_stage_screen(
            scores,
            config=Screening(),
            stage2_scores=[scores[2]],
            readout_arms={"base_b"},
        )


def test_screen_from_metrics_marks_baselines() -> None:
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 0.002, 12).tolist()
    by_gw = _by_gw_frame(
        {
            "control": [0.25] * 12,
            "treatment": [0.24 + e for e in noise],
            "base_b": [0.10 + e for e in noise],
        }
    )
    metrics = _metrics_frame(
        arms=["control", "treatment", "base_b"], values=[0.25, 0.24, 0.10]
    )
    screen = _screen_from_metrics(metrics, by_gw, readout_arms={"base_b"})
    reasons = dict(zip(screen["arm"], screen["stop_reason"], strict=True))
    assert reasons == {
        "control": "control",
        "base_b": "baseline",
        "treatment": "stage2_complete",
    }


def test_all_arms_untested_ignores_baseline_rows() -> None:
    screen = _screen_rows(
        {"treatment": ("stage1_insufficient_gws", False), "base_b": ("baseline", False)}
    )
    assert all_arms_untested(screen)
    only_baseline = _screen_rows({"base_b": ("baseline", False)})
    assert not all_arms_untested(only_baseline)


# --- stage 2 (the regression) --------------------------------------------------


def _screen_rows(rows: dict[str, tuple[str, bool]]) -> pl.DataFrame:
    """Screen rows ``arm -> (stop_reason, stage2_selected)`` plus control."""
    out = [
        {
            "arm": arm,
            "stop_stage": "stage2" if selected else "stage1",
            "stop_reason": reason,
            "stage1_effect": 0.01,
            "stage1_p": 0.01,
            "stage1_q": 0.02,
            "stage1_pass": selected,
            "stage2_selected": selected,
            "stage2_effect": None,
            "stage2_p": None,
            "schema_version": SCHEMA_VERSION,
        }
        for arm, (reason, selected) in {"control": ("control", False), **rows}.items()
    ]
    return TwoStageScreenSchema.validate(
        pl.DataFrame(out, schema=TWO_STAGE_SCREEN_COLUMNS)
    )


def _series(mean: float, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    return (mean + rng.normal(0.0, 0.05, 38)).tolist()


class _Scorer:
    """Decision series per arm; the baseline is by far the best on the numbers."""

    def __init__(self, means: dict[str, float]) -> None:
        self.means = means
        self.asked: list[list[str]] = []

    def selection_series(self, arms: Sequence[str]) -> dict[str, list[float]]:
        self.asked.append(list(arms))
        return {a: _series(self.means[a], i) for i, a in enumerate(arms)}

    def holdout_series(self, arm: str) -> list[float]:
        return _series(self.means[arm], 99)

    def selection_gate_series(
        self, arms: Sequence[str], metrics: Sequence[str]
    ) -> dict[str, dict[str, list[float]]]:
        self.asked.append(list(arms))
        return {
            a: {m: _series(self.means[a], i) for m in metrics}
            for i, a in enumerate(arms)
        }

    def holdout_gate_series(
        self, arm: str, metrics: Sequence[str]
    ) -> dict[str, list[float]]:
        return {m: _series(self.means[arm], 99) for m in metrics}


# Legacy screen (written before readout rows existed): every arm marked
# stage2_selected, the baseline included.
_LEGACY_SCREEN = {
    "treatment": ("stage2_complete", True),
    "dose_a": ("stage2_complete", True),
    "base_b": ("stage2_complete", True),
}


@pytest.mark.parametrize("gate", [None, {"metric": "rmse"}])
def test_baseline_winning_stage2_on_numbers_is_never_selected(
    tmp_path: Path, gate: dict[str, Any] | None
) -> None:
    gates: dict[str, Any] = {"min_coverage": 0.5}
    if gate is not None:
        gates["gate"] = gate
    write_experiment_manifest(tmp_path, _manifest(_ARMS, gates))
    scorer = _Scorer({"treatment": 0.2, "dose_a": 0.6, "base_b": 5.0})
    out = decide_experiment(
        tmp_path,
        _EXP,
        _screen_rows(_LEGACY_SCREEN),
        scorer,
        loop=LoopConfig(max_holdout_touches=5),
        computed_at=_TS,
        gate_scorer=scorer if gate is not None else None,
    )
    assert scorer.asked == [["treatment", "dose_a"]]
    # The dose arm (a candidate) still wins stage 2 over the treatment.
    assert out.selected_arm == "dose_a"
    assert "base_b" not in out.selection


def test_only_baselines_surviving_reverts_at_stage1(tmp_path: Path) -> None:
    write_experiment_manifest(tmp_path, _manifest(_ARMS, {"min_coverage": 0.5}))
    scorer = _Scorer({"base_b": 5.0})
    out = decide_experiment(
        tmp_path,
        _EXP,
        _screen_rows(
            {"treatment": ("stage1_fail", False), "base_b": ("stage2_complete", True)}
        ),
        scorer,
        computed_at=_TS,
    )
    assert out.label == "revert"
    assert out.stopped_at == "stage1"
    assert out.selected_arm is None
    assert scorer.asked == []


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_exp_run_screens_baselines_as_readout(tmp_path: Path) -> None:
    """Submit + stage 1: a dose arm is a ``dose`` candidate, a baseline readout."""
    data_dir = stage1_data_copy(tmp_path / "data", "minutes_stage1")
    folder = tmp_path / "evals"
    folder.mkdir()
    path = _write_eval(folder, name="dose_baseline_stage1")
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    payload["dose_arms"] = [{"base": "dc_layered_v4", "patch": {_BLEND: 0.9}}]
    payload["baselines"] = ["dc_layered_v3"]
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    spec = load_eval_ref("dose_baseline_stage1", evals_dir=folder)
    result = run_experiment(
        data_dir,
        spec,
        batch_id="batch_20261205T120000Z_dosebl",
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_dose_baseline",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    manifest = load_experiment_manifest(data_dir, result.experiment_id)
    assert {a.arm: a.role for a in manifest.arms} == {
        "control": "control",
        "treatment": "treatment",
        _DOSE: "dose",
        "dc_layered_v3": "baseline",
    }
    rows = {r["arm"]: r for r in result.screen.iter_rows(named=True)}
    assert rows["dc_layered_v3"]["stop_reason"] == "baseline"
    assert not rows["dc_layered_v3"]["stage2_selected"]
    assert rows[_DOSE]["stop_reason"] != "baseline"
