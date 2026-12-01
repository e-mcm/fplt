"""Two-stage screening: FDR stage 1 → capped decision stage 2 (toolkit §2.6)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from pydantic import ValidationError

from fplt.backtest.two_stage_screening import (
    STAGE1_MEASURE_STAGES,
    STAGE2_MEASURE_STAGES,
    ArmStageScore,
    ScreeningConfig,
    is_stage1_measure_stage,
    is_stage2_measure_stage,
    one_sided_margin_pvalue,
    run_two_stage_screen,
    scores_from_paired_series,
    select_stage2_arms,
)
from fplt.schemas.two_stage_screening import TwoStageScreenSchema


def _null_scores(n: int, *, seed: int = 0) -> list[ArmStageScore]:
    """Many arms with tiny effects and large p-values (true nulls)."""
    rng = np.random.default_rng(seed)
    rows: list[ArmStageScore] = []
    for i in range(n):
        effect = float(rng.normal(0.0, 0.02))
        p_value = float(rng.uniform(0.2, 1.0))
        rows.append(ArmStageScore(arm=f"null_{i:02d}", effect=effect, p_value=p_value))
    return rows


def test_stage_helpers_and_config_defaults() -> None:
    assert STAGE1_MEASURE_STAGES == ("components", "prediction")
    assert STAGE2_MEASURE_STAGES == ("decision", "season")
    assert is_stage1_measure_stage("prediction") is True
    assert is_stage1_measure_stage("season") is False
    assert is_stage2_measure_stage("decision") is True
    assert is_stage2_measure_stage("components") is False
    cfg = ScreeningConfig()
    assert cfg.fdr_alpha == pytest.approx(0.1)
    assert cfg.stage2_cap == 5
    assert cfg.margin == 0.0


def test_screening_config_rejects_bad_fields() -> None:
    with pytest.raises(ValidationError):
        ScreeningConfig(margin=-0.1)
    with pytest.raises(ValidationError):
        ScreeningConfig(fdr_alpha=0.0)
    with pytest.raises(ValidationError):
        ScreeningConfig(stage2_cap=-1)


def test_one_sided_margin_pvalue_effect_and_null() -> None:
    rng = np.random.default_rng(1)
    effect_series = (0.5 + 0.05 * rng.standard_normal(40)).tolist()
    null_series = (0.05 * rng.standard_normal(40)).tolist()
    eff, p_eff = one_sided_margin_pvalue(effect_series, margin=0.1)
    null_eff, p_null = one_sided_margin_pvalue(null_series, margin=0.1)
    assert eff > 0.1
    assert p_eff < 0.05
    assert null_eff is not None
    assert p_null > p_eff
    with pytest.raises(ValueError, match="margin"):
        one_sided_margin_pvalue([0.1], margin=-1.0)
    nan_eff, nan_p = one_sided_margin_pvalue([])
    assert np.isnan(nan_eff)
    assert np.isnan(nan_p)
    bad_eff, bad_p = one_sided_margin_pvalue([1.0, float("nan")])
    assert np.isnan(bad_eff)
    assert np.isnan(bad_p)
    # Single observation: HAC p is unavailable → NaN p, finite effect.
    single_eff, single_p = one_sided_margin_pvalue([0.5], margin=0.0)
    assert single_eff == pytest.approx(0.5)
    assert np.isnan(single_p)


def test_scores_from_paired_series_orders_arms() -> None:
    series = {
        "b": [0.4] * 20,
        "a": [0.0] * 20,
    }
    scores = scores_from_paired_series(series, margin=0.05, bootstrap_reps=50)
    assert [s.arm for s in scores] == ["a", "b"]
    assert scores[1].effect > scores[0].effect
    assert scores[1].p_value < scores[0].p_value


def test_select_stage2_arms_respects_cap_and_ranking() -> None:
    survivors = [
        ArmStageScore(arm="c", effect=0.2, p_value=0.05),
        ArmStageScore(arm="a", effect=0.5, p_value=0.01),
        ArmStageScore(arm="b", effect=0.4, p_value=0.01),
    ]
    assert select_stage2_arms(survivors, stage2_cap=0) == ()
    assert select_stage2_arms(survivors, stage2_cap=1) == ("a",)
    assert select_stage2_arms(survivors, stage2_cap=2) == ("a", "b")
    assert select_stage2_arms(survivors, stage2_cap=10) == ("a", "b", "c")
    with pytest.raises(ValueError, match="stage2_cap"):
        select_stage2_arms(survivors, stage2_cap=-1)


def test_synthetic_batch_promotes_true_improver_only() -> None:
    """One true improver among nulls: only it (FDR-bounded) reaches stage 2."""
    nulls = _null_scores(20, seed=7)
    improver = ArmStageScore(arm="true_improver", effect=0.8, p_value=1e-6)
    stage2 = [
        ArmStageScore(arm="true_improver", effect=12.0, p_value=0.01),
    ]
    cfg = ScreeningConfig(margin=0.1, fdr_alpha=0.1, stage2_cap=5)
    result = run_two_stage_screen(
        [*nulls, improver],
        config=cfg,
        stage2_scores=stage2,
    )
    TwoStageScreenSchema.validate(result)
    promoted = result.filter(pl.col("stage2_selected"))
    assert promoted["arm"].to_list() == ["true_improver"]
    improver_row = result.filter(pl.col("arm") == "true_improver").row(0, named=True)
    assert improver_row["stage1_pass"] is True
    assert improver_row["stop_stage"] == "stage2"
    assert improver_row["stop_reason"] == "stage2_complete"
    assert improver_row["stage2_effect"] == pytest.approx(12.0)
    null_rows = result.filter(pl.col("arm").str.starts_with("null_"))
    assert null_rows.filter(pl.col("stage1_pass")).height == 0
    assert set(null_rows["stop_reason"].to_list()) == {"stage1_fail"}


def test_stage2_cap_respected_among_survivors() -> None:
    """More FDR survivors than the cap → only top-cap advance; rest record cap."""
    survivors = [
        ArmStageScore(arm="arm_a", effect=1.0, p_value=1e-5),
        ArmStageScore(arm="arm_b", effect=0.9, p_value=2e-5),
        ArmStageScore(arm="arm_c", effect=0.8, p_value=3e-5),
        ArmStageScore(arm="arm_d", effect=0.1, p_value=0.9),
    ]
    cfg = ScreeningConfig(margin=0.0, fdr_alpha=0.1, stage2_cap=2)
    result = run_two_stage_screen(survivors, config=cfg)
    selected = result.filter(pl.col("stage2_selected"))["arm"].to_list()
    assert selected == ["arm_a", "arm_b"]
    capped = result.filter(pl.col("stop_reason") == "stage2_cap")
    assert capped["arm"].to_list() == ["arm_c"]
    assert capped["stage1_pass"].to_list() == [True]
    assert capped["stop_stage"].to_list() == ["stage1"]
    failed = result.filter(pl.col("arm") == "arm_d").row(0, named=True)
    assert failed["stop_reason"] == "stage1_fail"
    assert failed["stage1_pass"] is False


def test_stop_reasons_recorded_including_control() -> None:
    scores = [
        ArmStageScore(arm="pass", effect=0.5, p_value=1e-4),
        ArmStageScore(arm="fail", effect=0.0, p_value=0.8),
    ]
    cfg = ScreeningConfig(margin=0.05, stage2_cap=1)
    result = run_two_stage_screen(scores, config=cfg)
    by_arm = {row["arm"]: row for row in result.iter_rows(named=True)}
    assert by_arm["control"]["stop_stage"] == "control"
    assert by_arm["control"]["stop_reason"] == "control"
    assert by_arm["control"]["stage1_pass"] is False
    assert by_arm["pass"]["stop_reason"] == "stage2_complete"
    assert by_arm["fail"]["stop_reason"] == "stage1_fail"
    assert set(result["stop_reason"].to_list()) <= {
        "control",
        "stage1_fail",
        "stage2_cap",
        "stage2_complete",
    }


def test_run_rejects_duplicates_control_and_unknown_stage2() -> None:
    cfg = ScreeningConfig()
    dup = [
        ArmStageScore(arm="a", effect=0.1, p_value=0.5),
        ArmStageScore(arm="a", effect=0.2, p_value=0.4),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        run_two_stage_screen(dup, config=cfg)
    with pytest.raises(ValueError, match="control"):
        run_two_stage_screen(
            [ArmStageScore(arm="control", effect=0.0, p_value=1.0)],
            config=cfg,
        )
    with pytest.raises(ValueError, match="not in stage1"):
        run_two_stage_screen(
            [ArmStageScore(arm="a", effect=0.5, p_value=1e-4)],
            config=cfg,
            stage2_scores=[ArmStageScore(arm="ghost", effect=1.0, p_value=0.1)],
        )


def test_config_rejects_wrong_measure_stages() -> None:
    cfg_bad_stage1 = ScreeningConfig(stage1_stages=("decision",))
    with pytest.raises(ValueError, match="component/forecast"):
        run_two_stage_screen([], config=cfg_bad_stage1)
    cfg_bad_stage2 = ScreeningConfig(stage2_stages=("prediction",))
    with pytest.raises(ValueError, match="decision/season"):
        run_two_stage_screen([], config=cfg_bad_stage2)
    cfg_unknown = ScreeningConfig.model_construct(
        margin=0.0,
        fdr_alpha=0.1,
        stage2_cap=1,
        control_arm="control",
        stage1_stages=("not_a_stage",),
        stage2_stages=("season",),
    )
    with pytest.raises(ValueError, match="unknown stage1"):
        run_two_stage_screen([], config=cfg_unknown)
    cfg_unknown2 = ScreeningConfig.model_construct(
        margin=0.0,
        fdr_alpha=0.1,
        stage2_cap=1,
        control_arm="control",
        stage1_stages=("components",),
        stage2_stages=("not_a_stage",),
    )
    with pytest.raises(ValueError, match="unknown stage2"):
        run_two_stage_screen([], config=cfg_unknown2)


def test_margin_point_estimate_gate() -> None:
    """BH reject alone is not enough when the point estimate misses the margin."""
    scores = [ArmStageScore(arm="weak", effect=0.05, p_value=1e-8)]
    cfg = ScreeningConfig(margin=0.2, fdr_alpha=0.1, stage2_cap=5)
    result = run_two_stage_screen(scores, config=cfg)
    row = result.filter(pl.col("arm") == "weak").row(0, named=True)
    assert row["stage1_pass"] is False
    assert row["stop_reason"] == "stage1_fail"


def test_empty_batch_returns_control_only() -> None:
    result = run_two_stage_screen([], config=ScreeningConfig())
    assert result.height == 1
    assert result["arm"].to_list() == ["control"]
    assert result["stop_reason"].to_list() == ["control"]


def test_nonfinite_scores_serialize_as_null() -> None:
    """Non-finite stage-1 effect/p become nulls; arm fails the margin gate."""
    scores = [
        ArmStageScore(arm="nan_arm", effect=float("nan"), p_value=float("nan")),
    ]
    result = run_two_stage_screen(scores, config=ScreeningConfig(stage2_cap=1))
    row = result.filter(pl.col("arm") == "nan_arm").row(0, named=True)
    assert row["stage1_effect"] is None
    assert row["stage1_p"] is None
    assert row["stage1_q"] is None
    assert row["stage1_pass"] is False
    assert row["stop_reason"] == "stage1_fail"


def test_scores_from_paired_series_min_gws_flags_short_series() -> None:
    scores = scores_from_paired_series(
        {"short": [0.1] * 5, "empty": [], "long": [0.1, 0.12, 0.08] * 4},
        min_gws=8,
        bootstrap_reps=50,
    )
    by_arm = {s.arm: s for s in scores}
    assert by_arm["short"].insufficient
    assert by_arm["short"].effect == pytest.approx(0.1)
    assert np.isnan(by_arm["short"].p_value)
    assert by_arm["empty"].insufficient
    assert np.isnan(by_arm["empty"].effect)
    assert not by_arm["long"].insufficient
    assert np.isfinite(by_arm["long"].p_value)
    # Default keeps old behaviour (no floor).
    (legacy,) = scores_from_paired_series({"x": [0.1] * 3}, bootstrap_reps=50)
    assert not legacy.insufficient


def test_screen_records_insufficient_gws_reason() -> None:
    scores = [
        ArmStageScore(arm="few", effect=0.3, p_value=float("nan"), insufficient=True),
        ArmStageScore(arm="good", effect=0.5, p_value=1e-4),
    ]
    result = run_two_stage_screen(scores, config=ScreeningConfig(stage2_cap=1))
    by_arm = {row["arm"]: row for row in result.iter_rows(named=True)}
    assert by_arm["few"]["stop_reason"] == "stage1_insufficient_gws"
    assert by_arm["few"]["stage1_pass"] is False
    assert by_arm["few"]["stage1_p"] is None
    assert by_arm["good"]["stop_reason"] == "stage2_complete"
