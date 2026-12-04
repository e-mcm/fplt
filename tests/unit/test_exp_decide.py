"""Loop #446: stage 2 + holdout + verdict for ``fplt exp run``."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fplt.backtest.decision_engine import (
    DecisionSpec,
    GateSpec,
    PrimaryMetric,
    freeze_decision,
)
from fplt.backtest.exp_decide import (
    DEFAULT_DECISION,
    ExpDecision,
    PerUnitDecisionScorer,
    all_arms_untested,
    decide_experiment,
    holdout_touch_count,
    record_holdout_touch,
)
from fplt.loop.config import LoopConfig
from fplt.schemas.experiment_results import PairedMetricsSchema, PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentManifest,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.schemas.two_stage_screening import (
    TWO_STAGE_SCREEN_COLUMNS,
    TwoStageScreenSchema,
)
from fplt.store.experiments import experiment_dir, write_experiment_manifest

_TS = datetime(2026, 11, 29, 4, 0, tzinfo=UTC)
_EXP = "exp_20261129T040000Z_dec446"
_N = 38
_PRIMARY = ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=38)


def _series(mean: float, seed: int = 0, n: int = _N) -> list[float]:
    rng = np.random.default_rng(seed)
    return (mean + rng.normal(0.0, 0.5, n)).tolist()


def _manifest(
    gates: dict[str, object] | None = None,
    windows: list[ExperimentWindow] | None = None,
) -> ExperimentManifest:
    return ExperimentManifest(
        experiment_id=_EXP,
        flavour="ab",
        question="Does a stronger minutes blend raise squad points?",
        arms=[
            ExperimentArm(
                arm="control", role="control", spec_hash="a" * 16, spec_label="c"
            ),
            ExperimentArm(
                arm="treatment", role="treatment", spec_hash="b" * 16, spec_label="t"
            ),
        ],
        windows=windows or [_PRIMARY],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        gates=gates if gates is not None else {"min_coverage": 0.5},
        eval_spec="demo",
        eval_spec_hash="d" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
        stage1_n_sims=2000,
        production_n_sims=10000,
    )


def _screen(selected: list[str]) -> pl.DataFrame:
    rows = [
        {
            "arm": arm,
            "stop_stage": "stage2" if arm in selected else "stage1",
            "stop_reason": "stage2_complete" if arm in selected else "stage1_fail",
            "stage1_effect": 0.01,
            "stage1_p": 0.01,
            "stage1_q": 0.02,
            "stage1_pass": arm in selected,
            "stage2_selected": arm in selected,
            "stage2_effect": None,
            "stage2_p": None,
            "schema_version": SCHEMA_VERSION,
        }
        for arm in ("treatment", "other")
    ]
    return TwoStageScreenSchema.validate(
        pl.DataFrame(rows, schema=TWO_STAGE_SCREEN_COLUMNS)
    )


def _per_unit(rows: dict[tuple[str, str], list[float]]) -> pl.DataFrame:
    out: list[dict[str, object]] = []
    for (arm, window), diffs in rows.items():
        for i, d in enumerate(diffs):
            out.append(
                {
                    "treatment_arm": arm,
                    "control_arm": "control",
                    "window": window,
                    "metric": "season_points",
                    "unit_season": "2024-25",
                    "unit_gw": i % 38 + 1,
                    "player_key": None,
                    "diff": d,
                    "stage": "season",
                    "schema_version": SCHEMA_VERSION,
                }
            )
    return PerUnitDiffSchema.validate(pl.DataFrame(out))


def _setup(
    tmp_path: Path,
    rows: dict[tuple[str, str], list[float]] | None = None,
    gates: dict[str, object] | None = None,
    windows: list[ExperimentWindow] | None = None,
) -> PerUnitDecisionScorer:
    write_experiment_manifest(tmp_path, _manifest(gates, windows))
    if rows is not None:
        path = experiment_dir(tmp_path, _EXP) / "results" / "per_unit.parquet"
        _per_unit(rows).write_parquet(path)
    return PerUnitDecisionScorer(tmp_path, _EXP)


def _decide(
    tmp_path: Path, scorer: PerUnitDecisionScorer, selected: list[str] | None = None
) -> ExpDecision:
    return decide_experiment(
        tmp_path,
        _EXP,
        _screen(["treatment"] if selected is None else selected),
        scorer,
        loop=LoopConfig(max_holdout_touches=1),
        computed_at=_TS,
    )


def _results(tmp_path: Path) -> Path:
    return experiment_dir(tmp_path, _EXP) / "results"


def test_keep_scores_holdout_only_for_selected_arm(tmp_path: Path) -> None:
    inner = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.8, 1),
            ("treatment", "holdout"): _series(0.8, 2),
            ("other", "primary"): _series(0.3, 3),
            ("other", "holdout"): _series(0.3, 4),
        },
    )
    seen: list[str] = []

    class Spy:
        def selection_series(self, arms: Sequence[str]) -> dict[str, list[float]]:
            return dict(inner.selection_series(arms))

        def holdout_series(self, arm: str) -> list[float]:
            seen.append(arm)
            return inner.holdout_series(arm)

    out = decide_experiment(
        tmp_path, _EXP, _screen(["treatment", "other"]), Spy(), computed_at=_TS
    )
    assert out.label == "keep"
    assert out.selected_arm == "treatment"
    assert out.stopped_at == "holdout"
    assert seen == ["treatment"]
    assert out.holdout_touches == 1
    verdict = ExperimentVerdict.model_validate_json(
        (_results(tmp_path) / "verdict.json").read_text()
    )
    assert verdict.overall == "keep"
    assert verdict.selected_arm == "treatment"
    assert verdict.holdout_touches == 1
    paired = PairedMetricsSchema.validate(
        pl.read_parquet(_results(tmp_path) / "paired.parquet")
    )
    assert set(paired["window"]) == {"primary", "holdout"}
    assert out.decision_source == "default"


def test_no_survivors_short_circuits_without_scoring(tmp_path: Path) -> None:
    scorer = _setup(tmp_path, {("treatment", "holdout"): _series(1.0)})
    out = _decide(tmp_path, scorer, selected=[])
    assert out.label == "revert"
    assert out.stopped_at == "stage1"
    assert holdout_touch_count(tmp_path, "2025-26") == 0
    assert not (_results(tmp_path) / "paired.parquet").exists()
    assert (_results(tmp_path) / "verdict.json").is_file()


def test_missing_series_is_inconclusive(tmp_path: Path) -> None:
    out = _decide(tmp_path, _setup(tmp_path))
    assert out.label == "inconclusive"
    assert out.stopped_at == "stage2"
    assert holdout_touch_count(tmp_path, "2025-26") == 0


def test_clear_selection_failure_short_circuits_before_holdout(
    tmp_path: Path,
) -> None:
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(-2.0),
            ("treatment", "holdout"): _series(2.0),
        },
    )
    out = _decide(tmp_path, scorer)
    assert out.label == "revert"
    assert "short-circuit" in out.reason
    assert holdout_touch_count(tmp_path, "2025-26") == 0
    assert out.holdout is None


def test_holdout_overlap_is_inconclusive(tmp_path: Path) -> None:
    window = ExperimentWindow(role="primary", seasons=["2025-26"], from_gw=1, to_gw=38)
    scorer = _setup(
        tmp_path,
        {("treatment", "primary"): _series(0.8), ("treatment", "holdout"): _series(1)},
        windows=[window],
    )
    out = _decide(tmp_path, scorer)
    assert out.label == "inconclusive"
    assert "overlaps" in out.reason
    assert holdout_touch_count(tmp_path, "2025-26") == 0


def test_holdout_failure_reverts(tmp_path: Path) -> None:
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.5),
            ("treatment", "holdout"): _series(-2.0),
        },
    )
    assert _decide(tmp_path, scorer).label == "revert"


def test_missing_holdout_series_does_not_touch(tmp_path: Path) -> None:
    scorer = _setup(tmp_path, {("treatment", "primary"): _series(0.8)})
    out = _decide(tmp_path, scorer)
    assert out.label == "inconclusive"
    assert holdout_touch_count(tmp_path, "2025-26") == 0


def test_selection_window_primary_and_frozen_decision(tmp_path: Path) -> None:
    decision = DecisionSpec(
        type="superiority",
        primary=PrimaryMetric(stage="season", metric="season_points", window="primary"),
        gates=[GateSpec(stage="season", metric="season_points")],
    )
    scorer = _setup(
        tmp_path,
        {("treatment", "primary"): _series(0.8)},
        gates=freeze_decision(decision),
    )
    out = _decide(tmp_path, scorer)
    assert out.decision_source == "frozen"
    assert out.label == "keep"
    assert out.stopped_at == "stage2"


def test_manifest_holdout_window_and_touch_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    windows = [
        _PRIMARY,
        ExperimentWindow(role="holdout", seasons=["2023-24"], from_gw=1, to_gw=38),
    ]
    record_holdout_touch(tmp_path, "2023-24", "other_exp")
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.8),
            ("treatment", "holdout"): _series(0.8, 5),
        },
        windows=windows,
    )
    with caplog.at_level("WARNING"):
        out = _decide(tmp_path, scorer)
    assert out.verdict.holdout_season == "2023-24"
    assert out.holdout_touches == 2, out.reason
    assert "touched 2 times" in caplog.text


def test_holdout_touch_is_idempotent_per_experiment(tmp_path: Path) -> None:
    assert holdout_touch_count(tmp_path, "2025-26") == 0
    assert record_holdout_touch(tmp_path, "2025-26", "a") == 1
    assert record_holdout_touch(tmp_path, "2025-26", "a") == 1
    assert record_holdout_touch(tmp_path, "2025-26", "b") == 2
    stamp = tmp_path / "holdout_touches" / "season=2025-26" / "exp=a.json"
    assert "at" in json.loads(stamp.read_text())


def test_per_unit_scorer_filters_window_metric_and_order(tmp_path: Path) -> None:
    scorer = _setup(
        tmp_path,
        {("treatment", "primary"): [1.0, 2.0], ("treatment", "holdout"): [3.0]},
    )
    assert scorer.selection_series(["treatment", "other"]) == {"treatment": [1.0, 2.0]}
    assert scorer.holdout_series("treatment") == [3.0]
    assert PerUnitDecisionScorer(tmp_path, _EXP, metric="x").holdout_series("t") == []


def test_default_decision_targets_holdout_season_points() -> None:
    assert DEFAULT_DECISION.primary is not None
    assert DEFAULT_DECISION.primary.window == "holdout"


def test_stage1_stop_reason_is_inconclusive_not_revert(tmp_path: Path) -> None:
    """Regression (#612): a tied stage-1 screen metric must not revert."""
    scorer = _setup(tmp_path, {("treatment", "holdout"): _series(1.0)})
    reason = "stage-1 screen metric prediction/log_goal is identical"
    out = decide_experiment(
        tmp_path,
        _EXP,
        _screen([]),
        scorer,
        loop=LoopConfig(max_holdout_touches=1),
        computed_at=_TS,
        stage1_stop_reason=reason,
    )
    assert out.label == "inconclusive"
    assert out.stopped_at == "stage1"
    assert out.reason == reason
    assert holdout_touch_count(tmp_path, "2025-26") == 0
    verdict = ExperimentVerdict.model_validate_json(
        (_results(tmp_path) / "verdict.json").read_text()
    )
    assert verdict.overall == "inconclusive"


def _insufficient_screen(*, mixed: bool = False) -> pl.DataFrame:
    screen = _screen([]).with_columns(
        pl.when(pl.col("arm") == "other")
        .then(pl.lit("stage1_fail" if mixed else "stage1_insufficient_gws"))
        .otherwise(pl.lit("stage1_insufficient_gws"))
        .alias("stop_reason"),
        pl.lit(None, dtype=pl.Float64).alias("stage1_p"),
    )
    control = screen.head(1).with_columns(
        pl.lit("control").alias("arm"), pl.lit("control").alias("stop_reason")
    )
    return pl.concat([control, screen])


def test_all_arms_untested_rules() -> None:
    assert all_arms_untested(_insufficient_screen())
    assert not all_arms_untested(_insufficient_screen(mixed=True))
    assert not all_arms_untested(_screen([]))
    assert not all_arms_untested(
        _insufficient_screen().filter(pl.col("arm") == "control")
    )
    assert not all_arms_untested(_screen([]).clear())


def test_all_arms_insufficient_is_inconclusive_not_revert(tmp_path: Path) -> None:
    """Regression: a window too short to test any arm must not revert the lever."""
    scorer = _setup(tmp_path, {("treatment", "holdout"): _series(1.0)})
    out = decide_experiment(
        tmp_path,
        _EXP,
        _insufficient_screen(),
        scorer,
        loop=LoopConfig(max_holdout_touches=1, stage1_min_gws=8),
        computed_at=_TS,
    )
    assert out.label == "inconclusive"
    assert out.stopped_at == "stage1"
    assert "fewer than loop.stage1_min_gws (8)" in out.reason
    assert holdout_touch_count(tmp_path, "2025-26") == 0
    verdict = ExperimentVerdict.model_validate_json(
        (_results(tmp_path) / "verdict.json").read_text()
    )
    assert verdict.overall == "inconclusive"


def test_some_arms_failing_stage1_still_reverts(tmp_path: Path) -> None:
    scorer = _setup(tmp_path, {("treatment", "holdout"): _series(1.0)})
    out = decide_experiment(
        tmp_path,
        _EXP,
        _insufficient_screen(mixed=True),
        scorer,
        loop=LoopConfig(max_holdout_touches=1),
        computed_at=_TS,
    )
    assert out.label == "revert"
    assert out.reason == "no stage-1 survivors"
