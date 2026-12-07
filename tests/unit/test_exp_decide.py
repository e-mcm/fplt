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
from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.exp_decide import (
    DEFAULT_DECISION,
    GATE_SOURCE,
    ExpDecision,
    PerUnitDecisionScorer,
    all_arms_untested,
    decide_experiment,
    frozen_eval_gate,
    frozen_non_inferiority_margins,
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


def test_confirm_protocol_retests_on_the_confirm_window(tmp_path: Path) -> None:
    """B2: dev GW1-19 / confirm GW20-38 of one season is not a holdout overlap."""
    windows = [
        ExperimentWindow(role="primary", seasons=["2025-26"], from_gw=1, to_gw=19),
        ExperimentWindow(
            role="confirm_retest", seasons=["2025-26"], from_gw=20, to_gw=38
        ),
    ]
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.8),
            ("treatment", "holdout"): _series(0.8, 5),
        },
        windows=windows,
    )
    out = _decide(tmp_path, scorer)
    assert (out.label, out.stopped_at) == ("keep", "holdout")
    assert out.verdict.holdout_season == "2025-26"
    assert holdout_touch_count(tmp_path, "2025-26") == 1


def test_confirm_window_overlapping_development_is_inconclusive(
    tmp_path: Path,
) -> None:
    windows = [
        ExperimentWindow(role="primary", seasons=["2025-26"], from_gw=1, to_gw=25),
        ExperimentWindow(
            role="confirm_retest", seasons=["2025-26"], from_gw=20, to_gw=38
        ),
    ]
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.8),
            ("treatment", "holdout"): _series(0.8, 5),
        },
        windows=windows,
    )
    out = _decide(tmp_path, scorer)
    assert out.label == "inconclusive"
    assert out.reason == "confirm window overlaps the screening window on 6 GW(s)"
    assert holdout_touch_count(tmp_path, "2025-26") == 0


# --- B2b: stage 2 decided by the frozen EvalSpec gate -------------------------

_GATE = {
    "metric": "rmse",
    "guardrails": [{"metric": "mae", "max_worsening": 0.05}],
}
_HOLDOUT_2324 = ExperimentWindow(
    role="holdout", seasons=["2023-24"], from_gw=1, to_gw=38
)


class _GateFake:
    """``GateScorer`` stub returning canned metric series per arm."""

    def __init__(
        self,
        selection: dict[str, dict[str, list[float]]],
        holdout: dict[str, dict[str, list[float]]] | None = None,
    ) -> None:
        self.selection = selection
        self.holdout = holdout or {}
        self.holdout_calls: list[str] = []

    def selection_gate_series(
        self, arms: Sequence[str], metrics: Sequence[str]
    ) -> dict[str, dict[str, list[float]]]:
        assert tuple(metrics) == ("rmse", "mae")
        return {a: self.selection[a] for a in arms if a in self.selection}

    def holdout_gate_series(
        self, arm: str, metrics: Sequence[str]
    ) -> dict[str, list[float]]:
        self.holdout_calls.append(arm)
        return self.holdout.get(arm, {})


def _both(primary: float, guard: float = 0.3, seed: int = 0) -> dict[str, list[float]]:
    return {"rmse": _series(primary, seed), "mae": _series(guard, seed + 50)}


def _gated(
    tmp_path: Path,
    fake: _GateFake | None,
    *,
    selected: list[str] | None = None,
    windows: list[ExperimentWindow] | None = None,
    gate: dict[str, object] | None = None,
) -> ExpDecision:
    frozen = _GATE if gate is None else gate
    scorer = _setup(
        tmp_path, gates={"min_coverage": 0.5, "gate": frozen}, windows=windows
    )
    return decide_experiment(
        tmp_path,
        _EXP,
        _screen(["treatment", "other"] if selected is None else selected),
        scorer,
        loop=LoopConfig(max_holdout_touches=5),
        computed_at=_TS,
        gate_scorer=fake,
    )


def _verdict_gates(tmp_path: Path) -> dict[tuple[str, str], str]:
    verdict = ExperimentVerdict.model_validate_json(
        (_results(tmp_path) / "verdict.json").read_text()
    )
    return {(g["stage"], g["arm"]): g["status"] for g in verdict.gates}


def test_frozen_eval_gate_reads_manifest_gates() -> None:
    assert frozen_eval_gate(_manifest()) is None
    gate = frozen_eval_gate(_manifest({"min_coverage": 0.5, "gate": _GATE}))
    assert gate == EvalGateSpec.model_validate(_GATE)


def test_gate_without_gate_scorer_is_inconclusive_not_default(tmp_path: Path) -> None:
    out = _gated(tmp_path, None)
    assert out.decision_source == GATE_SOURCE
    assert (out.label, out.stopped_at) == ("inconclusive", "stage2")
    assert "pre-registered gate" in out.reason


def test_gate_without_series_is_inconclusive(tmp_path: Path) -> None:
    out = _gated(tmp_path, _GateFake({}))
    assert (out.label, out.stopped_at) == ("inconclusive", "stage2")
    assert out.reason == "no gate series for survivors"


def test_gate_no_survivors_still_reverts_at_stage1(tmp_path: Path) -> None:
    out = _gated(tmp_path, _GateFake({"treatment": _both(1.0)}), selected=[])
    assert (out.label, out.stopped_at) == ("revert", "stage1")


def test_gate_every_survivor_drops_reverts(tmp_path: Path) -> None:
    fake = _GateFake({"treatment": _both(-0.8), "other": _both(0.8, guard=-0.8)})
    out = _gated(tmp_path, fake, windows=[_PRIMARY, _HOLDOUT_2324])
    assert (out.label, out.stopped_at) == ("revert", "stage2")
    assert "guardrail(s) ['mae']" in out.reason
    assert fake.holdout_calls == []
    assert holdout_touch_count(tmp_path, "2023-24") == 0
    assert _verdict_gates(tmp_path) == {
        ("gate:selection", "treatment"): "drop",
        ("gate:selection", "other"): "drop",
    }


def test_gate_drop_and_unclear_is_inconclusive(tmp_path: Path) -> None:
    fake = _GateFake({"treatment": _both(-0.8), "other": _both(0.0, seed=3)})
    out = _gated(tmp_path, fake)
    assert (out.label, out.stopped_at) == ("inconclusive", "stage2")
    assert out.selected_arm is None


def test_gate_keep_without_holdout_series_does_not_touch(tmp_path: Path) -> None:
    fake = _GateFake({"treatment": _both(0.8)})
    out = _gated(tmp_path, fake, selected=["treatment"])
    assert (out.label, out.stopped_at) == ("inconclusive", "holdout")
    assert out.selected_arm == "treatment"
    assert "not played" in out.reason
    assert holdout_touch_count(tmp_path, "2025-26") == 0


def test_gate_keeps_best_arm_on_holdout(tmp_path: Path) -> None:
    fake = _GateFake(
        {"treatment": _both(0.8), "other": _both(1.5, seed=1)},
        holdout={"other": _both(1.0, seed=2)},
    )
    out = _gated(tmp_path, fake, windows=[_PRIMARY, _HOLDOUT_2324])
    assert (out.label, out.stopped_at, out.selected_arm) == ("keep", "holdout", "other")
    assert fake.holdout_calls == ["other"]
    assert out.holdout_touches == 1
    assert out.verdict.holdout_season == "2023-24"
    gates = _verdict_gates(tmp_path)
    assert gates[("gate:holdout", "other")] == "keep"
    assert gates[("gate:selection", "treatment")] == "keep"
    assert not (_results(tmp_path) / "paired.parquet").exists()


def test_underpowered_gate_keep_is_capped_at_inconclusive(tmp_path: Path) -> None:
    fake = _GateFake(
        {"treatment": _both(0.8)}, holdout={"treatment": _both(1.0, seed=2)}
    )
    gate = {**_GATE, "allow_underpowered": "exploratory, one season"}
    out = _gated(tmp_path, fake, windows=[_PRIMARY, _HOLDOUT_2324], gate=gate)
    assert (out.label, out.stopped_at) == ("inconclusive", "holdout")
    assert out.selected_arm == "treatment"
    assert out.reason.endswith(
        "capped at inconclusive (allow_underpowered: exploratory, one season)"
    )
    # The underlying gate readout still says keep; only the verdict is capped.
    assert _verdict_gates(tmp_path)[("gate:holdout", "treatment")] == "keep"


def test_underpowered_decision_keep_is_capped_at_inconclusive(tmp_path: Path) -> None:
    """E4 on the DecisionSpec path (proposals): ``keep`` never survives."""
    frozen = {
        **DEFAULT_DECISION.model_dump(mode="json"),
        "allow_underpowered": "one season only",
    }
    scorer = _setup(
        tmp_path,
        {
            ("treatment", "primary"): _series(0.8, 1),
            ("treatment", "holdout"): _series(0.8, 2),
        },
        gates=frozen,
    )
    out = _decide(tmp_path, scorer)
    assert (out.label, out.stopped_at) == ("inconclusive", "holdout")
    assert out.reason == (
        "holdout 2025-26 re-test of treatment; capped at inconclusive "
        "(allow_underpowered: one season only)"
    )
    assert out.verdict.overall == "inconclusive"


def test_underpowered_gate_still_reverts_on_a_holdout_drop(tmp_path: Path) -> None:
    fake = _GateFake(
        {"treatment": _both(0.8)}, holdout={"treatment": _both(-1.0, seed=4)}
    )
    gate = {**_GATE, "allow_underpowered": "exploratory"}
    out = _gated(tmp_path, fake, windows=[_PRIMARY, _HOLDOUT_2324], gate=gate)
    assert (out.label, out.stopped_at) == ("revert", "holdout")
    assert "capped" not in out.reason


def test_gate_holdout_drop_reverts(tmp_path: Path) -> None:
    fake = _GateFake(
        {"treatment": _both(0.8)}, holdout={"treatment": _both(-1.0, seed=4)}
    )
    out = _gated(tmp_path, fake, windows=[_PRIMARY, _HOLDOUT_2324])
    assert (out.label, out.stopped_at) == ("revert", "holdout")
    assert out.reason.startswith("gate on holdout 2023-24 re-test of treatment")


def test_gate_holdout_overlap_is_inconclusive(tmp_path: Path) -> None:
    window = ExperimentWindow(role="primary", seasons=["2025-26"], from_gw=1, to_gw=38)
    fake = _GateFake({"treatment": _both(0.8)}, holdout={"treatment": _both(1.0)})
    out = _gated(tmp_path, fake, windows=[window])
    assert (out.label, out.stopped_at) == ("inconclusive", "stage2")
    assert "overlaps" in out.reason
    assert fake.holdout_calls == []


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


# --- G1: correctness track decided on non-inferiority ---------------------------

_MARGINS = {"rmse": 0.005, "mae": 0.01}


def _correctness_gates(gate: dict[str, object] | None = None) -> dict[str, object]:
    return {
        "min_coverage": 0.5,
        "gate": _GATE if gate is None else gate,
        "track": "correctness",
        "non_inferiority_margin": _MARGINS,
    }


def _tight(mean: float, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    return (mean + rng.normal(0.0, 1e-4, _N)).tolist()


def _flat(primary: float = -0.001, guard: float = 0.0) -> dict[str, list[float]]:
    """Slightly worse but well inside the margins (non-inferior)."""
    return {"rmse": _tight(primary), "mae": _tight(guard, seed=7)}


def _correctness(
    tmp_path: Path,
    fake: _GateFake,
    screen: pl.DataFrame,
    gate: dict[str, object] | None = None,
) -> ExpDecision:
    scorer = _setup(
        tmp_path,
        gates=_correctness_gates(gate),
        windows=[_PRIMARY, _HOLDOUT_2324],
    )
    return decide_experiment(
        tmp_path,
        _EXP,
        screen,
        scorer,
        loop=LoopConfig(max_holdout_touches=5),
        computed_at=_TS,
        gate_scorer=fake,
    )


def _stopped(reason: str) -> pl.DataFrame:
    """Screen where every arm stopped at stage 1 with ``reason``."""
    return _screen([]).with_columns(pl.lit(reason).alias("stop_reason"))


def test_frozen_non_inferiority_margins_reads_the_track() -> None:
    assert frozen_non_inferiority_margins(_manifest()) is None
    improvement = _manifest({"gate": _GATE})
    assert frozen_non_inferiority_margins(improvement) is None
    assert frozen_non_inferiority_margins(_manifest(_correctness_gates())) == _MARGINS
    broken: dict[str, object] = {**_correctness_gates(), "non_inferiority_margin": {}}
    with pytest.raises(ValueError, match="no frozen non_inferiority_margin"):
        frozen_non_inferiority_margins(_manifest(broken))


def test_correctness_fix_that_failed_the_superiority_screen_keeps(
    tmp_path: Path,
) -> None:
    """A non-inferior fix is kept although stage 1 found no improvement."""
    fake = _GateFake({"treatment": _flat()}, holdout={"treatment": _flat()})
    out = _correctness(tmp_path, fake, _stopped("stage1_fail"))
    assert (out.label, out.stopped_at, out.selected_arm) == (
        "keep",
        "holdout",
        "treatment",
    )
    assert out.reason.startswith("gate on holdout 2023-24 re-test of treatment")
    verdict = ExperimentVerdict.model_validate_json(
        (_results(tmp_path) / "verdict.json").read_text()
    )
    holdout = next(g for g in verdict.gates if g["stage"] == "gate:holdout")
    assert (holdout["track"], holdout["margin"]) == ("correctness", 0.005)
    assert holdout["guardrails"][0]["max_worsening"] == 0.01


def test_improvement_track_still_needs_the_screen(tmp_path: Path) -> None:
    fake = _GateFake({"treatment": _flat()}, holdout={"treatment": _flat()})
    out = _gated(tmp_path, fake, selected=[], windows=[_PRIMARY, _HOLDOUT_2324])
    assert (out.label, out.reason) == ("revert", "no stage-1 survivors")


@pytest.mark.parametrize(
    ("reason", "label"),
    [("stage1_guardrail", "revert"), ("stage1_insufficient_gws", "inconclusive")],
)
def test_correctness_arms_stopped_for_cause_stay_stopped(
    tmp_path: Path, reason: str, label: str
) -> None:
    fake = _GateFake({"treatment": _flat()}, holdout={"treatment": _flat()})
    out = _correctness(tmp_path, fake, _stopped(reason))
    assert (out.label, out.stopped_at) == (label, "stage1")
    assert fake.holdout_calls == []


def test_correctness_clearly_worse_reverts_on_selection(tmp_path: Path) -> None:
    fake = _GateFake(
        {"treatment": _flat(primary=-0.05), "other": _flat(guard=-0.5)},
    )
    out = _correctness(tmp_path, fake, _screen(["treatment"]))
    assert (out.label, out.stopped_at) == ("revert", "stage2")
    assert _verdict_gates(tmp_path) == {
        ("gate:selection", "treatment"): "drop",
        ("gate:selection", "other"): "drop",
    }
    assert fake.holdout_calls == []


def test_correctness_keep_is_capped_by_allow_underpowered(tmp_path: Path) -> None:
    fake = _GateFake({"treatment": _flat()}, holdout={"treatment": _flat()})
    gate: dict[str, object] = {**_GATE, "allow_underpowered": "one season only"}
    out = _correctness(tmp_path, fake, _screen(["treatment"]), gate=gate)
    assert (out.label, out.stopped_at) == ("inconclusive", "holdout")
    assert out.reason.endswith(
        "capped at inconclusive (allow_underpowered: one season only)"
    )
    assert _verdict_gates(tmp_path)[("gate:holdout", "treatment")] == "keep"
