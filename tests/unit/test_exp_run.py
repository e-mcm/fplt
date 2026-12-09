"""Loop #445: fplt exp run submit + stage-1 screen."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.eval_spec import (
    ChangeSpec,
    EvalSpec,
    GatesSpec,
    SuitesSpec,
    WindowSpec,
    load_eval_spec,
)
from fplt.backtest.exp_run import (
    ExpRunResult,
    _assemble_stage1_by_gw,
    _assemble_stage1_metrics,
    _read_by_gw,
    _screened_label,
    _write_stage1_results,
    eval_window_label,
    run_eval_spec,
    run_experiment,
    stage1_component_slot,
    stage1_scores_from_arm_metrics,
    treatment_patches_from_eval,
    validate_eval_spec,
)
from fplt.cli import main
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiment_submit import load_eval_ref
from fplt.store.experiments import (
    experiment_dir,
    is_stage1_arm_complete,
    load_experiment_manifest,
    mark_stage1_arm_complete,
)
from tests.experiment_support import (
    build_once,
    builder_league_copy,
    clone_cache,
    copy_tree,
    dump_pickle,
    load_pickle,
)

_LOCK = "a" * 64
_SHA = "deadbeef"
_TS = datetime(2026, 11, 29, 2, 0, 0, tzinfo=UTC)
_STAGE1: tuple[Path, ExpRunResult] | None = None


def _league(tmp_path: Path) -> Path:
    return builder_league_copy(tmp_path / "data")


def _minutes_stage1_template() -> tuple[Path, ExpRunResult]:
    """Fit the default minutes stage-1 experiment once per pytest run."""
    global _STAGE1
    if _STAGE1 is None:

        def build(root: Path) -> None:
            data_dir = builder_league_copy(root / "data")
            evals = root / "evals"
            evals.mkdir()
            _write_eval(evals)
            result = run_experiment(
                data_dir,
                "minutes_stage1",
                evals_dir=evals,
                batch_label="stage1-test",
                batch_id="batch_20261129T020000Z_aaaaaa",
                code_sha=_SHA,
                lockfile_hash=_LOCK,
                build_id="build_exp_run",
                n_sims_override=40,
                stage1_n_sims=40,
                host="test",
                submitted_by="test",
            )
            dump_pickle(root / "result.pkl", result)

        root = build_once("minutes-stage1", build)
        _STAGE1 = (root / "data", load_pickle(root / "result.pkl"))
    return _STAGE1


def _copy_stage1(
    tmp_path: Path, template: tuple[Path, ExpRunResult]
) -> tuple[Path, ExpRunResult]:
    """Isolated data directory plus a private copy of the stage-1 result."""
    src, result = template
    cloned = dataclasses.replace(
        result,
        arm_metrics=result.arm_metrics.clone(),
        screen=result.screen.clone(),
        cache=clone_cache(result.cache),
        phases=dict(result.phases),
        arm_models=dict(result.arm_models),
    )
    return copy_tree(src, tmp_path / "data"), cloned


@pytest.fixture(scope="module")
def _minutes_stage1_ran() -> tuple[Path, ExpRunResult]:
    """The default minutes stage-1 experiment, once per module."""
    return _minutes_stage1_template()


@pytest.fixture
def minutes_stage1(
    tmp_path: Path, _minutes_stage1_ran: tuple[Path, ExpRunResult]
) -> tuple[Path, ExpRunResult]:
    """Per-test copy of the module stage-1 directory."""
    return _copy_stage1(tmp_path, _minutes_stage1_ran)


def _write_eval(
    folder: Path,
    *,
    name: str = "minutes_stage1",
    from_gw: int = 1,
    to_gw: int = 1,
    slot: str | None = "minutes",
    lever: str = "hyperparam",
    control: str = "dc_layered_v4",
    screen_metric: str | None = None,
) -> Path:
    change: dict[str, object] = {
        "lever": lever,
        "orientation": "opt_in",
        "allow_multi_lever": True,
        "diff": ["components.minutes.params.logistic_blend"],
    }
    if slot is not None:
        change["slot"] = slot
    if lever == "model_fork":
        change = {
            "lever": "model_fork",
            "orientation": "opt_in",
            "diff": ["name"],
        }
    payload = {
        "name": name,
        "kind": "config",
        "question": "Does a stronger logistic blend help minutes?",
        "change": change,
        "control": control,
        "treatment": "dc_layered_v2",
        "window": {
            "seasons": ["2024-25"],
            "from_gw": from_gw,
            "to_gw": to_gw,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {
            "min_coverage": 0.5,
            "keep_if": {
                "components_any": ["minutes_brier_60"],
                "prediction_any": ["rmse"],
            },
            "drop_if": {
                "coverage_below_min": True,
                "mean_ppg_gate_fail": True,
            },
        },
    }
    if screen_metric is not None:
        payload["screen_metric"] = screen_metric
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _metrics_frame(
    *,
    arms: list[str] | None = None,
    values: list[float | None] | None = None,
    metric: str = "brier_60",
    stage: str = "components",
) -> pl.DataFrame:
    arm_names = arms or ["control", "treatment"]
    vals = values if values is not None else [0.25, 0.20]
    n = len(arm_names)
    return pl.DataFrame(
        {
            "arm": arm_names,
            "window": ["w"] * n,
            "metric": [metric] * n,
            "value": vals,
            "se": [None] * n,
            "n": [10] * n,
            "stage": [stage] * n,
            "schema_version": [SCHEMA_VERSION] * n,
        }
    )


def test_eval_helpers_window_slot_patches(tmp_path: Path) -> None:
    path = _write_eval(tmp_path)
    spec = load_eval_spec(path.stem, directory=tmp_path)
    assert eval_window_label(spec) == "2024-25:1-1"
    assert stage1_component_slot(spec) == "minutes"
    patches, labels = treatment_patches_from_eval(spec)
    assert labels == ["treatment"]
    assert patches == [{"model": "dc_layered_v2"}]


def test_eval_window_label_full_season_and_empty() -> None:
    full = EvalSpec(
        name="full",
        kind="model",
        question="q",
        change=ChangeSpec(lever="model_fork", orientation="opt_in"),
        control="dc_layered_v4",
        treatment="dc_layered_v2",
        window=WindowSpec(seasons=["2024-25"], from_gw=1, to_gw=38),
        suites=SuitesSpec(),
        gates=GatesSpec(),
    )
    assert eval_window_label(full) == "2024-25"
    empty = EvalSpec.model_construct(
        name="empty",
        kind="model",
        question="q",
        change=ChangeSpec(lever="model_fork", orientation="opt_in"),
        control="dc_layered_v4",
        treatment="dc_layered_v2",
        window=WindowSpec.model_construct(
            seasons=[], from_gw=1, to_gw=1, modes=["walk_forward"]
        ),
        suites=SuitesSpec(),
        gates=GatesSpec(),
    )
    with pytest.raises(ValueError, match="empty window.seasons"):
        eval_window_label(empty)


def test_stage1_component_slot_errors_and_fallback(tmp_path: Path) -> None:
    bad = _write_eval(tmp_path, name="bad_slot", slot="lineup")
    with pytest.raises(ValueError, match="not a layered component"):
        stage1_component_slot(load_eval_spec(bad.stem, directory=tmp_path))
    fork_path = tmp_path / "fork_slot.yaml"
    fork_path.write_text(
        yaml.safe_dump(
            {
                "name": "fork_slot",
                "kind": "model",
                "question": "model fork minutes fallback?",
                "change": {
                    "lever": "model_fork",
                    "orientation": "opt_in",
                    "diff": ["name"],
                },
                "control": "dc_layered_v4",
                "treatment": "dc_layered_v2",
                "window": {
                    "seasons": ["2024-25"],
                    "from_gw": 1,
                    "to_gw": 1,
                    "modes": ["walk_forward"],
                },
                "suites": {"prediction": True, "components": True, "steps": 1},
                "gates": {"min_coverage": 0.5},
            }
        ),
        encoding="utf-8",
    )
    assert stage1_component_slot(load_eval_spec("fork_slot", directory=tmp_path)) == (
        "minutes"
    )
    missing = EvalSpec(
        name="no_slot",
        kind="model",
        question="q",
        change=ChangeSpec(lever="model_fork", orientation="opt_in"),
        control="does_not_exist",
        treatment="dc_layered_v2",
        window=WindowSpec(seasons=["2024-25"], from_gw=1, to_gw=1),
        suites=SuitesSpec(),
        gates=GatesSpec(),
    )
    with pytest.raises(ValueError, match="needs change.slot"):
        stage1_component_slot(missing)


def _by_gw_frame(
    series: dict[str, list[float]],
    *,
    metric: str = "brier_60",
    stage: str = "components",
) -> pl.DataFrame:
    """Per-GW arm metrics (``ArmMetricsByGwSchema``) from ``arm -> values``."""
    rows = [
        {
            "arm": arm,
            "season": "2024-25",
            "gw": gw,
            "metric": metric,
            "value": value,
            "n": 20,
            "stage": stage,
            "schema_version": SCHEMA_VERSION,
        }
        for arm, values in series.items()
        for gw, value in enumerate(values, start=1)
    ]
    return ArmMetricsByGwSchema.validate(pl.DataFrame(rows))


def _noise(n: int, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.normal(0.0, 0.01, size=n)]


def test_stage1_scores_from_arm_metrics_loss_orientation() -> None:
    arm_metrics = _metrics_frame(
        arms=["control", "better", "worse"], values=[0.25, 0.2, 0.3]
    )
    ArmMetricsSchema.validate(arm_metrics)
    noise = _noise(12)
    control = [0.25 + e for e in noise]
    by_gw = _by_gw_frame(
        {
            "control": control,
            "better": [
                c - 0.05 + e / 2 for c, e in zip(control, _noise(12, 1), strict=True)
            ],
            "worse": [
                c + 0.05 + e / 2 for c, e in zip(control, _noise(12, 2), strict=True)
            ],
        }
    )
    scores = {s.arm: s for s in stage1_scores_from_arm_metrics(arm_metrics, by_gw)}
    assert scores["better"].effect == pytest.approx(0.05, abs=0.01)
    assert scores["worse"].effect == pytest.approx(-0.05, abs=0.01)
    assert not scores["better"].insufficient
    assert np.isfinite(scores["better"].p_value)
    assert scores["better"].p_value < 0.01  # clearly better: small one-sided p
    assert scores["worse"].p_value > 0.99  # clearly worse: p near one


def test_stage1_single_aggregate_no_longer_nan_for_every_arm() -> None:
    """Regression: one aggregate value per arm gave p=NaN for every arm."""
    arm_metrics = _metrics_frame()
    with_series = stage1_scores_from_arm_metrics(
        arm_metrics,
        _by_gw_frame(
            {
                "control": [0.25 + e for e in _noise(10)],
                "treatment": [0.2 + e for e in _noise(10, 3)],
            }
        ),
    )
    assert np.isfinite(with_series[0].p_value)
    assert with_series[0].effect == pytest.approx(0.05, abs=0.02)
    # Without a per-GW series the arm is flagged, not silently NaN-tested.
    legacy = stage1_scores_from_arm_metrics(arm_metrics)
    assert legacy[0].insufficient
    assert np.isnan(legacy[0].p_value)


def test_stage1_min_gws_guard_and_pairing() -> None:
    arm_metrics = _metrics_frame()
    short = _by_gw_frame({"control": [0.25] * 7, "treatment": [0.2] * 7})
    (score,) = stage1_scores_from_arm_metrics(arm_metrics, short, min_gws=8)
    assert score.insufficient
    assert score.effect == pytest.approx(0.05)
    assert np.isnan(score.p_value)
    # Only GWs present in both arms pair up (treatment missing GW 1).
    gappy = _by_gw_frame({"control": [0.25] * 9, "treatment": [0.2] * 9}).filter(
        ~((pl.col("arm") == "treatment") & (pl.col("gw") == 1))
    )
    (partial,) = stage1_scores_from_arm_metrics(arm_metrics, gappy, min_gws=9)
    assert partial.insufficient
    (ok,) = stage1_scores_from_arm_metrics(arm_metrics, gappy, min_gws=8)
    assert not ok.insufficient


def test_stage1_pairs_on_season_and_gw_across_seasons() -> None:
    """Two-season window: same GW numbers in each season stay separate pairs (#600)."""
    arm_metrics = _metrics_frame()
    first = _by_gw_frame({"control": [0.25] * 5, "treatment": [0.2] * 5})
    second = _by_gw_frame({"control": [0.3] * 5, "treatment": [0.2] * 5})
    second = second.with_columns(pl.lit("2025-26").alias("season"))
    by_gw = pl.concat([second, first])  # out of season order on purpose
    # 10 paired deadlines, not 5 collapsed GW numbers.
    (short,) = stage1_scores_from_arm_metrics(arm_metrics, by_gw, min_gws=11)
    assert short.insufficient
    (score,) = stage1_scores_from_arm_metrics(arm_metrics, by_gw, min_gws=10)
    assert not score.insufficient
    assert score.effect == pytest.approx((5 * 0.05 + 5 * 0.1) / 10)


def test_stage1_uses_the_selected_metric_only() -> None:
    arm_metrics = _metrics_frame()
    other = _by_gw_frame(
        {"control": [0.25] * 10, "treatment": [0.9] * 10}, metric="rps"
    )
    (score,) = stage1_scores_from_arm_metrics(arm_metrics, other)
    assert score.insufficient  # no brier_60 rows -> nothing paired


@settings(max_examples=30, deadline=None)
@given(
    delta=st.floats(min_value=0.02, max_value=0.2),
    seed=st.integers(min_value=0, max_value=1000),
    n=st.integers(min_value=8, max_value=30),
)
def test_stage1_effect_sign_follows_series_mean(
    delta: float, seed: int, n: int
) -> None:
    arm_metrics = _metrics_frame(arms=["control", "up", "down"], values=[0.3, 0.2, 0.4])
    base = [0.3 + e for e in _noise(n, seed)]
    by_gw = _by_gw_frame(
        {
            "control": base,
            "up": [b - delta for b in base],
            "down": [b + delta for b in base],
        }
    )
    scores = {s.arm: s for s in stage1_scores_from_arm_metrics(arm_metrics, by_gw)}
    assert scores["up"].effect == pytest.approx(delta)
    assert scores["down"].effect == pytest.approx(-delta)
    assert scores["up"].effect > 0 > scores["down"].effect


def test_stage1_scores_edge_cases() -> None:
    assert stage1_scores_from_arm_metrics(pl.DataFrame()) == []
    with pytest.raises(ValueError, match="missing control"):
        stage1_scores_from_arm_metrics(_metrics_frame(arms=["treatment"], values=[0.2]))
    with pytest.raises(ValueError, match="no stage-1 metric"):
        stage1_scores_from_arm_metrics(
            _metrics_frame(metric="rmse", stage="prediction")
        )
    skipped = stage1_scores_from_arm_metrics(
        _metrics_frame(
            arms=["control", "treatment", "baseline"],
            values=[0.25, None, 0.22],
        )
    )
    assert [s.arm for s in skipped] == ["baseline"]


def test_exp_run_e2e_schema_cache_and_resume(
    tmp_path: Path, minutes_stage1: tuple[Path, ExpRunResult]
) -> None:
    """Builder e2e: results schema, cache reuse, resume skips completed arms."""
    data_dir, first = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    assert first.resumed is False
    assert first.stage1_n_sims == 40
    ArmMetricsSchema.validate(first.arm_metrics)
    TwoStageScreenSchema.validate(first.screen)
    root = experiment_dir(data_dir, first.experiment_id)
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
    by_gw = ArmMetricsByGwSchema.validate(
        pl.read_parquet(root / "results" / "arm_metrics_by_gw.parquet")
    )
    assert set(by_gw["arm"]) == {"control", "treatment"}
    assert set(by_gw["gw"]) == {1}  # the builder window is a single GW
    # The one-GW window cannot be tested: explicit reason, no silent NaN p.
    treated = first.screen.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert treated["stop_reason"] == "stage1_insufficient_gws"
    assert treated["stage1_p"] is None
    assert treated["stage1_effect"] is not None
    for arm in ("control", "treatment"):
        assert (root / "stage1" / f"arm={arm}" / "arm_metrics_by_gw.parquet").is_file()
    manifest = load_experiment_manifest(data_dir, first.experiment_id)
    assert manifest.stage1_n_sims == 40
    assert manifest.flavour == "ab"
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "control")
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "treatment")
    # Control fills the cache; shared slots are reused on the treatment arm.
    assert sum(first.cache.hits.values()) >= 1
    assert (
        first.cache.misses.get("minutes", 0) >= 1
        or first.cache.hits.get("minutes", 0) >= 1
    )

    second = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        batch_label="stage1-test",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_exp_run",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert second.resumed is True
    assert second.experiment_id == first.experiment_id
    assert "control" in second.skipped_arms
    assert "treatment" in second.skipped_arms
    assert sum(second.cache.misses.values()) == 0
    TwoStageScreenSchema.validate(second.screen)


def test_exp_run_resume_rebuilds_missing_screen(
    tmp_path: Path, minutes_stage1: tuple[Path, ExpRunResult]
) -> None:
    data_dir, first = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    screen_path = (
        experiment_dir(data_dir, first.experiment_id) / "results" / "screen.parquet"
    )
    screen_path.unlink()
    second = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_resume_screen",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert second.resumed is True
    assert screen_path.is_file()
    TwoStageScreenSchema.validate(second.screen)


def test_exp_run_resume_screens_on_stored_per_gw_series(tmp_path: Path) -> None:
    """A resumed screen reads ``arm_metrics_by_gw.parquet`` (real p, no NaN)."""
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    # v4 vs v2 changes several slots (default: player RMSE); declare brier_60.
    _write_eval(evals, name="resume_series", screen_metric="components/brier_60")
    kwargs: dict[str, Any] = {
        "evals_dir": evals,
        "code_sha": _SHA,
        "lockfile_hash": _LOCK,
        "build_id": "build_resume_series",
        "n_sims_override": 40,
        "stage1_n_sims": 40,
        "host": "test",
        "submitted_by": "test",
    }
    first = run_experiment(data_dir, "resume_series", **kwargs)
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    metric = first.arm_metrics.filter(pl.col("stage") == "components")
    chosen = metric.filter(pl.col("metric") == "brier_60")
    assert not chosen.is_empty()
    control = [0.25 + e for e in _noise(12)]
    synthetic = _by_gw_frame(
        {"control": control, "treatment": [c - 0.05 for c in control]}
    )
    (results / "arm_metrics_by_gw.parquet").unlink()
    synthetic.write_parquet(results / "arm_metrics_by_gw.parquet")
    (results / "screen.parquet").unlink()
    second = run_experiment(data_dir, "resume_series", **kwargs)
    row = second.screen.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert row["stage1_p"] is not None
    assert row["stage1_effect"] == pytest.approx(0.05)
    assert row["stop_reason"] != "stage1_insufficient_gws"


def test_exp_run_legacy_results_without_per_gw_series(
    tmp_path: Path, minutes_stage1: tuple[Path, ExpRunResult]
) -> None:
    """Experiments from before per-GW storage resume as 'insufficient'."""
    data_dir, first = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    kwargs: dict[str, Any] = {
        "evals_dir": evals,
        "code_sha": _SHA,
        "lockfile_hash": _LOCK,
        "build_id": "build_legacy_series",
        "n_sims_override": 40,
        "stage1_n_sims": 40,
        "host": "test",
        "submitted_by": "test",
    }
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    (results / "arm_metrics_by_gw.parquet").unlink()
    (results / "screen.parquet").unlink()
    second = run_experiment(data_dir, "minutes_stage1", **kwargs)
    row = second.screen.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert row["stop_reason"] == "stage1_insufficient_gws"


def test_exp_run_resume_from_arm_markers(
    tmp_path: Path, minutes_stage1: tuple[Path, ExpRunResult]
) -> None:
    data_dir, first = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    (results / "arm_metrics.parquet").unlink()
    (results / "screen.parquet").unlink()
    third = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_resume_markers",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert third.resumed is True
    assert (results / "arm_metrics.parquet").is_file()
    assert (results / "screen.parquet").is_file()


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_exp_run_partial_arm_marker_skip(
    tmp_path: Path, minutes_stage1: tuple[Path, ExpRunResult]
) -> None:
    data_dir, first = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    root = experiment_dir(data_dir, first.experiment_id)
    (root / "results" / "arm_metrics.parquet").unlink()
    (root / "results" / "screen.parquet").unlink()
    (root / "stage1" / "arm=treatment" / "_SUCCESS").unlink()
    (root / "stage1" / "arm=treatment" / "arm_metrics.parquet").unlink(missing_ok=True)
    (root / "stage1" / "arm=treatment" / "arm_metrics_by_gw.parquet").unlink(
        missing_ok=True
    )
    timing = root / "logs" / "timing.json"
    if timing.is_file():
        timing.unlink()
    again = run_experiment(
        data_dir,
        "minutes_stage1",
        evals_dir=evals,
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_partial",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert again.resumed is False
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "control")
    assert is_stage1_arm_complete(data_dir, first.experiment_id, "treatment")


def test_assemble_and_write_stage1_helpers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    exp_id = "exp_20261129T020000Z_helper"
    root = experiment_dir(data_dir, exp_id)
    (root / "results").mkdir(parents=True)
    empty = _assemble_stage1_metrics(data_dir, exp_id, ["control", "treatment"])
    assert empty.is_empty()
    metrics = _metrics_frame()
    ArmMetricsSchema.validate(metrics)
    metrics.write_parquet(root / "results" / "arm_metrics.parquet")
    from_disk = _assemble_stage1_metrics(data_dir, exp_id, ["control", "treatment"])
    assert from_disk.height == 2
    (root / "results" / "arm_metrics.parquet").unlink()
    mark_stage1_arm_complete(
        data_dir,
        exp_id,
        "control",
        arm_metrics=metrics.filter(pl.col("arm") == "control"),
    )
    mark_stage1_arm_complete(
        data_dir,
        exp_id,
        "treatment",
        arm_metrics=metrics.filter(pl.col("arm") == "treatment"),
    )
    assembled = _assemble_stage1_metrics(data_dir, exp_id, ["control", "treatment"])
    assert assembled.height == 2
    screen = TwoStageScreenSchema.validate(
        pl.DataFrame(
            {
                "arm": ["treatment"],
                "stop_stage": ["stage1"],
                "stop_reason": ["stage1_fail"],
                "stage1_effect": [0.05],
                "stage1_p": [0.1],
                "stage1_q": [0.1],
                "stage1_pass": [False],
                "stage2_selected": [False],
                "stage2_effect": [None],
                "stage2_p": [None],
                "schema_version": [SCHEMA_VERSION],
            }
        )
    )
    assert _assemble_stage1_by_gw(data_dir, exp_id, ["control", "treatment"]) is None
    gw = _by_gw_frame({"control": [0.25] * 3, "treatment": [0.2] * 3})
    for arm in ("control", "treatment"):
        stage1 = root / "stage1" / f"arm={arm}"
        gw.filter(pl.col("arm") == arm).write_parquet(
            stage1 / "arm_metrics_by_gw.parquet"
        )
    assembled_gw = _assemble_stage1_by_gw(data_dir, exp_id, ["control", "treatment"])
    assert assembled_gw is not None
    assert assembled_gw.height == 6
    _write_stage1_results(data_dir, exp_id, assembled, screen, assembled_gw)
    assert (root / "results" / "arm_metrics_by_gw.parquet").is_file()
    assert _read_by_gw(root / "results") is not None
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
    # Second call is a no-op when both files exist.
    _write_stage1_results(data_dir, exp_id, assembled, screen)


def _skip_structural_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the one-GW builder league through ``fplt exp run``'s preflight."""
    monkeypatch.setattr(
        "fplt.backtest.eval_structure.structural_eval_failures", lambda spec: []
    )


def test_cli_exp_run(
    tmp_path: Path,
    minutes_stage1: tuple[Path, ExpRunResult],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir, _result = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    _skip_structural_checks(monkeypatch)
    main(
        [
            "exp",
            "run",
            "minutes_stage1",
            "--evals-dir",
            str(evals),
            "--batch",
            "cli",
            "--n-sims",
            "40",
            "--stage1-n-sims",
            "40",
            "--build-id",
            "cli_build",
        ]
    )
    # Resume path prints skipped_arms.
    main(
        [
            "exp",
            "run",
            "minutes_stage1",
            "--evals-dir",
            str(evals),
            "--batch",
            "cli",
            "--n-sims",
            "40",
            "--stage1-n-sims",
            "40",
            "--build-id",
            "cli_build",
        ]
    )


def test_cli_exp_run_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as excinfo:
        main(
            [
                "exp",
                "run",
                "missing_spec",
                "--evals-dir",
                str(tmp_path / "empty_evals"),
            ]
        )
    assert excinfo.value.code == 1


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_cli_exp_run_writes_verdict_and_stage1_only_skips_it(
    tmp_path: Path,
    minutes_stage1: tuple[Path, ExpRunResult],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir, _result = minutes_stage1
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    _skip_structural_checks(monkeypatch)
    argv = ["exp", "run", "minutes_stage1", "--evals-dir", str(evals)]
    argv += ["--n-sims", "40", "--stage1-n-sims", "40", "--build-id", "cli_build"]
    main([*argv, "--stage1-only"])
    out = capsys.readouterr().out
    assert "verdict=" not in out
    exp_id = next(
        line.split("=", 1)[1]
        for line in out.splitlines()
        if line.startswith("experiment_id=")
    )
    results = experiment_dir(data_dir, exp_id) / "results"
    assert (results / "screen.parquet").is_file()
    assert not (results / "verdict.json").exists()

    main(argv)  # full run resumes stage 1 and decides
    out = capsys.readouterr().out
    assert "reason=" in out
    assert (results / "verdict.json").is_file()
    assert (results / "summary.md").is_file()
    main(argv)  # verdict already written: no second decision
    assert "verdict=" not in capsys.readouterr().out


def test_stage1_declared_screen_metric_wins_over_fallback() -> None:
    """#601: a declared ``(stage, metric)`` is screened, not the first candidate."""
    arm_metrics = pl.concat(
        [_metrics_frame(), _metrics_frame(metric="scoreline_logloss")]
    )
    control = [2.9 + e for e in _noise(12)]
    by_gw = pl.concat(
        [
            _by_gw_frame({"control": [0.25] * 12, "treatment": [0.25] * 12}),
            _by_gw_frame(
                {"control": control, "treatment": [c - 0.1 for c in control]},
                metric="scoreline_logloss",
            ),
        ]
    )
    (fallback,) = stage1_scores_from_arm_metrics(arm_metrics, by_gw)
    assert fallback.effect == pytest.approx(0.0)  # brier_60 is first candidate
    (declared,) = stage1_scores_from_arm_metrics(
        arm_metrics, by_gw, screen_metric=("components", "scoreline_logloss")
    )
    assert declared.effect == pytest.approx(0.1)


@pytest.mark.parametrize(
    "frame",
    [
        _metrics_frame(),  # declared metric absent
        _metrics_frame(metric="scoreline_logloss", values=[None, None]),  # all null
    ],
)
def test_stage1_declared_screen_metric_missing_raises(frame: pl.DataFrame) -> None:
    """#601: never fall back silently when the declared metric has no values."""
    with pytest.raises(ValueError, match="declared stage-1 screen metric"):
        stage1_scores_from_arm_metrics(
            frame, screen_metric=("components", "scoreline_logloss")
        )


def test_screened_label_empty_fallback_and_declared() -> None:
    assert _screened_label(pl.DataFrame(), None) is None
    assert _screened_label(_metrics_frame(), None) == "components/brier_60"
    frame = _metrics_frame(metric="scoreline_logloss")
    declared = ("components", "scoreline_logloss")
    assert _screened_label(frame, declared) == "components/scoreline_logloss"


def test_validate_eval_spec_config_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B6d: validation needs no data dir and returns the stage-1 slot."""
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="validate_ok")
    spec = load_eval_ref("validate_ok", evals_dir=evals)
    _skip_structural_checks(monkeypatch)
    assert validate_eval_spec(spec) == "minutes"


def test_validate_eval_spec_rejects_structural_and_unknown_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="validate_window")
    spec = load_eval_ref("validate_window", evals_dir=evals)
    # The real structural preflight rejects the one-GW window (min paired GWs).
    with pytest.raises(ValueError, match="structural preflight"):
        validate_eval_spec(spec)
    _skip_structural_checks(monkeypatch)
    _write_eval(evals, name="validate_unknown", control="no_such_spec")
    unknown = load_eval_ref("validate_unknown", evals_dir=evals)
    with pytest.raises(KeyError, match="no_such_spec"):
        validate_eval_spec(unknown)


def test_cli_exp_run_validate_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--validate-only`` prints spec_ok and never touches FPLT_DATA_DIR."""
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="cli_validate")
    data_dir = tmp_path / "never_created"
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    _skip_structural_checks(monkeypatch)
    main(["exp", "run", "cli_validate", "--evals-dir", str(evals), "--validate-only"])
    out = capsys.readouterr().out
    assert "spec_ok=cli_validate kind=evalspec slot=minutes" in out
    assert not data_dir.exists()
    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "run", "missing", "--evals-dir", str(evals), "--validate-only"])
    assert excinfo.value.code == 1
    assert "spec invalid" in capsys.readouterr().err


def test_run_eval_spec_routes_improvement_and_equivalence(tmp_path: Path) -> None:
    """``run_eval_spec`` loads stems, runs exp run, and routes env boards."""
    from unittest.mock import MagicMock, patch

    evals = tmp_path / "evals"
    evals.mkdir()
    path = _write_eval(evals, name="route_me")
    loaded = load_eval_spec("route_me", directory=evals)
    fake_exp = MagicMock(name="exp")
    with patch(
        "fplt.backtest.exp_run.run_experiment", return_value=fake_exp
    ) as run_exp:
        out = run_eval_spec(tmp_path / "data", loaded, batch_label="t")
        assert out is fake_exp
        run_exp.assert_called_once()
        out_stem = run_eval_spec(
            tmp_path / "data", "route_me", evals_dir=evals, batch_label="t"
        )
        assert out_stem is fake_exp
        out_path = run_eval_spec(
            tmp_path / "data", path, evals_dir=evals, batch_label="t"
        )
        assert out_path is fake_exp

    env = load_eval_spec("runtime_deps_equivalence")
    fake_pe = MagicMock(name="promote", verdict="keep")
    with patch(
        "fplt.backtest.promote_eval.execute_promote_eval",
        return_value=fake_pe,
    ) as execute:
        out_eq = run_eval_spec(
            tmp_path / "data",
            env,
            output_dir=tmp_path / "out",
            allow_dirty=True,
            argv=["test"],
        )
        assert out_eq is fake_pe
        execute.assert_called_once()
        kwargs = execute.call_args.kwargs
        assert kwargs["allow_dirty"] is True
        assert kwargs["output_dir"] == tmp_path / "out"
        assert kwargs["argv"] == ["test"]
