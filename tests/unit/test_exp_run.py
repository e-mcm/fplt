"""Loop #445: fplt exp run submit + stage-1 screen."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.exp_run import (
    _assemble_stage1_metrics,
    _write_stage1_results,
    eval_window_label,
    run_experiment,
    stage1_component_slot,
    stage1_scores_from_arm_metrics,
    treatment_patches_from_eval,
)
from fplt.backtest.promote_eval import (
    ChangeSpec,
    EvalSpec,
    GatesSpec,
    SuitesSpec,
    WindowSpec,
    load_eval_spec,
)
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.schemas.experiment_results import ArmMetricsSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.two_stage_screening import TwoStageScreenSchema
from fplt.store.experiments import (
    experiment_dir,
    is_stage1_arm_complete,
    load_experiment_manifest,
    mark_stage1_arm_complete,
)
from tests.builders import build_league

_LOCK = "a" * 64
_SHA = "deadbeef"
_TS = datetime(2026, 11, 29, 2, 0, 0, tzinfo=UTC)


def _league(tmp_path: Path) -> Path:
    root = tmp_path / "data"
    build_league(DataStore(root))
    return root


def _write_eval(
    folder: Path,
    *,
    name: str = "minutes_stage1",
    from_gw: int = 1,
    to_gw: int = 1,
    slot: str | None = "minutes",
    lever: str = "hyperparam",
    control: str = "dc_layered_v4",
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


def test_stage1_scores_from_arm_metrics_loss_orientation() -> None:
    arm_metrics = _metrics_frame()
    ArmMetricsSchema.validate(arm_metrics)
    scores = stage1_scores_from_arm_metrics(arm_metrics)
    assert len(scores) == 1
    assert scores[0].arm == "treatment"
    assert scores[0].effect == pytest.approx(0.05)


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


def test_exp_run_e2e_schema_cache_and_resume(tmp_path: Path) -> None:
    """Builder e2e: results schema, cache reuse, resume skips completed arms."""
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    first = run_experiment(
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
    assert first.resumed is False
    assert first.stage1_n_sims == 40
    ArmMetricsSchema.validate(first.arm_metrics)
    TwoStageScreenSchema.validate(first.screen)
    root = experiment_dir(data_dir, first.experiment_id)
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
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


def test_exp_run_resume_rebuilds_missing_screen(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="resume_screen")
    first = run_experiment(
        data_dir,
        "resume_screen",
        evals_dir=evals,
        batch_id="batch_20261129T020000Z_bbbbbb",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_resume_screen",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    screen_path = (
        experiment_dir(data_dir, first.experiment_id) / "results" / "screen.parquet"
    )
    screen_path.unlink()
    second = run_experiment(
        data_dir,
        "resume_screen",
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


def test_exp_run_resume_from_arm_markers(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="resume_markers")
    first = run_experiment(
        data_dir,
        "resume_markers",
        evals_dir=evals,
        batch_id="batch_20261129T020000Z_cccccc",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_resume_markers",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    (results / "arm_metrics.parquet").unlink()
    (results / "screen.parquet").unlink()
    third = run_experiment(
        data_dir,
        "resume_markers",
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


def test_exp_run_partial_arm_marker_skip(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="partial_mark")
    first = run_experiment(
        data_dir,
        "partial_mark",
        evals_dir=evals,
        batch_id="batch_20261129T020000Z_dddddd",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_partial",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    root = experiment_dir(data_dir, first.experiment_id)
    (root / "results" / "arm_metrics.parquet").unlink()
    (root / "results" / "screen.parquet").unlink()
    (root / "stage1" / "arm=treatment" / "_SUCCESS").unlink()
    (root / "stage1" / "arm=treatment" / "arm_metrics.parquet").unlink(missing_ok=True)
    timing = root / "logs" / "timing.json"
    if timing.is_file():
        timing.unlink()
    again = run_experiment(
        data_dir,
        "partial_mark",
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
    _write_stage1_results(data_dir, exp_id, assembled, screen)
    assert (root / "results" / "arm_metrics.parquet").is_file()
    assert (root / "results" / "screen.parquet").is_file()
    # Second call is a no-op when both files exist.
    _write_stage1_results(data_dir, exp_id, assembled, screen)


def test_cli_exp_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="cli_stage1")
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    main(
        [
            "exp",
            "run",
            "cli_stage1",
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
            "cli_stage1",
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


def test_cli_exp_run_writes_verdict_and_stage1_only_skips_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="cli_verdict")
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    argv = ["exp", "run", "cli_verdict", "--evals-dir", str(evals)]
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
