"""Loop #446: ``summary.md`` rendering and ``decide_and_summarise`` wiring."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

import dataclasses
from pathlib import Path

import polars as pl
import pytest

from fplt.backtest.component_experiment import CacheStats
from fplt.backtest.exp_run import ExpRunResult, decide_and_summarise
from fplt.backtest.exp_summary import render_summary
from fplt.loop.config import LoopConfig
from fplt.schemas.manifests import ExperimentVerdict
from fplt.store.experiments import write_experiment_results
from tests.unit import test_exp_decide as helpers


def _result(screen: pl.DataFrame) -> ExpRunResult:
    return ExpRunResult(
        batch_id="b",
        experiment_id=helpers._EXP,
        arm_metrics=pl.DataFrame(),
        screen=screen,
        skipped_arms=(),
        cache=CacheStats(),
        stage1_n_sims=2000,
        production_n_sims=10000,
    )


def _results(tmp_path: Path) -> Path:
    return tmp_path / "experiments" / f"exp={helpers._EXP}" / "results"


def _run(
    tmp_path: Path,
    rows: dict[tuple[str, str], list[float]] | None,
    selected: list[str] | None = None,
) -> tuple[str, ExperimentVerdict]:
    helpers._setup(tmp_path, rows)
    screen = helpers._screen(["treatment"] if selected is None else selected)
    out = decide_and_summarise(tmp_path, _result(screen), loop=LoopConfig())
    assert out is not None
    root = _results(tmp_path)
    verdict = ExperimentVerdict.model_validate_json((root / "verdict.json").read_text())
    return (root / "summary.md").read_text(), verdict


def test_keep_summary_has_all_sections_and_holdout(tmp_path: Path) -> None:
    text, verdict = _run(
        tmp_path,
        {
            ("treatment", "primary"): helpers._series(0.8, 1),
            ("treatment", "holdout"): helpers._series(0.8, 2),
        },
    )
    assert verdict.overall == "keep"
    headings = [line for line in text.splitlines() if line.startswith("## ")]
    assert headings == [
        "## Hypothesis",
        "## Evidence (stage 1)",
        "## Arms",
        "## Stage results (stage 2 and holdout)",
        "## Verdict",
        "## Caveats",
    ]
    assert "Does a stronger minutes blend" in text
    assert "| treatment | +0.0100 | +0.0200 | True |" in text
    assert "- `treatment` (treatment): t" in text
    assert "- `treatment` selection: mean" in text
    assert "- holdout 2025-26 (`treatment`): mean" in text
    assert "**KEEP**" in text
    assert "Holdout touches this season: 1." in text


def test_revert_summary_on_holdout_failure(tmp_path: Path) -> None:
    text, verdict = _run(
        tmp_path,
        {
            ("treatment", "primary"): helpers._series(0.5),
            ("treatment", "holdout"): helpers._series(-2.0),
        },
    )
    assert verdict.overall == "revert"
    assert "**REVERT**" in text


def test_inconclusive_summary_when_holdout_series_missing(tmp_path: Path) -> None:
    text, verdict = _run(tmp_path, {("treatment", "primary"): helpers._series(0.8)})
    assert verdict.overall == "inconclusive"
    assert "**INCONCLUSIVE**" in text
    assert "holdout 2025-26 (" not in text


def test_early_stop_without_decision_series_writes_verdict_and_summary(
    tmp_path: Path,
) -> None:
    text, verdict = _run(tmp_path, None)
    assert verdict.overall == "inconclusive"
    assert verdict.stopped_at == "stage2"
    assert verdict.reason == "no decision series for stage-1 survivors"
    assert "Stage 2 not run: no decision series for stage-1 survivors." in text
    assert "**INCONCLUSIVE** (no decision series for stage-1 survivors)" in text
    assert not (_results(tmp_path) / "paired.parquet").exists()


def test_no_survivors_summary(tmp_path: Path) -> None:
    text, verdict = _run(tmp_path, None, selected=[])
    assert verdict.overall == "revert"
    assert "no stage-1 survivors" in text


def test_summary_without_treatment_arms(tmp_path: Path) -> None:
    helpers._setup(tmp_path, None)
    screen = helpers._screen([]).filter(pl.col("arm") == "nothing")
    assert decide_and_summarise(tmp_path, _result(screen)) is not None
    text = (_results(tmp_path) / "summary.md").read_text()
    assert "No treatment arms were screened." in text


def test_rerun_is_idempotent_when_verdict_exists(tmp_path: Path) -> None:
    _run(tmp_path, None)
    assert (
        decide_and_summarise(tmp_path, _result(helpers._screen(["treatment"]))) is None
    )


def test_summary_md_is_write_once(tmp_path: Path) -> None:
    _run(tmp_path, None)
    with pytest.raises(FileExistsError):
        write_experiment_results(tmp_path, helpers._EXP, summary_md="again")


def test_stage2_skip_writes_stage1_summary_once_without_verdict(
    tmp_path: Path,
) -> None:
    """#601: no stage-2 measure → stage-1 summary, no verdict, no simulation."""
    helpers._setup(tmp_path, None)
    result = dataclasses.replace(
        _result(helpers._screen(["treatment"])),
        screen_metric="components/scoreline_logloss",
        stage2_skip_reason="proposal declares no stage-2 (decision / season) measure",
    )
    assert decide_and_summarise(tmp_path, result, loop=LoopConfig()) is None
    root = _results(tmp_path)
    assert not (root / "verdict.json").exists()
    text = (root / "summary.md").read_text()
    assert "Screen metric: `components/scoreline_logloss`." in text
    assert "- Stage 2 not run: proposal declares no stage-2" in text
    assert "**NO VERDICT** (stage-1 screen only)" in text
    assert "## Caveats" in text
    # Re-running keeps the write-once summary instead of raising.
    assert decide_and_summarise(tmp_path, result, loop=LoopConfig()) is None
    assert (root / "summary.md").read_text() == text


def test_summary_records_screen_metric_on_full_path(tmp_path: Path) -> None:
    helpers._setup(tmp_path, {("treatment", "primary"): helpers._series(0.8, 1)})
    result = dataclasses.replace(
        _result(helpers._screen(["treatment"])), screen_metric="components/brier_60"
    )
    assert decide_and_summarise(tmp_path, result, loop=LoopConfig()) is not None
    text = (_results(tmp_path) / "summary.md").read_text()
    assert "Screen metric: `components/brier_60`." in text


def test_render_summary_without_outcome_defaults_reason() -> None:
    text = render_summary(helpers._manifest(), helpers._screen(["treatment"]), None)
    assert "- Stage 2 not run: stage 1 only." in text
    assert "Screen metric" not in text
