"""Forecast-only post_gw runs for replay predict runs (#40)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.post_gw import (
    format_replay_summary,
    post_gw_replay_fingerprint,
    run_post_gw_replay,
)
from fplt.automation.post_gw_replay import DEGRADED_INPUTS_TAG, STATUS_FLAGS_DEGRADED
from fplt.models.spec import load_model_specs
from fplt.schemas.manifests import AsOfDeadline
from fplt.store.post_gw_runs import succeeded_post_gw_run_ids
from fplt.store.push import load_run_manifest
from fplt.store.runs import REPLAY_SOURCE, SOURCE_TAG, RunWriter, run_dir
from fplt.types import GWKey
from tests.unit.test_post_gw import _SEASON, _build, _write_gameweeks
from tests.unit.test_post_gw_line_forecasts import _pmf, _preds, _seed

_KEY = GWKey(_SEASON, 1)
_SPEC = load_model_specs()["rolling_mean_v1"]
_PREDICT = "r_20261206T000000Z_aaaaaa"


def _predict_run(
    root: Path,
    *,
    tags: dict[str, str] | None = None,
    gw: int = 1,
    spec_label: str = _SPEC.name,
    run_id: str = _PREDICT,
) -> str:
    """Write a predict run holding ``_preds`` / ``_pmf`` for GW1."""
    with RunWriter(
        root,
        kind="adhoc",
        mode="backtest",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label=spec_label,
        model_id=_SPEC.model_id,
        as_of=[
            AsOfDeadline(
                season=_SEASON, gw=gw, deadline_utc=datetime(2026, 8, 1, tzinfo=UTC)
            )
        ],
        horizon=1,
        purpose="replay",
        run_id=run_id,
        code_sha="stub",
        lockfile_hash="b" * 64,
        host="test",
        auto_build_id=False,
        tags=tags if tags is not None else {SOURCE_TAG: REPLAY_SOURCE},
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", _preds("primary"))
        writer.write_parquet("predictions/points_pmf.parquet", _pmf("primary"))
    return run_id


def test_replay_scoring_writes_forecast_only_run(tmp_path: Path) -> None:
    _seed(tmp_path)
    rid = _predict_run(
        tmp_path,
        tags={SOURCE_TAG: REPLAY_SOURCE, DEGRADED_INPUTS_TAG: STATUS_FLAGS_DEGRADED},
    )
    build = _build()
    result = run_post_gw_replay(tmp_path, _KEY, predict_run_id=rid, build=build)
    assert not result.skipped
    assert result.run_id is not None
    assert result.fp == post_gw_replay_fingerprint(
        spec=_SPEC, build=build, key=_KEY, predict_run_id=rid
    )
    manifest = load_run_manifest(tmp_path, result.run_id)
    assert (manifest.kind, manifest.mode, manifest.purpose) == (
        "official",
        "backtest",
        "post_gw",
    )
    assert manifest.parent_run_id == rid
    assert manifest.line == "replay"  # labels it in the Last-week selector
    assert manifest.tags[SOURCE_TAG] == REPLAY_SOURCE
    assert manifest.tags["predict_run_id"] == rid
    assert manifest.tags[DEGRADED_INPUTS_TAG] == STATUS_FLAGS_DEGRADED
    out = run_dir(tmp_path, result.run_id)
    scores = pl.read_parquet(out / "forecast_scores.parquet")
    assert scores.height == 1
    assert scores["model_id"].to_list() == [_SPEC.model_id]
    assert not pl.read_parquet(out / "forecast_score_agg.parquet").is_empty()
    assert (out / "biggest_misses.parquet").is_file()
    # No decision was made: no scorecard / line comparison for readers to count.
    assert not (out / "scorecard.parquet").exists()
    assert not (out / "line_comparison.parquet").exists()
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Post-GW replay" in summary
    assert "Inputs degraded" in summary
    assert "## Forecast scores" in summary
    assert succeeded_post_gw_run_ids(tmp_path) == [result.run_id]

    again = run_post_gw_replay(tmp_path, _KEY, predict_run_id=rid, build=build)
    assert again.skipped
    assert again.run_id is None
    assert again.fp == result.fp


def test_replay_scoring_refuses_live_predict_run(tmp_path: Path) -> None:
    _seed(tmp_path)
    rid = _predict_run(tmp_path, tags={})
    with pytest.raises(ValueError, match="not a replay"):
        run_post_gw_replay(tmp_path, _KEY, predict_run_id=rid, build=_build())


def test_replay_scoring_refuses_other_gw(tmp_path: Path) -> None:
    _seed(tmp_path)
    rid = _predict_run(tmp_path, gw=2)
    with pytest.raises(ValueError, match="predicts"):
        run_post_gw_replay(tmp_path, _KEY, predict_run_id=rid, build=_build())


def test_replay_scoring_refuses_unknown_spec(tmp_path: Path) -> None:
    _seed(tmp_path)
    rid = _predict_run(tmp_path, spec_label="gone_v9")
    with pytest.raises(ValueError, match="unknown model spec"):
        run_post_gw_replay(tmp_path, _KEY, predict_run_id=rid, build=_build())


def test_replay_scoring_refuses_unchecked_gw(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[], unchecked=[1])
    rid = _predict_run(tmp_path)
    with pytest.raises(ValueError, match="unchecked"):
        run_post_gw_replay(
            tmp_path, _KEY, predict_run_id=rid, build=_build(), push=False
        )


def test_format_replay_summary_without_degraded() -> None:
    text = format_replay_summary(
        _KEY, model_id="abc", spec_name="spec_v1", degraded=None
    )
    assert text.startswith(f"# Post-GW replay — {_SEASON} GW1")
    assert "**spec_v1** (`abc`)" in text
    assert "degraded" not in text
