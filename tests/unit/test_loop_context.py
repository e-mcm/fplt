"""Idea-generation context pack: determinism, bounds, holdout, CLI (#509)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import pytest
import yaml

from fplt.loop.config import LoopConfig
from fplt.loop.context import (
    MAX_CONTEXT_BYTES,
    build_context,
    format_context_md,
    run_loop_context,
    write_context,
    write_post_gw_context,
)
from fplt.models.pipeline_spec import PipelineSpec, live_pipeline_defaults
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.loop_context import LoopContext
from fplt.schemas.manifests import AsOfDeadline
from fplt.store.runs import RunWriter, run_dir

_SEASON = "2026-27"
_HOLDOUT = "2025-26"
_NOW = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
_TS = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


def _pipeline() -> PipelineSpec:
    return live_pipeline_defaults(
        model="dc_layered_v4", mc_backend="python", name="production"
    )


def _agg_row(
    season: str, gw: int | None, slice_: str, metric: str, value: float
) -> dict[str, object]:
    return {
        "model_id": "m",
        "season": season,
        "gw": gw,
        "slice": slice_,
        "metric": metric,
        "value": value,
        "ci_lo": value - 0.01,
        "ci_hi": value + 0.01,
        "n": 100,
        "schema_version": 1,
    }


def _agg(season: str = _SEASON) -> pl.DataFrame:
    rows = [
        _agg_row(season, None, slice_, metric, value)
        for slice_, metric, value in (
            ("all", "mean_rps", 0.2),
            ("all", "pit_coverage_90", 0.7),
            ("position=DEF", "pit_coverage_80", 0.79),
            ("all", "pit_hist", 0.1),
        )
    ]
    rows.append(_agg_row(season, 5, "all", "mean_rps", 9.0))
    return pl.DataFrame(rows)


def _lines(season: str = _SEASON) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "line": "ep_next_h3",
                "model_id": "ep",
                "season": season,
                "gw": gw,
                "gw_kind": "normal",
                "chip_adjusted": False,
                "chip": None,
                "wildcard_active": False,
                "realised_points": 50,
                "primary_points": 45,
                "weekly_diff": 5,
                "cumulative_diff": cum,
                "ci_lo": -1.0,
                "ci_hi": 9.0,
                "n_gw": gw,
            }
            for gw, cum in ((9, 3), (10, 5))
        ]
    )


def _misses(season: str = _SEASON) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": season,
                "gw": 10,
                "player_key": 100 + i,
                "fixture_id": 200 + i,
                "xpts": 6.0,
                "actual_pts": 0,
                "abs_error": 6.0,
                "signed_error": -6.0,
                "reason": "benched",
                "predictable_at_T90": True,
                "rank": i + 1,
            }
            for i in range(3)
        ]
    )


def _register(tmp_path: Path) -> Path:
    path = tmp_path / "register.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "ideas": [
                    {
                        "idea_id": "a",
                        "hypothesis": "h-a",
                        "gap_ids": ["g1"],
                        "spec": "s/a.yaml",
                        "status": "revert",
                        "decided_at": "2026-11-01T00:00:00+00:00",
                        "reason": "no gain",
                    },
                    {
                        "idea_id": "b",
                        "hypothesis": "h-b",
                        "gap_ids": ["g1", "g2"],
                        "spec": "s/b.yaml",
                        "status": "queued",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def _full(tmp_path: Path, **over: object) -> LoopContext:
    kwargs: dict[str, object] = {
        "season": _SEASON,
        "gw": 10,
        "pipeline": _pipeline(),
        "forecast_score_agg": _agg(),
        "line_comparison": _lines(),
        "biggest_misses": _misses(),
        "brief": LoopBrief(season=_SEASON, gw=10, gaps=[]),
        "register_path": _register(tmp_path),
        "budget_path": tmp_path / "none.json",
        "now": _NOW,
    }
    kwargs.update(over)
    return build_context(**kwargs)  # type: ignore[arg-type]


def test_full_pack_sections(tmp_path: Path) -> None:
    ctx = _full(tmp_path)
    assert ctx.pipeline is not None
    assert ctx.pipeline.component_slots
    assert any(p.path == "planner.horizon" for p in ctx.pipeline.patchable_paths)
    assert [s.metric for s in ctx.scores] == ["mean_rps"]  # STD, slice=all, no hist
    assert ctx.scores[0].value == 0.2
    assert [c.metric for c in ctx.calibration] == [
        "pit_coverage_90",
        "pit_coverage_80",
    ]
    assert [(c.line, c.through_gw, c.cumulative_diff) for c in ctx.lines] == [
        ("ep_next_h3", 10, 5)
    ]
    assert ctx.miss_clusters[0].n == 3
    assert ctx.attempts_by_gap == {"g1": 2, "g2": 1}
    assert [i.idea_id for i in ctx.recent_verdicts] == ["a"]
    assert [i.idea_id for i in ctx.open_ideas] == ["b"]
    assert ctx.budget is not None
    assert ctx.budget.remaining_minutes == 360.0
    assert ctx.caps["top_n"] == 8
    assert not ctx.holdout_excluded


def test_deterministic_json_and_md(tmp_path: Path) -> None:
    a, b = _full(tmp_path), _full(tmp_path)
    assert a.model_dump_json() == b.model_dump_json()
    assert format_context_md(a) == format_context_md(b)
    assert "## Primary pipeline" in format_context_md(a)
    assert "[open] b" in format_context_md(a)


def test_holdout_season_rows_never_included(tmp_path: Path) -> None:
    ctx = _full(
        tmp_path,
        season=_HOLDOUT,
        forecast_score_agg=_agg(_HOLDOUT),
        line_comparison=_lines(_HOLDOUT),
        biggest_misses=_misses(_HOLDOUT),
    )
    assert ctx.holdout_excluded
    assert not (ctx.scores)
    assert not (ctx.calibration)
    assert not (ctx.lines)
    assert not (ctx.miss_clusters)
    assert ctx.brief is None
    assert "standing holdout" in format_context_md(ctx)


def test_holdout_rows_dropped_from_mixed_frames(tmp_path: Path) -> None:
    other = _agg(_HOLDOUT).with_columns(pl.lit(99.0).alias("value"))
    ctx = _full(tmp_path, forecast_score_agg=pl.concat([_agg(), other]))
    assert all(s.value != 99.0 for s in ctx.scores + ctx.calibration)


def test_sparse_inputs_give_valid_pack(tmp_path: Path) -> None:
    ctx = build_context(
        season=_SEASON, gw=1, register_path=tmp_path / "missing.yaml", now=_NOW
    )
    assert ctx.pipeline is None
    assert ctx.brief is None
    assert not (ctx.scores)
    assert not (ctx.lines)
    assert not (ctx.miss_clusters)
    assert not (ctx.recent_verdicts)
    assert LoopContext.model_validate_json(ctx.model_dump_json()) == ctx
    assert "_No brief._" in format_context_md(ctx)
    assert "_Not resolved._" in format_context_md(ctx)
    empty = build_context(
        season=_SEASON,
        gw=1,
        forecast_score_agg=pl.DataFrame(),
        line_comparison=pl.DataFrame(),
        biggest_misses=pl.DataFrame(),
        register_path=tmp_path / "missing.yaml",
        now=_NOW,
    )
    assert not empty.scores
    only_hist = pl.DataFrame([_agg_row(_SEASON, None, "all", "pit_hist", 0.1)])
    assert not _full(tmp_path, forecast_score_agg=only_hist).scores
    no_cal = pl.DataFrame([_agg_row(_SEASON, None, "all", "mean_rps", 0.1)])
    assert not _full(tmp_path, forecast_score_agg=no_cal).calibration


def test_size_bound_respected(tmp_path: Path) -> None:
    ctx = _full(tmp_path)
    assert ctx.pipeline is not None
    assert ctx.pipeline.n_patchable_paths >= len(ctx.pipeline.patchable_paths)
    assert len(ctx.model_dump_json().encode()) <= MAX_CONTEXT_BYTES


def test_fit_halves_paths_then_raises(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from fplt.loop import context as mod

    full = _full(tmp_path)
    assert full.pipeline is not None
    size = len(mod._dumps(full).encode())
    monkeypatch.setattr(mod, "MAX_CONTEXT_BYTES", size - 500)
    fitted = mod._fit(full)
    assert fitted.pipeline is not None
    assert len(fitted.pipeline.patchable_paths) < len(full.pipeline.patchable_paths)
    monkeypatch.setattr(mod, "MAX_CONTEXT_BYTES", 10)
    with pytest.raises(ValueError, match="exceeds"):
        mod._fit(full)
    with pytest.raises(ValueError, match="exceeds"):
        mod._fit(_full(tmp_path, pipeline=None))


def test_long_values_are_clipped() -> None:
    from fplt.loop.context import _clip

    assert _clip(1.5) == 1.5
    assert _clip(None) is None
    assert _clip("x" * 500).endswith("…")
    assert len(_clip("x" * 500)) == 100
    assert _clip(["a"]) == '["a"]'


def test_budget_remaining_uses_ledger(tmp_path: Path) -> None:
    ledger = {
        "weeks": {
            "2026-W49": [
                {
                    "experiment_id": "e",
                    "spec": "s",
                    "minutes": 100.0,
                    "finished_at": "2026-11-30T01:00:00+00:00",
                }
            ]
        }
    }
    path = tmp_path / "budget.json"
    path.write_text(json.dumps(ledger), encoding="utf-8")
    ctx = _full(tmp_path, budget_path=path)
    assert ctx.budget is not None
    assert (ctx.budget.week, ctx.budget.remaining_minutes) == ("2026-W49", 260.0)
    assert build_context(season=_SEASON, gw=1, now=_NOW).budget is not None


def test_write_context_once(tmp_path: Path) -> None:
    ctx = _full(tmp_path)
    js, md = write_context(tmp_path, ctx)
    assert json.loads(js.read_text()) == ctx.model_dump(mode="json")
    assert md.read_text().startswith("# Idea-generation context")
    with pytest.raises(FileExistsError):
        write_context(tmp_path, ctx)


def _post_gw_run(data_dir: Path, season: str = _SEASON) -> str:
    with RunWriter(
        data_dir,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="m",
        model_id="m",
        as_of=[AsOfDeadline(season=season, gw=10, deadline_utc=_TS)],
        horizon=1,
        purpose="post_gw",
        auto_build_id=False,
        run_id="20261129T120000Z_abc123",
    ) as writer:
        writer.write_parquet("forecast_score_agg.parquet", _agg(season))
        writer.write_parquet("line_comparison.parquet", _lines(season))
        writer.write_parquet("biggest_misses.parquet", _misses(season))
        brief = LoopBrief(season=season, gw=10, gaps=[])
        writer.write_json("brief.json", brief.model_dump(mode="json"))
        return writer.run_id


def test_run_loop_context_writes_beside_brief(tmp_path: Path) -> None:
    run_id = _post_gw_run(tmp_path)
    ctx = run_loop_context(
        tmp_path,
        season=_SEASON,
        gw=10,
        config=LoopConfig(),
        pipeline=_pipeline(),
        register_path=_register(tmp_path),
        now=_NOW,
    )
    root = run_dir(tmp_path, run_id)
    assert ctx.run_id == run_id
    assert ctx.brief is not None
    assert (root / "context.json").is_file()
    assert (root / "context.md").is_file()
    with pytest.raises(FileExistsError):
        run_loop_context(tmp_path, season=_SEASON, gw=10, pipeline=_pipeline())


def test_run_loop_context_default_pipeline_and_no_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_id = _post_gw_run(tmp_path)
    (run_dir(tmp_path, run_id) / "brief.json").unlink()
    monkeypatch.setattr(
        "fplt.automation.production.load_production_pipeline", _pipeline
    )
    ctx = run_loop_context(tmp_path, season=_SEASON, gw=10, now=_NOW)
    assert ctx.brief is None
    assert ctx.pipeline is not None


def test_run_loop_context_missing_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no post_gw"):
        run_loop_context(tmp_path, season=_SEASON, gw=1, pipeline=_pipeline())


def test_loop_context_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import _loop

    ctx = build_context(season=_SEASON, gw=10, run_id="r1", now=_NOW)
    monkeypatch.setattr("fplt.loop.context.run_loop_context", lambda *a, **k: ctx)
    ns = SimpleNamespace(
        loop_command="context", season=_SEASON, gw=10, data_dir=tmp_path, config=None
    )
    _loop(ns)
    out = capsys.readouterr().out
    assert "context.json" in out
    assert "run=r1" in out

    def boom(*a: object, **k: object) -> LoopContext:
        raise FileNotFoundError("no post_gw analysis run")

    monkeypatch.setattr("fplt.loop.context.run_loop_context", boom)
    with pytest.raises(SystemExit) as exc:
        _loop(ns)
    assert exc.value.code == 1
    assert "no post_gw" in capsys.readouterr().err


def test_run_loop_context_skips_corrupt_manifest_and_accepts_manifests(
    tmp_path: Path,
) -> None:
    from fplt.schemas.manifests import RunManifest

    run_id = _post_gw_run(tmp_path)
    broken = tmp_path / "runs" / "run=20260101T000000Z_bad000"
    broken.mkdir()
    (broken / "_SUCCESS").write_text("", encoding="utf-8")
    (broken / "manifest.json").write_text("{not json", encoding="utf-8")
    manifest = RunManifest.model_validate_json(
        (run_dir(tmp_path, run_id) / "manifest.json").read_text(encoding="utf-8")
    )
    ctx = run_loop_context(
        tmp_path,
        season=_SEASON,
        gw=10,
        pipeline=_pipeline(),
        now=_NOW,
        manifests=[manifest],
    )
    assert ctx.run_id == run_id
    (run_dir(tmp_path, run_id) / "context.json").unlink()
    (run_dir(tmp_path, run_id) / "context.md").unlink()
    again = run_loop_context(tmp_path, season=_SEASON, gw=10, pipeline=_pipeline())
    assert again.run_id == run_id


def _open_writer(data_dir: Path, run_id: str) -> RunWriter:
    return RunWriter(
        data_dir,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="m",
        model_id="m",
        as_of=[AsOfDeadline(season=_SEASON, gw=10, deadline_utc=_TS)],
        horizon=1,
        purpose="post_gw",
        auto_build_id=False,
        run_id=run_id,
    )


def test_write_post_gw_context_matches_cli_pack(tmp_path: Path) -> None:
    """B4: post-GW writes the same pack ``fplt loop context`` would."""
    register = _register(tmp_path)
    brief = LoopBrief(season=_SEASON, gw=10, gaps=[])
    with _open_writer(tmp_path, "20261129T120000Z_ctx001") as writer:
        ctx = write_post_gw_context(
            writer,
            tmp_path,
            season=_SEASON,
            gw=10,
            pipeline=_pipeline(),
            forecast_score_agg=_agg(),
            line_comparison=_lines(),
            biggest_misses=_misses(),
            brief=brief,
            config=LoopConfig(),
            register_path=register,
            now=_NOW,
        )
        run_id = writer.run_id
    assert ctx is not None
    assert ctx.run_id == run_id
    root = run_dir(tmp_path, run_id)
    expected = build_context(
        season=_SEASON,
        gw=10,
        config=LoopConfig(),
        run_id=run_id,
        pipeline=_pipeline(),
        forecast_score_agg=_agg(),
        line_comparison=_lines(),
        biggest_misses=_misses(),
        brief=brief,
        register_path=register,
        budget_path=tmp_path / "status" / "experiments" / "budget.json",
        now=_NOW,
    )
    assert json.loads((root / "context.json").read_text()) == expected.model_dump(
        mode="json"
    )
    assert (root / "context.md").read_text() == format_context_md(expected)
    assert (root / "_SUCCESS").is_file()


def test_write_post_gw_context_failure_is_non_fatal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A write failure logs a WARNING; the post-GW run still succeeds."""
    with _open_writer(tmp_path, "20261129T120000Z_ctx002") as writer:
        writer.write_text("context.json", "{}")  # the pack's write now collides
        ctx = write_post_gw_context(
            writer,
            tmp_path,
            season=_SEASON,
            gw=10,
            pipeline=_pipeline(),
            forecast_score_agg=None,
            line_comparison=None,
            biggest_misses=None,
            brief=None,
            config=LoopConfig(),
            now=_NOW,
        )
        run_id = writer.run_id
    assert ctx is None
    assert "context pack skipped" in caplog.text
    assert (run_dir(tmp_path, run_id) / "_SUCCESS").is_file()
