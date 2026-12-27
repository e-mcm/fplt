"""Weekly loop brief: ranking, evidence+CI, STD-only, empty, deterministic (#441)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.loop.brief import build_brief, format_brief_md, run_loop_brief, write_brief
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.schemas.loop_brief import LoopBrief
from fplt.schemas.manifests import AsOfDeadline
from fplt.store.runs import RunWriter, run_dir

_SEASON = "2024-25"
_TS = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)


def _cfg(**overrides: object) -> LoopConfig:
    base = {
        "top_n": 8,
        "max_proposals": 3,
        "budget_gha_minutes_per_week": 360,
        "auto_run": False,
        "promotion_min_weeks": 6,
        "max_holdout_touches": 10,
        "signal_q_max": 0.1,
        "oracle_share_metric": "mse_mean",
    }
    base.update(overrides)
    return LoopConfig.model_validate(base)


def _attribution_rows() -> pl.DataFrame:
    """STD oracle-gain rows: minutes dominates scoreline."""
    rows = []
    for component, gain, ci_lo, ci_hi in (
        ("minutes", 4.0, 3.0, 5.0),
        ("scoreline", 1.0, 0.5, 1.5),
        ("involvement", 0.5, 0.1, 0.9),
        ("other", 0.5, 0.2, 0.8),
    ):
        rows.append(
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "position": "MID",
                "price_band": "mid",
                "component": component,
                "metric": "mse_mean",
                "gain": gain,
                "ci_lo": ci_lo,
                "ci_hi": ci_hi,
                "n": 40,
                "schema_version": 1,
            }
        )
    # Per-GW noise must not enter the brief (season-to-date only).
    rows.append(
        {
            "model_id": "m",
            "season": _SEASON,
            "gw": 3,
            "position": "MID",
            "price_band": "mid",
            "component": "minutes",
            "metric": "mse_mean",
            "gain": 99.0,
            "ci_lo": 90.0,
            "ci_hi": 110.0,
            "n": 10,
            "schema_version": 1,
        }
    )
    return pl.DataFrame(rows)


def _signal_rows() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "covariate": "rest_days",
                "component": "minutes",
                "source": "declared",
                "effect_size": 0.4,
                "se": 0.05,
                "ci_low": 0.3,
                "ci_high": 0.5,
                "p_value": 0.001,
                "q_value": 0.05,
                "n": 100,
                "rank": 1,
                "rejected": True,
                "binned_delta": 0.2,
                "binned_ci_low": 0.1,
                "binned_ci_high": 0.3,
            },
            {
                "covariate": "noise_cov",
                "component": "minutes",
                "source": "declared",
                "effect_size": 0.9,
                "se": 0.1,
                "ci_low": 0.7,
                "ci_high": 1.1,
                "p_value": 0.2,
                "q_value": 0.4,
                "n": 100,
                "rank": 2,
                "rejected": False,
                "binned_delta": None,
                "binned_ci_low": None,
                "binned_ci_high": None,
            },
        ]
    )


def _forecast_agg_rows() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "slice": "all",
                "metric": "pit_coverage_90",
                "value": 0.7,
                "ci_lo": 0.65,
                "ci_hi": 0.75,
                "n": 200,
                "schema_version": 1,
            },
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "slice": "all",
                "metric": "pit_coverage_50",
                "value": 0.51,
                "ci_lo": 0.45,
                "ci_hi": 0.55,
                "n": 200,
                "schema_version": 1,
            },
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "slice": "line=primary",
                "metric": "selection_bias",
                "value": 0.8,
                "ci_lo": 0.5,
                "ci_hi": 1.1,
                "n": 50,
                "schema_version": 1,
            },
            # Per-GW row must be ignored.
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": 5,
                "slice": "all",
                "metric": "pit_coverage_90",
                "value": 0.1,
                "ci_lo": 0.0,
                "ci_hi": 0.2,
                "n": 20,
                "schema_version": 1,
            },
        ]
    )


def _misses_rows() -> pl.DataFrame:
    rows = []
    for i, err in enumerate((8.0, 7.0, 9.0, 6.5)):
        rows.append(
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": 10,
                "player_key": 1000 + i,
                "fixture_id": 2000 + i,
                "xpts": 6.0,
                "actual_pts": 0,
                "abs_error": err,
                "signed_error": -err,
                "reason": "benched",
                "predictable_at_T90": True,
                "rank": i + 1,
            }
        )
    rows.append(
        {
            "model_id": "m",
            "season": _SEASON,
            "gw": 10,
            "player_key": 9999,
            "fixture_id": 2999,
            "xpts": 1.0,
            "actual_pts": 15,
            "abs_error": 14.0,
            "signed_error": 14.0,
            "reason": "other",
            "predictable_at_T90": False,
            "rank": 5,
        }
    )
    return pl.DataFrame(rows)


def _line_cmp_rows() -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "line": "ep_next_h3",
                "model_id": "ep",
                "season": _SEASON,
                "gw": 10,
                "gw_kind": "normal",
                "chip_adjusted": False,
                "chip": None,
                "wildcard_active": False,
                "realised_points": 50,
                "primary_points": 40,
                "weekly_diff": 10,
                "cumulative_diff": 25,
                "ci_lo": 5.0,
                "ci_hi": 40.0,
                "n_gw": 10,
            },
            {
                "line": "v4_h5",
                "model_id": "m",
                "season": _SEASON,
                "gw": 10,
                "gw_kind": "normal",
                "chip_adjusted": False,
                "chip": None,
                "wildcard_active": False,
                "realised_points": 41,
                "primary_points": 40,
                "weekly_diff": 1,
                "cumulative_diff": 2,
                "ci_lo": -3.0,
                "ci_hi": 7.0,
                "n_gw": 10,
            },
        ]
    )


def test_load_loop_config_defaults() -> None:
    cfg = load_loop_config()
    assert cfg.top_n == 8
    assert cfg.max_proposals == 3
    assert cfg.auto_run is False
    assert cfg.promotion_min_weeks == 6
    assert cfg.max_holdout_touches == 10
    assert cfg.budget_gha_minutes_per_week == 360
    assert cfg.stage1_n_sims == 2000
    assert cfg.stage1_min_gws == 8


def test_empty_inputs_give_empty_brief() -> None:
    brief = build_brief(season=_SEASON, gw=10, config=_cfg())
    assert brief.gaps == []
    assert "No gaps" in format_brief_md(brief)


def test_ranking_by_approx_ev_then_ci_width() -> None:
    """Higher share×effect ranks first; equal EV prefers narrower CI."""
    attribution = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "position": "MID",
                "price_band": "mid",
                "component": "minutes",
                "metric": "mse_mean",
                "gain": 2.0,
                "ci_lo": 1.0,
                "ci_hi": 3.0,  # width 2
                "n": 20,
                "schema_version": 1,
            },
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "position": "DEF",
                "price_band": "budget",
                "component": "minutes",
                "metric": "mse_mean",
                "gain": 2.0,
                "ci_lo": 1.5,
                "ci_hi": 2.5,  # width 1 — same EV, narrower CI
                "n": 20,
                "schema_version": 1,
            },
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "position": "FWD",
                "price_band": "premium",
                "component": "scoreline",
                "metric": "mse_mean",
                "gain": 0.5,
                "ci_lo": 0.0,
                "ci_hi": 1.0,
                "n": 20,
                "schema_version": 1,
            },
        ]
    )
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(top_n=3),
        error_attribution=attribution,
    )
    assert [g.gap_id for g in brief.gaps] == [
        "minutes.component_share.DEF.budget",
        "minutes.component_share.MID.mid",
        "scoreline.component_share.FWD.premium",
    ]
    assert brief.gaps[0].approx_ev == pytest.approx(brief.gaps[1].approx_ev)
    assert brief.gaps[0].ci_width < brief.gaps[1].ci_width
    assert brief.gaps[0].approx_ev > brief.gaps[2].approx_ev


def test_every_gap_has_evidence_and_ci() -> None:
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(),
        error_attribution=_attribution_rows(),
        signal_screen=_signal_rows(),
        forecast_score_agg=_forecast_agg_rows(),
        biggest_misses=_misses_rows(),
        line_comparison=_line_cmp_rows(),
    )
    assert brief.gaps
    kinds = {g.kind for g in brief.gaps}
    assert "component_share" in kinds
    assert "signal" in kinds
    assert "calibration" in kinds
    assert "selection_bias" in kinds
    assert "predictable_misses" in kinds
    assert "line_gap" in kinds
    for gap in brief.gaps:
        assert gap.season_to_date is True
        assert gap.evidence.ci_lo <= gap.evidence.ci_hi
        assert gap.evidence.n >= 0
        assert gap.evidence.table
        assert gap.ci_width == pytest.approx(
            abs(gap.evidence.ci_hi - gap.evidence.ci_lo)
        )


def test_season_to_date_only_ignores_per_gw_rows() -> None:
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(),
        error_attribution=_attribution_rows(),
        forecast_score_agg=_forecast_agg_rows(),
    )
    assert all("gw=3" not in g.gap_id for g in brief.gaps)
    cal = [g for g in brief.gaps if g.kind == "calibration"]
    assert len(cal) == 1
    assert cal[0].evidence.statistic == pytest.approx(0.7)
    # pit_coverage_50 CI contains 0.5 → not a failure.
    assert all("pit_coverage_50" not in g.gap_id for g in brief.gaps)
    # q>0.1 signal excluded.
    assert all("noise_cov" not in g.gap_id for g in brief.gaps)


def test_deterministic_output() -> None:
    kwargs = {
        "season": _SEASON,
        "gw": 10,
        "config": _cfg(),
        "error_attribution": _attribution_rows(),
        "signal_screen": _signal_rows(),
        "forecast_score_agg": _forecast_agg_rows(),
        "biggest_misses": _misses_rows(),
        "line_comparison": _line_cmp_rows(),
    }
    a = build_brief(**kwargs)
    b = build_brief(**kwargs)
    assert a.model_dump() == b.model_dump()
    assert format_brief_md(a) == format_brief_md(b)


def test_write_brief_once(tmp_path: Path) -> None:
    brief = build_brief(season=_SEASON, gw=1, config=_cfg())
    write_brief(tmp_path, brief)
    assert (tmp_path / "brief.json").is_file()
    assert (tmp_path / "brief.md").is_file()
    loaded = LoopBrief.model_validate_json(
        (tmp_path / "brief.json").read_text(encoding="utf-8")
    )
    assert loaded.season == _SEASON
    with pytest.raises(FileExistsError):
        write_brief(tmp_path, brief)


def test_run_loop_brief_from_post_gw_run(tmp_path: Path) -> None:
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="rolling_mean_v1",
        model_id="rolling_mean_v1",
        as_of=[AsOfDeadline(season=_SEASON, gw=10, deadline_utc=_TS)],
        horizon=1,
        purpose="post_gw",
        tags={"gw": f"{_SEASON}-10", "purpose": "post_gw"},
        auto_build_id=False,
        run_id="20240901T120000Z_abc123",
    ) as writer:
        writer.write_parquet("forecast_score_agg.parquet", _forecast_agg_rows())
        writer.write_parquet("biggest_misses.parquet", _misses_rows())
        writer.write_parquet("line_comparison.parquet", _line_cmp_rows())
        writer.write_parquet("error_attribution.parquet", _attribution_rows())
        writer.write_parquet("signal_screen.parquet", _signal_rows())
        run_id = writer.run_id
    # Scan manifests from disk (CLI path).
    brief = run_loop_brief(
        tmp_path,
        season=_SEASON,
        gw=10,
        config=_cfg(),
    )
    assert brief.run_id == run_id
    assert brief.gaps
    root = run_dir(tmp_path, run_id)
    assert (root / "brief.json").is_file()
    assert (root / "brief.md").is_file()


def test_run_loop_brief_missing_run(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="no post_gw"):
        run_loop_brief(tmp_path, season=_SEASON, gw=1, config=_cfg())


def test_prior_attempts_attached() -> None:
    attribution = _attribution_rows().filter(pl.col("gw").is_null()).head(1)
    gap_id = "minutes.component_share.MID.mid"
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(),
        error_attribution=attribution,
        prior_attempts={gap_id: ["idea_a", "idea_b"]},
    )
    assert brief.gaps
    assert brief.gaps[0].prior_attempts == ["idea_a", "idea_b"]


def test_config_rejects_bad_metric_and_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="oracle_share_metric"):
        _cfg(oracle_share_metric="not_a_metric")
    with pytest.raises(FileNotFoundError):
        load_loop_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- not a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_loop_config(bad)


def test_gap_evidence_rejects_inverted_ci() -> None:
    from fplt.schemas.loop_brief import GapEvidence

    with pytest.raises(ValueError, match="ci_lo"):
        GapEvidence(
            statistic=1.0,
            ci_lo=2.0,
            ci_hi=1.0,
            n=1,
            table="t",
        )


def test_zero_gain_attribution_falls_back_to_equal_shares() -> None:
    rows = (
        _attribution_rows()
        .filter(pl.col("gw").is_null())
        .with_columns(pl.lit(0.0).alias("gain"))
    )
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(),
        error_attribution=rows,
        signal_screen=_signal_rows(),
    )
    # A zero gain is no gap itself; the fallback shows on the signal's weight.
    assert {g.kind for g in brief.gaps} == {"signal"}
    assert all(g.oracle_share == pytest.approx(0.25) for g in brief.gaps)


def test_skips_null_ci_and_unknown_signal_component() -> None:
    attribution = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "position": "MID",
                "price_band": "mid",
                "component": "minutes",
                "metric": "mse_mean",
                "gain": 1.0,
                "ci_lo": None,
                "ci_hi": None,
                "n": 10,
                "schema_version": 1,
            }
        ]
    )
    screen = pl.DataFrame(
        [
            {
                "covariate": "weird",
                "component": "planner_like",
                "source": "declared",
                "effect_size": 0.3,
                "se": 0.05,
                "ci_low": 0.2,
                "ci_high": 0.4,
                "p_value": 0.01,
                "q_value": 0.05,
                "n": 50,
                "rank": 1,
                "rejected": True,
                "binned_delta": None,
                "binned_ci_low": None,
                "binned_ci_high": None,
            }
        ]
    )
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(),
        error_attribution=attribution,
        signal_screen=screen,
    )
    assert all(g.kind != "component_share" for g in brief.gaps)
    assert any(g.gap_id == "minutes.signal.weird" for g in brief.gaps)


def test_selection_bias_ci_containing_zero_skipped() -> None:
    agg = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": None,
                "slice": "line=primary",
                "metric": "selection_bias",
                "value": 0.1,
                "ci_lo": -0.2,
                "ci_hi": 0.3,
                "n": 20,
                "schema_version": 1,
            }
        ]
    )
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), forecast_score_agg=agg)
    assert brief.gaps == []


def test_miss_cluster_requires_two_rows() -> None:
    misses = _misses_rows().filter(pl.col("predictable_at_T90")).head(1)
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), biggest_misses=misses)
    assert brief.gaps == []


def test_scan_empty_runs_dir(tmp_path: Path) -> None:
    from fplt.loop.brief import _scan_post_gw_manifests

    assert _scan_post_gw_manifests(tmp_path) == []
    (tmp_path / "runs").mkdir()
    assert _scan_post_gw_manifests(tmp_path) == []
    # Non-dir / missing _SUCCESS are skipped.
    (tmp_path / "runs" / "run=not_a_dir").write_text("x", encoding="utf-8")
    bare = tmp_path / "runs" / "run=no_success"
    bare.mkdir()
    assert _scan_post_gw_manifests(tmp_path) == []


def test_write_brief_via_run_writer(tmp_path: Path) -> None:
    brief = build_brief(season=_SEASON, gw=2, config=_cfg())
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="rolling_mean_v1",
        model_id="rolling_mean_v1",
        as_of=[AsOfDeadline(season=_SEASON, gw=2, deadline_utc=_TS)],
        horizon=1,
        purpose="post_gw",
        auto_build_id=False,
        run_id="20240901T120000Z_def456",
    ) as writer:
        write_brief(writer.path, brief, writer=writer)
    root = run_dir(tmp_path, "20240901T120000Z_def456")
    assert (root / "brief.json").is_file()
    assert (root / "brief.md").is_file()


def test_run_loop_brief_with_explicit_manifests(tmp_path: Path) -> None:
    from fplt.schemas.manifests import RunManifest

    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="s" * 64,
        spec_label="rolling_mean_v1",
        model_id="rolling_mean_v1",
        as_of=[AsOfDeadline(season=_SEASON, gw=11, deadline_utc=_TS)],
        horizon=1,
        purpose="post_gw",
        auto_build_id=False,
        run_id="20240901T120000Z_ghi789",
    ) as writer:
        writer.write_parquet("forecast_score_agg.parquet", _forecast_agg_rows())
        run_id = writer.run_id
    manifest = RunManifest.model_validate_json(
        (run_dir(tmp_path, run_id) / "manifest.json").read_text(encoding="utf-8")
    )
    brief = run_loop_brief(
        tmp_path,
        season=_SEASON,
        gw=11,
        config=_cfg(),
        manifests=[manifest],
    )
    assert brief.run_id == run_id


def test_oracle_share_metric_mismatch_uses_equal() -> None:
    rows = (
        _attribution_rows()
        .filter(pl.col("metric") == "mse_mean")
        .with_columns(pl.lit("rps").alias("metric"))
    )
    brief = build_brief(
        season=_SEASON,
        gw=10,
        config=_cfg(oracle_share_metric="mse_mean"),
        error_attribution=rows,
        signal_screen=_signal_rows(),
    )
    # Shares fall back to equal; signal still ranks.
    assert any(g.kind == "signal" for g in brief.gaps)


def test_make_gap_rejects_nonfinite_via_nan_ci() -> None:
    from fplt.loop.brief import _make_gap

    assert (
        _make_gap(
            gap_id="x",
            kind="signal",
            component="minutes",
            statistic=1.0,
            ci_lo=float("nan"),
            ci_hi=1.0,
            n=1,
            table="t",
            row_keys={},
            oracle_share=1.0,
            effect_size=1.0,
        )
        is None
    )
    assert (
        _make_gap(
            gap_id="x",
            kind="signal",
            component="minutes",
            statistic=1.0,
            ci_lo=0.0,
            ci_hi=1.0,
            n=1,
            table="t",
            row_keys={},
            oracle_share=1.0,
            effect_size=-1.0,
        )
        is None
    )


def test_share_for_unknown_component() -> None:
    from fplt.loop.brief import _share_for

    assert _share_for({"minutes": 0.5}, "planner") == 1.0


def test_empty_predictable_misses() -> None:
    misses = _misses_rows().with_columns(pl.lit(False).alias("predictable_at_T90"))
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), biggest_misses=misses)
    assert all(g.kind != "predictable_misses" for g in brief.gaps)


def test_line_gap_without_ci_skipped() -> None:
    cmp = _line_cmp_rows().with_columns(
        pl.lit(None).cast(pl.Float64).alias("ci_lo"),
        pl.lit(None).cast(pl.Float64).alias("ci_hi"),
    )
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), line_comparison=cmp)
    assert brief.gaps == []


def test_scan_skips_corrupt_manifest(tmp_path: Path) -> None:
    from fplt.loop.brief import _scan_post_gw_manifests

    bad = tmp_path / "runs" / "run=corrupt01"
    bad.mkdir(parents=True)
    (bad / "_SUCCESS").write_text("", encoding="utf-8")
    (bad / "manifest.json").write_text("{not-json", encoding="utf-8")
    assert _scan_post_gw_manifests(tmp_path) == []


def test_loop_cli_without_subcommand_exits() -> None:
    from types import SimpleNamespace

    from fplt.cli import _loop

    with pytest.raises(SystemExit) as excinfo:
        _loop(SimpleNamespace(loop_command=None))
    assert excinfo.value.code == 2


def test_loop_brief_cli_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from fplt.cli import _loop
    from fplt.schemas.loop_brief import LoopBrief

    written = LoopBrief(season=_SEASON, gw=10, run_id="r1", gaps=[])

    def fake_run(
        data_dir: Path,
        *,
        season: str,
        gw: int,
        config: object | None = None,
        manifests: object | None = None,
    ) -> LoopBrief:
        assert data_dir == tmp_path
        assert season == _SEASON
        assert gw == 10
        return written

    monkeypatch.setattr("fplt.loop.brief.run_loop_brief", fake_run)
    _loop(
        SimpleNamespace(
            loop_command="brief",
            season=_SEASON,
            gw=10,
            data_dir=tmp_path,
            config=None,
        )
    )
    out = capsys.readouterr().out
    assert "brief.json" in out
    assert "run=r1" in out


def test_loop_brief_cli_missing_run_exits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from fplt.cli import _loop_brief

    monkeypatch.setattr(
        "fplt.loop.brief.run_loop_brief",
        lambda *_a, **_k: (_ for _ in ()).throw(FileNotFoundError("no post_gw")),
    )
    with pytest.raises(SystemExit) as excinfo:
        _loop_brief(
            SimpleNamespace(
                season=_SEASON,
                gw=1,
                data_dir=tmp_path,
                config=None,
            )
        )
    assert excinfo.value.code == 1
    assert "no post_gw" in capsys.readouterr().err


def test_loop_brief_cli_uses_settings_data_dir(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from types import SimpleNamespace

    from fplt.cli import _loop_brief
    from fplt.schemas.loop_brief import LoopBrief
    from fplt.settings import Settings

    monkeypatch.setattr(
        "fplt.cli.get_settings",
        lambda: Settings(data_dir=tmp_path),
    )
    monkeypatch.setattr(
        "fplt.loop.brief.run_loop_brief",
        lambda data_dir, **_k: LoopBrief(season=_SEASON, gw=3, run_id=None, gaps=[]),
    )
    _loop_brief(SimpleNamespace(season=_SEASON, gw=3, data_dir=None, config=None))
    assert "GW3" in capsys.readouterr().out


def test_main_dispatches_loop_brief(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.schemas.loop_brief import LoopBrief

    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(
        "fplt.loop.brief.run_loop_brief",
        lambda *_a, **_k: LoopBrief(season=_SEASON, gw=7, run_id="x", gaps=[]),
    )
    main(
        ["loop", "brief", "--season", _SEASON, "--gw", "7", "--data-dir", str(tmp_path)]
    )
    assert "GW7" in capsys.readouterr().out


def test_minutes_undercall_misses_route_to_minutes() -> None:
    misses = _misses_rows().with_columns(
        pl.when(pl.col("reason") == "benched")
        .then(pl.lit("minutes_undercall"))
        .otherwise(pl.col("reason"))
        .alias("reason")
    )
    brief = build_brief(season=_SEASON, gw=10, config=_cfg(), biggest_misses=misses)
    ids = {g.gap_id for g in brief.gaps if g.kind == "predictable_misses"}
    assert ids == {"minutes.predictable_misses.minutes_undercall"}
