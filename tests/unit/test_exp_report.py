"""Phone summary renderer (``fplt.loop.exp_report``) on synthetic artifacts."""
# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.backtest.decision_engine import DecisionSpec, GateSpec, PrimaryMetric
from fplt.loop import exp_report
from fplt.loop.exp_report import (
    build_report,
    render_html,
    render_report,
    render_text,
    safe_render_report,
)
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentManifest,
    ExperimentVerdict,
    ExperimentWindow,
)
from fplt.store.experiments import (
    experiment_dir,
    write_experiment_manifest,
    write_experiment_results,
)

_TS = datetime(2026, 12, 1, 3, 0, tzinfo=UTC)
_EXP = "exp_1"


def _setup(data: Path, arms: list[str], gates: dict[str, Any] | None = None) -> None:
    manifest = ExperimentManifest(
        experiment_id=_EXP,
        flavour="comparison",
        question="Does a longer half-life help?",
        arms=[
            ExperimentArm(
                arm=a,
                role="control" if a == "control" else "treatment",
                spec_hash="a" * 64,
                spec_label=a,
            )
            for a in arms
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=2)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
        stage1_n_sims=2000,
        production_n_sims=10000,
        gates=gates or {},
    )
    write_experiment_manifest(data, manifest)


def _metrics(values: dict[str, dict[str, float]]) -> pl.DataFrame:
    rows = [
        {
            "arm": arm,
            "window": "w",
            "metric": key.split("/")[1],
            "value": value,
            "se": None,
            "n": 10,
            "stage": key.split("/")[0],
            "schema_version": 1,
        }
        for arm, kv in values.items()
        for key, value in kv.items()
    ]
    return pl.DataFrame(
        rows,
        schema={
            "arm": pl.Utf8,
            "window": pl.Utf8,
            "metric": pl.Utf8,
            "value": pl.Float64,
            "se": pl.Float64,
            "n": pl.Int64,
            "stage": pl.Utf8,
            "schema_version": pl.Int64,
        },
    )


def _screen(rows: list[dict[str, Any]]) -> pl.DataFrame:
    base: dict[str, Any] = {
        "stage1_effect": None,
        "stage1_p": None,
        "stage1_q": None,
        "stage1_pass": False,
        "stage2_selected": False,
        "stage2_effect": None,
        "stage2_p": None,
        "schema_version": 1,
    }
    return pl.DataFrame(
        [{**base, **r} for r in rows],
        schema={
            "arm": pl.Utf8,
            "stop_stage": pl.Utf8,
            "stop_reason": pl.Utf8,
            "stage1_effect": pl.Float64,
            "stage1_p": pl.Float64,
            "stage1_q": pl.Float64,
            "stage1_pass": pl.Boolean,
            "stage2_selected": pl.Boolean,
            "stage2_effect": pl.Float64,
            "stage2_p": pl.Float64,
            "schema_version": pl.Int64,
        },
    )


_CTRL: dict[str, Any] = {
    "arm": "control",
    "stop_stage": "control",
    "stop_reason": "control",
}


def _fail(
    arm: str, effect: float | None, p: float | None, q: float | None
) -> dict[str, Any]:
    return {
        "arm": arm,
        "stop_stage": "stage1",
        "stop_reason": "stage1_fail",
        "stage1_effect": effect,
        "stage1_p": p,
        "stage1_q": q,
    }


def _verdict(data: Path, overall: str, **kw: Any) -> None:
    v = ExperimentVerdict(overall=overall, computed_at=_TS, **kw)
    (experiment_dir(data, _EXP) / "results" / "verdict.json").write_text(
        v.model_dump_json(), encoding="utf-8"
    )


def _no_p_experiment(data: Path) -> None:
    _setup(data, ["control", "hl_30", "hl_45"])
    write_experiment_results(
        data,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {"components/rps": 0.2200, "components/logloss": 1.0},
                "hl_30": {"components/rps": 0.2210, "components/logloss": 1.001},
                "hl_45": {"components/rps": 0.2195, "components/logloss": 0.999},
            }
        ),
        screen=_screen(
            [
                _CTRL,
                _fail("hl_30", -0.001, None, None),
                _fail("hl_45", 0.0005, None, None),
            ]
        ),
    )
    _verdict(
        data,
        "revert",
        stopped_at="stage1",
        reason="no stage-1 survivors",
        gates=[{"stage": "stage1", "status": "fail", "reason": "no survivors"}],
    )
    logs = experiment_dir(data, _EXP) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "timing.json").write_text(json.dumps({"total_s": 612.0}))


def test_stage1_revert_text_has_arm_table_and_hint(tmp_path: Path) -> None:
    _no_p_experiment(tmp_path)
    report = build_report(
        tmp_path, _EXP, spec="configs/x/dc-half-life.yaml", minutes=14
    )
    text = render_text(report)
    assert text.startswith("REVERT dc-half-life\nexp_1\n")
    assert "stopped: stage1; reason: no stage-1 survivors" in text
    assert "stage-1 metric components/rps" in text
    assert "+0.0010" in text  # hl_30 delta vs control
    assert "-0.0005" in text  # hl_45 delta
    assert "S1: no p-value" in text
    assert "components/logloss d:" in text
    assert "10.2 min compute, 14 min job, n_sims 2000/10000" in text
    assert "no p-values" in text  # structural hint
    assert "Best raw effect: hl_45 +0.0005" in text
    assert len(text.encode()) <= exp_report.TEXT_MAX_BYTES
    assert report.missing == ()


def _proposal_setup(
    data: Path,
    arms: list[str],
    *,
    gates: list[GateSpec] | None = None,
) -> None:
    """Write a proposal-flavour manifest with an optional frozen DecisionSpec."""
    decision = DecisionSpec(
        type="superiority",
        primary=PrimaryMetric(
            stage="component:score", metric="scoreline_logloss", window="primary"
        ),
        gates=gates or [],
    )
    manifest = ExperimentManifest(
        experiment_id=_EXP,
        flavour="proposal",
        question="Does a longer half-life help on scoreline logloss?",
        proposal_spec="score-protocol-dc-halflife-long",
        proposal_hash="b" * 64,
        arms=[
            ExperimentArm(
                arm=a,
                role="control" if a == "control" else "treatment",
                spec_hash="a" * 64,
                spec_label=a,
            )
            for a in arms
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2021-22"], from_gw=1, to_gw=38)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
        stage1_n_sims=40,
        production_n_sims=10000,
        gates={"decision": decision.model_dump(mode="json")},
    )
    write_experiment_manifest(data, manifest)


def test_declared_scoreline_logloss_is_the_stage1_metric(tmp_path: Path) -> None:
    """Score proposals with a stage-1 gate show that metric, not rps (#605)."""
    _proposal_setup(
        tmp_path,
        ["control", "xi_long"],
        gates=[GateSpec(stage="component:score", metric="scoreline_logloss")],
    )
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {
                    "components/rps": 0.2200,
                    "components/scoreline_logloss": 2.1000,
                },
                "xi_long": {
                    "components/rps": 0.2100,
                    "components/scoreline_logloss": 2.0500,
                },
            }
        ),
        screen=_screen([_CTRL, _fail("xi_long", 0.05, None, None)]),
    )
    _verdict(tmp_path, "revert", stopped_at="stage1", reason="no stage-1 survivors")
    report = build_report(tmp_path, _EXP, spec="score-protocol-dc-halflife-long")
    assert report.primary == "components/scoreline_logloss"
    text = render_text(report)
    assert "stage-1 metric components/scoreline_logloss" in text
    assert "components/rps d:" in text  # rps still listed as an other metric
    assert "-0.0500" in text  # scoreline_logloss delta (arm - control)
    page = render_html(report)
    assert "stage-1 metric: components/scoreline_logloss" in page


def test_proposal_without_stage1_gate_keeps_candidate_fallback(
    tmp_path: Path,
) -> None:
    """No component/prediction gate → same STAGE1_METRIC_CANDIDATES pick as before."""
    _proposal_setup(
        tmp_path,
        ["control", "xi_long"],
        gates=[GateSpec(stage="season", metric="season_points")],
    )
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {
                    "components/rps": 0.2200,
                    "components/scoreline_logloss": 2.1000,
                },
                "xi_long": {
                    "components/rps": 0.2100,
                    "components/scoreline_logloss": 2.0500,
                },
            }
        ),
        screen=_screen([_CTRL, _fail("xi_long", 0.01, None, None)]),
    )
    _verdict(tmp_path, "revert", stopped_at="stage1", reason="no stage-1 survivors")
    report = build_report(tmp_path, _EXP)
    assert report.primary == "components/rps"
    assert "stage-1 metric components/rps" in render_text(report)


def test_declared_metric_survives_missing_arm_metrics(tmp_path: Path) -> None:
    """Header still names the screened metric when arm_metrics is absent (#605)."""
    _proposal_setup(
        tmp_path,
        ["control", "xi_long"],
        gates=[GateSpec(stage="component:score", metric="scoreline_logloss")],
    )
    write_experiment_results(
        tmp_path, _EXP, screen=_screen([_CTRL, _fail("xi_long", 0.05, None, None)])
    )
    report = build_report(tmp_path, _EXP)
    assert report.primary == "components/scoreline_logloss"
    assert "arm_metrics.parquet" in report.missing
    assert "stage-1 metric components/scoreline_logloss" in render_text(report)
    # Direct branch: None frame + declared metric (diff-cover on _primary_key).
    assert exp_report._primary_key(None, ("components", "scoreline_logloss")) == (
        "components/scoreline_logloss"
    )
    assert exp_report._primary_key(None) is None


def _top_level_lever(data: Path, gates: dict[str, Any] | None) -> None:
    """A lever the minutes component cannot see, screened on player RMSE."""
    _setup(data, ["control", "treatment"], gates)
    write_experiment_results(
        data,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {"components/brier_60": 0.0968, "prediction/mse_mean": 3.94},
                "treatment": {
                    "components/brier_60": 0.0968,
                    "prediction/mse_mean": 3.91,
                },
            }
        ),
        screen=_screen([_CTRL, _fail("treatment", 0.03, 0.2, 0.2)]),
    )


def test_frozen_eval_gate_names_the_stage1_metric(tmp_path: Path) -> None:
    """Regression: ``hard_starters_lgbm_ab`` screened on mse, shown as brier_60."""
    _top_level_lever(tmp_path, {"gate": {"metric": "rmse"}})
    text = render_text(build_report(tmp_path, _EXP))
    assert "stage-1 metric prediction/mse_mean" in text
    assert "3.9100  -0.0300" in text
    assert "components/brier_60 d:" in text  # still listed as an other metric


def test_recorded_screen_metric_wins_over_every_fallback(tmp_path: Path) -> None:
    """The verdict says what stage 1 screened on; nothing is worked out again."""
    _top_level_lever(tmp_path, {"gate": {"metric": "brier_60"}})
    _verdict(tmp_path, "revert", screen_metric="prediction/mse_mean")
    assert build_report(tmp_path, _EXP).primary == "prediction/mse_mean"


@pytest.mark.parametrize("gates", [None, {"gate": {"metric": "no_such_metric"}}])
def test_no_usable_eval_gate_keeps_candidate_fallback(
    tmp_path: Path, gates: dict[str, Any] | None
) -> None:
    """An older verdict with no gate, or an unreadable one, still renders."""
    _top_level_lever(tmp_path, gates)
    assert build_report(tmp_path, _EXP).primary == "components/brier_60"


def test_unreadable_decision_gates_fall_back_to_candidates(tmp_path: Path) -> None:
    """Garbage manifest gates skip the declaration and keep the candidate pick."""
    # Comparison manifests may carry non-DecisionSpec gates; soft-fail them.
    broken = ExperimentManifest(
        experiment_id=_EXP,
        flavour="comparison",
        question="Does a longer half-life help?",
        arms=[
            ExperimentArm(
                arm=a,
                role="control" if a == "control" else "treatment",
                spec_hash="a" * 64,
                spec_label=a,
            )
            for a in ["control", "hl_30"]
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=2)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="c" * 64,
        submitted_by="test",
        host="test",
        submitted_at=_TS,
        stage1_n_sims=2000,
        production_n_sims=10000,
        gates={"not_a_decision": True},
    )
    write_experiment_manifest(tmp_path, broken)
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {"components/rps": 0.22},
                "hl_30": {"components/rps": 0.21},
            }
        ),
        screen=_screen([_CTRL, _fail("hl_30", 0.01, None, None)]),
    )
    assert exp_report._declared_screen_metric(broken) is None
    report = build_report(tmp_path, _EXP)
    assert report.primary == "components/rps"


def test_elimination_rules_with_p_values(tmp_path: Path) -> None:
    _setup(tmp_path, ["control", "a", "b", "c", "d"])
    passed: dict[str, Any] = {
        "stage1_effect": 0.2,
        "stage1_p": 0.01,
        "stage1_q": 0.02,
        "stage1_pass": True,
    }
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {x: {"components/rps": 0.2} for x in ["control", "a", "b", "c", "d"]}
        ),
        screen=_screen(
            [
                _CTRL,
                _fail("a", -0.1, 0.9, 0.9),
                _fail("b", 0.1, 0.2, 0.5),
                {
                    "arm": "c",
                    "stop_stage": "stage1",
                    "stop_reason": "stage2_cap",
                    **passed,
                },
                {
                    "arm": "d",
                    "stop_stage": "stage2",
                    "stop_reason": "stage2_complete",
                    "stage2_selected": True,
                    "stage2_effect": 1.25,
                    **passed,
                },
            ]
        ),
    )
    _verdict(tmp_path, "keep", selected_arm="d", stopped_at="holdout")
    text = render_text(build_report(tmp_path, _EXP))
    assert "S1: not better than control" in text
    assert "S1: q 0.50 > 0.1" in text
    assert "S1 ok; cut by stage-2 cap" in text
    assert "S2: selected" in text
    assert "stage2 d: +1.2500" in text
    assert "KEEP: review summary.md" in text


def test_out_text_edge_rows() -> None:
    assert exp_report._out_text(None, None, "x") == "no screen row"
    row: dict[str, Any] = {
        "stop_reason": "stage1_fail",
        "stage1_effect": 0.1,
        "stage1_p": 0.2,
        "stage1_q": None,
    }
    assert exp_report._out_text(row, None, "x") == "S1"
    row["stop_reason"] = "stage2_complete"
    assert exp_report._out_text(row, "y", "x") == "S2: not selected"
    row["stop_reason"] = "stage1_guardrail"
    assert exp_report._out_text(row, None, "x") == (
        "S1 ok; guardrail metric clearly worse"
    )
    row["stop_reason"] = "baseline"
    assert exp_report._out_text(row, None, "x") == "baseline (readout only)"


def test_missing_artifacts_still_render(tmp_path: Path) -> None:
    _setup(tmp_path, ["control", "x"])
    report = build_report(tmp_path, _EXP)
    text = render_text(report)
    assert text.startswith("NO VERDICT ")
    assert "no stage-1 metrics available" in text
    assert "missing: arm_metrics.parquet, screen.parquet, verdict.json" in text
    assert "No verdict.json" in text
    assert "no screen row" in render_html(report)


def test_unreadable_artifact_is_reported_not_raised(tmp_path: Path) -> None:
    _no_p_experiment(tmp_path)
    (experiment_dir(tmp_path, _EXP) / "results" / "screen.parquet").write_bytes(b"x")
    report = build_report(tmp_path, _EXP)
    assert "screen.parquet (unreadable)" in report.missing


def test_missing_manifest_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        build_report(tmp_path, "exp_nope")


def test_many_arms_long_labels_stay_under_cap(tmp_path: Path) -> None:
    arms = ["control", *[f"arm_with_a_very_long_name_{i:03d}" for i in range(80)]]
    _setup(tmp_path, arms)
    vals = {
        a: {
            "components/rps": 0.22 + i * 1e-4,
            "components/logloss": 1.0 + i * 1e-4,
            "components/brier_cs_home": 0.2,
            "prediction/mean_rps": 0.3,
        }
        for i, a in enumerate(arms)
    }
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(vals),
        screen=_screen([_CTRL, *[_fail(a, -0.01, None, None) for a in arms[1:]]]),
    )
    _verdict(tmp_path, "revert", stopped_at="stage1", reason="r" * 400)
    report = build_report(tmp_path, _EXP)
    text = render_text(report)
    assert len(text.encode()) <= exp_report.TEXT_MAX_BYTES
    assert "more arms" in text
    assert "arm_with_a_ve~" not in text  # shared prefix stripped, not clipped
    tiny = render_text(report, max_bytes=200)
    assert len(tiny.encode()) <= 200
    assert tiny.endswith("...")


def test_html_escapes_labels_and_is_self_contained(tmp_path: Path) -> None:
    evil = "<script>alert(1)</script>&"
    _setup(tmp_path, ["control", evil])
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {"control": {"components/rps": 0.2}, evil: {"components/rps": 0.3}}
        ),
        screen=_screen([_CTRL, _fail(evil, -0.1, 0.5, 0.5)]),
    )
    _verdict(tmp_path, "inconclusive", stopped_at="stage1", reason="x<y")
    page = render_html(build_report(tmp_path, _EXP, spec="a<b"))
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "x&lt;y" in page
    assert "a&lt;b" in page
    assert "width=device-width" in page
    assert "prefers-color-scheme:dark" in page
    assert "http://" not in page
    assert "https://" not in page
    assert "src=" not in page
    assert "INCONCLUSIVE: effect unclear" in page


def test_html_paired_and_gates_sections(tmp_path: Path) -> None:
    _no_p_experiment(tmp_path)
    paired = pl.DataFrame(
        {
            "treatment_arm": ["hl_45"],
            "control_arm": ["control"],
            "window": ["primary"],
            "metric": ["points"],
            "diff": [1.5],
            "ci_lo": [0.1],
            "ci_hi": [2.9],
            "p": [0.03],
            "method": ["hac"],
            "stage": ["stage2"],
            "schema_version": [1],
        }
    )
    write_experiment_results(tmp_path, _EXP, paired=paired)
    page = render_html(build_report(tmp_path, _EXP))
    assert "Paired (stage 2" in page
    assert "+1.5000" in page
    assert "<h2>Gates</h2>" in page
    assert "stage1 fail: no survivors" in page


def test_runtime_corrupt_timing_ignored(tmp_path: Path) -> None:
    _no_p_experiment(tmp_path)
    (experiment_dir(tmp_path, _EXP) / "logs" / "timing.json").write_text("{nope")
    assert build_report(tmp_path, _EXP).runtime_s is None


def test_hints_for_each_verdict() -> None:
    ctrl = exp_report.ArmLine("control", "c", "control", {}, None, None, None, None, "")
    arm = exp_report.ArmLine("t", "t", "treatment", {}, 0.1, 0.5, 0.5, None, "")
    arms = (ctrl, arm)
    assert "KEEP" in exp_report._hint("keep", "holdout", arms)
    assert "REVERT" in exp_report._hint("revert", "stage1", arms)
    assert "INCONCLUSIVE" in exp_report._hint("inconclusive", "stage1", arms)
    assert "incomplete" in exp_report._hint(None, None, arms)
    bare = exp_report.ArmLine("t", "t", "treatment", {}, None, None, None, None, "")
    assert "Best raw effect" not in exp_report._hint("revert", "stage1", (ctrl, bare))
    # A baseline's raw effect is never offered as the best lead.
    base = exp_report.ArmLine("b", "b", "baseline", {}, 0.9, None, None, None, "")
    hint = exp_report._hint("revert", "stage1", (ctrl, bare, base))
    assert "Best raw effect" not in hint


def test_render_report_redacts_secrets(tmp_path: Path) -> None:
    _setup(tmp_path, ["control", "s3cr3t-arm"])
    rendered = render_report(build_report(tmp_path, _EXP), secrets=["s3cr3t-arm"])
    assert "s3cr3t-arm" not in rendered.text
    assert "s3cr3t-arm" not in rendered.html


def test_safe_render_never_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert safe_render_report(tmp_path, "exp_nope") is None
    assert "render failed" in caplog.text
    _no_p_experiment(tmp_path)
    ok = safe_render_report(tmp_path, _EXP, spec="s")
    assert ok is not None
    assert "REVERT s" in ok.text

    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("x")

    monkeypatch.setattr(exp_report, "render_text", boom)
    assert safe_render_report(tmp_path, _EXP) is None


def test_unknown_metric_has_no_primary_and_no_control_has_no_delta(
    tmp_path: Path,
) -> None:
    _setup(tmp_path, ["control", "t"])
    write_experiment_results(
        tmp_path, _EXP, arm_metrics=_metrics({"t": {"other/thing": 1.0}})
    )
    report = build_report(tmp_path, _EXP)
    assert report.primary is None
    assert exp_report._delta(report, report.arms[1], "other/thing") is None


def test_render_is_deterministic(tmp_path: Path) -> None:
    _no_p_experiment(tmp_path)
    a = render_report(build_report(tmp_path, _EXP))
    b = render_report(build_report(tmp_path, _EXP))
    assert a == b


def test_short_arm_labels_strip_shared_prefix_and_stay_distinct() -> None:
    arms = [
        "dc_layered_v4_native[score.xi=0.01]",
        "dc_layered_v4_native[score.xi=0.0165]",
        "dc_layered_v4_native[score.xi=0.025]",
    ]
    assert exp_report._short_arm_labels(arms) == {
        arms[0]: "0.01",
        arms[1]: "0.0165",
        arms[2]: "0.025",
    }
    twoscale = [
        "dc_layered_v4_native[score=dc_twoscale_xt0100_xg0000]",
        "dc_layered_v4_native[score=dc_twoscale_xt0100_xg0020]",
    ]
    assert list(exp_report._short_arm_labels(twoscale).values()) == [
        "xg0000",
        "xg0020",
    ]


def test_short_arm_labels_fall_back_when_ambiguous() -> None:
    assert exp_report._short_arm_labels(["a"]) == {"a": "a"}
    assert exp_report._short_arm_labels([]) == {}
    same = ["x[k=1]", "x[k=1]"]
    assert exp_report._short_arm_labels(same) == {"x[k=1]": "x[k=1]"}
    prefixed = ["m[a=1]", "m[a=1]b"]  # one label is a prefix of the other
    shorts = exp_report._short_arm_labels(prefixed)
    assert len(set(shorts.values())) == 2
    assert all(shorts.values())


def test_text_table_rows_are_distinguishable_for_long_arm_labels(
    tmp_path: Path,
) -> None:
    """Regression: every row printed as 'dc_layered_v4~' in the phone table."""
    long = [
        "dc_layered_v4_native[score.xi=0.01]",
        "dc_layered_v4_native[score.xi=0.0165]",
    ]
    _setup(tmp_path, ["control", *long])
    write_experiment_results(
        tmp_path,
        _EXP,
        arm_metrics=_metrics(
            {
                "control": {"components/rps": 0.36},
                long[0]: {"components/rps": 0.3595},
                long[1]: {"components/rps": 0.3615},
            }
        ),
        screen=_screen(
            [
                _CTRL,
                _fail(long[0], 0.0005, None, None),
                _fail(long[1], -0.0015, None, None),
            ]
        ),
    )
    _verdict(tmp_path, "revert", stopped_at="stage1", reason="no stage-1 survivors")
    text = render_text(build_report(tmp_path, _EXP, spec="s"))
    assert "dc_layered_v4~" not in text
    assert "0.01 " in text
    assert "0.0165" in text
