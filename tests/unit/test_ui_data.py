"""Tests for the read-only ``DashboardStore`` adapter and local fallbacks."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.data.quarantine import append_quarantine
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.manifests import AsOfDeadline, OfficialPointer
from fplt.store.runs import RunWriter
from fplt.ui.data import DashboardStore

_TS = datetime(2026, 11, 26, 12, 0, 0, tzinfo=UTC)


def _plan_rows() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": ["deadbeef", "deadbeef"],
            "as_of_season": ["2025-26", "2025-26"],
            "as_of_gw": [12, 12],
            "target_gw": [12, 12],
            "step": [0, 0],
            "player_key": [101, 102],
            "position": ["MID", "FWD"],
            "team_key": [3, 7],
            "in_xi": [True, True],
            "captain": [True, False],
            "vice": [False, True],
            "bought": [True, False],
            "sold": [False, True],
            "xpts": [6.0, 5.0],
            "hit": [4.0, 4.0],
        }
    )


def test_dashboard_store_empty(tmp_path: Path) -> None:
    store = DashboardStore(tmp_path)
    assert store.runs_catalog().is_empty()
    assert store.official_lines().is_empty()
    assert store.latest_plan_summary().is_empty()
    assert store.quarantine_summary().is_empty()
    assert store.status_payload() is None


def test_dashboard_store_reads_runs_plan_official_quarantine_status(
    tmp_path: Path,
) -> None:
    deadline = AsOfDeadline(season="2025-26", gw=12, deadline_utc=_TS)
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="plan",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[deadline],
        horizon=3,
        plan_horizon=3,
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=_TS,
        run_id="r_20261126T120000Z_plan01",
    ) as writer:
        writer.write_parquet("plans/plan.parquet", _plan_rows())

    pointer = OfficialPointer(
        predict_run_id="r_pred",
        plan_run_id="r_20261126T120000Z_plan01",
        role="primary",
        squad_mode="real",
        written_at=_TS,
    )
    official = (
        tmp_path
        / "official"
        / "season=2025-26"
        / "gw=12"
        / "checkpoint=T-90m"
        / "line=v4_h3.json"
    )
    official.parent.mkdir(parents=True)
    official.write_text(pointer.model_dump_json(), encoding="utf-8")

    append_quarantine(
        tmp_path,
        pl.DataFrame(
            {
                "season": ["2025-26"],
                "source": ["fpl_api"],
                "capture_path": ["fpl_api/season=2025-26/captured_at=x"],
                "captured_at": [_TS],
                "gate": ["null_share"],
                "detail": ["fixture"],
                "previous_capture_path": [None],
                "available_at": [_TS],
                "schema_version": [SCHEMA_VERSION],
            }
        ),
    )

    status_path = tmp_path / "status" / "status.json"
    status_path.parent.mkdir(parents=True)
    status_path.write_text(
        json.dumps({"last_error": None, "quarantines": 1}),
        encoding="utf-8",
    )

    store = DashboardStore(tmp_path)
    runs = store.runs_catalog()
    assert runs.height == 1
    assert runs["run_id"].to_list()[0] == "r_20261126T120000Z_plan01"
    assert runs["kind"].to_list()[0] == "official"

    official_frame = store.official_lines()
    assert official_frame.height == 1
    assert official_frame["line"].to_list()[0] == "v4_h3"

    plan = store.latest_plan_summary()
    assert plan.height == 1
    assert int(plan["transfers_in"][0]) == 1
    assert int(plan["captain_key"][0]) == 101

    quarantine = store.quarantine_summary()
    assert quarantine.height == 1
    assert quarantine["source"].to_list()[0] == "fpl_api"

    assert store.status_payload() == {"last_error": None, "quarantines": 1}


def test_dashboard_store_ignores_legacy_plans_tree(tmp_path: Path) -> None:
    """Legacy ``plans/`` is archive-only; summary comes from plan runs."""
    path = tmp_path / "plans" / "deadbeef" / "as_of=2025-26_gw12_h03" / "part.parquet"
    path.parent.mkdir(parents=True)
    _plan_rows().write_parquet(path)
    store = DashboardStore(tmp_path)
    assert store.latest_plan_summary().is_empty()


def test_dashboard_store_this_week_loaders(tmp_path: Path) -> None:
    from fplt.schemas.manifests import AppliedRecord, BuildManifest, BuildTableEntry
    from fplt.store.builds import STAGING_VERSION, write_build_manifest, write_table
    from fplt.store.official import write_applied_record, write_official_pointer

    players = pl.DataFrame(
        {
            "season": ["2025-26"],
            "player_key": [101],
            "element_id": [1],
            "team_key": [3],
            "position": ["MID"],
            "web_name": ["A"],
            "available_at": [_TS],
            "source": ["test"],
        }
    )
    entry = write_table(tmp_path, "players", players)
    build_id = "abcd" * 8
    write_build_manifest(
        tmp_path,
        BuildManifest(
            build_id=build_id,
            created_at=_TS,
            staging_version=STAGING_VERSION,
            code_sha="abc",
            raw_manifest_hash="d" * 64,
            raw_cutoff=_TS,
            tables={
                "players": BuildTableEntry(
                    sha=entry.sha, rows=entry.rows, schema_hash=entry.schema_hash
                )
            },
        ),
    )
    deadline = AsOfDeadline(season="2025-26", gw=12, deadline_utc=_TS)
    pred_id = "r_20261126T120000Z_pred01"
    plan_id = "r_20261126T120000Z_plan02"
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[deadline],
        horizon=3,
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=_TS,
        run_id=pred_id,
        build_id=build_id,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet(
            "predictions/player_fixture.parquet",
            pl.DataFrame(
                {
                    "model_id": ["deadbeef"],
                    "as_of_season": ["2025-26"],
                    "as_of_gw": [12],
                    "target_season": ["2025-26"],
                    "target_gw": [12],
                    "player_key": [101],
                    "fixture_id": [1],
                    "xpts": [5.0],
                    "xpts_sd": [1.0],
                    "p_played": [0.9],
                    "p_60": [0.7],
                    "p_goal": [0.2],
                    "p_assist": [0.1],
                    "p_cs": [0.3],
                    "p_haul": [0.05],
                }
            ),
        )
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="plan",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[deadline],
        horizon=3,
        plan_horizon=3,
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=_TS,
        run_id=plan_id,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("plans/plan.parquet", _plan_rows())
    write_official_pointer(
        tmp_path,
        season="2025-26",
        gw=12,
        line="v4_h3",
        checkpoint="T-90m",
        pointer=OfficialPointer(
            predict_run_id=pred_id,
            plan_run_id=plan_id,
            role="primary",
            squad_mode="real",
            written_at=_TS,
        ),
    )
    write_applied_record(
        tmp_path,
        season="2025-26",
        gw=12,
        checkpoint="T-90m",
        record=AppliedRecord(line="v4_h3", plan_run_id=plan_id, submitted_at=_TS),
    )
    store = DashboardStore(tmp_path)
    assert store.applied_line(season="2025-26", gw=12, checkpoint="T-90m") == "v4_h3"
    assert store.applied_line(season="2025-26", gw=99, checkpoint="T-90m") is None
    assert store.run_manifest(pred_id) is not None
    assert store.run_manifest("missing") is None
    frame = store.load_table("player_fixture", run_id=pred_id)
    assert frame.height == 1
    assert store.load_table("minutes", run_id=pred_id).is_empty()
    curated = store.curated_tables(build_id)
    assert curated["players"].height == 1
    assert store.curated_tables(None)["players"].is_empty()
    assert store.curated_tables("nope")["players"].is_empty()
    assert store.ops_timing(season="2025-26", gw=12, checkpoint="T-90m") is None
    from fplt.schemas.timing import TimingRecord
    from fplt.utils.timing import ops_timing_path

    ops_path = ops_timing_path(
        tmp_path / "official" / "season=2025-26" / "gw=12" / "checkpoint=T-90m"
    )
    ops_path.parent.mkdir(parents=True, exist_ok=True)
    ops_path.write_text(
        json.dumps(
            TimingRecord(
                kind="ops_tick",
                recorded_at=_TS,
                phases={"ingest": 2.0},
                total_s=2.0,
            ).model_dump_json_doc()
        ),
        encoding="utf-8",
    )
    loaded = store.ops_timing(season="2025-26", gw=12, checkpoint="T-90m")
    assert loaded is not None
    assert loaded.total_s == 2.0
    assert len(store.ops_timing_history(season="2025-26")) == 1
    assert store.remote_timing_records() == []


def test_dashboard_store_post_gw_loaders(tmp_path: Path) -> None:
    deadline = AsOfDeadline(season="2025-26", gw=12, deadline_utc=_TS)
    scorecard = pl.DataFrame(
        {
            "model_id": ["deadbeef"],
            "season": ["2025-26"],
            "gw": [12],
            "gw_kind": ["normal"],
            "plan_ev": [50.0],
            "realised_points": [55],
            "realised_minus_plan_ev": [5.0],
            "pmf_percentile": [0.6],
            "fpl_average": [None],
            "fpl_highest": [None],
            "rank_change": [None],
            "season_points_to_date": [55],
            "points_at_rank": [None],
            "percentile": [None],
            "realised_ex_chips": [55],
            "chip": [None],
        }
    )
    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[deadline],
        horizon=1,
        purpose="post_gw",
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=_TS,
        run_id="r_20261128T120000Z_post01",
        line="primary",
        auto_build_id=False,
    ) as writer:
        writer.write_parquet("scorecard.parquet", scorecard)
        writer.write_parquet(
            "season_to_date.parquet",
            pl.DataFrame(
                {
                    "model_id": ["deadbeef"],
                    "season": ["2025-26"],
                    "through_gw": [12],
                    "gameweeks": [1],
                    "season_points": [55],
                    "plan_ev_sum": [50.0],
                    "regret_sum": [0],
                    "captaincy_regret_sum": [0],
                    "hits_sum": [0.0],
                    "hit_payback_to_date": [0.0],
                    "points_at_rank": [None],
                    "percentile": [None],
                }
            ),
        )

    store = DashboardStore(tmp_path)
    catalog = store.post_gw_runs()
    assert catalog.height == 1
    assert catalog["gw"].to_list() == [12]
    cards = store.post_gw_scorecards(season="2025-26", through_gw=12)
    assert cards.height == 1
    assert int(cards["realised_points"][0]) == 55
    loaded = store.load_table("scorecard", run_id="r_20261128T120000Z_post01")
    assert loaded.height == 1
    assert store.post_gw_scorecards(season="2025-26", through_gw=1).is_empty()


def test_dashboard_store_benchmarks_ops_helpers(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    from fplt.data.benchmark_projections import write_benchmark_archive
    from fplt.data.store import DataStore
    from fplt.schemas.manifests import AppliedRecord, OfficialPointer
    from fplt.store.official import official_checkpoint_dir
    from fplt.types import GWKey

    store = DashboardStore(tmp_path)
    assert store.benchmark_projections(season="2025-26", gw=1).is_empty()
    assert store.player_outcomes(season="2025-26", gw=1).is_empty()
    assert store.official_predict_table(season="2025-26", gw=1).is_empty()
    assert store.gw_alarms(season="2025-26", gw=1) == []
    assert store.status_freshness_rows() == []
    assert store.status_last_error() is None

    stamp = datetime(2025, 11, 1, tzinfo=UTC)
    write_benchmark_archive(
        tmp_path,
        GWKey("2025-26", 12),
        pl.DataFrame(
            {
                "source": ["ep_next"],
                "as_of_season": ["2025-26"],
                "as_of_gw": [12],
                "target_season": ["2025-26"],
                "target_gw": [12],
                "player_key": [1],
                "fixture_id": [1],
                "xpts": [5.0],
                "available_at": [stamp],
                "quality_flag": [None],
            }
        ),
    )
    assert store.benchmark_projections(season="2025-26", gw=12).height == 1

    DataStore(tmp_path).write(
        "player_fixture_outcomes",
        pl.DataFrame(
            {
                "season": ["2025-26"],
                "gw": [12],
                "fixture_id": [1],
                "player_key": [1],
                "team_key": [1],
                "pts": [4],
                "minutes": [90],
                "goals": [0],
                "assists": [0],
                "clean_sheets": [0],
                "available_at": [stamp],
                "schema_version": [1],
                "source": ["fpl_api"],
            }
        ),
    )
    outs = store.player_outcomes(season="2025-26", gw=12)
    assert outs.height == 1

    cp = official_checkpoint_dir(tmp_path, season="2025-26", gw=12, checkpoint="T-90m")
    cp.mkdir(parents=True)
    pointer = OfficialPointer(
        predict_run_id="r_pred",
        plan_run_id="r_plan",
        written_at=stamp,
        role="primary",
        squad_mode="real",
    )
    (cp / "line=v4_h3.json").write_text(pointer.model_dump_json(), encoding="utf-8")
    # applied.json
    applied = AppliedRecord(line="v4_h3", plan_run_id="r_plan", submitted_at=stamp)
    (cp / "applied.json").write_text(applied.model_dump_json(), encoding="utf-8")
    assert store.applied_record(season="2025-26", gw=12, checkpoint="T-90m") is not None
    assert store.applied_line(season="2025-26", gw=12, checkpoint="T-90m") == "v4_h3"

    # With a predict run on disk, official_predict_table resolves.
    from fplt.schemas.manifests import AsOfDeadline
    from fplt.store.runs import RunWriter

    with RunWriter(
        tmp_path,
        kind="official",
        mode="live",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[AsOfDeadline(season="2025-26", gw=12, deadline_utc=stamp)],
        horizon=1,
        code_sha="abc1234",
        lockfile_hash="b" * 64,
        host="test",
        started_at=stamp,
        run_id="r_pred",
        line="v4_h3",
        auto_build_id=False,
    ) as writer:
        writer.write_parquet(
            "predictions/player_fixture.parquet",
            pl.DataFrame(
                {
                    "model_id": ["deadbeef"],
                    "as_of_season": ["2025-26"],
                    "as_of_gw": [12],
                    "target_season": ["2025-26"],
                    "target_gw": [12],
                    "player_key": [1],
                    "fixture_id": [1],
                    "xpts": [5.0],
                    "xpts_sd": [1.0],
                    "p_played": [0.9],
                    "p_60": [0.7],
                    "p_goal": [0.2],
                    "p_assist": [0.1],
                    "p_cs": [0.1],
                    "p_haul": [0.05],
                }
            ),
        )

    preds = store.official_predict_table(season="2025-26", gw=12, line="v4_h3")
    assert not preds.is_empty()

    alarms = tmp_path / "official" / "season=2025-26" / "gw=12" / "alarms"
    alarms.mkdir(parents=True)
    (alarms / "retry.json").write_text(
        json.dumps(
            {
                "alarm": "retry",
                "kind": "alarm",
                "written_at": stamp.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    (alarms / "urgent.json").write_text("not-json", encoding="utf-8")
    (alarms / "missing_official_slate.json").write_text("[]", encoding="utf-8")
    found = store.gw_alarms(season="2025-26", gw=12)
    assert len(found) == 3

    status_dir = tmp_path / "status"
    status_dir.mkdir()
    (status_dir / "status.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at": stamp.isoformat(),
                "last_captures": [
                    {"source": "fpl_api", "captured_at": stamp.isoformat()},
                    "skip",
                    {"name": "alt", "reason": "missing"},
                ],
                "last_plans": [],
                "next_deadline": {"reason": "none"},
                "token_expiry": {"reason": "none"},
                "prod_sha_reason": "unset",
                "last_error": {"at": stamp.isoformat(), "message": "boom"},
                "heartbeats": [
                    {"name": "snapshot", "last_at": stamp.isoformat()},
                    "skip",
                ],
            }
        ),
        encoding="utf-8",
    )
    # status_payload validates loosely as dict; freshness helpers tolerate it.
    freshness = store.status_freshness_rows()
    assert any(r["key"] == "fpl_api" for r in freshness)
    assert store.status_last_error() == "boom"


def test_experiment_snapshot_skips_corrupt_verdict_and_timing(tmp_path: Path) -> None:
    from fplt.backtest.experiment_speed import experiment_timing_path
    from fplt.schemas.manifests import ExperimentArm, ExperimentWindow
    from fplt.store.experiments import experiment_dir, submit_experiment

    exp_id = "exp_20261126T120000Z_badjson"
    submit_experiment(
        tmp_path,
        flavour="comparison",
        question="corrupt results?",
        arms=[
            ExperimentArm(
                arm="control", role="control", spec_hash="a" * 64, spec_label="c"
            ),
            ExperimentArm(
                arm="t", role="treatment", spec_hash="a" * 64, spec_label="t"
            ),
        ],
        windows=[
            ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=5)
        ],
        horizon=1,
        code_sha="abc",
        lockfile_hash="b" * 64,
        gates={},
        submitted_by="test",
        host="test",
        experiment_id=exp_id,
        submitted_at=_TS,
    )
    results = experiment_dir(tmp_path, exp_id) / "results"
    (results / "verdict.json").write_text("{not-json", encoding="utf-8")
    (results / "summary.md").write_text("# summary only\n", encoding="utf-8")
    timing = experiment_timing_path(tmp_path, exp_id)
    timing.parent.mkdir(parents=True, exist_ok=True)
    timing.write_text("{bad", encoding="utf-8")
    store = DashboardStore(tmp_path)
    snap = store.experiment_snapshot(exp_id)
    assert snap.verdict is None
    assert snap.report_md is not None
    assert "summary only" in snap.report_md

    timing.write_text("[1, 2, 3]", encoding="utf-8")
    snap2 = store.experiment_snapshot(exp_id)
    assert snap2.timing is None


def test_loop_briefs_loads_latest_per_gw(tmp_path: Path) -> None:
    from fplt.schemas.loop_brief import (
        BRIEF_SCHEMA_VERSION,
        BriefGap,
        GapEvidence,
        LoopBrief,
    )

    store = DashboardStore(tmp_path)
    assert store.loop_briefs() == []

    def _write(run_id: str, *, season: str, gw: int) -> None:
        run = tmp_path / "runs" / f"run={run_id}"
        run.mkdir(parents=True)
        brief = LoopBrief(
            schema_version=BRIEF_SCHEMA_VERSION,
            season=season,
            gw=gw,
            run_id=run_id,
            gaps=[
                BriefGap(
                    gap_id=f"gap.{gw}",
                    kind="signal",
                    component="minutes",
                    evidence=GapEvidence(
                        statistic=0.1,
                        ci_lo=0.0,
                        ci_hi=0.2,
                        n=1,
                        table="t",
                    ),
                    approx_ev=1.0,
                    oracle_share=0.1,
                    effect_size=0.1,
                    ci_width=0.2,
                    rank=1,
                )
            ],
        )
        (run / "brief.json").write_text(
            json.dumps(brief.model_dump(mode="json")), encoding="utf-8"
        )

    _write("r_20261126T100000Z_a", season="2025-26", gw=11)
    _write("r_20261126T110000Z_b", season="2025-26", gw=12)
    _write("r_20261126T120000Z_c", season="2025-26", gw=12)  # newer same GW
    (tmp_path / "runs" / "run=r_bad").mkdir(parents=True)
    (tmp_path / "runs" / "run=r_bad" / "brief.json").write_text(
        "{not-json", encoding="utf-8"
    )

    briefs = store.loop_briefs()
    assert len(briefs) == 2
    assert [(b.season, b.gw, b.run_id) for b in briefs] == [
        ("2025-26", 11, "r_20261126T100000Z_a"),
        ("2025-26", 12, "r_20261126T120000Z_c"),
    ]


def test_loop_context_packs_loads_latest_per_gw(tmp_path: Path) -> None:
    from fplt.schemas.loop_context import LoopContext

    store = DashboardStore(tmp_path)
    assert store.loop_context_packs() == []

    def _write(run_id: str, gw: int, *, md: bool = True) -> None:
        run = tmp_path / "runs" / f"run={run_id}"
        run.mkdir(parents=True)
        ctx = LoopContext(
            season="2026-27",
            gw=gw,
            run_id=run_id,
            holdout_season="2025-26",
            holdout_excluded=False,
        )
        (run / "context.json").write_text(ctx.model_dump_json(), encoding="utf-8")
        if md:
            (run / "context.md").write_text(f"# ctx {gw}\n", encoding="utf-8")

    _write("r1", 11)
    _write("r2", 12, md=False)
    _write("r3", 12)  # newer run, same GW
    (tmp_path / "runs" / "run=bad").mkdir(parents=True)
    (tmp_path / "runs" / "run=bad" / "context.json").write_text("{x", encoding="utf-8")

    packs = store.loop_context_packs()
    assert [(c.gw, c.run_id, md) for c, md in packs] == [
        (11, "r1", "# ctx 11\n"),
        (12, "r3", "# ctx 12\n"),
    ]
    (tmp_path / "runs" / "run=r3" / "context.md").unlink()
    assert store.loop_context_packs()[-1][1] == ""


def test_plan_report_md_reads_local_report(tmp_path: Path) -> None:
    store = DashboardStore(tmp_path)
    run = tmp_path / "runs" / "run=r1"
    run.mkdir(parents=True)
    assert store.plan_report_md("r1") is None  # no file
    (run / "report.md").write_text("# 2026-27\n", encoding="utf-8")
    assert store.plan_report_md("r1") == "# 2026-27\n"
    (run / "report.md").write_text("  \n", encoding="utf-8")
    assert store.plan_report_md("r1") is None  # blank
    (run / "report.md").write_bytes(b"\xff\xfe\x00bad")
    assert store.plan_report_md("r1") is None  # undecodable


def test_plan_report_md_rejects_unsafe_run_id(tmp_path: Path) -> None:
    (tmp_path / "report.md").write_text("secret", encoding="utf-8")
    (tmp_path / "runs").mkdir()
    store = DashboardStore(tmp_path)
    assert store.plan_report_md("") is None
    assert store.plan_report_md("../x") is None
    assert store.plan_report_md("a/b") is None
