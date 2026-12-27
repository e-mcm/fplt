"""Post-GW analysis run: fingerprint skip-if-done, data_checked gate (#393)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request

import polars as pl
import pytest

from fplt.automation import post_gw as post_gw_mod
from fplt.automation.post_gw import (
    format_post_gw_ntfy,
    format_post_gw_summary,
    has_pending_post_gw,
    pending_post_gw,
    post_gw_fingerprint,
    run_post_gw,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.models.spec import load_model_specs
from fplt.optimise.decision_scoring import classify_gameweek
from fplt.schemas.manifests import BuildManifest, BuildTableEntry
from fplt.settings import Settings
from fplt.store.fingerprint import fp_index_exists, write_fp_index
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_decision_scoring import _decision_gw


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_TS = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)
_DEADLINE = datetime(2024, 8, 16, 11, 0, tzinfo=UTC)
_SEASON = "2024-25"


def _ops() -> ProductionOps:
    pipeline = live_pipeline_defaults(model="rolling_mean_v1", horizon=3)
    return ProductionOps(
        models=["rolling_mean_v1"],
        plan_horizon=3,
        pipeline=pipeline,
        lines=[
            OfficialLine(
                line="primary",
                spec="rolling_mean_v1",
                horizon=3,
                role="primary",
                squad_mode="real",
            )
        ],
    )


def _build(*, outcomes_sha: str = "o" * 64) -> BuildManifest:
    return BuildManifest(
        build_id="b" * 64,
        created_at=_TS,
        staging_version=1,
        code_sha="abc1234",
        raw_manifest_hash="r" * 64,
        raw_cutoff=_TS,
        tables={
            "gameweeks": BuildTableEntry(sha="g" * 64, rows=1, schema_hash="s" * 64),
            "player_fixture_outcomes": BuildTableEntry(
                sha=outcomes_sha, rows=1, schema_hash="s" * 64
            ),
            "fixture_outcomes": BuildTableEntry(
                sha="f" * 64, rows=1, schema_hash="s" * 64
            ),
        },
    )


def _write_gameweeks(
    root: Path,
    *,
    checked: list[int],
    unchecked: list[int] | None = None,
    n_fixtures_by_gw: dict[int, int] | None = None,
) -> DataStore:
    store = DataStore(root)
    rows: list[dict[str, object]] = []
    for gw in checked:
        rows.append(
            {
                "season": _SEASON,
                "gw": gw,
                "deadline_time": _DEADLINE,
                "finished": True,
                "data_checked": True,
                "available_at": _TS,
                "source": "fpl_api",
            }
        )
    for gw in unchecked or []:
        rows.append(
            {
                "season": _SEASON,
                "gw": gw,
                "deadline_time": _DEADLINE,
                "finished": False,
                "data_checked": False,
                "available_at": _TS,
                "source": "fpl_api",
            }
        )
    store.write("gameweeks", pl.DataFrame(rows))
    if n_fixtures_by_gw:
        fx_rows: list[dict[str, object]] = []
        fixture_id = 1
        for gw, count in n_fixtures_by_gw.items():
            for _ in range(count):
                fx_rows.append(
                    {
                        "season": _SEASON,
                        "fixture_id": fixture_id,
                        "gw": gw,
                        "team_h_key": 1,
                        "team_a_key": 2,
                        "kickoff_time": _DEADLINE,
                        "team_h_score": 1,
                        "team_a_score": 0,
                        "finished": True,
                        "available_at": _TS,
                        "source": "fpl_api",
                    }
                )
                fixture_id += 1
        if fx_rows:
            store.write("fixtures", pl.DataFrame(fx_rows))
    return store


def _decisions_for(
    *,
    gw: int,
    xi_pts: list[int] | None = None,
    n_fixtures: int | None = None,
    chip: str | None = None,
) -> pl.DataFrame:
    frame = _decision_gw(
        xi_pts=xi_pts or [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8],
        captain_index=10,
        n_fixtures=n_fixtures,
    ).with_columns(
        pl.lit(gw).cast(pl.Int64).alias("gw"),
        pl.lit(_SEASON).alias("season"),
    )
    if chip is not None:
        frame = frame.with_columns(pl.lit(chip).alias("chip"))
    return frame


def test_scored_slate_reuses_an_unchanged_squad() -> None:
    """The module cache returns the same points without scoring the squad twice."""
    from fplt.optimise.attainable import component_regret
    from fplt.optimise.realised import score_gameweek
    from tests.post_gw_slate import cache_misses

    picks = _decisions_for(gw=1)
    scored = score_gameweek(picks)
    before = cache_misses()
    assert score_gameweek(picks) == scored
    assert cache_misses() == before
    marked = picks.with_columns(pl.lit("probe").alias("_probe"))
    probed = score_gameweek(marked)
    assert cache_misses() == before + 1
    assert score_gameweek(marked) == probed
    assert cache_misses() == before + 1
    regret = component_regret(picks)
    again = component_regret(picks)
    assert regret.equals(again)
    assert regret is not again


def test_fingerprint_stable_then_changes_with_outcomes_sha(tmp_path: Path) -> None:
    spec = load_model_specs()["rolling_mean_v1"]
    key = GWKey(_SEASON, 1)
    first = post_gw_fingerprint(
        spec=spec, build=_build(outcomes_sha="a" * 64), target_gw=key, data_dir=tmp_path
    )
    again = post_gw_fingerprint(
        spec=spec, build=_build(outcomes_sha="a" * 64), target_gw=key, data_dir=tmp_path
    )
    assert first == again
    changed = post_gw_fingerprint(
        spec=spec, build=_build(outcomes_sha="c" * 64), target_gw=key, data_dir=tmp_path
    )
    assert changed != first


def test_no_write_before_data_checked(tmp_path: Path) -> None:
    store = _write_gameweeks(tmp_path, checked=[], unchecked=[1])
    assert not has_pending_post_gw(tmp_path, store, _build(), ops=_ops())
    with pytest.raises(ValueError, match="unchecked"):
        run_post_gw(
            tmp_path,
            GWKey(_SEASON, 1),
            build=_build(),
            ops=_ops(),
            decisions=_decisions_for(gw=1),
            notify=False,
            push=False,
            rank_snapshot=None,
        )


def test_writes_once_and_skips_on_re_tick(tmp_path: Path) -> None:
    store = _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    decisions = _decisions_for(gw=1)
    settings = Settings(ntfy_url="https://ntfy.sh/test-post-gw")
    posts: list[Request] = []

    def fake_post(request: Request) -> object:
        posts.append(request)
        return object()

    first = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        settings=settings,
        notify=True,
        post=fake_post,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert first.skipped is False
    assert first.run_id is not None
    assert fp_index_exists(tmp_path, first.fp)
    run_path = run_dir(tmp_path, first.run_id)
    assert (run_path / "scorecard.parquet").is_file()
    assert (run_path / "attribution.parquet").is_file()
    assert (run_path / "summary.md").is_file()
    assert (run_path / "brief.json").is_file()
    assert (run_path / "brief.md").is_file()
    # B4: the proposer's context pack is written beside the brief.
    context = json.loads((run_path / "context.json").read_text(encoding="utf-8"))
    assert context["run_id"] == first.run_id
    assert (run_path / "context.md").is_file()
    assert (run_path / "_SUCCESS").is_file()
    summary = (run_path / "summary.md").read_text(encoding="utf-8")
    assert "## Season to date" in summary
    assert summary.index("## Season to date") < summary.index("## This gameweek")
    assert len(posts) == 1

    second = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        settings=settings,
        notify=True,
        post=fake_post,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert second.skipped is True
    assert second.run_id is None
    assert second.fp == first.fp
    assert len(posts) == 1
    assert not has_pending_post_gw(tmp_path, store, _build(), ops=_ops())


def test_double_and_blank_gameweeks(tmp_path: Path) -> None:
    store = _write_gameweeks(
        tmp_path,
        checked=[1, 2],
        n_fixtures_by_gw={1: 12, 2: 0},
    )
    del store
    dgw = _decisions_for(
        gw=1,
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 14],
        n_fixtures=12,
    )
    bgw = _decisions_for(
        gw=2,
        xi_pts=[0] * 11,
        n_fixtures=0,
    ).with_columns(pl.lit(0).alias("actual_minutes"))
    # Blank: force zero minutes on all rows.
    bgw = bgw.with_columns(pl.lit(0).cast(pl.Int64).alias("actual_minutes"))

    double = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=dgw,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=12,
    )
    blank = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 2),
        build=_build(),
        ops=_ops(),
        decisions=bgw,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=0,
    )
    assert double.skipped is False
    assert blank.skipped is False
    d_score = pl.read_parquet(run_dir(tmp_path, double.run_id) / "scorecard.parquet")
    b_score = pl.read_parquet(run_dir(tmp_path, blank.run_id) / "scorecard.parquet")
    assert d_score["gw_kind"][0] == "double"
    assert b_score["gw_kind"][0] == "blank"
    assert int(b_score["realised_points"][0]) == 0


def test_pending_skips_when_by_fp_preseeded(tmp_path: Path) -> None:
    store = _write_gameweeks(tmp_path, checked=[1])
    spec = load_model_specs()["rolling_mean_v1"]
    key = GWKey(_SEASON, 1)
    fp = post_gw_fingerprint(
        spec=spec, build=_build(), target_gw=key, data_dir=tmp_path
    )
    write_fp_index(tmp_path, fp, "r_preseed")
    assert pending_post_gw(tmp_path, store, _build(), ops=_ops()) == []
    assert has_pending_post_gw(tmp_path, store, _build(), ops=_ops()) is False


def test_summary_and_ntfy_lead_with_season_points() -> None:
    scorecard = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": 3,
                "gw_kind": "normal",
                "plan_ev": 50.0,
                "realised_points": 61,
                "realised_minus_plan_ev": 11.0,
                "pmf_percentile": 0.64,
                "fpl_average": None,
                "fpl_highest": None,
                "rank_change": None,
                "season_points_to_date": 180,
                "points_at_rank": None,
                "percentile": None,
                "realised_ex_chips": 55,
                "chip": "bboost",
            }
        ]
    )
    std = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "through_gw": 3,
                "gameweeks": 3,
                "season_points": 180,
                "plan_ev_sum": 150.0,
                "regret_sum": 12,
                "captaincy_regret_sum": 4,
                "hits_sum": 4.0,
                "hit_payback_to_date": 2.0,
                "points_at_rank": None,
                "percentile": None,
            }
        ]
    )
    attribution = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": 3,
                "gw_kind": "normal",
                "plan_ev": 50.0,
                "realised_points": 61,
                "luck_vs_model": 11.0,
                "captaincy_regret": 2,
                "xi_bench_regret": 1,
                "transfer_regret": 0,
                "chip_timing_regret": None,
                "hindsight_best": 64,
                "regret": 3,
                "hit": 0.0,
                "hit_payback_to_date": 2.0,
                "chip_value": 6.0,
                "intervention_delta": None,
            }
        ]
    )
    body = format_post_gw_summary(scorecard, std, attribution)
    assert body.index("## Season to date") < body.index("## This gameweek")
    line = format_post_gw_ntfy(scorecard, std)
    # Regression: GW13 showed the recommended plan's points as if they were ours.
    assert "GW3: plan 61 pts" in line
    assert "you" not in line

    def _cmp(line_name: str, pts: int, *, gw: int = 3) -> dict[str, object]:
        return {
            "gw": gw,
            "line": line_name,
            "chip_adjusted": False,
            "weekly_diff": pts - 61,
            "realised_points": pts,
        }

    cmp = pl.DataFrame(
        [_cmp("actual", 48), _cmp("shadow", 60), _cmp("actual", 9, gw=4)]
    )
    with_avg = scorecard.with_columns(
        pl.lit(55.0).alias("fpl_average"), pl.lit(-1234.0).alias("rank_change")
    )
    line = format_post_gw_ntfy(with_avg, std, line_comparison=cmp)
    assert line.startswith("GW3: you 48 pts (avg 55, rank ↓1,234); plan 61 pts")
    # A line behind the plan is still named. ``actual`` stays in the "you" lead.
    assert "lines: shadow 60 (-1)" in line
    assert "actual" not in line.split("lines:", 1)[1]
    up = with_avg.with_columns(pl.lit(500.0).alias("rank_change"))
    assert "rank ↑500" in format_post_gw_ntfy(up, std, line_comparison=cmp)
    bare = format_post_gw_ntfy(scorecard, std, line_comparison=cmp)
    assert "GW3: you 48 pts; plan 61 pts" in bare
    no_actual = cmp.filter(pl.col("line") != "actual")
    assert "you" not in format_post_gw_ntfy(scorecard, std, line_comparison=no_actual)
    assert "season 180" in line


def test_chip_ex_chips_on_scorecard(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    # Bench boost: ex-chips should drop bench points.
    picks = _decisions_for(gw=1, chip="bboost").with_columns(
        pl.when(~pl.col("in_xi"))
        .then(pl.lit(3))
        .otherwise(pl.col("actual_pts"))
        .alias("actual_pts"),
        pl.when(~pl.col("in_xi"))
        .then(pl.lit(90))
        .otherwise(pl.col("actual_minutes"))
        .alias("actual_minutes"),
    )
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=picks,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    score = pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet")
    assert score["chip"][0] == "bboost"
    assert score["realised_ex_chips"][0] is not None
    assert int(score["realised_points"][0]) > int(score["realised_ex_chips"][0])
    attr = pl.read_parquet(run_dir(tmp_path, result.run_id) / "attribution.parquet")
    assert attr["chip_value"][0] is not None
    assert float(attr["chip_value"][0]) > 0
    # One week spans no chip window: grant timing regret is unknown, not 0.
    assert attr["chip_timing_regret"][0] is None


def test_format_empty_scorecard() -> None:
    empty = pl.DataFrame(
        schema={
            "model_id": pl.Utf8(),
            "season": pl.Utf8(),
            "gw": pl.Int64(),
            "gw_kind": pl.Utf8(),
            "plan_ev": pl.Float64(),
            "realised_points": pl.Int64(),
            "realised_minus_plan_ev": pl.Float64(),
            "pmf_percentile": pl.Float64(),
            "fpl_average": pl.Float64(),
            "fpl_highest": pl.Float64(),
            "rank_change": pl.Float64(),
            "season_points_to_date": pl.Int64(),
            "points_at_rank": pl.Float64(),
            "percentile": pl.Float64(),
            "realised_ex_chips": pl.Int64(),
            "chip": pl.Utf8(),
        }
    )
    assert format_post_gw_summary(empty, empty, empty).startswith("_No")
    assert format_post_gw_ntfy(empty, empty) == "post_gw: no scorecard"


def test_fingerprint_includes_pointer_digest(tmp_path: Path) -> None:
    from fplt.store.official import official_checkpoint_dir

    spec = load_model_specs()["rolling_mean_v1"]
    key = GWKey(_SEASON, 1)
    base = official_checkpoint_dir(tmp_path, season=_SEASON, gw=1, checkpoint="T-90m")
    base.mkdir(parents=True)
    (base / "line=primary.json").write_text('{"predict_run_id":"r1"}', encoding="utf-8")
    (base / "applied.json").write_text('{"line":"primary"}', encoding="utf-8")
    with_ptr = post_gw_fingerprint(
        spec=spec, build=_build(), target_gw=key, data_dir=tmp_path
    )
    empty = post_gw_fingerprint(
        spec=spec, build=_build(), target_gw=GWKey(_SEASON, 2), data_dir=tmp_path
    )
    assert with_ptr != empty


def test_pmf_percentile_from_official_pointer(tmp_path: Path) -> None:
    from fplt.store.official import official_checkpoint_dir
    from fplt.store.runs import run_dir

    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    predict_id = "r_pmf_predict"
    pred = run_dir(tmp_path, predict_id)
    (pred / "predictions").mkdir(parents=True)
    (pred / "_SUCCESS").write_text("", encoding="utf-8")
    rows = []
    for player_key in range(1, 12):
        for points_bin, probability in ((2, 0.5), (8, 0.5)):
            rows.append(
                {
                    "run_id": predict_id,
                    "as_of_season": _SEASON,
                    "as_of_gw": 1,
                    "deadline_utc": _DEADLINE,
                    "target_season": _SEASON,
                    "target_gw": 1,
                    "horizon": 1,
                    "player_key": player_key,
                    "team_key": 1,
                    "schema_version": 1,
                    "points_bin": points_bin,
                    "probability": probability,
                }
            )
    pl.DataFrame(rows).write_parquet(pred / "predictions" / "points_pmf_gw.parquet")
    base = official_checkpoint_dir(tmp_path, season=_SEASON, gw=1, checkpoint="T-90m")
    base.mkdir(parents=True)
    (base / "line=primary.json").write_text(
        f'{{"predict_run_id":"{predict_id}","plan_run_id":"r_plan"}}',
        encoding="utf-8",
    )
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=_decisions_for(gw=1),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    score = pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet")
    assert score["pmf_percentile"][0] is not None
    assert 0.0 <= float(score["pmf_percentile"][0]) <= 1.0


def test_freehit_ex_chips_relines_pre_squad(tmp_path: Path) -> None:
    """Free Hit with no buys: ex-chips re-lines the same fifteen (#392)."""
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=_decisions_for(gw=1, chip="freehit"),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    score = pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet")
    assert score["chip"][0] == "freehit"
    assert score["realised_ex_chips"][0] is not None
    cmp = pl.read_parquet(run_dir(tmp_path, result.run_id) / "line_comparison.parquet")
    assert not cmp.is_empty()
    assert set(cmp["chip_adjusted"].to_list()) == {True, False}


def test_line_comparison_shadow_diff(tmp_path: Path) -> None:
    from fplt.analysis.line_comparison import decision_line_points_clause
    from fplt.automation.post_gw import (
        _line_comparison_summary_lines,
        format_post_gw_ntfy,
    )

    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    primary = _decisions_for(gw=1, xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 6])
    shadow = _decisions_for(
        gw=1, xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8]
    ).with_columns(pl.lit("shadow_model").alias("model_id"))
    empty = primary.clear()
    future_only = shadow.with_columns(pl.lit(9).cast(pl.Int64).alias("gw"))
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=primary,
        line_decisions={
            "shadow": shadow,
            "primary": primary,  # skipped (same as primary_line)
            "empty": empty,
            "future": future_only,  # filtered out by through_gw
        },
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    cmp = pl.read_parquet(run_dir(tmp_path, result.run_id) / "line_comparison.parquet")
    shadow_row = cmp.filter(
        (pl.col("line") == "shadow") & (~pl.col("chip_adjusted"))
    ).row(0, named=True)
    assert int(shadow_row["weekly_diff"]) == 4
    assert int(shadow_row["cumulative_diff"]) == 4
    body = (run_dir(tmp_path, result.run_id) / "summary.md").read_text(encoding="utf-8")
    assert "## Lines (chips / ex-chips)" in body
    assert "shadow" in body
    shadow_bits = [ln for ln in body.splitlines() if "shadow_model" in ln]
    assert shadow_bits
    assert all("season " in ln for ln in shadow_bits)
    ntfy = format_post_gw_ntfy(
        pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet"),
        pl.read_parquet(run_dir(tmp_path, result.run_id) / "season_to_date.parquet"),
        line_comparison=cmp,
    )
    clause = decision_line_points_clause(cmp, gw=1)
    assert clause is not None
    assert clause.startswith("lines: shadow ")
    assert "(+4)" in clause
    assert "primary " in clause
    assert clause in ntfy
    assert decision_line_points_clause(None, gw=1) is None
    assert decision_line_points_clause(cmp.clear(), gw=1) is None
    assert decision_line_points_clause(cmp, gw=99) is None
    primary_only = cmp.filter(pl.col("line") == "primary")
    assert decision_line_points_clause(primary_only, gw=1) is None
    assert _line_comparison_summary_lines(cmp.clear(), gw=1) == [
        "_No line comparison rows._"
    ]


def test_summary_names_each_line_season_points() -> None:
    """Season points on a line are the sum of its weeks, not only this GW."""
    scorecard = pl.DataFrame(
        [
            {
                "model_id": "prod",
                "season": _SEASON,
                "gw": 2,
                "gw_kind": "normal",
                "plan_ev": 50.0,
                "realised_points": 61,
                "realised_minus_plan_ev": 11.0,
                "pmf_percentile": None,
                "fpl_average": None,
                "fpl_highest": None,
                "rank_change": None,
                "season_points_to_date": 101,
                "points_at_rank": None,
                "percentile": None,
                "realised_ex_chips": 61,
                "chip": None,
            }
        ]
    )
    std = pl.DataFrame(
        {
            "model_id": ["prod"],
            "season": [_SEASON],
            "through_gw": [2],
            "gameweeks": [2],
            "season_points": [101],
            "plan_ev_sum": [90.0],
            "regret_sum": [0],
            "captaincy_regret_sum": [0],
            "hits_sum": [0.0],
            "hit_payback_to_date": [0.0],
            "points_at_rank": [None],
            "percentile": [None],
        }
    )

    def _row(line: str, model: str, gw: int, points: int, diff: int, cum: int) -> dict:
        return {
            "line": line,
            "model_id": model,
            "season": _SEASON,
            "gw": gw,
            "gw_kind": "normal",
            "chip_adjusted": False,
            "chip": None,
            "wildcard_active": False,
            "realised_points": points,
            "primary_points": 40 if gw == 1 else 61,
            "weekly_diff": diff,
            "cumulative_diff": cum,
            "ci_lo": None,
            "ci_hi": None,
            "n_gw": gw,
        }

    cmp = pl.DataFrame(
        [
            _row("v4_h3", "prod", 1, 40, 0, 0),
            _row("v4_h3", "prod", 2, 61, 0, 0),
            _row("challenger_h3", "crowd", 1, 42, 2, 2),
            _row("challenger_h3", "crowd", 2, 70, 9, 11),
        ]
    )
    body = format_post_gw_summary(scorecard, std, pl.DataFrame(), line_comparison=cmp)
    challenger = [ln for ln in body.splitlines() if "challenger_h3" in ln]
    assert len(challenger) == 1
    assert "crowd" in challenger[0]
    assert "70 pts" in challenger[0]
    assert "season 112" in challenger[0]
    assert "STD +11" in challenger[0]


def test_freehit_ex_chips_incomplete_ledger_null(tmp_path: Path) -> None:
    """All-bought FH frame cannot recover a pre-FH fifteen → null ex-chips."""
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    picks = _decisions_for(gw=1, chip="freehit").with_columns(
        pl.lit(True).alias("bought")
    )
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=picks,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    score = pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet")
    assert score["chip"][0] == "freehit"
    assert score["realised_ex_chips"][0] is None


def test_pending_notifies_only_the_latest_checked_gw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (workflow): a spec flip re-scored GW13 and ntfy'd it.

    GW15 had just been checked. The GW13 alert was a backfill of an old week,
    not the week that finished. Only the latest checked GW is notified.
    """
    from fplt.automation.post_gw import PostGwResult, run_pending_post_gw

    store = _write_gameweeks(tmp_path, checked=[1, 2])
    seen: list[tuple[int, bool]] = []

    def _fake(_data_dir: Path, key: GWKey, **kwargs: object) -> PostGwResult:
        seen.append((key.gw, bool(kwargs["notify"])))
        return PostGwResult(key=key, run_id=None, fp="x", skipped=True, notified=False)

    monkeypatch.setattr("fplt.automation.post_gw.run_post_gw", _fake)
    run_pending_post_gw(tmp_path, store, _build(), ops=_ops(), notify=True, push=False)
    assert seen == [(1, False), (2, True)]


def test_line_comparison_relabels_a_refit_to_one_series() -> None:
    """Regression (meaning): GW14 post_gw died on ``multiple models present``.

    A refit writes a new model_id onto the next plan. The season is still one
    series, labelled with the model that decided the GW being scored.
    """
    primary = pl.concat(
        [
            _decisions_for(gw=gw).with_columns(pl.lit("new").alias("model_id"))
            for gw in (1, 2)
        ]
    )
    cand = pl.concat(
        [
            _decisions_for(gw=1).with_columns(pl.lit("old").alias("model_id")),
            _decisions_for(gw=2).with_columns(pl.lit("new").alias("model_id")),
        ]
    )
    out = post_gw_mod._line_comparison(
        primary_line="primary",
        primary_decisions=primary,
        primary_model_id="new",
        line_decisions={"cand": cand},
        through_gw=2,
        n_fixtures_by_gw=None,
    )
    cand_rows = out.filter((pl.col("line") == "cand") & ~pl.col("chip_adjusted"))
    assert cand_rows["gw"].sort().to_list() == [1, 2]
    assert set(cand_rows["model_id"].to_list()) == {"new"}


def _refit_comparison(cand_models: dict[int, list[str]]) -> pl.DataFrame:
    """Compare a primary through GW3 with a candidate's ``{gw: model_ids}``."""
    primary = pl.concat([_decisions_for(gw=gw) for gw in (1, 2, 3)])
    cand = pl.concat(
        [
            _decisions_for(gw=gw).with_columns(pl.lit(model).alias("model_id"))
            for gw, models in cand_models.items()
            for model in models
        ]
    )
    out = post_gw_mod._line_comparison(
        primary_line="primary",
        primary_decisions=primary,
        primary_model_id=str(primary["model_id"][0]),
        line_decisions={"cand": cand},
        through_gw=3,
        n_fixtures_by_gw=None,
    )
    assert out.filter(pl.col("line") == "primary")["gw"].n_unique() == 3
    return out.filter((pl.col("line") == "cand") & ~pl.col("chip_adjusted")).sort("gw")


@pytest.mark.parametrize(
    ("cand_models", "label"),
    [
        # GW15 2026-27: refit between GW1 and GW2, then no slate for GW3.
        ({1: ["old"], 2: ["new"]}, "new"),
        ({1: ["old"], 2: ["mid"], 3: ["new"]}, "new"),
        ({1: ["old"], 3: ["new"]}, "new"),
        ({2: ["old"], 3: ["old"]}, "old"),
        # Rows after the scored GW never pick the label.
        ({1: ["old"], 2: ["new"], 4: ["later"]}, "new"),
    ],
    ids=["refit-then-missed", "two-refits", "missed-then-refit", "none", "later-gw"],
)
def test_line_comparison_scores_any_refit_and_missed_gw_pattern(
    cand_models: dict[int, list[str]], label: str
) -> None:
    """Regression (meaning): GW15 post_gw died on ``multiple models present``.

    A candidate that decided nothing for the scored GW was labelled from its
    whole history, which holds two models after a refit.
    """
    rows = _refit_comparison(cand_models)
    assert rows["gw"].to_list() == [gw for gw in sorted(cand_models) if gw <= 3]
    assert set(rows["model_id"].to_list()) == {label}


def test_line_comparison_rejects_two_models_on_the_latest_decided_gw() -> None:
    with pytest.raises(ValueError, match=r"gw=3 need one model_id.*\['a', 'b'\]"):
        _refit_comparison({1: ["a"], 2: ["a", "b"]})


def test_run_pending_swallows_value_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.post_gw import run_pending_post_gw

    store = _write_gameweeks(tmp_path, checked=[1])
    monkeypatch.setattr(
        "fplt.automation.post_gw.run_post_gw",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")),
    )
    results = run_pending_post_gw(
        tmp_path, store, _build(), ops=_ops(), notify=False, push=False
    )
    assert results == []


def test_missing_decisions_raises(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    with pytest.raises(ValueError, match="no decisions"):
        run_post_gw(
            tmp_path,
            GWKey(_SEASON, 1),
            build=_build(),
            ops=_ops(),
            decisions=pl.DataFrame(
                schema={
                    "model_id": pl.Utf8(),
                    "season": pl.Utf8(),
                    "gw": pl.Int64(),
                    "player_key": pl.Int64(),
                    "position": pl.Utf8(),
                    "in_xi": pl.Boolean(),
                    "captain": pl.Boolean(),
                    "vice": pl.Boolean(),
                    "bought": pl.Boolean(),
                    "sold": pl.Boolean(),
                    "xpts": pl.Float64(),
                    "actual_pts": pl.Int64(),
                    "actual_minutes": pl.Int64(),
                    "hit": pl.Float64(),
                    "free_transfers": pl.Int64(),
                    "team_key": pl.Int64(),
                    "price": pl.Int64(),
                }
            ),
            notify=False,
            push=False,
            rank_snapshot=None,
        )


def test_pending_empty_season(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert pending_post_gw(tmp_path, store, _build(), ops=_ops()) == []


def test_pending_dedupes_duplicate_gameweek_rows(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON, _SEASON],
                "gw": [1, 1],
                "deadline_time": [_DEADLINE, _DEADLINE],
                "finished": [True, True],
                "data_checked": [True, True],
                # Two captures of GW1 (one row per gw per available_at).
                "available_at": [_TS, _TS.replace(hour=13)],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    pending = pending_post_gw(tmp_path, store, _build(), ops=_ops())
    assert len(pending) == 1


def test_format_with_empty_season_to_date() -> None:
    scorecard = pl.DataFrame(
        [
            {
                "model_id": "m",
                "season": _SEASON,
                "gw": 1,
                "gw_kind": "normal",
                "plan_ev": 10.0,
                "realised_points": 10,
                "realised_minus_plan_ev": 0.0,
                "pmf_percentile": None,
                "fpl_average": None,
                "fpl_highest": None,
                "rank_change": None,
                "season_points_to_date": 10,
                "points_at_rank": None,
                "percentile": None,
                "realised_ex_chips": None,
                "chip": None,
            }
        ]
    )
    empty_std = pl.DataFrame(
        schema={
            "model_id": pl.Utf8(),
            "season": pl.Utf8(),
            "through_gw": pl.Int64(),
            "gameweeks": pl.Int64(),
            "season_points": pl.Int64(),
            "plan_ev_sum": pl.Float64(),
            "regret_sum": pl.Int64(),
            "captaincy_regret_sum": pl.Int64(),
            "hits_sum": pl.Float64(),
            "hit_payback_to_date": pl.Float64(),
            "points_at_rank": pl.Float64(),
            "percentile": pl.Float64(),
        }
    )
    body = format_post_gw_summary(scorecard, empty_std, empty_std)
    assert "_No season-to-date rows._" in body
    assert "season 0" in format_post_gw_ntfy(scorecard, empty_std)


def test_matching_model_id_and_naive_deadline(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    naive = datetime(2024, 8, 16, 11, 0)  # no tz
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON],
                "gw": [1],
                "deadline_time": [naive],
                "finished": [True],
                "data_checked": [True],
                "available_at": [_TS],
                "source": ["fpl_api"],
            }
        ),
    )
    mid = load_model_specs()["rolling_mean_v1"].model_id
    decisions = _decisions_for(gw=1).with_columns(pl.lit(mid).alias("model_id"))
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert result.skipped is False


def test_n_fixtures_empty_and_chip_blank_column(tmp_path: Path) -> None:
    from fplt.automation import post_gw as mod

    store = DataStore(tmp_path)
    assert mod._n_fixtures(store, GWKey(_SEASON, 1)) is None
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [_SEASON],
                "fixture_id": [1],
                "gw": [2],
                "team_h_key": [1],
                "team_a_key": [2],
                "kickoff_time": [_DEADLINE],
                "team_h_score": [None],
                "team_a_score": [None],
                "finished": [False],
                "available_at": [_TS],
                "source": ["fpl_api"],
            }
        ),
    )
    assert mod._n_fixtures(store, GWKey(_SEASON, 1)) == 0
    picks = _decisions_for(gw=1).with_columns(
        pl.lit(None).cast(pl.Utf8()).alias("chip")
    )
    assert mod._chip(picks) is None
    picks2 = picks.with_columns(pl.lit("  ").alias("chip"))
    assert mod._chip(picks2) is None
    assert mod._chip(pl.DataFrame({"x": [1]})) is None


def test_pmf_edge_paths(tmp_path: Path) -> None:
    from fplt.automation import post_gw as mod
    from fplt.store.official import official_checkpoint_dir
    from fplt.store.runs import run_dir

    key = GWKey(_SEASON, 1)
    picks = _decisions_for(gw=1)
    assert (
        mod._pmf_pct(tmp_path, key, picks, realised=10, line="primary", model_id="m")
        is None
    )
    base = official_checkpoint_dir(tmp_path, season=_SEASON, gw=1, checkpoint="T-90m")
    base.mkdir(parents=True)
    (base / "line=primary.json").write_text("{not-json", encoding="utf-8")
    assert (
        mod._pmf_pct(tmp_path, key, picks, realised=10, line="primary", model_id="m")
        is None
    )
    (base / "line=primary.json").write_text(
        '{"predict_run_id":"r_missing"}', encoding="utf-8"
    )
    assert (
        mod._pmf_pct(tmp_path, key, picks, realised=10, line="primary", model_id="m")
        is None
    )
    pred = run_dir(tmp_path, "r_empty")
    (pred / "predictions").mkdir(parents=True)
    pl.DataFrame(
        {
            "run_id": ["r_empty"],
            "as_of_season": [_SEASON],
            "as_of_gw": [1],
            "deadline_utc": [_DEADLINE],
            "target_season": [_SEASON],
            "target_gw": [2],
            "horizon": [1],
            "player_key": [1],
            "team_key": [1],
            "schema_version": [1],
            "points_bin": [1],
            "probability": [1.0],
        }
    ).write_parquet(pred / "predictions" / "points_pmf_gw.parquet")
    (base / "line=primary.json").write_text(
        '{"predict_run_id":"r_empty"}', encoding="utf-8"
    )
    assert (
        mod._pmf_pct(tmp_path, key, picks, realised=10, line="primary", model_id="m")
        is None
    )
    # empty XI → percentile based on realised
    empty_xi = picks.with_columns(pl.lit(False).alias("in_xi"))
    pl.DataFrame(
        {
            "run_id": ["r_empty"],
            "as_of_season": [_SEASON],
            "as_of_gw": [1],
            "deadline_utc": [_DEADLINE],
            "target_season": [_SEASON],
            "target_gw": [1],
            "horizon": [1],
            "player_key": [999],
            "team_key": [1],
            "schema_version": [1],
            "points_bin": [1],
            "probability": [1.0],
        }
    ).write_parquet(pred / "predictions" / "points_pmf_gw.parquet")
    (base / "line=primary.json").write_text(
        '{"predict_run_id":"r_empty"}', encoding="utf-8"
    )
    assert (
        mod._pmf_pct(tmp_path, key, empty_xi, realised=0, line="primary", model_id="m")
        == 0.0
    )
    # XI players missing from PMF → totals stay 0
    assert (
        mod._pmf_pct(tmp_path, key, picks, realised=10, line="primary", model_id="m")
        == 1.0
    )


def test_bootstrap_event_scores_and_rank_change(tmp_path: Path) -> None:
    import gzip
    import json

    from fplt.automation.post_gw import (
        bootstrap_event_scores,
        rank_change_from_history,
    )

    raw = (
        tmp_path
        / "raw"
        / "fpl_api"
        / "season=2024-25"
        / "captured_at=2024-09-01T12-00-00Z"
    )
    raw.mkdir(parents=True)
    payload = {
        "events": [
            {
                "id": 1,
                "deadline_time": "2024-08-16T11:00:00Z",
                "finished": True,
                "data_checked": True,
                "average_entry_score": 42,
                "highest_score": 110,
            }
        ]
    }
    with gzip.open(raw / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    avg, highest = bootstrap_event_scores(tmp_path / "raw", "2024-25", 1)
    assert avg == pytest.approx(42.0)
    assert highest == pytest.approx(110.0)
    assert bootstrap_event_scores(tmp_path / "raw", "2024-25", 99) == (None, None)
    assert bootstrap_event_scores(tmp_path / "raw", "2099-00", 1) == (None, None)
    assert rank_change_from_history(None, 1) is None
    history = {
        "current": [
            {"event": 1, "overall_rank": 100_000},
            {"event": 2, "overall_rank": 80_000},
        ]
    }
    assert rank_change_from_history(history, 2) == pytest.approx(20_000.0)
    assert rank_change_from_history(history, 1) is None
    assert rank_change_from_history({"current": "bad"}, 2) is None


def test_scorecard_rank_context_from_injects(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    decisions = _decisions_for(gw=1)
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        n_fixtures=10,
        push=False,
        notify=False,
        fpl_average=44.0,
        fpl_highest=99.0,
        rank_change=500.0,
    )
    assert result.run_id is not None
    scorecard = pl.read_parquet(run_dir(tmp_path, result.run_id) / "scorecard.parquet")
    assert float(scorecard["fpl_average"][0]) == pytest.approx(44.0)
    assert float(scorecard["fpl_highest"][0]) == pytest.approx(99.0)
    assert float(scorecard["rank_change"][0]) == pytest.approx(500.0)


def test_bootstrap_and_rank_change_edge_paths(tmp_path: Path) -> None:
    import gzip
    import json

    from fplt.automation.post_gw import (
        _optional_float,
        bootstrap_event_scores,
        rank_change_from_history,
    )

    raw = (
        tmp_path
        / "raw"
        / "fpl_api"
        / "season=2024-25"
        / "captured_at=2024-09-02T12-00-00Z"
    )
    raw.mkdir(parents=True)
    # Non-dict payload
    with gzip.open(raw / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump([1, 2, 3], handle)
    assert bootstrap_event_scores(tmp_path / "raw", "2024-25", 1) == (None, None)

    raw2 = (
        tmp_path
        / "raw"
        / "fpl_api"
        / "season=2024-25"
        / "captured_at=2024-09-03T12-00-00Z"
    )
    raw2.mkdir(parents=True)
    with gzip.open(raw2 / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"events": "nope"}, handle)
    assert bootstrap_event_scores(tmp_path / "raw", "2024-25", 1) == (None, None)

    raw3 = (
        tmp_path
        / "raw"
        / "fpl_api"
        / "season=2024-25"
        / "captured_at=2024-09-04T12-00-00Z"
    )
    raw3.mkdir(parents=True)
    with gzip.open(raw3 / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(
            {
                "events": [
                    "skip",
                    {"id": "bad", "average_entry_score": 1},
                    {"id": 1, "average_entry_score": "", "highest_score": "x"},
                ]
            },
            handle,
        )
    avg, hi = bootstrap_event_scores(tmp_path / "raw", "2024-25", 1)
    assert avg is None
    assert hi is None

    assert rank_change_from_history({"current": [{"event": 2}]}, 2) is None
    assert (
        rank_change_from_history(
            {"current": [1, {"event": 2, "overall_rank": "bad"}]}, 2
        )
        is None
    )
    assert (
        rank_change_from_history({"current": [{"event": 5, "overall_rank": 10}]}, 5)
        is None
    )
    assert _optional_float("") is None
    assert _optional_float("nope") is None
    assert _optional_float(3) == pytest.approx(3.0)


@pytest.mark.parametrize(
    ("keys", "expected"),
    [
        ([GWKey(_SEASON, g) for g in range(1, 12)], "1..11"),
        ([GWKey(_SEASON, g) for g in (5, 1, 2, 3, 7, 8)], "1..3,5,7..8"),
        ([GWKey(_SEASON, 4)], "4"),
        ([GWKey("2024-25", 2), GWKey("2025-26", 3)], "2024-25: 2; 2025-26: 3"),
    ],
)
def test_format_gw_ranges(keys: list[GWKey], expected: str) -> None:
    from fplt.automation.post_gw import format_gw_ranges

    assert format_gw_ranges(keys) == expected


def test_run_pending_collapses_no_decision_skips_into_one_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from fplt.automation.post_gw import NoDecisionsError, run_pending_post_gw

    store = _write_gameweeks(tmp_path, checked=[1, 2, 3, 4])

    def fake(data_dir: Path, key: GWKey, **_k: object) -> object:
        if key.gw == 4:
            raise ValueError("real problem")
        raise NoDecisionsError("dc_layered_v4_native", key)

    monkeypatch.setattr("fplt.automation.post_gw.run_post_gw", fake)
    with caplog.at_level(logging.DEBUG, logger="fplt.automation.post_gw"):
        results = run_pending_post_gw(
            tmp_path, store, _build(), ops=_ops(), notify=False, push=False
        )
    assert results == []
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in warnings] == [
        "post_gw: skipped 3 gameweeks (no saved decisions for model "
        "dc_layered_v4_native): 1..3"
    ]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1  # only the genuine failure keeps its traceback
    assert "real problem" in errors[0].getMessage()
    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert len(debug) == 3
    assert debug[0].exc_info is not None


def test_no_decisions_error_is_still_a_value_error() -> None:
    from fplt.automation.post_gw import NoDecisionsError

    err = NoDecisionsError("m", GWKey(_SEASON, 2))
    assert isinstance(err, ValueError)
    assert "no decisions for model_id=m" in str(err)
    assert err.key == GWKey(_SEASON, 2)


def test_n_fixtures_counts_distinct_fixtures_not_snapshot_rows(tmp_path: Path) -> None:
    """Regression: GW13 (10 fixtures, ~6000 snapshot rows) was labelled double."""
    store = _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    fixtures = store.read("fixtures")
    later, latest = (
        fixtures.with_columns(
            (pl.col("available_at") + pl.duration(hours=hours)).alias("available_at")
        )
        for hours in (1, 2)
    )
    store.write("fixtures", pl.concat([fixtures, later, latest]))
    count = post_gw_mod._n_fixtures(store, GWKey(_SEASON, 1))  # pyright: ignore[reportPrivateUsage]
    assert count == 10
    assert classify_gameweek(n_fixtures=count) == "normal"
    assert post_gw_mod._n_fixtures(store, GWKey(_SEASON, 2)) == 0  # pyright: ignore[reportPrivateUsage]


def test_player_names_and_squad_roles(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    names = post_gw_mod._player_names  # pyright: ignore[reportPrivateUsage]
    roles = post_gw_mod._squad_roles  # pyright: ignore[reportPrivateUsage]
    assert names(store, _SEASON) == {}  # no players table
    base = {
        "season": _SEASON,
        "element_id": 1,
        "team_key": 1,
        "position": "MID",
        "source": "fpl_api",
    }
    store.write(
        "players",
        pl.DataFrame(
            [
                {**base, "player_key": 7, "web_name": "Old", "available_at": _TS},
                {
                    **base,
                    "player_key": 7,
                    "web_name": "Barnes",
                    "available_at": datetime(2026, 9, 1, tzinfo=UTC),
                },
                {**base, "player_key": 8, "web_name": "Wirtz", "available_at": _TS},
            ]
        ),
    )
    assert names(store, _SEASON) == {7: "Barnes", 8: "Wirtz"}
    assert names(store, "1999-00") == {}
    picks = pl.DataFrame(
        {
            "player_key": [7, 8, 9],
            "in_xi": [True, False, True],
            "sold": [False, False, True],
        }
    )
    assert roles(picks) == {7: "XI", 8: "bench"}
    assert roles(picks.drop("sold")) == {7: "XI", 8: "bench", 9: "XI"}
    assert roles(pl.DataFrame()) == {}


def test_analysis_version_bump_changes_post_gw_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scoring change must re-score checked GWs, not skip on the old fp."""
    spec = load_model_specs()[_ops().primary_line().spec]
    kwargs = {"spec": spec, "build": _build(), "target_gw": GWKey(_SEASON, 1)}
    before = post_gw_mod.post_gw_fingerprint(data_dir=tmp_path, **kwargs)
    assert post_gw_mod.post_gw_fingerprint(data_dir=tmp_path, **kwargs) == before
    monkeypatch.setattr(
        post_gw_mod,
        "POST_GW_ANALYSIS_VERSION",
        post_gw_mod.POST_GW_ANALYSIS_VERSION + 1,
    )
    assert post_gw_mod.post_gw_fingerprint(data_dir=tmp_path, **kwargs) != before
