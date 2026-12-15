"""Candidate-line decision rows for post_gw line_comparison (#496)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.post_gw import run_pending_post_gw, run_post_gw
from fplt.automation.post_gw_lines import (
    CandidateLines,
    MissingLineOutcomesError,
    PostGwInputError,
    candidate_line_decisions,
    gw_outcomes,
    line_decision_history,
    line_gw_decisions,
    slate_failures,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.optimise.decisions import read_decisions
from fplt.schemas.manifests import RunManifest
from fplt.schemas.plan import DecisionSchema
from fplt.store.official import (
    pointer_path,
    slate_failed_path,
    write_slate_failed_markers,
)
from fplt.store.plan_runs import PLAN_TABLE
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_post_gw import (
    _SEASON,
    _TS,
    _build,
    _decisions_for,
    _ops,
    _write_gameweeks,
)


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_XI_PRIMARY = [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 6]
_XI_CAND = [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8]
_NO_OUTCOMES = pl.DataFrame(
    schema={
        "gw": pl.Int64(),
        "player_key": pl.Int64(),
        "actual_pts": pl.Int64(),
        "actual_minutes": pl.Int64(),
    }
)


def _ops_with(*lines: str) -> ProductionOps:
    base = _ops()
    extra = [
        OfficialLine(line=name, spec="rolling_mean_v1", horizon=3, role="candidate")
        for name in lines
    ]
    return ProductionOps(
        models=base.models,
        plan_horizon=3,
        pipeline=live_pipeline_defaults(model="rolling_mean_v1", horizon=3),
        lines=[*base.lines, *extra],
    )


def _write_outcomes(root: Path, decisions: list[pl.DataFrame], *, dgw: bool) -> None:
    """One outcome row per decision row (two fixtures each when ``dgw``)."""
    rows: list[dict[str, object]] = []
    for frame in decisions:
        for rec in frame.iter_rows(named=True):
            parts = [(rec["actual_pts"], rec["actual_minutes"])]
            if dgw:
                parts = [(rec["actual_pts"] - 1, 45), (1, 45)]
            for i, (pts, minutes) in enumerate(parts):
                rows.append(
                    {
                        "season": rec["season"],
                        "gw": rec["gw"],
                        "fixture_id": rec["gw"] * 100 + i,
                        "player_key": rec["player_key"],
                        "team_key": 1,
                        "pts": pts,
                        "minutes": minutes,
                        "goals": 0,
                        "assists": 0,
                        "clean_sheets": 0,
                        "available_at": _TS,
                        "schema_version": 1,
                        "source": "test",
                    }
                )
    DataStore(root).write("player_fixture_outcomes", pl.DataFrame(rows))


def _write_line(
    root: Path,
    line: str,
    frame: pl.DataFrame,
    *,
    with_plan: bool = True,
    checkpoint: str = "T-90m",
) -> None:
    """Write a plan run + pointer for ``line`` at ``frame``'s GW."""
    gw = int(frame["gw"][0])
    suffix = "" if checkpoint == "T-90m" else f"-{checkpoint}"
    run_id = f"plan-{line}-{gw}{suffix}"
    plan = frame.select(
        "model_id",
        pl.col("season").alias("as_of_season"),
        pl.col("gw").alias("as_of_gw"),
        pl.col("gw").alias("target_gw"),
        pl.lit(0).alias("step"),
        "player_key",
        "position",
        pl.lit(1).alias("team_key"),
        "in_xi",
        "captain",
        "vice",
        "bought",
        "sold",
        "xpts",
        "hit",
        "chip",
    )
    if with_plan:
        path = run_dir(root, run_id) / PLAN_TABLE
        path.parent.mkdir(parents=True, exist_ok=True)
        plan.write_parquet(path)
    ptr = pointer_path(root, season=_SEASON, gw=gw, line=line, checkpoint=checkpoint)
    ptr.parent.mkdir(parents=True, exist_ok=True)
    ptr.write_text(
        json.dumps({"plan_run_id": run_id, "predict_run_id": "p"}), encoding="utf-8"
    )


def _cand(gw: int, xi: list[int], chip: str | None = None) -> pl.DataFrame:
    return _decisions_for(gw=gw, xi_pts=xi, chip=chip).with_columns(
        pl.lit("cand_model").alias("model_id"),
        pl.lit(chip, dtype=pl.Utf8).alias("chip"),
    )


def _cand_lines(root: Path, gw: int, *names: str) -> CandidateLines:
    return candidate_line_decisions(root, _ops_with(*names), GWKey(_SEASON, gw))


def _cand_rows(root: Path, gw: int, *names: str) -> dict[str, pl.DataFrame]:
    out = _cand_lines(root, gw, *names)
    assert out.failures == ()
    return out.decisions


def _only_failure(out: CandidateLines) -> PostGwInputError:
    assert len(out.failures) == 1
    return out.failures[0]


def test_candidate_rows_from_pointer_and_outcomes(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1, 2])
    frames = [_cand(1, _XI_CAND), _cand(2, _XI_CAND, chip="bboost")]
    _write_outcomes(tmp_path, frames, dgw=False)
    for frame in frames:
        _write_line(tmp_path, "cand", frame)
    out = _cand_rows(tmp_path, 2, "cand")
    assert set(out) == {"cand"}  # primary is never read here
    rows = out["cand"]
    DecisionSchema.validate(rows)
    assert sorted(rows["gw"].unique().to_list()) == [1, 2]
    assert rows.filter(pl.col("gw") == 2)["chip"][0] == "bboost"
    assert int(rows.filter(pl.col("gw") == 1)["actual_pts"].sum()) == int(
        frames[0]["actual_pts"].sum()
    )
    # Through-GW ceiling: the GW2 plan is ignored when analysing GW1.
    assert _cand_rows(tmp_path, 1, "cand")["cand"]["gw"].unique().to_list() == [1]


def test_double_gameweek_sums_fixtures(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=True)
    _write_line(tmp_path, "cand", frame)
    rows = _cand_rows(tmp_path, 1, "cand")["cand"]
    assert rows["actual_pts"].sum() == frame["actual_pts"].sum()
    assert set(rows["actual_minutes"].to_list()) == {90}


def _break_gw2(root: Path, case: str, frame: pl.DataFrame) -> None:
    """Write line ``cand`` GW2 inputs broken in the way ``case`` names."""
    ptr = pointer_path(root, season=_SEASON, gw=2, line="cand")
    if case == "no_pointer":
        return
    if case == "no_plan":
        _write_line(root, "cand", frame, with_plan=False)
    elif case == "not_json":
        _write_line(root, "cand", frame)
        ptr.write_text("not json", encoding="utf-8")
    elif case == "no_plan_run_id":
        _write_line(root, "cand", frame)
        ptr.write_text(json.dumps({"predict_run_id": "p"}), encoding="utf-8")
    elif case == "no_step0":
        _write_line(root, "cand", frame.with_columns(pl.lit(9).alias("gw")))
        ptr9 = pointer_path(root, season=_SEASON, gw=9, line="cand")
        ptr.parent.mkdir(parents=True, exist_ok=True)
        ptr.write_text(ptr9.read_text(encoding="utf-8"), encoding="utf-8")
        ptr9.unlink()
    else:  # bad_schema
        _write_line(root, "cand", frame.with_columns(pl.lit("XX").alias("position")))


@pytest.mark.parametrize(
    ("case", "source"),
    [
        ("no_pointer", "pointer"),
        ("not_json", "pointer"),
        ("no_plan_run_id", "pointer"),
        ("no_plan", "plan"),
        ("no_step0", "plan"),
        ("bad_schema", "DecisionSchema"),
    ],
)
def test_broken_candidate_input_fails_and_keeps_other_lines(
    tmp_path: Path, case: str, source: str
) -> None:
    """Regression (F7): each of these used to be skipped with a log line.

    A missing or unreadable GW2 pointer / plan or schema-invalid rows silently
    dropped the GW from the line's history, so its line comparison was wrong
    and nothing failed. Now the line fails with a named error and the other
    lines still load.
    """
    _write_gameweeks(tmp_path, checked=[1, 2, 3])
    cand = [_cand(g, _XI_CAND) for g in (1, 2, 3)]
    good = [_cand(g, _XI_PRIMARY) for g in (1, 2, 3)]
    _write_outcomes(tmp_path, cand, dgw=False)
    for gw in (1, 3):
        _write_line(tmp_path, "cand", cand[gw - 1])
    for frame in good:
        _write_line(tmp_path, "good", frame)
    _break_gw2(tmp_path, case, cand[1])
    out = _cand_lines(tmp_path, 3, "cand", "good")
    err = _only_failure(out)
    assert (err.line, err.key, err.source) == ("cand", GWKey(_SEASON, 2), source)
    assert f"line=cand season={_SEASON} gw=2 source={source}" in str(err)
    assert set(out.decisions) == {"good"}
    assert out.decisions["good"]["gw"].unique().sort().to_list() == [1, 2, 3]


def test_line_added_mid_season_and_blank_gw_are_not_gaps(tmp_path: Path) -> None:
    """History starts at the first pointer; blank GWs have no gameweeks row."""
    _write_gameweeks(tmp_path, checked=[1, 2, 4])  # GW3 blank: no row at all
    frames = [_cand(g, _XI_CAND) for g in (2, 4)]
    _write_outcomes(tmp_path, frames, dgw=False)
    for frame in frames:
        _write_line(tmp_path, "cand", frame)
    out = _cand_rows(tmp_path, 4, "cand", "ghost")
    assert set(out) == {"cand"}  # "ghost" has no pointers at all: not live yet
    assert out["cand"]["gw"].unique().sort().to_list() == [2, 4]
    assert _cand_rows(tmp_path, 1, "cand") == {}  # before its first pointer


def test_no_outcomes_table_fails_line(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    _write_line(tmp_path, "cand", _cand(1, _XI_CAND))
    err = _only_failure(_cand_lines(tmp_path, 1, "cand"))
    assert err.source == "player_fixture_outcomes"


def test_pointer_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(PostGwInputError, match="source=pointer: no pointer at"):
        line_gw_decisions(
            tmp_path, GWKey(_SEASON, 1), line="cand", outcomes=_NO_OUTCOMES
        )


def _write_fixtures(root: Path, rows: list[tuple[int, int, int, int, int]]) -> None:
    """Staged fixtures ``(fixture_id, gw, home, away, capture day)``."""
    DataStore(root).write(
        "fixtures",
        pl.DataFrame(
            [
                {
                    "season": _SEASON,
                    "fixture_id": fid,
                    "gw": gw,
                    "team_h_key": home,
                    "team_a_key": away,
                    "kickoff_time": _TS,
                    "team_h_score": 1,
                    "team_a_score": 0,
                    "finished": True,
                    "available_at": _TS.replace(day=day),
                    "source": "fpl_api",
                }
                for fid, gw, home, away, day in rows
            ]
        ),
    )


def _line_missing_player_1(root: Path) -> None:
    """GW1 line ``cand`` (every plan row at club 1); player 1 has no outcome."""
    _write_gameweeks(root, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(root, [frame.filter(pl.col("player_key") != 1)], dgw=False)
    _write_line(root, "cand", frame)


def test_blank_player_without_outcome_gets_zero(tmp_path: Path) -> None:
    """Club 1 has no GW1 fixture: no outcome row is a true blank."""
    _line_missing_player_1(tmp_path)
    _write_fixtures(tmp_path, [(1, 1, 3, 4, 1)])
    rows = _cand_rows(tmp_path, 1, "cand")["cand"]
    blank = rows.filter(pl.col("player_key") == 1)
    assert blank["actual_pts"].to_list() == [0] * blank.height
    assert blank["actual_minutes"].to_list() == [0] * blank.height


def test_missing_outcome_for_a_club_that_played_raises(tmp_path: Path) -> None:
    """Regression (``meaning``): club 1 played GW1, player 1 has no outcome.

    He used to be scored 0 points / 0 minutes, i.e. as not having played.
    """
    _line_missing_player_1(tmp_path)
    _write_fixtures(tmp_path, [(1, 1, 1, 2, 1)])
    err = _only_failure(_cand_lines(tmp_path, 1, "cand"))
    assert isinstance(err, MissingLineOutcomesError)
    assert (err.line, err.key, err.source) == (
        "cand",
        GWKey(_SEASON, 1),
        "player_fixture_outcomes",
    )
    assert err.player_keys == [1]
    assert f"line=cand season={_SEASON} gw=1" in str(err)
    assert "player_key [1]" in str(err)


def test_fixture_moved_out_of_the_gameweek_is_a_blank(tmp_path: Path) -> None:
    """The newest capture of fixture 1 puts it in GW2, so GW1 was a blank."""
    _line_missing_player_1(tmp_path)
    _write_fixtures(tmp_path, [(1, 1, 1, 2, 1), (1, 2, 1, 2, 5), (2, 1, 3, 4, 1)])
    rows = _cand_rows(tmp_path, 1, "cand")["cand"]
    assert rows.filter(pl.col("player_key") == 1)["actual_minutes"][0] == 0


def test_missing_outcome_without_fixtures_fails_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No fixture rows: a blank cannot be told from a missing outcome."""
    _line_missing_player_1(tmp_path)
    err = _only_failure(_cand_lines(tmp_path, 1, "cand"))
    assert err.source == "fixtures"
    assert "player_key [1]" in str(err)
    real = DataStore.read

    def boom(self: DataStore, name: str) -> pl.DataFrame:
        if name == "fixtures":
            raise OSError("disk")
        return real(self, name)

    monkeypatch.setattr(DataStore, "read", boom)
    assert _only_failure(_cand_lines(tmp_path, 1, "cand")).source == "fixtures"


def test_unreadable_fixtures_do_not_fail_complete_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=False)
    _write_line(tmp_path, "cand", frame)
    real = DataStore.read

    def boom(self: DataStore, name: str) -> pl.DataFrame:
        if name == "fixtures":
            raise OSError("disk")
        return real(self, name)

    monkeypatch.setattr(DataStore, "read", boom)
    assert _cand_rows(tmp_path, 1, "cand")["cand"].height == frame.height


def test_malformed_fixtures_fail_line(tmp_path: Path) -> None:
    _line_missing_player_1(tmp_path)
    with pytest.raises(PostGwInputError) as exc:
        line_gw_decisions(
            tmp_path,
            GWKey(_SEASON, 1),
            line="cand",
            outcomes=gw_outcomes(DataStore(tmp_path), GWKey(_SEASON, 1)),
            fixtures=pl.DataFrame({"gw": [1]}),
        )
    assert exc.value.source == "fixtures"


def _post(root: Path, ops: ProductionOps, **kw: object) -> Path:
    res = run_post_gw(
        root,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=ops,
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
        **kw,  # type: ignore[arg-type]
    )
    assert res.run_id is not None
    return run_dir(root, res.run_id)


def test_post_gw_scores_candidate_and_is_deterministic(tmp_path: Path) -> None:
    frame = _cand(1, _XI_CAND)
    outs = []
    for name in ("a", "b"):
        root = tmp_path / name
        root.mkdir()
        _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
        _write_outcomes(root, [frame], dgw=False)
        _write_line(root, "cand", frame)
        outs.append(_post(root, _ops_with("cand")))
    cmp = pl.read_parquet(outs[0] / "line_comparison.parquet")
    row = cmp.filter((pl.col("line") == "cand") & (~pl.col("chip_adjusted"))).row(
        0, named=True
    )
    assert int(row["weekly_diff"]) == 4  # captain x2
    assert cmp.equals(pl.read_parquet(outs[1] / "line_comparison.parquet"))


def test_primary_only_output_unchanged(tmp_path: Path) -> None:
    """Primary-only config: default (None) equals explicit ``{}`` (pre-#496)."""
    runs = []
    for name, extra in (("x", {}), ("y", {"line_decisions": {}})):
        root = tmp_path / name
        root.mkdir()
        _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
        runs.append(_post(root, _ops(), **extra))
    for table in ("line_comparison", "scorecard", "forecast_scores", "attribution"):
        left = pl.read_parquet(runs[0] / f"{table}.parquet")
        assert left.equals(pl.read_parquet(runs[1] / f"{table}.parquet"))
    assert set(pl.read_parquet(runs[0] / "line_comparison.parquet")["line"]) == {
        "primary"
    }


def test_candidate_without_data_leaves_primary_comparison(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    run = _post(tmp_path, _ops_with("cand"))  # candidate configured, no pointer
    cmp = pl.read_parquet(run / "line_comparison.parquet")
    assert set(cmp["line"]) == {"primary"}


def test_post_gw_writes_other_lines_and_reports_failed_line(tmp_path: Path) -> None:
    """F7: a broken candidate is named in ``failures``; the run is still written."""
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=False)
    _write_line(tmp_path, "cand", frame, with_plan=False)
    _write_line(tmp_path, "good", frame)
    res = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops_with("cand", "good"),
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    assert [(e.line, e.source) for e in res.failures] == [("cand", "plan")]
    cmp = pl.read_parquet(run_dir(tmp_path, res.run_id) / "line_comparison.parquet")
    assert set(cmp["line"]) == {"primary", "good"}


def test_run_pending_records_broken_primary_history(tmp_path: Path) -> None:
    """F7: a broken primary pointer history writes no run and is returned."""
    _write_gameweeks(tmp_path, checked=[1, 2], n_fixtures_by_gw={1: 10, 2: 10})
    frames = [_cand(g, _XI_PRIMARY) for g in (1, 2)]
    _write_outcomes(tmp_path, frames, dgw=False)
    _write_line(tmp_path, "primary", frames[0])  # GW2 pointer missing
    assert read_decisions(tmp_path).is_empty()
    results = run_pending_post_gw(
        tmp_path,
        DataStore(tmp_path),
        _build(),
        ops=_ops(),
        notify=False,
        push=False,
        line_decisions={},
    )
    by_gw = {item.key.gw: item for item in results}
    assert by_gw[1].run_id is not None
    assert by_gw[1].failures == ()
    failed = by_gw[2]
    assert failed.run_id is None
    assert not failed.skipped
    assert [(e.line, e.key.gw, e.source) for e in failed.failures] == [
        ("primary", 2, "pointer")
    ]


def test_run_pending_threads_line_decisions(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    results = run_pending_post_gw(
        tmp_path,
        DataStore(tmp_path),
        _build(),
        ops=_ops(),
        notify=False,
        push=False,
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        line_decisions={"manual": _cand(1, _XI_CAND)},
    )
    assert len(results) == 1
    assert results[0].run_id is not None
    cmp = pl.read_parquet(
        run_dir(tmp_path, results[0].run_id) / "line_comparison.parquet"
    )
    assert "manual" in set(cmp["line"])


def test_unreadable_gameweeks_fails_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(self: DataStore, name: str) -> pl.DataFrame:
        raise OSError(name)

    monkeypatch.setattr(DataStore, "read", boom)
    err = _only_failure(_cand_lines(tmp_path, 1, "cand"))
    assert (err.line, err.source) == ("cand", "gameweeks")


def _fail_slate(root: Path, gw: int, *lines: str) -> None:
    write_slate_failed_markers(
        root,
        season=_SEASON,
        gw=gw,
        lines=list(lines),
        reason="official slate T-90m: build lacks match_odds",
        missing_tables=["match_odds"],
        failed_at=_TS,
    )


def test_slate_failed_gw_is_no_decision_not_a_gap(tmp_path: Path) -> None:
    """Owner decision 2026-12-06: a failed T-90m slate is "no decision".

    Without the marker, the GW2 gap would fail the line on GW2 and on every
    later GW forever (see the ``no_pointer`` case above, which still fails).
    """
    _write_gameweeks(tmp_path, checked=[1, 2, 3])
    cand = [_cand(g, _XI_CAND) for g in (1, 2, 3)]
    _write_outcomes(tmp_path, cand, dgw=False)
    for gw in (1, 3):
        _write_line(tmp_path, "cand", cand[gw - 1])
    _fail_slate(tmp_path, 2, "cand")
    rows = _cand_rows(tmp_path, 3, "cand")["cand"]
    assert rows["gw"].unique().sort().to_list() == [1, 3]
    markers = slate_failures(tmp_path, GWKey(_SEASON, 3))
    assert [(m.line, m.gw, m.missing_tables) for m in markers] == [
        ("cand", 2, ["match_odds"])
    ]


def test_plan_checkpoint_marker_resolves_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (workflow): T-6h ``line=*.json`` is a marker, not a pointer.

    GW15 2026-27 fell back to T-6h and then failed with ``KeyError: plan_run_id``.
    The marker records that a plan existed. The plan is the newest succeeded
    one for the line that finished before the marker was written.
    """
    from datetime import UTC, datetime

    _write_gameweeks(tmp_path, checked=[2])
    frame = _cand(2, _XI_CAND, chip="bboost")
    _write_outcomes(tmp_path, [frame], dgw=False)
    _write_line(tmp_path, "primary", frame, checkpoint="T-6h")
    written = datetime(2024, 9, 2, tzinfo=UTC)
    pointer_path(
        tmp_path, season=_SEASON, gw=2, line="primary", checkpoint="T-6h"
    ).write_text(
        json.dumps(
            {
                "checkpoint": "T-6h",
                "line": "primary",
                "kind": "plan_checkpoint",
                "written_at": written.isoformat(),
            }
        ),
        encoding="utf-8",
    )
    catalog = pl.DataFrame(
        [
            {
                "run_id": "plan-primary-2-T-6h",
                "run_type": "plan",
                "status": "succeeded",
                "spec_label": "rolling_mean_v1",
                "line": "primary",
                "as_of_season": _SEASON,
                "as_of_gw": 2,
                "plan_horizon": 3,
                "horizon": 3,
                "finished_at": datetime(2024, 9, 1, tzinfo=UTC),
                "parent_run_id": "predict-1",
            }
        ]
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw_lines._plan_catalog", lambda _data_dir: catalog
    )
    monkeypatch.setattr("fplt.automation.post_gw_lines.load_production_ops", _ops)
    history = line_decision_history(tmp_path, GWKey(_SEASON, 2), line="primary")
    assert history is not None
    assert history["gw"].unique().to_list() == [2]
    assert history["chip"].to_list() == ["bboost"] * 15


def _marker_file(root: Path, line: str = "primary") -> Path:
    path = pointer_path(root, season=_SEASON, gw=2, line=line, checkpoint="T-6h")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "checkpoint": "T-6h",
                "line": line,
                "kind": "plan_checkpoint",
                "written_at": "2024-09-02T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    return path


def test_plan_marker_rejects_a_non_object_and_a_wrong_line(tmp_path: Path) -> None:
    from fplt.automation.post_gw_lines import _plan_run_id

    blob = tmp_path / "line.json"
    blob.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        _plan_run_id(tmp_path, blob, GWKey(_SEASON, 2), "primary")
    path = _marker_file(tmp_path, "other")
    with pytest.raises(ValueError, match="line=other"):
        _plan_run_id(tmp_path, path, GWKey(_SEASON, 2), "primary")


def test_plan_marker_names_an_unknown_line_and_a_missing_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.post_gw_lines import _plan_run_id

    path = _marker_file(tmp_path)
    cand_only = _ops().model_copy(
        update={
            "lines": [
                OfficialLine(
                    line="cand", spec="rolling_mean_v1", horizon=3, role="candidate"
                )
            ]
        }
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw_lines.load_production_ops", lambda: cand_only
    )
    with pytest.raises(ValueError, match="not in configs/ops/production.yaml"):
        _plan_run_id(tmp_path, path, GWKey(_SEASON, 2), "primary")
    monkeypatch.setattr("fplt.automation.post_gw_lines.load_production_ops", _ops)
    monkeypatch.setattr(
        "fplt.automation.post_gw_lines._plan_catalog",
        lambda _data_dir: pl.DataFrame(
            schema={
                "run_type": pl.Utf8(),
                "status": pl.Utf8(),
                "line": pl.Utf8(),
                "spec_label": pl.Utf8(),
                "as_of_season": pl.Utf8(),
                "as_of_gw": pl.Int64(),
                "plan_horizon": pl.Int64(),
                "horizon": pl.Int64(),
                "parent_run_id": pl.Utf8(),
                "finished_at": pl.Datetime(time_zone="UTC"),
                "run_id": pl.Utf8(),
            }
        ),
    )
    with pytest.raises(ValueError, match="cannot resolve T-6h"):
        _plan_run_id(tmp_path, path, GWKey(_SEASON, 2), "primary")


def test_plan_catalog_unions_local_rows_with_the_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.post_gw_lines import _plan_catalog
    from fplt.store.catalog import empty_runs_catalog

    local = pl.DataFrame({"run_id": ["local"]})
    remote = pl.DataFrame({"run_id": ["remote"]})
    monkeypatch.setattr("fplt.store.catalog.read_runs_catalog", lambda _d: local)
    monkeypatch.setattr(
        "fplt.automation.plan_index.fetch_remote_plan_catalog", lambda: remote
    )
    assert _plan_catalog(tmp_path)["run_id"].to_list() == ["remote", "local"]
    monkeypatch.setattr(
        "fplt.store.catalog.read_runs_catalog", lambda _d: empty_runs_catalog()
    )
    assert _plan_catalog(tmp_path)["run_id"].to_list() == ["remote"]
    monkeypatch.setattr("fplt.store.catalog.read_runs_catalog", lambda _d: local)
    monkeypatch.setattr(
        "fplt.automation.plan_index.fetch_remote_plan_catalog",
        lambda: empty_runs_catalog(),
    )
    assert _plan_catalog(tmp_path)["run_id"].to_list() == ["local"]


def test_missing_plan_is_pulled_and_a_miss_on_every_bucket_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.post_gw_lines import _ensure_plan_local
    from fplt.data.remote import Remote, RemoteError

    lab = Remote(target="lab", kind="lab", env={})
    data = Remote(target="data", kind="data", env={})
    monkeypatch.setattr(
        "fplt.automation.plan_index.plan_index_remotes", lambda: [lab, data]
    )

    def pull(remote: Remote, _prefix: str, dest: Path) -> list[Path]:
        if remote.kind == "lab":
            raise RemoteError("not in lab")
        table = dest / "plans" / "plan.parquet"
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_bytes(b"plan")
        return [table]

    monkeypatch.setattr("fplt.data.remote.pull", pull)
    _ensure_plan_local(tmp_path, "r_plan")
    assert (tmp_path / "runs" / "run=r_plan" / "plans" / "plan.parquet").is_file()

    monkeypatch.setattr(
        "fplt.data.remote.pull",
        lambda *_a, **_k: (_ for _ in ()).throw(RemoteError("gone")),
    )
    with pytest.raises(ValueError, match="was not found"):
        _ensure_plan_local(tmp_path, "r_missing")


def test_missed_t90_uses_earlier_plan_checkpoint(tmp_path: Path) -> None:
    """Regression (workflow): a T-90m slate that dies before writing anything.

    GW15 2026-27's slate raised on match_odds coverage and the deadline then
    passed, so no T-90m pointer will ever appear. The T-6h plan is the
    decision that was published; post_gw must score it instead of failing
    every later tick.
    """
    _write_gameweeks(tmp_path, checked=[1, 2])
    early = _cand(1, _XI_CAND)
    late = _cand(2, _XI_CAND, chip="bboost")
    _write_outcomes(tmp_path, [early, late], dgw=False)
    _write_line(tmp_path, "cand", early)
    _write_line(tmp_path, "cand", late, checkpoint="T-6h")
    rows = _cand_rows(tmp_path, 2, "cand")["cand"]
    assert rows["gw"].unique().sort().to_list() == [1, 2]
    assert rows.filter(pl.col("gw") == 2)["chip"].to_list() == ["bboost"] * 15


def test_missed_t90_with_no_earlier_plan_is_skipped(tmp_path: Path) -> None:
    """A line with no plan at all for that GW is 'no decision', not a failure.

    Nothing was recorded under T-90m, so this is not a lost pointer.
    """
    _write_gameweeks(tmp_path, checked=[1, 2])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame, _cand(2, _XI_CAND)], dgw=False)
    _write_line(tmp_path, "cand", frame)
    rows = _cand_rows(tmp_path, 2, "cand")["cand"]
    assert rows["gw"].unique().to_list() == [1]


def test_t6h_does_not_hide_a_lost_t90_pointer(tmp_path: Path) -> None:
    """Another line's T-90m pointer means this line's gap is still a failure."""
    _write_gameweeks(tmp_path, checked=[1, 2])
    cand = [_cand(g, _XI_CAND) for g in (1, 2)]
    _write_outcomes(tmp_path, cand, dgw=False)
    _write_line(tmp_path, "cand", cand[0])
    _write_line(tmp_path, "cand", cand[1], checkpoint="T-6h")
    _write_line(tmp_path, "other", cand[1])
    err = _only_failure(_cand_lines(tmp_path, 2, "cand"))
    assert (err.line, err.key.gw, err.source) == ("cand", 2, "pointer")


def test_slate_failed_marker_for_another_line_does_not_cover_gap(
    tmp_path: Path,
) -> None:
    """A GW with neither pointer nor marker for the line still raises."""
    _write_gameweeks(tmp_path, checked=[1, 2])
    cand = [_cand(g, _XI_CAND) for g in (1, 2)]
    _write_outcomes(tmp_path, cand, dgw=False)
    _write_line(tmp_path, "cand", cand[0])
    _fail_slate(tmp_path, 2, "other")
    err = _only_failure(_cand_lines(tmp_path, 2, "cand"))
    assert (err.line, err.key.gw, err.source) == ("cand", 2, "pointer")


def test_pointer_wins_over_slate_failed_marker(tmp_path: Path) -> None:
    """A retry that succeeded after a failed attempt leaves both files."""
    _write_gameweeks(tmp_path, checked=[1])
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=False)
    _fail_slate(tmp_path, 1, "cand")
    _write_line(tmp_path, "cand", frame)
    assert _cand_rows(tmp_path, 1, "cand")["cand"]["gw"].to_list() == [1] * 15
    assert slate_failures(tmp_path, GWKey(_SEASON, 1)) == ()


def test_slate_failures_ordered_and_capped_at_key(tmp_path: Path) -> None:
    for gw, lines in ((5, ("b", "a")), (2, ("c",)), (9, ("a",))):
        _fail_slate(tmp_path, gw, *lines)
    write_slate_failed_markers(  # another checkpoint is not read
        tmp_path, season=_SEASON, gw=3, lines=["x"], reason="r", checkpoint="T-6h"
    )
    got = slate_failures(tmp_path, GWKey(_SEASON, 5))
    assert [(m.gw, m.line) for m in got] == [(2, "c"), (5, "a"), (5, "b")]
    assert slate_failures(tmp_path, GWKey("2025-26", 38)) == ()


def test_unreadable_slate_failed_marker_raises(tmp_path: Path) -> None:
    path = slate_failed_path(tmp_path, season=_SEASON, gw=4, line="cand")
    path.parent.mkdir(parents=True)
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(PostGwInputError) as info:
        slate_failures(tmp_path, GWKey(_SEASON, 4))
    assert (info.value.line, info.value.key.gw, info.value.source) == (
        "cand",
        4,
        "slate_failed",
    )


def test_post_gw_records_no_decision_line(tmp_path: Path) -> None:
    """The marked candidate is left out, named in the result and manifest."""
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    frame = _cand(1, _XI_CAND)
    _write_outcomes(tmp_path, [frame], dgw=False)
    _write_line(tmp_path, "good", frame)
    _fail_slate(tmp_path, 1, "cand")
    res = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 1),
        build=_build(),
        ops=_ops_with("cand", "good"),
        decisions=_decisions_for(gw=1, xi_pts=_XI_PRIMARY),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    assert res.failures == ()
    assert [(m.line, m.gw) for m in res.no_decision] == [("cand", 1)]
    out = run_dir(tmp_path, res.run_id)
    assert set(pl.read_parquet(out / "line_comparison.parquet")["line"]) == {
        "primary",
        "good",
    }
    manifest = RunManifest.model_validate_json(
        (out / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest.tags["no_decision"] == "cand@1"


def test_run_pending_skips_primary_slate_failed_gw(tmp_path: Path) -> None:
    """Primary pointer history with a failed-slate GW2 still scores GW3."""
    _write_gameweeks(
        tmp_path, checked=[1, 2, 3], n_fixtures_by_gw={1: 10, 2: 10, 3: 10}
    )
    frames = [_cand(g, _XI_PRIMARY) for g in (1, 2, 3)]
    _write_outcomes(tmp_path, frames, dgw=False)
    for gw in (1, 3):
        _write_line(tmp_path, "primary", frames[gw - 1])
    _fail_slate(tmp_path, 2, "primary")
    results = run_pending_post_gw(
        tmp_path,
        DataStore(tmp_path),
        _build(),
        ops=_ops(),
        notify=False,
        push=False,
        line_decisions={},
    )
    by_gw = {item.key.gw: item for item in results}
    assert set(by_gw) == {1, 3}  # GW2: no decision, so no run (not a failure)
    assert all(item.failures == () for item in results)
    assert by_gw[1].no_decision == ()
    assert [(m.line, m.gw) for m in by_gw[3].no_decision] == [("primary", 2)]
    std = pl.read_parquet(
        run_dir(tmp_path, str(by_gw[3].run_id)) / "season_to_date.parquet"
    )
    assert int(std["gameweeks"][0]) == 2
