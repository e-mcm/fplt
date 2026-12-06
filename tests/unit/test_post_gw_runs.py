"""Season-to-date readers count each GW once: newest succeeded post_gw run wins.

Regression for the double count: each ``POST_GW_ANALYSIS_VERSION`` bump
re-scores checked GWs as new write-once runs, and the prior readers summed
every run's rows.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fplt.automation import post_gw as post_gw_mod
from fplt.automation import post_gw_points as pts
from fplt.store.post_gw_runs import newest_run_rows, succeeded_post_gw_run_ids
from fplt.store.runs import run_dir
from fplt.types import GWKey
from fplt.ui.data import DashboardStore
from fplt.ui.pages.last_week import _prior_forecast_scores as ui_prior_scores
from tests.builders import write_test_post_gw_run

_SEASON = "2026-27"
_OLD = "r_20261101T120000Z_aaaaaa"  # first scoring of GW1
_GW2 = "r_20261108T120000Z_bbbbbb"  # GW2
_NEW = "r_20261120T120000Z_cccccc"  # GW1 re-scored after a version bump
_FAILED = "r_20261121T120000Z_dddddd"  # later GW1 re-score that failed
_RUNNING = "r_20261122T120000Z_eeeeee"  # later GW1 re-score never finished


def _scores(gw: int, tag: float, *, model_id: str = "m", n: int = 2) -> pl.DataFrame:
    """Forecast-score-shaped rows; ``mu_hat`` tags the run they came from."""
    return pl.DataFrame(
        {
            "model_id": [model_id] * n,
            "season": [_SEASON] * n,
            "gw": [gw] * n,
            "player_key": list(range(1, n + 1)),
            "fixture_id": [gw * 10] * n,
            "line": ["primary"] * n,
            "mu_hat": [tag] * n,
        }
    )


def _seed(data_dir: Path, name: str, *, extra: bool = True) -> None:
    """GW1 scored twice (old, then re-score) and GW2 once; plus junk runs."""
    write_test_post_gw_run(
        data_dir, run_id=_OLD, season=_SEASON, gw=1, tables={name: _scores(1, 1.0)}
    )
    write_test_post_gw_run(
        data_dir, run_id=_GW2, season=_SEASON, gw=2, tables={name: _scores(2, 2.0)}
    )
    write_test_post_gw_run(
        data_dir, run_id=_NEW, season=_SEASON, gw=1, tables={name: _scores(1, 9.0)}
    )
    if not extra:
        return
    for run_id, status in ((_FAILED, "failed"), (_RUNNING, "running")):
        write_test_post_gw_run(
            data_dir,
            run_id=run_id,
            season=_SEASON,
            gw=1,
            tables={name: _scores(1, 66.0)},
            status=status,
        )


def _assert_counted_once(frame: pl.DataFrame) -> None:
    assert frame.height == 4  # 2 rows x GW1 + 2 rows x GW2, not 6
    by_gw = dict(frame.group_by("gw").agg(pl.col("mu_hat").unique()).iter_rows())
    assert by_gw == {1: [9.0], 2: [2.0]}  # GW1 from the newest succeeded run


def test_prior_forecast_scores_counts_rescored_gw_once(tmp_path: Path) -> None:
    _seed(tmp_path, "forecast_scores")
    prior = post_gw_mod._prior_forecast_scores(
        tmp_path, GWKey(_SEASON, 3), model_id="m"
    )
    _assert_counted_once(prior)
    # Only earlier GWs: at GW2 just the re-scored GW1 rows.
    at_gw2 = post_gw_mod._prior_forecast_scores(
        tmp_path, GWKey(_SEASON, 2), model_id="m"
    )
    assert at_gw2["mu_hat"].to_list() == [9.0, 9.0]


def test_prior_line_forecast_scores_counts_rescored_gw_once(tmp_path: Path) -> None:
    _seed(tmp_path, post_gw_mod.LINE_FORECAST_SCORES_FILE)
    prior = post_gw_mod._prior_forecast_scores(
        tmp_path,
        GWKey(_SEASON, 3),
        model_id="m",
        filename=post_gw_mod.LINE_FORECAST_SCORES_FILE,
    )
    _assert_counted_once(prior)


def test_prior_point_scores_counts_rescored_gw_once(tmp_path: Path) -> None:
    _seed(tmp_path, pts.POINT_SCORES_FILE)
    _assert_counted_once(pts._prior_point_scores(tmp_path, GWKey(_SEASON, 3)))


def test_prior_readers_skip_runs_without_the_file(tmp_path: Path) -> None:
    write_test_post_gw_run(
        tmp_path, run_id=_OLD, season=_SEASON, gw=1, tables={"scorecard": _scores(1, 1)}
    )
    key = GWKey(_SEASON, 3)
    assert post_gw_mod._prior_forecast_scores(tmp_path, key, model_id="m").is_empty()
    assert pts._prior_point_scores(tmp_path, key).is_empty()


def test_ui_season_to_date_counts_rescored_gw_once(tmp_path: Path) -> None:
    _seed(tmp_path, "scorecard")
    fs_dir = tmp_path / "fs"
    _seed(fs_dir, "forecast_scores")
    store = DashboardStore(tmp_path)
    _assert_counted_once(store.post_gw_scorecards(season=_SEASON, through_gw=3))
    through_1 = store.post_gw_scorecards(season=_SEASON, through_gw=1)
    assert through_1["mu_hat"].to_list() == [9.0, 9.0]
    assert store.post_gw_scorecards(season="2025-26", through_gw=3).is_empty()
    _assert_counted_once(
        ui_prior_scores(DashboardStore(fs_dir), season=_SEASON, through_gw=3)
    )


def test_succeeded_post_gw_run_ids_filters_and_orders(tmp_path: Path) -> None:
    assert succeeded_post_gw_run_ids(tmp_path) == []  # no runs/ yet
    _seed(tmp_path, "forecast_scores")
    write_test_post_gw_run(
        tmp_path,
        run_id="r_20261123T120000Z_ffffff",
        season=_SEASON,
        gw=1,
        tables={},
        purpose="",  # a succeeded non-post_gw run
    )
    # _SUCCESS present but the manifest still says running: not counted.
    odd = write_test_post_gw_run(
        tmp_path,
        run_id="r_20261124T120000Z_abcdef",
        season=_SEASON,
        gw=1,
        tables={},
        status="running",
    )
    (odd / "_SUCCESS").write_text("", encoding="utf-8")
    # _SUCCESS with a missing or invalid manifest: skipped.
    broken = run_dir(tmp_path, "r_20261125T120000Z_000000")
    broken.mkdir()
    (broken / "_SUCCESS").write_text("", encoding="utf-8")
    bad = run_dir(tmp_path, "r_20261126T120000Z_111111")
    bad.mkdir()
    (bad / "_SUCCESS").write_text("", encoding="utf-8")
    (bad / "manifest.json").write_text("{}", encoding="utf-8")
    assert succeeded_post_gw_run_ids(tmp_path) == [_OLD, _GW2, _NEW]


def test_newest_run_rows_keeps_newest_run_per_key() -> None:
    assert newest_run_rows([]).is_empty()
    assert newest_run_rows([(_OLD, _scores(1, 1.0).clear())]).is_empty()
    other = _scores(1, 5.0, model_id="other")
    frames = [
        (_OLD, pl.concat([_scores(1, 1.0), other])),
        (_GW2, _scores(2, 2.0)),
        (_NEW, _scores(1, 9.0)),
    ]
    got = newest_run_rows(frames)  # rank order: the last run wins
    assert got.columns == _scores(1, 0.0).columns
    grouped = got.group_by("model_id", "gw").agg(pl.col("mu_hat").unique())
    keyed = {(m, gw): mu for m, gw, mu in grouped.iter_rows()}
    # Another model's GW1 rows only exist in the old run, so they stay.
    assert keyed == {("m", 1): [9.0], ("m", 2): [2.0], ("other", 1): [5.0]}
    by_line = newest_run_rows(frames, keys=("season", "gw", "line"))
    assert by_line.filter(pl.col("gw") == 1)["mu_hat"].to_list() == [9.0, 9.0]


def test_newest_run_rows_ranks_by_position_not_run_id() -> None:
    """Callers pass rank order; a lower-ranked newer run id loses (#40)."""
    got = newest_run_rows([(_NEW, _scores(1, 9.0)), (_OLD, _scores(1, 1.0))])
    assert set(got["mu_hat"]) == {1.0}


def test_live_post_gw_run_beats_newer_replay(tmp_path: Path) -> None:
    """A live GW score is never replaced by a later replay of that GW (#40)."""
    from fplt.store.runs import REPLAY_SOURCE, SOURCE_TAG

    name = "forecast_scores"
    write_test_post_gw_run(
        tmp_path, run_id=_OLD, season=_SEASON, gw=1, tables={name: _scores(1, 1.0)}
    )
    replay = {SOURCE_TAG: REPLAY_SOURCE}
    write_test_post_gw_run(
        tmp_path,
        run_id=_NEW,
        season=_SEASON,
        gw=1,
        tables={name: _scores(1, 9.0)},
        tags=replay,
    )
    write_test_post_gw_run(
        tmp_path,
        run_id=_GW2,
        season=_SEASON,
        gw=2,
        tables={name: _scores(2, 2.0)},
        tags=replay,
    )
    assert succeeded_post_gw_run_ids(tmp_path) == [_GW2, _NEW, _OLD]
    prior = post_gw_mod._prior_forecast_scores(
        tmp_path, GWKey(_SEASON, 3), model_id="m"
    )
    by_gw = dict(prior.group_by("gw").agg(pl.col("mu_hat").first()).iter_rows())
    # GW1 keeps the live score; GW2 exists only as a replay, so it counts.
    assert by_gw == {1: 1.0, 2: 2.0}


def test_replay_coverage_lists_replay_only_gws(tmp_path: Path) -> None:
    """Live GWs, other models / seasons and later GWs are not "replayed" (#40)."""
    from fplt.store.post_gw_runs import ReplayCoverage, replay_coverage
    from fplt.store.runs import DEGRADED_INPUTS_TAG, REPLAY_SOURCE, SOURCE_TAG

    replay = {SOURCE_TAG: REPLAY_SOURCE}
    bad = {**replay, DEGRADED_INPUTS_TAG: "player_status_flags"}
    runs = [
        (1, "m", bad, _SEASON),
        (2, "m", replay, _SEASON),
        (3, "m", replay, _SEASON),  # also scored live below
        (3, "m", {}, _SEASON),
        (4, "other", replay, _SEASON),  # another model's replay
        (5, "m", bad, "2025-26"),  # another season
        (9, "m", replay, _SEASON),  # not before the analysed GW
    ]
    for i, (gw, model, tags, season) in enumerate(runs):
        write_test_post_gw_run(
            tmp_path,
            run_id=f"r_20261201T{i:06d}Z_aaaaaa",
            season=season,
            gw=gw,
            tables={},
            model_id=model,
            tags=tags,
        )
    got = replay_coverage(tmp_path, season=_SEASON, before_gw=9, model_id="m")
    assert got == ReplayCoverage(replayed=(1, 2), degraded=(1,))
    empty = replay_coverage(
        tmp_path / "none", season=_SEASON, before_gw=9, model_id="m"
    )
    assert empty == ReplayCoverage(replayed=(), degraded=())


def test_replay_note_and_summary() -> None:
    from fplt.store.post_gw_runs import ReplayCoverage

    assert post_gw_mod.replay_note(None, season=_SEASON) is None
    none = ReplayCoverage(replayed=(), degraded=())
    assert post_gw_mod.replay_note(none, season=_SEASON) is None
    clean = ReplayCoverage(replayed=(11, 12), degraded=())
    assert post_gw_mod.replay_note(clean, season=_SEASON) == (
        "_Includes GW11..12 replayed after the fact (no live run)._"
    )
    cov = ReplayCoverage(replayed=tuple(range(1, 13)), degraded=tuple(range(1, 11)))
    note = post_gw_mod.replay_note(cov, season=_SEASON)
    assert note == (
        "_Includes GW1..12 replayed after the fact (no live run); "
        "inputs degraded GW1..10._"
    )
