"""Forecast scoring for candidate lines in post_gw (#496)."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
import pytest

from fplt.automation import post_gw as post_gw_mod
from fplt.automation.post_gw import run_post_gw
from fplt.automation.post_gw_lines import (
    ForecastGroup,
    PostGwInputError,
    pointer_predict_id,
    split_forecast_lines,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.backtest.forecast_scores import empty_forecast_scores
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.models.spec import load_model_specs
from fplt.store.official import pointer_path
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.builders import write_test_post_gw_run
from tests.post_gw_slate import scored_slate
from tests.unit.test_biggest_misses import _fixtures, _outcomes
from tests.unit.test_post_gw import (
    _SEASON,
    _build,
    _decisions_for,
    _write_gameweeks,
)


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_KEY = GWKey(_SEASON, 1)
_SPECS = load_model_specs()


def _ops(*cands: tuple[str, str]) -> ProductionOps:
    """Primary rolling_mean_v1 plus ``(line, spec)`` candidates."""
    return ProductionOps(
        models=["rolling_mean_v1"],
        plan_horizon=3,
        pipeline=live_pipeline_defaults(model="rolling_mean_v1", horizon=3),
        lines=[
            OfficialLine(
                line="primary",
                spec="rolling_mean_v1",
                horizon=3,
                role="primary",
                squad_mode="real",
            ),
            *[
                OfficialLine(line=n, spec=s, horizon=3, role="candidate")
                for n, s in cands
            ],
        ],
    )


def _pointer(root: Path, line: str, predict_id: str, gw: int = 1) -> None:
    path = pointer_path(root, season=_SEASON, gw=gw, line=line)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"predict_run_id": predict_id, "plan_run_id": "p"}),
        encoding="utf-8",
    )


def _frame(gw: int = 1) -> pl.DataFrame:
    return _decisions_for(gw=gw).with_columns(pl.lit(None, dtype=pl.Utf8).alias("chip"))


def test_split_shared_grouped_and_dropped(tmp_path: Path) -> None:
    ops = _ops(
        ("same", "rolling_mean_v1"),
        ("other_a", "ep_next_v1"),
        ("other_b", "ep_next_v1"),
        ("nopointer", "ep_next_v1"),
        ("nogw", "ep_next_v1"),
    )
    for line, pid in (
        ("primary", "P"),
        ("same", "P"),
        ("other_a", "Q"),
        ("other_b", "Q"),
        ("nogw", "R"),
    ):
        _pointer(tmp_path, line, pid)
    frames = {
        name: _frame() for name in ("same", "other_a", "other_b", "nopointer", "nospec")
    }
    frames["nogw"] = _frame(gw=2)
    specs = {k: v for k, v in _SPECS.items() if k != "x"}
    shared, groups = split_forecast_lines(tmp_path, ops, _KEY, specs, frames)
    assert set(shared) == {"same"}
    assert len(groups) == 1
    group = groups[0]
    assert group.anchor == "other_a"
    assert group.model_id == _SPECS["ep_next_v1"].model_id
    assert set(group.selected) == {"other_a", "other_b"}
    # A spec missing from the mapping is dropped quietly.
    without = {k: v for k, v in specs.items() if k != "ep_next_v1"}
    shared2, groups2 = split_forecast_lines(tmp_path, ops, _KEY, without, frames)
    assert set(shared2) == {"same"}
    assert groups2 == []


def test_pointer_predict_id_missing_is_none_unreadable_raises(tmp_path: Path) -> None:
    """Regression (F7): an unreadable pointer used to read as "no pointer"."""
    assert pointer_predict_id(tmp_path, _KEY, "a") is None  # e.g. shadow_predict
    _pointer(tmp_path, "a", "RID")
    assert pointer_predict_id(tmp_path, _KEY, "a") == "RID"
    pointer_path(tmp_path, season=_SEASON, gw=1, line="a").write_text("{}")
    with pytest.raises(PostGwInputError, match="line=a .* source=pointer"):
        pointer_predict_id(tmp_path, _KEY, "a")


def _seed(root: Path) -> None:
    _write_gameweeks(root, checked=[1], n_fixtures_by_gw={1: 10})
    store = DataStore(root)
    store.write("fixtures", _fixtures(n=10))
    store.write(
        "player_fixture_outcomes",
        _outcomes(
            [
                {
                    "player_key": 1,
                    "fixture_id": 1,
                    "team_key": 1,
                    "pts": 5,
                    "minutes": 90,
                }
            ]
        ),
    )


def _pmf(line: str) -> pl.DataFrame:  # noqa: ARG001 - same shape for any line
    return pl.DataFrame(
        {
            "player_key": [1, 1],
            "fixture_id": [1, 1],
            "points_bin": [5, 2],
            "probability": [0.7, 0.3],
            "target_season": [_SEASON, _SEASON],
            "target_gw": [1, 1],
        }
    )


def _preds(line: str) -> pl.DataFrame:
    spec = "rolling_mean_v1" if line in ("primary", "same") else "ep_next_v1"
    return pl.DataFrame(
        {"player_key": [1], "fixture_id": [1], "xpts": [4.0]}
    ).with_columns(
        pl.lit(_SPECS[spec].model_id).alias("model_id"),
        pl.lit(_SEASON).alias("target_season"),
        pl.lit(1).alias("target_gw"),
    )


def _patch_predictions(monkeypatch: pytest.MonkeyPatch, *, no_pmf: set[str]) -> None:
    monkeypatch.setattr(
        post_gw_mod,
        "_official_predictions",
        lambda d, k, *, line, run_id=None: _preds(line),
    )
    monkeypatch.setattr(
        post_gw_mod,
        "_official_points_pmf",
        lambda d, k, *, line, run_id=None: (
            pl.DataFrame() if line in no_pmf else _pmf(line)
        ),
    )


def test_forecast_eval_flags_shared_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _patch_predictions(monkeypatch, no_pmf=set())
    scores, agg = post_gw_mod._forecast_eval(
        tmp_path,
        _KEY,
        model_id="m",
        line="primary",
        decisions=_frame(),
        extra_selected={"cand": _frame()},
    )
    assert scores["selected_lines"][0] == "cand,primary"
    slices = set(agg["slice"].to_list())
    assert {"line=primary", "line=cand"} <= slices
    # No extras: flags and slices are the primary-only shape.
    only, agg_only = post_gw_mod._forecast_eval(
        tmp_path, _KEY, model_id="m", line="primary", decisions=_frame()
    )
    assert only["selected_lines"][0] == "primary"
    assert "line=cand" not in set(agg_only["slice"].to_list())


def test_line_forecast_evals_groups_and_degrades(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _patch_predictions(monkeypatch, no_pmf={"nopmf"})
    groups = [
        ForecastGroup("model_a", "a", {"a": _frame(), "a2": _frame()}),
        ForecastGroup("model_b", "nopmf", {"nopmf": _frame()}),
    ]
    scores, agg = post_gw_mod._line_forecast_evals(tmp_path, _KEY, groups)
    assert set(scores["model_id"]) == {"model_a"}  # no-PMF group skipped
    assert scores["selected_lines"][0] == "a,a2"
    assert set(agg["model_id"]) == {"model_a"}

    # Exceptions are swallowed per group.
    def boom(*a: object, **k: object) -> None:
        raise ValueError("bad")

    monkeypatch.setattr(post_gw_mod, "_forecast_eval", boom)
    empty, empty_agg = post_gw_mod._line_forecast_evals(tmp_path, _KEY, groups)
    assert empty.is_empty()
    assert empty_agg.is_empty()


def test_prior_scores_read_named_file(tmp_path: Path) -> None:
    prior = _line_scores_row()
    write_test_post_gw_run(
        tmp_path,
        run_id="a",
        season=_SEASON,
        gw=1,
        tables={"line_forecast_scores": prior},
    )
    key = GWKey(_SEASON, 2)
    got = post_gw_mod._prior_forecast_scores(
        tmp_path, key, model_id="m", filename="line_forecast_scores.parquet"
    )
    assert got.height == 1
    assert post_gw_mod._prior_forecast_scores(tmp_path, key, model_id="m").is_empty()


def _line_scores_row() -> pl.DataFrame:
    base = empty_forecast_scores()
    row = {c: None for c in base.columns}
    row.update(
        model_id="m",
        season=_SEASON,
        gw=1,
        player_key=1,
        fixture_id=1,
        y=1,
        selected_lines="cand",
    )
    return pl.DataFrame([row], schema=base.schema)


def test_run_post_gw_scores_candidate_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _patch_predictions(monkeypatch, no_pmf=set())
    ops = _ops(("same", "rolling_mean_v1"), ("own", "ep_next_v1"))
    for line, pid in (("primary", "P"), ("same", "P"), ("own", "Q")):
        _pointer(tmp_path, line, pid)
    res = run_post_gw(
        tmp_path,
        _KEY,
        build=_build(),
        ops=ops,
        decisions=_frame(),
        line_decisions={"same": _frame(), "own": _frame()},
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    out = run_dir(tmp_path, res.run_id)
    main = pl.read_parquet(out / "forecast_scores.parquet")
    assert main["selected_lines"][0] == "primary,same"
    own = pl.read_parquet(out / "line_forecast_scores.parquet")
    assert set(own["model_id"]) == {_SPECS["ep_next_v1"].model_id}
    assert own["selected_lines"][0] == "own"
    own_agg = pl.read_parquet(out / "line_forecast_score_agg.parquet")
    assert set(own_agg["model_id"]) == {_SPECS["ep_next_v1"].model_id}
    assert "line=own" in set(own_agg["slice"].to_list())
    # The primary agg never mixes in the candidate model (brief stays primary).
    main_agg = pl.read_parquet(out / "forecast_score_agg.parquet")
    assert set(main_agg["model_id"]) == {_SPECS["rolling_mean_v1"].model_id}


def test_primary_only_adds_only_empty_line_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(tmp_path)
    _patch_predictions(monkeypatch, no_pmf=set())
    _pointer(tmp_path, "primary", "P")
    res = run_post_gw(
        tmp_path,
        _KEY,
        build=_build(),
        ops=_ops(),
        decisions=_frame(),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
    )
    assert res.run_id is not None
    out = run_dir(tmp_path, res.run_id)
    assert pl.read_parquet(out / "line_forecast_scores.parquet").is_empty()
    assert pl.read_parquet(out / "line_forecast_score_agg.parquet").is_empty()
    main = pl.read_parquet(out / "forecast_scores.parquet")
    assert set(main["selected_lines"]) == {"primary"}
