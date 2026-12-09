"""Live post-GW drivers: oracle attribution + PIT signal screen adapters (#495)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.automation import post_gw as pg
from fplt.automation.post_gw import AnalysisContext, run_post_gw
from fplt.data.store import DataStore
from fplt.loop import post_gw_drivers as drv
from fplt.schemas.error_attribution import ErrorAttributionSchema
from fplt.schemas.signal_screen import SignalScreenSchema
from fplt.store.official import official_checkpoint_dir
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.builders import write_test_post_gw_run
from tests.post_gw_slate import scored_slate
from tests.post_gw_world import LINE, MODEL_ID, SEASON, build_world
from tests.unit.test_post_gw import _build, _decisions_for, _ops


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


def _ctx(
    root: Path, gw: int, scores: pl.DataFrame | None, *, line: str = LINE
) -> AnalysisContext:
    return AnalysisContext(
        data_dir=root,
        key=GWKey(SEASON, gw),
        model_id=MODEL_ID,
        line=line,
        n_scored_gws=gw,
        forecast_scores=scores,
    )


def test_resolvers_return_real_adapters() -> None:
    assert pg.resolve_error_attribution_driver() is drv.error_attribution_driver
    assert pg.resolve_signal_screen_driver() is drv.signal_screen_driver


def test_panel_filters_scope_and_computes_residual(tmp_path: Path) -> None:
    scores = build_world(tmp_path, gws=4, components=False)
    other_model = scores.head(3).with_columns(pl.lit("other").alias("model_id"))
    panel = drv.residual_panel(_ctx(tmp_path, 3, pl.concat([scores, other_model])))
    assert panel["gw"].max() == 3  # later GWs and other models excluded
    assert panel.height == scores.filter(pl.col("gw") <= 3).height
    joined = panel.join(scores, on=["gw", "player_key", "fixture_id"], suffix="_s")
    assert (joined["residual"] == joined["y"] - joined["mu_hat"]).all()
    assert set(panel["component"]) == {"points"}


def test_panel_merges_prior_runs_and_dedupes(tmp_path: Path) -> None:
    scores = build_world(tmp_path, gws=3, components=False)
    write_test_post_gw_run(
        tmp_path,
        run_id="r_prior",
        season=SEASON,
        gw=2,
        tables={"forecast_scores": scores.filter(pl.col("gw") <= 2)},
    )
    this_gw = scores.filter(pl.col("gw") == 3)
    # ctx also repeats a prior row: must not double count.
    ctx_scores = pl.concat([this_gw, scores.filter(pl.col("gw") == 2).head(2)])
    panel = drv.residual_panel(_ctx(tmp_path, 3, ctx_scores))
    assert panel.height == scores.height
    assert panel.select(["gw", "player_key", "fixture_id"]).is_unique().all()


def test_panel_empty_without_scores(tmp_path: Path) -> None:
    build_world(tmp_path, gws=2, components=False)
    panel = drv.residual_panel(_ctx(tmp_path, 2, None))
    assert panel.is_empty()
    assert {"residual", "mu_hat", "position", "gw"} <= set(panel.columns)
    assert drv.residual_panel(_ctx(tmp_path, 2, panel)).is_empty()


def test_panel_row_cap_keeps_latest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = build_world(tmp_path, gws=3, components=False)
    monkeypatch.setattr(drv, "MAX_SCREEN_ROWS", 20)
    panel = drv.residual_panel(_ctx(tmp_path, 3, scores))
    assert panel.height == 20
    assert panel["gw"].min() == 3


def test_signal_screen_finds_minutes_signal(tmp_path: Path) -> None:
    scores = build_world(tmp_path, gws=6, fixtures=2, per_side=6, components=False)
    out = drv.signal_screen_driver(_ctx(tmp_path, 6, scores))
    SignalScreenSchema.validate(out)
    row = out.filter(pl.col("covariate") == "minutes_last_3").row(0, named=True)
    assert row["source"] == "derived"
    assert row["effect_size"] > 0
    assert row["q_value"] < 0.1


def test_signal_screen_empty_when_no_scores(tmp_path: Path) -> None:
    build_world(tmp_path, gws=2, components=False)
    out = drv.signal_screen_driver(_ctx(tmp_path, 2, None))
    assert out.is_empty()
    SignalScreenSchema.validate(out)


def test_oracle_inputs_reads_pointed_components(tmp_path: Path) -> None:
    build_world(tmp_path, gws=3)
    inputs = drv.oracle_inputs(_ctx(tmp_path, 2, None))
    assert inputs is not None
    assert set(inputs["minutes"]["as_of_gw"]) == {1, 2}  # GW3 not yet played
    assert set(inputs["outcomes"]["price_band"]) == {"mid"}  # default 60 → mid
    assert inputs["outcomes"]["gw"].max() == 2
    assert inputs["results"]["fixture_id"].n_unique() == 4
    assert set(inputs["outcomes"]["position"]) <= {"GK", "DEF", "MID", "FWD"}


def test_oracle_inputs_includes_full_outputs_when_stored(tmp_path: Path) -> None:
    build_world(tmp_path, gws=2, full_outputs=True)
    inputs = drv.oracle_inputs(_ctx(tmp_path, 2, None))
    assert inputs is not None
    assert set(inputs["scoreline_pmf"]["as_of_gw"]) == {1, 2}
    assert inputs["minutes_pmf"]["probability"].sum() > 0
    assert set(inputs["other"]["minutes_bucket"]) == {"0", "1-59", "60+"}


def test_oracle_inputs_omit_full_outputs_for_older_runs(tmp_path: Path) -> None:
    build_world(tmp_path, gws=2)
    inputs = drv.oracle_inputs(_ctx(tmp_path, 2, None))
    assert inputs is not None
    assert "scoreline_pmf" not in inputs
    assert "minutes_pmf" not in inputs


def test_attribution_driver_runs_with_full_outputs(tmp_path: Path) -> None:
    build_world(tmp_path, gws=3, full_outputs=True)
    out = drv.error_attribution_driver(_ctx(tmp_path, 3, None))
    ErrorAttributionSchema.validate(out)
    assert not out.is_empty()
    assert "other" in set(out["component"])


def test_attribution_driver_skips_other_for_older_runs(tmp_path: Path) -> None:
    build_world(tmp_path, gws=3)
    out = drv.error_attribution_driver(_ctx(tmp_path, 3, None))
    assert not out.is_empty()
    assert "other" not in set(out["component"])


def test_oracle_inputs_caps_gws(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_world(tmp_path, gws=4)
    monkeypatch.setattr(drv, "MAX_ORACLE_GWS", 2)
    inputs = drv.oracle_inputs(_ctx(tmp_path, 4, None))
    assert inputs is not None
    assert set(inputs["minutes"]["as_of_gw"]) == {3, 4}


def test_oracle_inputs_skips_broken_pointers(tmp_path: Path) -> None:
    build_world(tmp_path, gws=3)
    cp = official_checkpoint_dir(tmp_path, season=SEASON, gw=1, checkpoint="T-90m")
    (cp / f"line={LINE}.json").write_text("{bad", encoding="utf-8")
    cp2 = official_checkpoint_dir(tmp_path, season=SEASON, gw=2, checkpoint="T-90m")
    (cp2 / f"line={LINE}.json").write_text(
        json.dumps({"predict_run_id": "r_missing"}), encoding="utf-8"
    )
    # A non-numeric gw directory is ignored.
    (cp.parents[1] / "gw=latest").mkdir()
    inputs = drv.oracle_inputs(_ctx(tmp_path, 3, None))
    assert inputs is not None
    assert set(inputs["minutes"]["as_of_gw"]) == {3}


@pytest.mark.parametrize(
    "missing", ["line", "player_fixture_outcomes", "fixture_outcomes"]
)
def test_oracle_inputs_none_when_data_missing(tmp_path: Path, missing: str) -> None:
    build_world(tmp_path, gws=2)
    line = LINE
    if missing == "line":
        line = "other_line"
    else:
        DataStore(tmp_path).path(missing).unlink()
    assert drv.oracle_inputs(_ctx(tmp_path, 2, None, line=line)) is None


def test_error_attribution_passes_caps_and_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build_world(tmp_path, gws=2)
    seen: dict[str, Any] = {}
    real = drv.oracle_attribution

    def spy(**kwargs: Any) -> pl.DataFrame:
        seen.update(kwargs)
        return real(**{**kwargs, "n_sims": 50, "bootstrap_reps": 10})

    monkeypatch.setattr(drv, "oracle_attribution", spy)
    out = drv.error_attribution_driver(_ctx(tmp_path, 2, None))
    ErrorAttributionSchema.validate(out)
    assert seen["model_id"] == MODEL_ID
    assert seen["components"] == drv.SUPPORTED_COMPONENTS
    assert seen["n_sims"] == drv.ORACLE_N_SIMS
    assert seen["bootstrap_reps"] == drv.ORACLE_BOOTSTRAP_REPS
    assert set(out["component"]) == {"minutes", "scoreline", "involvement"}


def test_error_attribution_empty_without_components(tmp_path: Path) -> None:
    build_world(tmp_path, gws=2, components=False)
    out = drv.error_attribution_driver(_ctx(tmp_path, 2, None))
    assert out.is_empty()
    ErrorAttributionSchema.validate(out)


@pytest.mark.slow
def test_run_post_gw_end_to_end_feeds_brief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = build_world(tmp_path, gws=4, fixtures=2, per_side=6).with_columns(
        pl.lit("policy").alias("model_id")  # model id of the decisions fixture
    )
    monkeypatch.setattr(
        pg,
        "_forecast_eval",
        lambda *a, **k: (scores, pg.empty_forecast_score_agg()),
    )
    decisions = pl.concat(
        [
            _decisions_for(gw=g).with_columns(pl.lit(SEASON).alias("season"))
            for g in range(1, 5)
        ]
    )
    res = run_post_gw(
        tmp_path,
        GWKey(SEASON, 4),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=2,
    )
    assert res.run_id is not None
    path = run_dir(tmp_path, res.run_id)
    attr = pl.read_parquet(path / "error_attribution.parquet")
    screen = pl.read_parquet(path / "signal_screen.parquet")
    assert not attr.is_empty()
    assert set(attr["component"]) == {"minutes", "scoreline", "involvement"}
    assert not screen.is_empty()
    brief = json.loads((path / "brief.json").read_text(encoding="utf-8"))
    kinds = {g["kind"] for g in brief["gaps"]}
    assert {"component_share", "signal"} <= kinds
    assert any(g["gap_id"] == "minutes.signal.minutes_last_3" for g in brief["gaps"])


@pytest.mark.slow
def test_runtime_stays_bounded_at_season_scale(tmp_path: Path) -> None:
    scores = build_world(tmp_path, gws=20, fixtures=10, per_side=14)
    ctx = _ctx(tmp_path, 20, scores)
    start = time.perf_counter()
    drv.error_attribution_driver(ctx)
    drv.signal_screen_driver(ctx)
    assert time.perf_counter() - start < 45.0
