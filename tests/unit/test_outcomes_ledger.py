"""B9: outcomes staging and Store.ledger view."""

from __future__ import annotations

from pathlib import Path

import pandera.polars as pa
import polars as pl
import pytest

from fplt.backtest.walk_forward import walk_forward
from fplt.data.outcomes import (
    build_fixture_outcomes,
    build_player_fixture_outcomes,
    stage_outcomes,
)
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.baselines.rolling_mean import RollingMeanPredictor
from fplt.models.spec import ModelSpec
from fplt.store import Store
from fplt.store.runs import run_dir, write_backtest_run
from fplt.types import GWKey
from tests.builders import build_league


def test_stage_outcomes_only_checked_gameweeks(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    written = stage_outcomes(store)
    player = written["player_fixture_outcomes"]
    assert set(player["gw"].to_list()) == {1}
    assert player.filter(pl.col("player_key") == 200)["pts"].to_list() == [2]
    # Latest stats row for player 100 (40 pts, not the earlier 8).
    assert player.filter(pl.col("player_key") == 100)["pts"].to_list() == [40]
    fixture = written["fixture_outcomes"]
    assert fixture.height == 1
    assert fixture["team_h_score"].to_list() == [2]
    assert fixture["team_a_score"].to_list() == [0]


def test_build_outcomes_empty_when_nothing_checked(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert build_player_fixture_outcomes(store).is_empty()
    assert build_fixture_outcomes(store).is_empty()
    assert stage_outcomes(store) == {}


def test_ledger_view_joins_outcomes_for_checked_only(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    spec = ModelSpec(name="rolling_mean", kind="rolling_mean", params={"window": 5})
    frame = walk_forward(
        RollingMeanPredictor(spec),
        PITData(store),
        [GWKey("2024-25", 1), GWKey("2024-25", 2)],
        steps=1,
    )
    run = write_backtest_run(
        tmp_path,
        spec=spec,
        as_ofs=[
            (GWKey("2024-25", 1), store.deadline(GWKey("2024-25", 1))),
            (GWKey("2024-25", 2), store.deadline(GWKey("2024-25", 2))),
        ],
        horizon=1,
        frame=frame,
    )
    stage_outcomes(store)
    view = Store(tmp_path).ledger(runs=[run.run_id])
    gw1 = view.filter(pl.col("target_gw") == 1)
    gw2 = view.filter(pl.col("target_gw") == 2)
    assert gw2["actual_pts"].null_count() == gw2.height
    assert gw1.filter(pl.col("player_key") == 200)["actual_pts"].to_list() == [2]
    assert gw1["actual_goals"].null_count() == 0


def test_store_ledger_discovers_runs(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    spec = ModelSpec(name="rolling_mean", kind="rolling_mean", params={"window": 5})
    frame = walk_forward(
        RollingMeanPredictor(spec),
        PITData(store),
        [GWKey("2024-25", 1)],
        steps=1,
    )
    write_backtest_run(
        tmp_path,
        spec=spec,
        as_ofs=[(GWKey("2024-25", 1), store.deadline(GWKey("2024-25", 1)))],
        horizon=1,
        frame=frame,
    )
    stage_outcomes(store)
    ledger = Store(tmp_path).ledger()
    gw1 = ledger.filter(pl.col("target_gw") == 1)
    assert gw1.filter(pl.col("player_key") == 200)["actual_pts"].to_list() == [2]
    assert gw1["actual_pts"].null_count() == 0


def _predict_run(
    data_dir: Path, run_id: str, xpts: float, *, run_kind: str = "live"
) -> None:
    """A minimal succeeded predict run: one player-fixture at GW1's deadline."""
    folder = run_dir(data_dir, run_id)
    (folder / "predictions").mkdir(parents=True)
    pl.DataFrame(
        {
            "model_id": ["m"],
            "run_kind": [run_kind],
            "as_of_season": ["2024-25"],
            "as_of_gw": [1],
            "target_season": ["2024-25"],
            "target_gw": [1],
            "horizon": [1],
            "player_key": [200],
            "position": ["MID"],
            "fixture_id": [1],
            "xpts": [xpts],
        }
    ).write_parquet(folder / "predictions" / "player_fixture.parquet")
    (folder / "_SUCCESS").touch()


def test_ledger_keeps_latest_run_per_model_and_deadline(tmp_path: Path) -> None:
    """Regression (grain): two predict runs at one deadline doubled every row."""
    stage_outcomes(build_league(DataStore(tmp_path)))
    _predict_run(tmp_path, "r_20240801T090000Z_aaaaaa", 1.0)
    _predict_run(tmp_path, "r_20240801T100000Z_bbbbbb", 2.0)  # the re-run
    _predict_run(tmp_path, "r_20240801T110000Z_cccccc", 3.0, run_kind="backtest")
    ledger = Store(tmp_path).ledger(include_benchmarks=False)
    # The live re-run replaces the first live run; drift's backtest stays.
    assert ledger.sort("run_kind")[["run_kind", "xpts"]].rows() == [
        ("backtest", 3.0),
        ("live", 2.0),
    ]
    assert ledger["actual_pts"].to_list() == [2, 2]
    explicit = Store(tmp_path).ledger(
        runs=["r_20240801T090000Z_aaaaaa", "r_20240801T100000Z_bbbbbb"]
    )
    assert explicit["xpts"].to_list() == [2.0]


def test_ledger_without_outcomes_keeps_latest_run(tmp_path: Path) -> None:
    _predict_run(tmp_path, "r_20240801T090000Z_aaaaaa", 1.0)
    _predict_run(tmp_path, "r_20240801T100000Z_bbbbbb", 2.0)
    ledger = Store(tmp_path).ledger(include_benchmarks=False)
    assert ledger["xpts"].to_list() == [2.0]
    assert ledger["actual_pts"].null_count() == 1


def test_ledger_rejects_a_run_that_repeats_a_player_fixture(tmp_path: Path) -> None:
    """One run that predicts a player-fixture twice fails the ledger grain."""
    _predict_run(tmp_path, "r_20240801T090000Z_aaaaaa", 1.0)
    path = (
        run_dir(tmp_path, "r_20240801T090000Z_aaaaaa")
        / "predictions"
        / "player_fixture.parquet"
    )
    once = pl.read_parquet(path)
    pl.concat([once, once]).write_parquet(path)
    with pytest.raises(pa.errors.SchemaError, match="not unique"):
        Store(tmp_path).ledger(include_benchmarks=False)
