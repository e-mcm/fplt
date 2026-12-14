"""Decision replays refuse to score played minutes as missing points (``meaning``).

2025-26 staged mid-season movers with their end-of-season club, so their
forecasts were made against the wrong fixtures. The (player, fixture) join for
realised points found nothing and replays scored 389 real points as missing,
with no error. ``require_realised_points`` now checks the whole replay window
against staged ``player_fixture_stats`` before any solve.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.backtest.ledger import ledger_path
from fplt.backtest.simulated_season import run_chip_arm_sim_season
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.optimise.actuals_guard import (
    MissingRealisedPointsError,
    require_realised_points,
)
from fplt.optimise.chip_calibration import run_chip_gate_calibration
from fplt.optimise.decisions import read_decisions, run_decisions
from fplt.settings import get_settings
from tests.builders import CHIP_WORLD_SEASON
from tests.squad_builder import copy_chip_world, install_decision_plan_memo

_SEASON = "2025-26"
_MODEL = "m"
_STAMP = datetime(2025, 12, 20, 23, tzinfo=UTC)


def _ledger(rows: list[tuple[int, int, int, int | None]]) -> pl.DataFrame:
    """Ledger rows ``(target_gw, player_key, fixture_id, actual_pts)``."""
    return pl.DataFrame(
        {
            "model_id": [_MODEL] * len(rows),
            "target_season": [_SEASON] * len(rows),
            "target_gw": [r[0] for r in rows],
            "player_key": [r[1] for r in rows],
            "fixture_id": [r[2] for r in rows],
            "actual_pts": [r[3] for r in rows],
        },
        schema_overrides={"actual_pts": pl.Int64},
    )


def _stats(rows: list[tuple[int, int, int, int]]) -> pl.DataFrame:
    """Staged rows ``(gw, player_key, fixture_id, minutes)``."""
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "gw": [r[0] for r in rows],
            "player_key": [r[1] for r in rows],
            "fixture_id": [r[2] for r in rows],
            "minutes": [r[3] for r in rows],
            "available_at": [_STAMP] * len(rows),
        }
    )


def _check(ledger: pl.DataFrame, stats: pl.DataFrame, gws: list[int]) -> None:
    require_realised_points(
        ledger, stats, model_id=_MODEL, season=_SEASON, gameweeks=gws
    )


def test_played_but_forecast_against_another_fixture_raises() -> None:
    """Regression: player 209036, GW17 played fixture 166, ledger has 167."""
    ledger = _ledger([(17, 209036, 167, None), (17, 1, 160, 2)])
    stats = _stats([(17, 209036, 166, 90), (17, 1, 160, 90)])
    with pytest.raises(MissingRealisedPointsError) as exc:
        _check(ledger, stats, [17])
    message = str(exc.value)
    assert "season 2025-26 GW17" in message
    assert "1 player-gameweeks" in message
    assert "209036 (played fixture 166)" in message
    assert "forecast fixture does not match the fixture played" in message
    assert exc.value.player_keys == [209036]
    assert (exc.value.season, exc.value.gameweek, exc.value.total) == (
        _SEASON,
        17,
        1,
    )


def test_the_first_gameweek_is_named_and_the_window_is_counted() -> None:
    keys = [10, 11, 12, 13, 14, 15, 16]
    ledger = _ledger([(gw, k, 99, None) for gw in (3, 4) for k in keys])
    stats = _stats([(3, k, 1, 90) for k in keys] + [(4, 10, 2, 45)])
    with pytest.raises(MissingRealisedPointsError) as exc:
        _check(ledger, stats, [3, 4])
    message = str(exc.value)
    assert "GW3: 7 player-gameweeks" in message
    assert "10 (played fixture 1), 11" in message
    assert "14 (played fixture 1) and 2 more" in message
    assert "15 (played" not in message
    assert "8 player-gameweeks in 2 gameweeks" in message


def test_clean_replay_passes() -> None:
    ledger = _ledger([(1, 1, 5, 6), (1, 2, 5, 1), (2, 1, 9, 2)])
    stats = _stats([(1, 1, 5, 90), (1, 2, 5, 30), (2, 1, 9, 90)])
    _check(ledger, stats, [1, 2])


@pytest.mark.parametrize(
    "stats_rows",
    [[], [(1, 1, 5, 0)]],
    ids=["no_staged_row", "zero_minutes"],
)
def test_a_true_blank_passes(stats_rows: list[tuple[int, int, int, int]]) -> None:
    ledger = _ledger([(1, 1, 5, None), (1, 2, 5, 3)])
    stats = _stats([(1, 2, 5, 90), *stats_rows])
    _check(ledger, stats, [1])


def test_double_gameweek_with_one_fixture_missing_raises() -> None:
    ledger = _ledger([(2, 1, 5, 6), (2, 1, 7, None)])
    stats = _stats([(2, 1, 5, 90), (2, 1, 8, 90)])
    with pytest.raises(MissingRealisedPointsError, match=r"1 \(played fixture 8\)"):
        _check(ledger, stats, [2])


def test_double_gameweek_with_both_fixtures_scored_passes() -> None:
    ledger = _ledger([(2, 1, 5, 6), (2, 1, 8, 2)])
    stats = _stats([(2, 1, 5, 90), (2, 1, 8, 90)])
    _check(ledger, stats, [2])


def test_a_player_forecast_for_a_blank_on_the_wrong_club_raises() -> None:
    """The model forecast him in GW1 only; GW2 he played and has no row."""
    ledger = _ledger([(1, 1, 5, 2)])
    stats = _stats([(1, 1, 5, 90), (2, 1, 12, 90)])
    with pytest.raises(MissingRealisedPointsError, match="GW2"):
        _check(ledger, stats, [1, 2])


def test_players_the_model_never_forecast_are_not_checked() -> None:
    ledger = _ledger([(1, 1, 5, 2)])
    stats = _stats([(1, 1, 5, 90), (1, 2, 5, 90)])
    _check(ledger, stats, [1])


def test_snapshot_copies_use_the_latest_row() -> None:
    """A later correction to 0 minutes wins over an earlier capture."""
    ledger = _ledger([(1, 1, 5, None)])
    stats = pl.concat(
        [
            _stats([(1, 1, 5, 90)]),
            _stats([(1, 1, 5, 0)]).with_columns(
                pl.lit(datetime(2025, 12, 21, tzinfo=UTC)).alias("available_at")
            ),
        ]
    )
    _check(ledger, stats, [1])


def test_out_of_window_other_season_and_other_model_rows_are_ignored() -> None:
    ledger = pl.concat(
        [
            _ledger([(1, 1, 5, 2)]),
            _ledger([(1, 2, 5, None)]).with_columns(pl.lit("other").alias("model_id")),
        ]
    )
    stats = pl.concat(
        [
            _stats([(1, 1, 5, 90), (3, 1, 9, 90)]),
            _stats([(1, 1, 6, 90)]).with_columns(pl.lit("2024-25").alias("season")),
        ]
    )
    _check(ledger, stats, [1])


@pytest.mark.parametrize(
    ("ledger", "stats", "gws"),
    [
        (_ledger([]), _stats([(1, 1, 5, 90)]), [1]),
        (_ledger([(1, 1, 5, None)]), _stats([]), [1]),
        (_ledger([(1, 1, 5, None)]), _stats([(1, 1, 5, 90)]), []),
        (
            _ledger([(1, 1, 5, None)]).with_columns(pl.lit("x").alias("model_id")),
            _stats([(1, 1, 5, 90)]),
            [1],
        ),
    ],
    ids=["empty_ledger", "empty_stats", "no_gameweeks", "model_not_in_ledger"],
)
def test_empty_inputs_pass(
    ledger: pl.DataFrame, stats: pl.DataFrame, gws: list[int]
) -> None:
    _check(ledger, stats, gws)


# --- every replay entry point ------------------------------------------------

_WORLD_MODEL = "rolling_mean_v1"
_RULES = "2025-26"


@pytest.fixture
def _memo(monkeypatch: pytest.MonkeyPatch) -> None:
    install_decision_plan_memo(monkeypatch)


def _world_missing_one_actual(root: Path, *, fixture_offset: int = 7) -> int:
    """Chip world with realised points, where one GW2 appearance has none.

    Every forecast player-fixture gets staged outcomes (realised points).
    Staged stats show player 10 playing GW2 in fixture ``1002 +
    fixture_offset``; his forecast is for fixture 1002
    (``write_chip_world_predictions``: ``player_key * 100 + gw``), so offset
    0 is the clean world.
    """
    copy_chip_world(root)
    forecast = (
        pl.read_parquet(ledger_path(root))
        .select(
            pl.col("target_season").alias("season"),
            pl.col("target_gw").alias("gw"),
            "fixture_id",
            "player_key",
        )
        .unique()
    )
    store = DataStore(root)
    store.write(
        "player_fixture_outcomes",
        forecast.with_columns(
            (pl.col("player_key") // 10).alias("team_key"),
            pl.lit(2).alias("pts"),
            pl.lit(90).alias("minutes"),
            pl.lit(0).alias("goals"),
            pl.lit(0).alias("assists"),
            pl.lit(0).alias("clean_sheets"),
            pl.lit(_STAMP).alias("available_at"),
            pl.lit(1).alias("schema_version"),
            pl.lit("test").alias("source"),
        ),
    )
    stats = _stats([(2, 10, 1002 + fixture_offset, 90)]).with_columns(
        pl.lit(CHIP_WORLD_SEASON).alias("season"),
        pl.lit(2).alias("total_points"),
        pl.lit("test").alias("source"),
    )
    store.write("player_fixture_stats", stats)
    return 10


def _call_run_decisions(root: Path) -> None:
    run_decisions(root, _WORLD_MODEL, CHIP_WORLD_SEASON, 1, 3, 1)


def _call_sim_season(root: Path) -> None:
    run_chip_arm_sim_season(
        root,
        _WORLD_MODEL,
        CHIP_WORLD_SEASON,
        1,
        3,
        1,
        arms=("off",),
        chip_rules_season=_RULES,
        n_paths=1,
    )


def _call_chip_calibration(root: Path) -> None:
    run_chip_gate_calibration(
        root,
        _WORLD_MODEL,
        [CHIP_WORLD_SEASON],
        root / "gate.yaml",
        chip_rules_season=_RULES,
    )


@pytest.mark.usefixtures("_memo")
@pytest.mark.parametrize(
    "call",
    [_call_run_decisions, _call_sim_season, _call_chip_calibration],
    ids=["run_decisions", "sim_season", "chip_calibration"],
)
def test_replay_entry_points_refuse_a_missing_actual(
    tmp_path: Path, call: Callable[[Path], None]
) -> None:
    key = _world_missing_one_actual(tmp_path)
    with pytest.raises(MissingRealisedPointsError, match=f"GW2: .*{key} \\(played"):
        call(tmp_path)
    assert read_decisions(tmp_path).is_empty()


@pytest.mark.usefixtures("_memo")
def test_run_decisions_passes_when_the_played_fixture_was_forecast(
    tmp_path: Path,
) -> None:
    _world_missing_one_actual(tmp_path, fixture_offset=0)
    run_decisions(tmp_path, _WORLD_MODEL, CHIP_WORLD_SEASON, 1, 3, 1)
    assert not read_decisions(tmp_path).is_empty()


@pytest.mark.usefixtures("_memo")
def test_cli_decisions_exits_non_zero_and_names_the_player(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    key = _world_missing_one_actual(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "decisions",
                    "--chip-board",
                    "--chip-arms",
                    "off",
                    "--season",
                    CHIP_WORLD_SEASON,
                    "--models",
                    _WORLD_MODEL,
                    "--chip-rules-season",
                    _RULES,
                    "--from-gw",
                    "1",
                    "--to-gw",
                    "3",
                    "--horizon",
                    "1",
                ]
            )
    finally:
        get_settings.cache_clear()
    assert exc.value.code not in (0, None)
    assert f"{key} (played fixture" in capsys.readouterr().err
