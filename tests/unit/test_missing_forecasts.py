"""Decision sims refuse to plan on missing forecasts (bug kind ``workflow``).

A chip decision board once ran a whole season for a model whose forecasts
sat under its pre-migration ``model_id``: the reader returned no rows, most
arms scored zero, and only the ``gated`` arm failed, late. Every public
decision entry point now raises ``MissingForecastsError`` before any solve.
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
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import load_model_id_aliases
from fplt.optimise.decisions import (
    MissingForecastsError,
    read_decisions,
    require_forecasts,
    run_chip_decision_board,
    run_decisions,
    simulate_decisions,
)
from fplt.optimise.state import SquadState
from fplt.settings import get_settings
from tests.builders import CHIP_WORLD_SEASON
from tests.squad_builder import (
    copy_chip_world,
    install_decision_plan_memo,
    six_club_pool,
)

_MODEL = "rolling_mean_v1"
_RULES = "2025-26"


@pytest.fixture(autouse=True)
def _reuse_identical_decision_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    install_decision_plan_memo(monkeypatch)


def _old_id(name: str) -> str:
    return next(r.old_model_id for r in load_model_id_aliases() if r.name == name)


def _world_under_old_id(root: Path) -> str:
    """Chip world whose forecasts sit under the model's pre-migration id."""
    copy_chip_world(root)
    path = ledger_path(root)
    old = _old_id(_MODEL)
    pl.read_parquet(path).with_columns(pl.lit(old).alias("model_id")).write_parquet(
        path
    )
    return old


def _state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 1000,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [],
        }
    )


def _empty_actuals() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "gw": pl.Int64(),
            "player_key": pl.Int64(),
            "actual_pts": pl.Int64(),
            "actual_minutes": pl.Int64(),
        }
    )


def _candidates(gameweeks: list[int]) -> pl.DataFrame:
    pool = six_club_pool().drop("xpts")
    return pl.concat([pool.with_columns(pl.lit(gw).alias("gw")) for gw in gameweeks])


def _predictions(as_of_gws: list[int]) -> pl.DataFrame:
    pool = six_club_pool()
    return pl.concat(
        [
            pool.select(
                pl.lit(gw).cast(pl.Int64).alias("as_of_gw"),
                pl.lit(gw).cast(pl.Int64).alias("target_gw"),
                pl.col("player_key").cast(pl.Int64),
                pl.col("xpts").cast(pl.Float64),
            )
            for gw in as_of_gws
        ]
    )


def _no_predictions() -> pl.DataFrame:
    return _predictions([1]).clear()


def _fixtures(rows: list[tuple[int, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [CHIP_WORLD_SEASON] * len(rows),
            "gw": [gw for gw, _ in rows],
            "available_at": [when for _, when in rows],
        },
        schema={
            "season": pl.String(),
            "gw": pl.Int64(),
            "available_at": pl.Datetime("us", "UTC"),
        },
    )


_EARLY = datetime(2024, 7, 1, tzinfo=UTC)


def _cutoffs(gameweeks: list[int]) -> dict[int, datetime]:
    return {gw: datetime(2024, 8, gw, tzinfo=UTC) for gw in gameweeks}


# --- the bug, reproduced on the tiny chip world -----------------------------


def test_board_refuses_forecasts_stored_under_the_aliased_id(tmp_path: Path) -> None:
    """Before the fix this board wrote zero-point seasons and returned."""
    old = _world_under_old_id(tmp_path)
    new = load_model_specs()[_MODEL].model_id
    with pytest.raises(MissingForecastsError) as caught:
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            CHIP_WORLD_SEASON,
            1,
            3,
            1,
            arms=("off", "optimised"),
            chip_rules_season=_RULES,
        )
    message = str(caught.value)
    assert f"model_id={new!r}" in message
    assert f"season={CHIP_WORLD_SEASON}" in message
    assert "GW1" in message
    assert f"aliased model_id {old!r}" in message
    assert caught.value.aliased_id == old
    # Raised before any solve: no decision row was written.
    assert read_decisions(tmp_path).is_empty()


# --- kind guard: every public decision entry point --------------------------


def _call_simulate(root: Path) -> None:
    simulate_decisions(
        _candidates([1, 2]),
        _no_predictions(),
        _empty_actuals(),
        _state(),
        model_id="m",
        season=CHIP_WORLD_SEASON,
        gameweeks=[1, 2],
        horizon=1,
    )


def _call_run_decisions(root: Path) -> None:
    run_decisions(root, _MODEL, CHIP_WORLD_SEASON, 1, 3, 1)


def _call_board(root: Path) -> None:
    run_chip_decision_board(
        root,
        [_MODEL],
        CHIP_WORLD_SEASON,
        1,
        3,
        1,
        arms=("off",),
        chip_rules_season=_RULES,
    )


def _call_sim_season(root: Path) -> None:
    run_chip_arm_sim_season(
        root,
        _MODEL,
        CHIP_WORLD_SEASON,
        1,
        3,
        1,
        arms=("off",),
        chip_rules_season=_RULES,
        n_paths=1,
    )


@pytest.mark.parametrize(
    "call",
    [_call_simulate, _call_run_decisions, _call_board, _call_sim_season],
    ids=["simulate_decisions", "run_decisions", "board", "sim_season"],
)
def test_every_decision_entry_point_refuses_an_empty_forecast_set(
    tmp_path: Path, call: Callable[[Path], None]
) -> None:
    _world_under_old_id(tmp_path)
    with pytest.raises(MissingForecastsError, match="no forecasts for model_id="):
        call(tmp_path)
    assert read_decisions(tmp_path).is_empty()


@pytest.mark.parametrize(
    "argv",
    [
        ["decisions", "--chip-board", "--chip-arms", "off"],
        ["sim-season", "--chip-arms", "off", "--n-paths", "1"],
    ],
    ids=["decisions_chip_board", "sim_season"],
)
def test_cli_decision_commands_exit_non_zero_on_an_empty_forecast_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> None:
    old = _world_under_old_id(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    *argv,
                    "--season",
                    CHIP_WORLD_SEASON,
                    "--models",
                    _MODEL,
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
    err = capsys.readouterr().err
    assert "no forecasts for model_id=" in err
    assert old in err


# --- the preflight itself ---------------------------------------------------


def test_a_deadline_without_its_own_forecasts_is_named() -> None:
    with pytest.raises(MissingForecastsError, match="made at the GW2 deadline"):
        require_forecasts(
            _predictions([1, 3]),
            model_id="0123456789abcdef",
            season=CHIP_WORLD_SEASON,
            gameweeks=[1, 2, 3],
        )


def test_an_unaliased_id_gets_no_alias_hint() -> None:
    with pytest.raises(MissingForecastsError) as caught:
        require_forecasts(
            _no_predictions(),
            model_id="0123456789abcdef",
            season=CHIP_WORLD_SEASON,
            gameweeks=[4],
        )
    assert "at all (first simulated deadline GW4)" in str(caught.value)
    assert "aliased" not in str(caught.value)
    assert caught.value.aliased_id is None
    assert (caught.value.model_id, caught.value.season, caught.value.gameweek) == (
        "0123456789abcdef",
        CHIP_WORLD_SEASON,
        4,
    )


def test_the_alias_hint_works_in_both_directions() -> None:
    row = load_model_id_aliases()[0]
    for asked, other in (
        (row.old_model_id, row.new_model_id),
        (row.new_model_id, row.old_model_id),
    ):
        with pytest.raises(MissingForecastsError) as caught:
            require_forecasts(
                _no_predictions(),
                model_id=asked,
                season=CHIP_WORLD_SEASON,
                gameweeks=[1],
            )
        assert caught.value.aliased_id == other
        assert f"aliased model_id {other!r}" in str(caught.value)


def test_blank_deadlines_are_exempt() -> None:
    """No fixture visible by GW2's deadline: no forecasts are expected there.

    GW2's only fixture is published after its deadline, so the GW2 deadline
    still saw a blank. Without ``fixtures`` nothing is exempt.
    """
    fixtures = _fixtures(
        [(1, _EARLY), (3, _EARLY), (2, datetime(2024, 9, 1, tzinfo=UTC))]
    )
    require_forecasts(
        _predictions([1, 3]),
        model_id="0123456789abcdef",
        season=CHIP_WORLD_SEASON,
        gameweeks=[1, 2, 3],
        fixtures=fixtures,
        fixture_cutoffs=_cutoffs([1, 2, 3]),
    )
    with pytest.raises(MissingForecastsError, match="GW2"):
        require_forecasts(
            _predictions([1, 3]),
            model_id="0123456789abcdef",
            season=CHIP_WORLD_SEASON,
            gameweeks=[1, 2, 3],
            fixtures=fixtures,
            fixture_cutoffs=None,
        )


def test_a_fixture_of_another_season_does_not_unblank_a_deadline() -> None:
    fixtures = _fixtures([(1, _EARLY)]).with_columns(pl.lit("2023-24").alias("season"))
    require_forecasts(
        _no_predictions(),
        model_id="0123456789abcdef",
        season=CHIP_WORLD_SEASON,
        gameweeks=[1],
        fixtures=fixtures,
    )


def test_a_sim_through_a_blank_deadline_still_plays_it() -> None:
    gameweeks = [1, 2, 3]
    frame = simulate_decisions(
        _candidates(gameweeks),
        _predictions([1, 3]),
        _empty_actuals(),
        _state(),
        model_id="m",
        season=CHIP_WORLD_SEASON,
        gameweeks=gameweeks,
        horizon=1,
        fixtures=_fixtures([(1, _EARLY), (3, _EARLY)]),
        fixture_cutoffs=_cutoffs(gameweeks),
    )
    assert sorted(frame["gw"].unique().to_list()) == gameweeks


def test_the_initial_draft_passes_with_its_own_forecasts(tmp_path: Path) -> None:
    """GW1 starts from an empty squad and needs only GW1's forecasts."""
    copy_chip_world(tmp_path)
    path = run_decisions(tmp_path, _MODEL, CHIP_WORLD_SEASON, 1, 1, 1)
    frame = pl.read_parquet(path)
    assert frame["gw"].unique().to_list() == [1]
    assert frame.height > 0
