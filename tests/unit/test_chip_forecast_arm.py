"""The ``forecast`` chip arm: optimised scheduler, BB / FH scored in points."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.backtest.simulated_season import (
    DecisionPolicy,
    chip_arm_policies,
    run_simulated_season_eval,
)
from fplt.cli import main
from fplt.models.pipeline_spec import PolicyChips
from fplt.models.spec import load_model_specs
from fplt.optimise.chip_gate import ChipHoldGate, GatedChip, deadline_chip_gain
from fplt.optimise.chip_scheduler import (
    RANK_LANDMARK,
    RANK_UNSCORED,
    ChipOpportunity,
    _best_packing,
    _resolve_forced_collisions,
    schedule_chip_windows,
    windows_from_opportunities,
)
from fplt.optimise.chip_windows import ChipUseWindows, chip_arm_model_id
from fplt.optimise.decisions import (
    DEFAULT_CHIP_ARMS,
    DEFAULT_LIVE_CHIP_ARM,
    _scheduled_windows,
    read_chip_windows,
    read_decisions,
    run_chip_decision_board,
    run_plan,
    simulate_decisions,
)
from fplt.optimise.state import ChipInventory, SquadState, load_squad_state
from fplt.scoring.chips import ChipGrant, ChipRules
from fplt.settings import get_settings
from tests.builders import CHIP_WORLD_SEASON, staged_fixtures
from tests.squad_builder import copy_chip_world, install_decision_plan_memo

_SEASON = "2024-25"
_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI = 51 (GK 4; DEF 5,4,4,3; MID 6,5,5,3; FWD 7,5); bench = 8.
_OWNED_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0]
_OWNED_XPTS += [7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))
# Not owned: a GK and a FWD on club 6, the Free Hit pool.
_POOL = {98: ("GK", 5.0), 99: ("FWD", 6.0)}
_ALL = {"wildcard": 1, "freehit": 1, "bboost": 1, "3xc": 1}
_BB_ONLY = {"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0}
_FH_ONLY = {"wildcard": 0, "freehit": 1, "bboost": 0, "3xc": 0}
_MODEL = "rolling_mean_v1"


def _players() -> pl.DataFrame:
    keys = [*_OWNED, *_POOL]
    return pl.DataFrame(
        {
            "player_key": keys,
            "team_key": [1 + i // 3 for i in range(15)] + [6, 6],
            "position": _POSITIONS + [pos for pos, _ in _POOL.values()],
        }
    )


def _week(overrides: dict[int, float | None] | None = None) -> dict[int, float]:
    """One week's forecasts; an override of ``None`` drops the player (blank)."""
    base = dict(zip(_OWNED, _OWNED_XPTS, strict=True))
    base |= {key: xpts for key, (_, xpts) in _POOL.items()}
    for key, value in (overrides or {}).items():
        if value is None:
            base.pop(key)
        else:
            base[key] = value
    return base


def _predictions(
    gws: Iterable[int], weeks: dict[int, dict[int, float | None]] | None = None
) -> pl.DataFrame:
    rows = [
        {"gw": gw, "player_key": key, "xpts": xpts}
        for gw in gws
        for key, xpts in _week((weeks or {}).get(gw)).items()
    ]
    return pl.DataFrame(rows)


# Every owned player at 5 xPts: bench 20 (8 in a normal week).
_BIG_BENCH: dict[int, float | None] = dict.fromkeys(_OWNED, 5.0)
# Club 1 (keys 1-3: both owned GKs and the best DEF) has no forecast.
_OWNED_BLANK: dict[int, float | None] = dict.fromkeys((1, 2, 3))


def _fixtures(
    *, doubles: tuple[int, ...] = (), blanks: tuple[int, ...] = ()
) -> pl.DataFrame:
    """Six clubs, three games a week; a double adds 1 v 3, a blank drops 5 v 6."""
    rows = [
        {"season": _SEASON, "gw": gw, "team_h_key": home, "team_a_key": away}
        for gw in range(1, 39)
        for home, away in ((1, 2), (3, 4), (5, 6))
        if not (gw in blanks and home == 5)
    ]
    rows += [
        {"season": _SEASON, "gw": gw, "team_h_key": 1, "team_a_key": 3}
        for gw in doubles
    ]
    return staged_fixtures(rows)


def _schedule(
    *,
    forecast: bool,
    as_of_gw: int = 5,
    short_horizon: int = 3,
    predictions: pl.DataFrame | None = None,
    fixtures: pl.DataFrame | None = None,
    remaining: dict[str, int] | None = None,
    owned: list[int] | None = None,
    players: pl.DataFrame | None = None,
    hold_gate: ChipHoldGate | None = None,
) -> ChipUseWindows:
    return schedule_chip_windows(
        fixtures if fixtures is not None else _fixtures(),
        season=_SEASON,
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=as_of_gw,
        short_horizon=short_horizon,
        predictions=(
            predictions
            if predictions is not None
            else _predictions(range(as_of_gw, min(38, as_of_gw + 9) + 1))
        ),
        player_teams=players if players is not None else _players(),
        owned_player_keys=_OWNED if owned is None else owned,
        inventory=ChipInventory.model_validate(
            {"remaining": remaining or _ALL, "played": []}
        ),
        forecast_scores=forecast,
        hold_gate=hold_gate,
    )


# --- gains used ----------------------------------------------------------------


def test_tiny_world_gains() -> None:
    """Pins the gains the scheduler tests below rely on."""
    players = _players()
    positions = dict(zip(players["player_key"], players["position"], strict=True))

    def gain(chip: GatedChip, week: dict[int, float]) -> float:
        return deadline_chip_gain(chip, week=week, positions=positions, owned=_OWNED)

    assert gain("bboost", _week()) == pytest.approx(8.0)
    assert gain("bboost", _week(_BIG_BENCH)) == pytest.approx(20.0)
    # Pool GK 5 for the owned GK 4 (+1); pool FWD 6 for the MID 3 (+3).
    assert gain("freehit", _week()) == pytest.approx(4.0)
    # Club 1 blanks (both owned GKs, DEF 5): the pool GK alone adds 5 more.
    assert gain("freehit", _week(_OWNED_BLANK)) == pytest.approx(9.0)


# --- Bench Boost ----------------------------------------------------------------


def test_ordinary_half_bench_boost_waits_for_the_better_forecast_week() -> None:
    """Regression: with no doubles every heuristic BB score is 0.

    ``optimised`` therefore allows the deadline week; ``forecast`` sees the
    GW9 bench (20 > 8) and holds BB for it.
    """
    predictions = _predictions(range(5, 15), {9: _BIG_BENCH})
    optimised = _schedule(forecast=False, predictions=predictions, remaining=_BB_ONLY)
    assert optimised.allows("bboost", 5)
    windows = _schedule(forecast=True, predictions=predictions, remaining=_BB_ONLY)
    assert windows.allowed["bboost"] == frozenset({9})
    assert windows.forced == {}
    assert windows.no_chip == frozenset({5, 6, 7})


def test_bench_boost_played_when_the_deadline_week_is_best() -> None:
    predictions = _predictions(range(5, 15), {5: _BIG_BENCH})
    windows = _schedule(forecast=True, predictions=predictions, remaining=_BB_ONLY)
    # GW6-7 (bench 8) tie the best later week, so the cut keeps them too.
    assert windows.allowed["bboost"] == frozenset({5, 6, 7})
    assert windows.forced == {"bboost": frozenset({5})}


def test_visible_double_beyond_forecasts_holds_bench_boost() -> None:
    """A GW17 double has no forecast but outranks the best forecast week."""
    predictions = _predictions(range(5, 15), {5: _BIG_BENCH})
    windows = _schedule(
        forecast=True,
        predictions=predictions,
        fixtures=_fixtures(doubles=(17,)),
        remaining=_BB_ONLY,
    )
    assert windows.allowed["bboost"] == frozenset({17})
    assert windows.forced == {}
    assert not any(windows.allows("bboost", gw) for gw in (5, 6, 7))


def test_double_inside_forecasts_is_scored_not_ranked() -> None:
    """A forecast double week competes on its forecast bench, not its flag."""
    predictions = _predictions(range(5, 15), {5: _BIG_BENCH})
    windows = _schedule(
        forecast=True,
        predictions=predictions,
        fixtures=_fixtures(doubles=(9,)),
        remaining=_BB_ONLY,
    )
    assert windows.forced == {"bboost": frozenset({5})}


# --- Free Hit -------------------------------------------------------------------


def test_ordinary_half_free_hit_waits_for_the_owned_blank_week() -> None:
    predictions = _predictions(range(5, 15), {10: _OWNED_BLANK})
    optimised = _schedule(forecast=False, predictions=predictions, remaining=_FH_ONLY)
    assert optimised.allows("freehit", 5)
    windows = _schedule(forecast=True, predictions=predictions, remaining=_FH_ONLY)
    assert windows.allowed["freehit"] == frozenset({10})
    assert windows.no_chip == frozenset({5, 6, 7})


def test_free_hit_played_when_the_deadline_week_is_best() -> None:
    predictions = _predictions(range(5, 15), {5: _OWNED_BLANK})
    windows = _schedule(forecast=True, predictions=predictions, remaining=_FH_ONLY)
    assert windows.forced == {"freehit": frozenset({5})}


def test_visible_blank_beyond_forecasts_holds_free_hit() -> None:
    predictions = _predictions(range(5, 15), {5: _OWNED_BLANK})
    windows = _schedule(
        forecast=True,
        predictions=predictions,
        fixtures=_fixtures(blanks=(18,)),
        remaining=_FH_ONLY,
    )
    assert windows.allowed["freehit"] == frozenset({18})
    assert windows.forced == {}


# --- Triple Captain / Wildcard / force-play -------------------------------------


@pytest.mark.parametrize("as_of_gw", [5, 12, 17, 22])
def test_triple_captain_and_wildcard_match_optimised(as_of_gw: int) -> None:
    gws = range(as_of_gw, min(38, as_of_gw + 9) + 1)
    predictions = _predictions(gws, {as_of_gw + 2: _BIG_BENCH})
    fixtures = _fixtures(doubles=(9, 25), blanks=(12, 30))
    windows = {
        arm: _schedule(
            forecast=arm, as_of_gw=as_of_gw, predictions=predictions, fixtures=fixtures
        )
        for arm in (False, True)
    }
    for chip in ("3xc", "wildcard"):
        assert windows[True].allowed[chip] == windows[False].allowed[chip]


def test_window_end_force_play_packs_every_chip_on_distinct_weeks() -> None:
    windows = _schedule(
        forecast=True,
        as_of_gw=16,
        short_horizon=3,
        predictions=_predictions(range(16, 20)),
        remaining=_ALL,
    )
    forced = [gw for weeks in windows.forced.values() for gw in weeks]
    assert sorted(forced) == [16, 17, 18, 19]
    assert set(windows.forced) == set(_ALL)


def test_scarce_packing_puts_bench_boost_and_free_hit_on_their_landmarks() -> None:
    """Four chips, four weeks, forecasts for GW16 only: landmarks rank first."""
    windows = _schedule(
        forecast=True,
        as_of_gw=16,
        short_horizon=1,
        predictions=_predictions([16]),
        fixtures=_fixtures(doubles=(18,), blanks=(19,)),
    )
    assert windows.forced["bboost"] == frozenset({18})
    assert windows.forced["freehit"] == frozenset({19})
    forced = [gw for weeks in windows.forced.values() for gw in weeks]
    assert sorted(forced) == [16, 17, 18, 19]


# --- optimised unchanged ---------------------------------------------------------

# ``optimised`` windows from the scheduler before the forecast arm existed
# (same calls as below): BB / FH / TC / WC with one use left in each half.
_OPTIMISED_BEFORE = {
    5: ChipUseWindows(
        allowed={
            "bboost": frozenset({9, 25}),
            "3xc": frozenset({9, 25}),
            "freehit": frozenset({12, 30}),
            "wildcard": frozenset({8, 24}),
        },
        no_chip=frozenset({5, 6, 7}),
    ),
    17: ChipUseWindows(
        allowed={
            "bboost": frozenset({17, 18, 19, 25}),
            "3xc": frozenset({17, 18, 19, 25}),
            "freehit": frozenset({17, 18, 19, 30}),
            "wildcard": frozenset({17, 18, 19, 24}),
        },
        forced={
            "bboost": frozenset({19}),
            "3xc": frozenset({18}),
            "freehit": frozenset({17}),
        },
    ),
    22: ChipUseWindows(
        allowed={
            "bboost": frozenset({25}),
            "3xc": frozenset({25}),
            "freehit": frozenset({30}),
            "wildcard": frozenset({22, 23, 24}),
        },
        forced={"wildcard": frozenset({24})},
    ),
}


@pytest.mark.parametrize("as_of_gw", sorted(_OPTIMISED_BEFORE))
def test_optimised_windows_unchanged(as_of_gw: int) -> None:
    gws = range(as_of_gw, min(38, as_of_gw + 9) + 1)
    windows = _schedule(
        forecast=False,
        as_of_gw=as_of_gw,
        predictions=_predictions(gws, {as_of_gw + 2: _BIG_BENCH}),
        fixtures=_fixtures(doubles=(9, 25), blanks=(12, 30)),
    )
    assert windows == _OPTIMISED_BEFORE[as_of_gw]


# --- failure modes ----------------------------------------------------------------


def test_draft_deadline_holds_bench_boost_and_free_hit() -> None:
    """No owned squad: hold BB / FH like the gated arm; TC / WC unchanged."""
    windows = _schedule(forecast=True, owned=[])
    optimised = _schedule(forecast=False, owned=[])
    assert windows.allowed["bboost"] == frozenset()
    assert windows.allowed["freehit"] == frozenset()
    for chip in ("3xc", "wildcard"):
        assert windows.allowed[chip] == optimised.allowed[chip]


def test_fail_loud_inputs() -> None:
    with pytest.raises(ValueError, match="forecast chip arm at GW5 needs player pos"):
        _schedule(forecast=True, players=_players().drop("position"))
    with pytest.raises(ValueError, match="no forecasts for GW7 inside the short"):
        _schedule(forecast=True, predictions=_predictions(range(5, 7)))
    with pytest.raises(ValueError, match="no forecasts for GW5 inside the short"):
        _schedule(forecast=True, predictions=_predictions(range(6, 10)))
    gate = ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": True},
            "quantiles": {
                chip: {"first": {"normal": [1.0, 1.0], "landmark": [1.0, 1.0]}}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )
    with pytest.raises(ValueError, match="forecast_scores or hold_gate, not both"):
        _schedule(forecast=True, hold_gate=gate)


# --- ranks in the cut, packing and collisions --------------------------------------


def _row(gw: int, score: float, rank: int = 0) -> ChipOpportunity:
    return ChipOpportunity(
        chip="bboost", window="first", gameweek=gw, score=score, rank=rank
    )


def test_unscored_weeks_stay_out_of_the_cut() -> None:
    """An unscored far week neither blocks a near week nor ties the best."""
    rows = (_row(5, 3.0), _row(6, 1.0), _row(12, 0.0, RANK_UNSCORED))
    windows = windows_from_opportunities(rows, as_of_gw=5, short_horizon=2)
    assert windows.allowed == {"bboost": frozenset({5, 6})}
    assert windows.forced == {"bboost": frozenset({5})}
    held = windows_from_opportunities(
        (_row(12, 0.0, RANK_UNSCORED),), as_of_gw=5, short_horizon=2
    )
    assert held.allowed == {"bboost": frozenset()}


def test_landmark_rank_beats_any_score() -> None:
    rows = (_row(5, 1000.0), _row(12, 0.0, RANK_LANDMARK))
    windows = windows_from_opportunities(rows, as_of_gw=5, short_horizon=2)
    assert windows.allowed == {"bboost": frozenset({12})}
    assert windows.forced == {}


def test_packing_counts_landmarks_before_points() -> None:
    grants = [ChipGrant(name="bboost", window="first")]
    scores = {("bboost", 18): 30.0, ("bboost", 19): 0.0}
    assert _best_packing(grants, [18, 19], scores, set(grants)) == {grants[0]: 18}
    plan = _best_packing(
        grants, [18, 19], scores, set(grants), landmarks={("bboost", 19)}
    )
    assert plan == {grants[0]: 19}


def test_forced_collision_does_not_compare_points_with_heuristic() -> None:
    by_grant = {
        ChipGrant(name="bboost", window="first"): [_row(5, 2.0)],
        ChipGrant(name="3xc", window="first"): [
            ChipOpportunity(chip="3xc", window="first", gameweek=5, score=9.0)
        ],
    }
    forced = {"bboost": 5, "3xc": 5}
    assert _resolve_forced_collisions(forced, by_grant) == {"3xc": 5}
    # Points vs heuristic: fixed chip order (BB before TC) decides.
    assert _resolve_forced_collisions(forced, by_grant, {"bboost"}) == {"bboost": 5}


# --- wiring ------------------------------------------------------------------------


def test_forecast_arm_is_opt_in_with_its_own_ledger_id() -> None:
    assert "forecast" not in DEFAULT_CHIP_ARMS
    assert DEFAULT_LIVE_CHIP_ARM == "optimised"
    assert chip_arm_model_id("abc", "forecast") == "abc::chip_forecast"
    assert PolicyChips().arm == "optimised"
    assert PolicyChips(arm="forecast").arm == "forecast"
    with pytest.raises(ValidationError, match="hold_gate needs arm 'gated'"):
        PolicyChips(arm="forecast", hold_gate="chip_hold_gate.yaml")


def _state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "purchase_price": 50, "selling_price": 50}
                for key in _OWNED
            ],
            "chips": {"remaining": _BB_ONLY, "played": []},
        }
    )


def test_scheduled_windows_forward_forecast_scores() -> None:
    predictions = _predictions(range(5, 15), {9: _BIG_BENCH})
    predictions = predictions.rename({"gw": "target_gw"}).with_columns(
        pl.lit(5).alias("as_of_gw")
    )
    kwargs = {
        "fixtures": _fixtures(),
        "season": _SEASON,
        "rules": ChipRules.for_season("2025-26"),
        "as_of_gw": 5,
        "short_horizon": 3,
        "predictions": predictions,
        "pool": _players().with_columns(pl.lit(50).alias("price")),
        "state": _state(),
        "gameweeks": list(range(5, 39)),
    }
    assert _scheduled_windows(**kwargs).allows("bboost", 5)
    forecast = _scheduled_windows(**kwargs, forecast_scores=True)
    assert forecast.allowed["bboost"] == frozenset({9})


def test_simulate_decisions_refuses_precomputed_windows_for_forecast() -> None:
    with pytest.raises(ValueError, match="'forecast' schedules its windows"):
        simulate_decisions(
            pl.DataFrame(),
            pl.DataFrame(),
            pl.DataFrame(),
            _state(),
            model_id="m",
            season=_SEASON,
            gameweeks=[5],
            horizon=3,
            chip_arm="forecast",
            chip_rules_season="2025-26",
            chip_windows=ChipUseWindows(),
            fixtures=_fixtures(),
        )


@pytest.fixture
def _plan_memo(monkeypatch: pytest.MonkeyPatch) -> None:
    install_decision_plan_memo(monkeypatch)


# A legal fifteen from the chip world (see ``test_gated_chip_arm``).
_WORLD_OWNED = (10, 20, 11, 21, 31, 61, 62, 13, 23, 33, 43, 53, 44, 54, 64)


@pytest.mark.slow
@pytest.mark.usefixtures("_plan_memo")
def test_run_plan_forecast_arm_logs_its_windows(tmp_path: Path) -> None:
    copy_chip_world(tmp_path)
    state = SquadState.model_validate(
        {
            "bank": 100,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "hit_cost": 4,
            "decay": 0.9,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "selling_price": 40 + key // 10}
                for key in _WORLD_OWNED
            ],
        }
    )
    _plan, _path, report, _run = run_plan(
        tmp_path,
        _MODEL,
        CHIP_WORLD_SEASON,
        5,
        2,
        squad=state,
        chip_rules_season="2025-26",
        price_forecast_method=None,
        chip_arm="forecast",
    )
    logged = read_chip_windows(tmp_path)
    assert logged["model_id"].to_list() == [
        chip_arm_model_id(load_model_specs()[_MODEL].model_id, "forecast")
    ]
    assert "## Chip windows" in report


@pytest.mark.slow
@pytest.mark.usefixtures("_plan_memo")
def test_board_runs_the_forecast_arm(tmp_path: Path) -> None:
    copy_chip_world(tmp_path)
    board = run_chip_decision_board(
        tmp_path,
        [_MODEL],
        CHIP_WORLD_SEASON,
        1,
        4,
        1,
        arms=["forecast"],
        chip_rules_season="2025-26",
    )
    assert board["chip_arm"].to_list() == ["forecast"]
    ids = set(read_decisions(tmp_path)["model_id"].to_list())
    assert ids == {chip_arm_model_id(load_model_specs()[_MODEL].model_id, "forecast")}


def test_sim_season_policies_and_eval_take_the_forecast_arm() -> None:
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    policies = chip_arm_policies(preds, base_model_id="m", arms=["off", "forecast"])
    assert [(p.policy_id, p.chip_arm, p.chip_hold_gate) for p in policies] == [
        ("m", "off", None),
        ("m::chip_forecast", "forecast", None),
    ]
    seen: dict[str, object] = {}

    def spy(*_args: object, **kwargs: object) -> pl.DataFrame:
        seen[str(kwargs["model_id"])] = kwargs["chip_arm"]
        return pl.DataFrame()

    with (
        patch("fplt.backtest.simulated_season.simulate_decisions", side_effect=spy),
        patch(
            "fplt.backtest.simulated_season.summarise_decisions",
            return_value=pl.DataFrame(),
        ),
    ):
        run_simulated_season_eval(
            pl.DataFrame(
                {
                    "gw": [1],
                    "player_key": [1],
                    "position": ["MID"],
                    "team_key": [1],
                    "price": [50],
                }
            ),
            [
                DecisionPolicy("m", preds),
                DecisionPolicy("m::chip_forecast", preds, chip_arm="forecast"),
            ],
            load_squad_state().model_copy(
                update={"owned": [], "bank": 1000, "free_transfers": 1}
            ),
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            path_actuals=pl.DataFrame(
                {
                    "path_id": [0],
                    "gw": [1],
                    "player_key": [1],
                    "actual_pts": [2],
                    "actual_minutes": [90],
                }
            ),
            fixtures=pl.DataFrame({"season": ["2025-26"]}),
        )
    assert seen == {"m": "off", "m::chip_forecast": "forecast"}


@pytest.mark.parametrize(
    ("argv", "target", "formatter"),
    [
        (
            [
                "decisions",
                "--chip-board",
                "--season",
                "2025-26",
                "--models",
                _MODEL,
                "--chip-arms",
                "optimised",
                "forecast",
                "--summarise-only",
            ],
            "fplt.cli.run_chip_decision_board",
            "fplt.cli.format_chip_decision_scoreboard",
        ),
        (
            ["sim-season", "--season", "2025-26", "--chip-arms", "off", "forecast"],
            "fplt.cli.run_chip_arm_sim_season",
            "fplt.cli.format_simulated_season_report",
        ),
    ],
)
def test_cli_boards_accept_the_forecast_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    target: str,
    formatter: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    with patch(target) as run_mock, patch(formatter, return_value="board"):
        try:
            main(argv)
        finally:
            get_settings.cache_clear()
    assert list(run_mock.call_args.kwargs["arms"])[-1] == "forecast"
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] is None


def test_cli_plan_forwards_the_forecast_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    get_settings.cache_clear()
    argv = ["plan", "--model", _MODEL, "--season", "2025-26", "--gw", "3"]
    with patch(
        "fplt.cli.run_plan", return_value=(None, tmp_path, "report", "run")
    ) as run_mock:
        try:
            main([*argv, "--chip-arm", "forecast"])
        finally:
            get_settings.cache_clear()
    assert run_mock.call_args.kwargs["chip_arm"] == "forecast"
    assert run_mock.call_args.kwargs["chip_hold_gate_path"] is None
