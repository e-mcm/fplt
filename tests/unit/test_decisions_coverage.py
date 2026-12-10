"""Coverage-focused unit tests for ``fplt.optimise.decisions`` helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import polars as pl
import pytest

from fplt.models.spec_identity import load_model_id_aliases
from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.decisions import (
    MissingForecastsError,
    _actual_rows,
    _actuals,
    _consume_chip,
    _decisions,
    _empty_decisions,
    _explain_chip_windows_note,
    _next_free_after_chip,
    _normalize_price_forecast_method,
    _prediction_rows,
    _rule_based_windows,
    _scheduled_windows,
    _static_windows_for_arm,
    _window_points,
    actual_rows_from_ledger,
    format_chip_decision_scoreboard,
    points_from_ledger,
    prediction_rows_from_ledger,
    read_chip_windows,
    read_decisions,
    require_deadline_forecasts,
    run_chip_decision_board,
    run_plan,
    simulate_decisions,
    summarise_chip_decisions,
    write_chip_windows,
    write_decisions,
)
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipRules
from tests.builders import staged_fixtures


def _inventory(**remaining: int) -> ChipInventory:
    base = {"wildcard": 1, "freehit": 1, "bboost": 1, "3xc": 1}
    base.update(remaining)
    return ChipInventory(remaining=base, played=[])


def _rules(*, free_hit_keeps: bool = True) -> ChipRules:
    return ChipRules.model_validate(
        {
            "one_chip_per_gameweek": True,
            "free_hit_keeps_free_transfers": free_hit_keeps,
            "windows": [
                {
                    "id": "all",
                    "start_event": 1,
                    "stop_event": 38,
                    "carries_over": False,
                }
            ],
            "grants": [
                {"name": "wildcard", "window": "all"},
                {"name": "freehit", "window": "all"},
                {"name": "bboost", "window": "all"},
                {"name": "3xc", "window": "all"},
            ],
        }
    )


def _decision_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "model_id": "m1",
        "season": "2024-25",
        "gw": 1,
        "player_key": 1,
        "position": "MID",
        "in_xi": True,
        "captain": False,
        "vice": False,
        "bought": False,
        "sold": False,
        "xpts": 4.0,
        "actual_pts": 5,
        "actual_minutes": 90,
        "hit": 0.0,
        "free_transfers": 1,
        "chip": None,
    }
    row.update(overrides)
    return row


def test_points_from_ledger_empty_and_no_match() -> None:
    empty = points_from_ledger(pl.DataFrame(), "m", "2024-25", 1, [1])
    assert empty.is_empty()
    ledger = pl.DataFrame(
        {
            "model_id": ["other"],
            "as_of_season": ["2024-25"],
            "as_of_gw": [1],
            "target_season": ["2024-25"],
            "target_gw": [1],
            "player_key": [1],
            "xpts": [2.0],
            "fixture_id": [10],
        }
    )
    assert points_from_ledger(ledger, "m", "2024-25", 1, [1]).is_empty()


def test_read_write_decisions_and_chip_windows_empty_paths(tmp_path: Path) -> None:
    assert read_decisions(tmp_path).is_empty()
    assert read_chip_windows(tmp_path).is_empty()
    path = write_decisions(tmp_path, _empty_decisions())
    assert path.name == "part.parquet"
    assert not path.exists()
    win_path = write_chip_windows(
        tmp_path, model_id="m", season="2024-25", windows_by_gw={}
    )
    assert win_path.name == "part.parquet"
    assert not win_path.exists()


def test_write_decisions_adds_chip_column_when_missing(tmp_path: Path) -> None:
    row = _decision_row()
    del row["chip"]
    frame = pl.DataFrame([row])
    path = write_decisions(tmp_path, frame)
    loaded = read_decisions(tmp_path)
    assert path.exists()
    assert "chip" in loaded.columns
    assert loaded.height == 1


def _forecasts(pairs: list[tuple[int, int]]) -> pl.DataFrame:
    """One forecast row per ``(as_of_gw, target_gw)`` pair."""
    return pl.DataFrame(
        {
            "as_of_gw": [as_of for as_of, _ in pairs],
            "target_gw": [target for _, target in pairs],
            "player_key": [1] * len(pairs),
            "xpts": [1.0] * len(pairs),
        },
        schema={
            "as_of_gw": pl.Int64(),
            "target_gw": pl.Int64(),
            "player_key": pl.Int64(),
            "xpts": pl.Float64(),
        },
    )


def _forecast_ledger(model_ids: list[str], season: str = "2024-25") -> pl.DataFrame:
    """Ledger columns ``require_deadline_forecasts`` reads, one row per id."""
    return pl.DataFrame(
        {
            "model_id": model_ids,
            "as_of_season": [season] * len(model_ids),
            "target_season": [season] * len(model_ids),
        }
    )


def test_require_deadline_forecasts_accepts_any_forecast_inside_the_horizon() -> None:
    # GW1 has its own week; GW2 has only next week's forecast (inside H=2).
    predictions = _forecasts([(1, 1), (2, 3)])
    require_deadline_forecasts(
        predictions, model_id="m", season="2024-25", gameweeks=[1, 2], horizon=2
    )
    require_deadline_forecasts(
        pl.DataFrame(), model_id="m", season="2024-25", gameweeks=[], horizon=3
    )


@pytest.mark.parametrize(
    "predictions",
    [
        pytest.param(pl.DataFrame(), id="no-columns"),
        pytest.param(_forecasts([]), id="no-rows"),
        # Issued at other deadlines, or for a week outside the horizon.
        pytest.param(_forecasts([(1, 2), (1, 3), (2, 4), (3, 5)]), id="outside"),
    ],
)
def test_require_deadline_forecasts_names_model_season_and_gameweeks(
    predictions: pl.DataFrame,
) -> None:
    with pytest.raises(MissingForecastsError) as caught:
        require_deadline_forecasts(
            predictions, model_id="m", season="2024-25", gameweeks=[2, 3], horizon=2
        )
    error = caught.value
    assert isinstance(error, ValueError)
    assert (error.model_id, error.season, error.gameweeks) == ("m", "2024-25", [2, 3])
    assert error.other_model_ids is None
    assert error.old_model_ids == []
    assert str(error) == (
        "no forecasts for model_id='m' season='2024-25' at 2 of 2 simulated "
        "deadlines (GW2, GW3): each deadline needs predictions issued at it "
        "(as_of_gw) for a gameweek inside its horizon"
    )


def test_require_deadline_forecasts_lists_only_the_missing_deadlines() -> None:
    with pytest.raises(MissingForecastsError) as caught:
        require_deadline_forecasts(
            _forecasts([(1, 1), (3, 3)]),
            model_id="m",
            season="2024-25",
            gameweeks=[1, 2, 3],
            horizon=1,
        )
    assert caught.value.gameweeks == [2]
    assert "1 of 3 simulated deadlines (GW2)" in str(caught.value)


def test_require_deadline_forecasts_caps_the_horizon_at_gameweek_38() -> None:
    # H=3 at GW38 looks at GW38 only; a GW39 row is not a forecast for it.
    with pytest.raises(MissingForecastsError, match=r"\(GW38\)"):
        require_deadline_forecasts(
            _forecasts([(38, 39)]),
            model_id="m",
            season="2024-25",
            gameweeks=[38],
            horizon=3,
        )


def test_require_deadline_forecasts_reports_other_ledger_model_ids() -> None:
    ledger = pl.concat(
        [
            _forecast_ledger(["zz", "m", "aa", "aa"]),
            # Another season's rows are not forecasts for this one.
            _forecast_ledger(["other-season"], season="2023-24"),
        ]
    )
    with pytest.raises(MissingForecastsError) as caught:
        require_deadline_forecasts(
            _forecasts([]),
            model_id="m",
            season="2024-25",
            gameweeks=[1],
            horizon=1,
            ledger=ledger,
        )
    assert caught.value.other_model_ids == ["aa", "zz"]
    assert caught.value.old_model_ids == []
    assert (
        "the predictions ledger holds 2024-25 forecasts under other model ids: "
        "aa, zz; run fplt predict"
    ) in str(caught.value)


@pytest.mark.parametrize(
    "ledger",
    [
        pytest.param(pl.DataFrame(), id="empty-ledger"),
        pytest.param(_forecast_ledger(["m"]), id="only-this-model"),
    ],
)
def test_require_deadline_forecasts_says_when_no_other_model_has_rows(
    ledger: pl.DataFrame,
) -> None:
    with pytest.raises(MissingForecastsError) as caught:
        require_deadline_forecasts(
            _forecasts([]),
            model_id="m",
            season="2024-25",
            gameweeks=[1],
            horizon=1,
            ledger=ledger,
        )
    assert caught.value.other_model_ids == []
    assert str(caught.value).endswith(
        "; the predictions ledger holds no 2024-25 forecasts under any other "
        "model id; run fplt predict / backtest for this spec first"
    )


def test_require_deadline_forecasts_flags_the_models_own_old_id() -> None:
    alias = load_model_id_aliases()[0]
    with pytest.raises(MissingForecastsError) as caught:
        require_deadline_forecasts(
            _forecasts([]),
            model_id=alias.new_model_id,
            season="2024-25",
            gameweeks=[1],
            horizon=1,
            ledger=_forecast_ledger(["unrelated", alias.old_model_id]),
        )
    assert caught.value.other_model_ids == sorted(["unrelated", alias.old_model_id])
    assert caught.value.old_model_ids == [alias.old_model_id]
    assert (
        f"({alias.old_model_id} is this model's id before its "
        "model_id_aliases.yaml move; readers do not map old ids yet)"
    ) in str(caught.value)


def test_simulate_refuses_a_deadline_without_forecasts_before_solving() -> None:
    """Kind guard: no caller of ``simulate_decisions`` can play zero forecasts."""
    candidates = pl.DataFrame(
        {
            "gw": [1, 2],
            "player_key": [1, 1],
            "position": ["MID", "MID"],
            "team_key": [1, 1],
            "price": [50, 50],
        }
    )
    actuals = pl.DataFrame(
        {"gw": [1], "player_key": [1], "actual_pts": [1], "actual_minutes": [90]}
    )
    state = SquadState.model_validate(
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
    with (
        patch("fplt.optimise.decisions.plan_squad") as solve,
        pytest.raises(MissingForecastsError) as caught,
    ):
        simulate_decisions(
            candidates,
            _forecasts([(1, 1)]),
            actuals,
            state,
            model_id="m::chip_optimised",
            season="2024-25",
            gameweeks=[1, 2],
            horizon=1,
        )
    solve.assert_not_called()
    assert caught.value.model_id == "m::chip_optimised"
    assert caught.value.gameweeks == [2]


def test_simulate_rejects_unknown_chip_arm_and_empty_gw_pool() -> None:
    candidates = pl.DataFrame(
        {
            "gw": [1],
            "player_key": [1],
            "position": ["MID"],
            "team_key": [1],
            "price": [50],
        }
    )
    predictions = pl.DataFrame(
        {
            "as_of_gw": [1, 2],
            "target_gw": [1, 2],
            "player_key": [1, 1],
            "xpts": [1.0, 1.0],
        }
    )
    actuals = pl.DataFrame(
        {
            "gw": [1],
            "player_key": [1],
            "actual_pts": [1],
            "actual_minutes": [90],
        }
    )
    state = SquadState.model_validate(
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
    with pytest.raises(ValueError, match="unknown chip_arm"):
        simulate_decisions(
            candidates,
            predictions,
            actuals,
            state,
            model_id="m",
            season="2024-25",
            gameweeks=[1],
            horizon=1,
            chip_arm="not_an_arm",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="no candidates for gw"):
        simulate_decisions(
            candidates,
            predictions,
            actuals,
            state,
            model_id="m",
            season="2024-25",
            gameweeks=[2],
            horizon=1,
        )


def test_run_plan_rejects_unknown_chip_arm(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown chip_arm"):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            chip_arm="bogus",  # type: ignore[arg-type]
        )


def test_chip_board_rejects_empty_models_or_arms(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="models must be non-empty"):
        run_chip_decision_board(tmp_path, [], "2024-25", 1, 2, 1, simulate=False)
    with pytest.raises(ValueError, match="arms must be non-empty"):
        run_chip_decision_board(
            tmp_path,
            ["rolling_mean_v1"],
            "2024-25",
            1,
            2,
            1,
            arms=[],
            simulate=False,
        )


def test_summarise_and_format_empty_chip_board() -> None:
    summary = summarise_chip_decisions(
        _empty_decisions(), season="2024-25", chip_rules_season="2024-25"
    )
    assert summary.is_empty()
    assert format_chip_decision_scoreboard(summary) == (
        "_No chip-decision rows to score._"
    )


def test_prediction_and_actual_rows_empty_paths() -> None:
    assert prediction_rows_from_ledger(pl.DataFrame(), "m", "2024-25").is_empty()
    assert actual_rows_from_ledger(pl.DataFrame(), "m", "2024-25").is_empty()
    wrong = pl.DataFrame(
        {
            "model_id": ["other"],
            "as_of_season": ["2024-25"],
            "target_season": ["2024-25"],
            "as_of_gw": [1],
            "target_gw": [1],
            "player_key": [1],
            "xpts": [1.0],
            "actual_pts": [2],
            "actual_minutes": [90],
            "horizon": [1],
        }
    )
    assert _prediction_rows(wrong, "m", "2024-25").is_empty()
    assert _actual_rows(wrong, "m", "2024-25").is_empty()


def test_actual_rows_horizon_filter_without_fixture_id() -> None:
    ledger = pl.DataFrame(
        {
            "model_id": ["m", "m"],
            "target_season": ["2024-25", "2024-25"],
            "target_gw": [1, 1],
            "player_key": [1, 1],
            "actual_pts": [3, 5],
            "horizon": [1, 2],
            "as_of_gw": [1, 1],
        }
    )
    out = _actual_rows(ledger, "m", "2024-25")
    assert out.height == 1
    assert out["actual_pts"][0] == 3
    assert out["actual_minutes"][0] is None


def test_window_points_empty() -> None:
    assert _window_points(pl.DataFrame(), 1, [1, 2]).is_empty()
    preds = pl.DataFrame(
        {
            "as_of_gw": [2],
            "target_gw": [2],
            "player_key": [1],
            "xpts": [1.0],
        }
    )
    assert _window_points(preds, 1, [1]).is_empty()


def test_normalize_price_forecast_method() -> None:
    assert _normalize_price_forecast_method(None) is None
    assert _normalize_price_forecast_method("flat") is None
    assert _normalize_price_forecast_method("mean_gw_delta") == "mean_gw_delta"
    with pytest.raises(ValueError, match="unknown price forecast"):
        _normalize_price_forecast_method("magic")  # type: ignore[arg-type]


def test_next_free_after_chip_wildcard_and_freehit() -> None:
    state = SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 2,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [],
        }
    )
    assert _next_free_after_chip(state, chip="wildcard", moves=3, rules=None) == 1
    keep = _next_free_after_chip(
        state, chip="freehit", moves=0, rules=_rules(free_hit_keeps=True)
    )
    assert keep == 2  # banked FTs kept, no moves
    reset = _next_free_after_chip(
        state, chip="freehit", moves=0, rules=_rules(free_hit_keeps=False)
    )
    assert reset == 1


def test_consume_chip_errors() -> None:
    inv = _inventory(wildcard=0, freehit=0, bboost=0, **{"3xc": 0})
    with pytest.raises(ValueError, match="unknown chip"):
        _consume_chip(inv, "assistant_manager", 1)
    with pytest.raises(ValueError, match="no remaining"):
        _consume_chip(inv, "wildcard", 1)
    updated = _consume_chip(_inventory(), "bboost", 5)
    assert updated.remaining["bboost"] == 0
    assert updated.played[0].name == "bboost"
    assert updated.played[0].gw == 5


def test_static_windows_only_pass_through_precomputed_windows() -> None:
    pre = ChipUseWindows(allowed={"bboost": frozenset({1})})
    assert _static_windows_for_arm("rule_based", chip_windows=pre) is pre
    assert _static_windows_for_arm("optimised", chip_windows=None) is None
    assert _static_windows_for_arm("rule_based", chip_windows=None) is None
    assert _static_windows_for_arm("off", chip_windows=pre) is None


def _rule_based_state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "hit_cost": 4,
            "decay": 0.9,
            "bench_weight": 0.0,
            "owned": [],
            "chips": _inventory().model_dump(),
        }
    )


def test_rule_based_windows_requires_fixtures_and_forecast_deadline() -> None:
    fixtures = staged_fixtures(
        [{"season": "2024-25", "gw": 2, "team_h_key": 1, "team_a_key": 2}]
    )
    preds = pl.DataFrame({"target_gw": [2], "player_key": [1], "xpts": [1.0]})
    for bad in (None, pl.DataFrame()):
        with pytest.raises(ValueError, match="requires fixtures"):
            _rule_based_windows(
                fixtures=bad,
                season="2024-25",
                rules=_rules(),
                as_of_gw=2,
                predictions=preds,
                state=_rule_based_state(),
                gameweeks=[2],
            )
    with pytest.raises(ValueError, match="as_of_gw on predictions"):
        _rule_based_windows(
            fixtures=fixtures,
            season="2024-25",
            rules=_rules(),
            as_of_gw=2,
            predictions=preds,
            state=_rule_based_state(),
            gameweeks=[2],
        )


def test_rule_based_windows_rank_tc_on_this_deadlines_forecasts_only() -> None:
    """Regression (grain): TC ranking took the max over every forecast deadline.

    GW10 and GW12 have equal doubles. Forecasts made at GW2 prefer GW12; a
    later (GW9) forecast prefers GW10 and must not be seen at GW2.
    """
    rows = [
        {"season": "2024-25", "gw": gw, "team_h_key": home, "team_a_key": away}
        for gw in (10, 12)
        for home, away in ((1, 2), (1, 3))
    ]
    fixtures = staged_fixtures(rows)
    preds = pl.DataFrame(
        {
            "as_of_gw": [2, 2, 9, 9],
            "target_gw": [10, 12, 10, 12],
            "player_key": [1, 1, 1, 1],
            "xpts": [5.0, 9.0, 30.0, 1.0],
        }
    )
    rules = ChipRules.for_season("2025-26")
    windows = _rule_based_windows(
        fixtures=fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=2,
        predictions=preds,
        state=_rule_based_state(),
        gameweeks=list(range(1, 39)),
    )
    # BB takes the first-ranked double; TC the next. GW12 ranks first at GW2.
    assert windows.forced["bboost"] == frozenset({12})
    assert windows.forced["3xc"] == frozenset({10})


def test_scheduled_windows_requires_fixtures() -> None:
    state = SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [],
        }
    )
    with pytest.raises(ValueError, match="requires fixtures"):
        _scheduled_windows(
            fixtures=None,
            season="2024-25",
            rules=_rules(),
            as_of_gw=1,
            short_horizon=3,
            predictions=pl.DataFrame(
                {"target_gw": [1], "player_key": [1], "xpts": [1.0]}
            ),
            pool=pl.DataFrame({"player_key": [1], "team_key": [1]}),
            state=state,
            gameweeks=[1],
        )


def _tc_only_state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [],
            "chips": {
                "remaining": {"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 1},
                "played": [],
            },
        }
    )


def _schedule_tc(predictions: pl.DataFrame) -> ChipUseWindows:
    fixtures = staged_fixtures(
        [
            {"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2}
            for gw in range(5, 13)
        ]
    )
    return _scheduled_windows(
        fixtures=fixtures,
        season="2024-25",
        rules=_rules(),
        as_of_gw=5,
        short_horizon=2,
        predictions=predictions,
        pool=pl.DataFrame({"player_key": [1], "team_key": [1]}),
        state=_tc_only_state(),
        gameweeks=list(range(5, 13)),
        force_play=False,
    )


def test_scheduled_windows_ignore_forecasts_from_other_deadlines() -> None:
    """Regression (bug:grain): the optimised scheduler read the whole ledger.

    ``run_decisions`` / ``run_plan`` pass every ``as_of_gw`` of the season.
    A forecast made after the GW5 deadline (as_of 8: 30 xpts in GW8) moved
    Triple Captain off GW5; a stale as_of 3 row overwrote GW6. Only forecasts
    made at the deadline being planned may shape its chip windows.
    """
    deadline = pl.DataFrame(
        {
            "as_of_gw": [5, 5],
            "target_gw": [5, 6],
            "player_key": [1, 1],
            "xpts": [6.0, 6.0],
        }
    )
    other_deadlines = pl.DataFrame(
        {
            "as_of_gw": [8, 3],
            "target_gw": [8, 6],
            "player_key": [1, 1],
            "xpts": [30.0, 1.0],
        }
    )
    pit_only = _schedule_tc(deadline)
    assert pit_only.allows("3xc", 5)
    assert _schedule_tc(pl.concat([deadline, other_deadlines])) == pit_only


def test_scheduled_windows_require_as_of_gw() -> None:
    """Without ``as_of_gw`` the scheduler cannot tell deadline-visible rows."""
    with pytest.raises(ValueError, match="as_of_gw"):
        _schedule_tc(pl.DataFrame({"target_gw": [5], "player_key": [1], "xpts": [6.0]}))


def test_actuals_without_minutes_column() -> None:
    frame = pl.DataFrame({"gw": [1, 1], "player_key": [1, 1], "actual_pts": [2, 3]})
    out = _actuals(frame)
    assert out.height == 1
    assert out["actual_pts"][0] == 5
    assert out["actual_minutes"][0] is None


def test_explain_chip_windows_note_paths(tmp_path: Path) -> None:
    assert (
        _explain_chip_windows_note(tmp_path, model_id="m", season="2024-25", gameweek=1)
        is None
    )
    windows = ChipUseWindows(
        allowed={"bboost": frozenset({1})},
        forced={"bboost": frozenset({1})},
        no_chip=frozenset({2}),
    )
    write_chip_windows(
        tmp_path,
        model_id="m::chip_optimised",
        season="2024-25",
        windows_by_gw={1: windows},
    )
    note = _explain_chip_windows_note(
        tmp_path, model_id="m", season="2024-25", gameweek=1
    )
    assert note is not None
    assert "chip_windows" in note
    assert "bboost" in note
    assert (
        _explain_chip_windows_note(tmp_path, model_id="m", season="2024-25", gameweek=3)
        is None
    )


def test_decisions_schema_coerces_missing_chip() -> None:
    row = _decision_row()
    del row["chip"]
    checked = _decisions(pl.DataFrame([row]))
    assert checked["chip"][0] is None


def test_explain_decision_gameweek_missing_and_with_windows(tmp_path: Path) -> None:
    from fplt.models.spec import load_model_specs
    from fplt.optimise.decisions import explain_decision_gameweek

    spec = load_model_specs()["rolling_mean_v1"]
    with pytest.raises(ValueError, match="no decision rows"):
        explain_decision_gameweek(tmp_path, "rolling_mean_v1", "2024-25", 1)

    row = _decision_row(model_id=spec.model_id, player_key=1, gw=1)
    write_decisions(tmp_path, pl.DataFrame([row]))
    windows = ChipUseWindows(allowed={"bboost": frozenset({1})})
    write_chip_windows(
        tmp_path,
        model_id=f"{spec.model_id}::chip_optimised",
        season="2024-25",
        windows_by_gw={1: windows},
    )
    with (
        patch(
            "fplt.optimise.decisions._player_names",
            return_value={1: "PlayerOne"},
        ),
        patch(
            "fplt.optimise.decisions.explain_gameweek",
            return_value="body\n",
        ),
        patch("fplt.optimise.decisions.PITData"),
        patch("fplt.optimise.decisions.DataStore"),
    ):
        text = explain_decision_gameweek(tmp_path, "rolling_mean_v1", "2024-25", 1)
    assert "rolling_mean_v1" in text
    assert "chip_windows" in text
    assert "hit=" in text


def test_chip_windows_log_filled_when_provided() -> None:
    """``chip_windows_log`` records active windows for optimised arm."""
    # Minimal smoke via mock: ensure the log branch assigns when provided.
    log: dict[int, ChipUseWindows] = {}
    windows = ChipUseWindows(allowed={"3xc": frozenset({1})})
    # Drive the log assignment path without a full MILP by patching plan_squad.
    candidates = pl.DataFrame(
        {
            "gw": [1] * 15,
            "player_key": list(range(1, 16)),
            "position": ["GK", "DEF", "DEF", "DEF", "DEF", "DEF"]
            + ["MID"] * 5
            + ["FWD"] * 4,
            "team_key": [1, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 1, 2],
            "price": [45] * 15,
        }
    )
    predictions = pl.DataFrame(
        {
            "as_of_gw": [1] * 15,
            "target_gw": [1] * 15,
            "player_key": list(range(1, 16)),
            "xpts": [float(i) for i in range(1, 16)],
        }
    )
    actuals = pl.DataFrame(
        {
            "gw": [1] * 15,
            "player_key": list(range(1, 16)),
            "actual_pts": [2] * 15,
            "actual_minutes": [90] * 15,
        }
    )
    state = SquadState.model_validate(
        {
            "bank": 1000,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": 0.0,
            "owned": [],
            "chips": _inventory(),
        }
    )
    picks = pl.DataFrame(
        {
            "step": [0] * 15,
            "player_key": list(range(1, 16)),
            "position": candidates["position"].to_list(),
            "team_key": candidates["team_key"].to_list(),
            "price": [45] * 15,
            "xpts": [1.0] * 15,
            "in_xi": [True] * 11 + [False] * 4,
            "captain": [True] + [False] * 14,
            "vice": [False, True] + [False] * 13,
            "bought": [True] * 15,
            "sold": [False] * 15,
        }
    )
    fake_plan = MagicMock()
    fake_plan.picks = picks
    fake_plan.chips = [None]
    fake_plan.hits = [0.0]
    fake_plan.free_transfers = [1]
    fake_plan.points = 10.0
    with patch("fplt.optimise.decisions.plan_squad", return_value=fake_plan):
        frame = simulate_decisions(
            candidates,
            predictions,
            actuals,
            state,
            model_id="m",
            season="2024-25",
            gameweeks=[1],
            horizon=1,
            chip_arm="optimised",
            chip_rules_season="2025-26",
            chip_windows=windows,
            chip_windows_log=log,
        )
    assert 1 in log
    assert frame.height == 15
