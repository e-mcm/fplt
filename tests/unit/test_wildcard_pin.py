"""Wildcard pin for chip backtest boards (``fplt.optimise.wildcard_pin``)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from fplt.backtest.simulated_season import (
    DecisionPolicy,
    chip_arm_policies,
    run_chip_arm_sim_season,
    run_simulated_season_eval,
)
from fplt.cli import main
from fplt.optimise import decisions as decisions_mod
from fplt.optimise.chip_gate import ChipHoldGate, write_chip_hold_gate
from fplt.optimise.chip_report import run_chip_report
from fplt.optimise.chip_windows import (
    ChipUseWindows,
    chip_arm_model_id,
    parse_chip_arm_model_id,
)
from fplt.optimise.decisions import (
    read_chip_windows,
    read_decisions,
    run_chip_decision_board,
    run_decisions,
)
from fplt.optimise.state import ChipInventory, ChipPlay, load_squad_state
from fplt.optimise.wildcard_pin import (
    apply_wildcard_pin,
    pinned_wildcard_model_id,
    validate_wildcard_pin,
)
from fplt.scoring.chips import ChipName, ChipRules
from fplt.settings import get_settings
from tests.builders import (
    CHIP_WORLD_SEASON,
    stage_chip_world,
    write_chip_world_predictions,
)
from tests.squad_builder import copy_chip_world

_MODEL = "rolling_mean_v1"
_RULES = ChipRules.for_season("2025-26")
_FULL = ChipInventory(remaining=_RULES.remaining_counts(), played=[])
_SEASON = list(range(1, 39))


def _apply(
    windows: ChipUseWindows,
    pin: tuple[int, ...],
    *,
    as_of_gw: int = 2,
    inventory: ChipInventory = _FULL,
    rules: ChipRules = _RULES,
) -> ChipUseWindows:
    return apply_wildcard_pin(
        windows, pin, rules=rules, as_of_gw=as_of_gw, inventory=inventory
    )


def test_pinned_id_round_trips_through_chip_arm_ids() -> None:
    pinned = pinned_wildcard_model_id("abc", [25, 2])
    assert pinned == "abc::wc_pin_2_25"
    encoded = chip_arm_model_id(pinned, "gated")
    assert encoded == "abc::wc_pin_2_25::chip_gated"
    assert parse_chip_arm_model_id(encoded) == (pinned, "gated")
    assert parse_chip_arm_model_id(pinned) == (pinned, None)


def test_apply_replaces_the_arm_wildcard_and_keeps_other_hooks() -> None:
    windows = ChipUseWindows(
        allowed={"wildcard": frozenset({3, 4}), "bboost": frozenset({5, 7})},
        forced={"wildcard": frozenset({4}), "bboost": frozenset({5})},
        no_chip=frozenset({8}),
    )
    out = _apply(windows, (6, 25))
    assert out.allowed == {
        "wildcard": frozenset({6, 25}),
        "bboost": frozenset({5, 7}),
    }
    assert out.forced == {"wildcard": frozenset({6, 25}), "bboost": frozenset({5})}
    assert out.no_chip == frozenset({8})


def test_apply_drops_a_pinned_week_already_past() -> None:
    out = _apply(ChipUseWindows(), (6, 25), as_of_gw=7)
    assert out.allowed["wildcard"] == frozenset({25})
    assert out.forced == {"wildcard": frozenset({25})}
    # On the pinned week itself it is still live (forced at step 0).
    assert _apply(ChipUseWindows(), (6, 25), as_of_gw=6).forced["wildcard"] == {
        6,
        25,
    }


def test_apply_skips_a_window_whose_wildcard_is_spent() -> None:
    remaining: dict[ChipName, int] = {**_RULES.remaining_counts(), "wildcard": 1}
    spent = ChipInventory(remaining=remaining, played=[ChipPlay(name="wildcard", gw=3)])
    out = _apply(ChipUseWindows(), (6, 25), as_of_gw=4, inventory=spent)
    assert out.allowed["wildcard"] == frozenset({25})
    gone = ChipInventory(
        remaining={**remaining, "wildcard": 0},
        played=[ChipPlay(name="wildcard", gw=3), ChipPlay(name="wildcard", gw=21)],
    )
    held = _apply(ChipUseWindows(), (6, 25), as_of_gw=22, inventory=gone)
    # Nothing live: an explicit empty set forbids the Wildcard (a missing key
    # would leave it unrestricted, e.g. under rule-based windows).
    assert held.allowed["wildcard"] == frozenset()
    assert "wildcard" not in held.forced


def test_apply_pins_both_wildcard_windows_of_pre_2025_rules() -> None:
    rules = ChipRules.for_season("2024-25")
    inventory = ChipInventory(remaining=rules.remaining_counts(), played=[])
    out = _apply(ChipUseWindows(), (10, 30), rules=rules, inventory=inventory)
    assert out.forced == {"wildcard": frozenset({10, 30})}


def test_apply_pin_wins_collisions(caplog: pytest.LogCaptureFixture) -> None:
    windows = ChipUseWindows(
        allowed={"bboost": frozenset({5, 6}), "3xc": frozenset({7})},
        forced={"bboost": frozenset({5, 6}), "3xc": frozenset({7})},
    )
    with caplog.at_level(logging.WARNING, logger="fplt.optimise.wildcard_pin"):
        out = _apply(windows, (6,))
        alone = _apply(ChipUseWindows(forced={"3xc": frozenset({6})}), (6,))
    assert out.forced == {
        "wildcard": frozenset({6}),
        "bboost": frozenset({5}),
        "3xc": frozenset({7}),
    }
    assert out.allowed["bboost"] == frozenset({5, 6})
    assert alone.forced == {"wildcard": frozenset({6})}
    assert "displaces forced bboost in GW[6]" in caplog.text
    assert "displaces forced 3xc in GW[6]" in caplog.text


def test_apply_pin_trims_must_use_weeks(caplog: pytest.LogCaptureFixture) -> None:
    windows = ChipUseWindows(
        must_use={
            "freehit": frozenset({5, 6, 7}),
            "bboost": frozenset({6}),
            "wildcard": frozenset({5, 6}),
        },
    )
    with caplog.at_level(logging.WARNING, logger="fplt.optimise.wildcard_pin"):
        out = _apply(windows, (6,))
    assert out.must_use == {"freehit": frozenset({5, 7})}
    assert out.forced == {"wildcard": frozenset({6})}
    assert "takes must_use freehit week(s) GW[6]" in caplog.text
    assert "takes must_use bboost week(s) GW[6]" in caplog.text


def test_apply_lifts_no_chip_and_keeps_gated_empty_sets() -> None:
    windows = ChipUseWindows(
        allowed={"wildcard": frozenset({3}), "bboost": frozenset()},
        no_chip=frozenset({4, 5, 6}),
    )
    out = _apply(windows, (6,))
    assert out.no_chip == frozenset({4, 5})
    assert out.allowed == {"wildcard": frozenset({6}), "bboost": frozenset()}


def test_validate_returns_sorted_weeks() -> None:
    assert validate_wildcard_pin([25, 2], _RULES, gameweeks=_SEASON, draft_gw=1) == (
        2,
        25,
    )
    # One pin is enough: the other window plays no Wildcard.
    assert validate_wildcard_pin([30], _RULES, gameweeks=_SEASON, draft_gw=1) == (30,)


@pytest.mark.parametrize(
    ("pin", "gameweeks", "draft_gw", "rules_season", "match"),
    [
        ([], _SEASON, 1, "2025-26", "at least one gameweek"),
        ([5, 5], _SEASON, 1, "2025-26", r"repeats gameweeks \[5\]"),
        ([25], list(range(1, 10)), 1, "2025-26", r"GW25 is not a simulated.*1\.\.9"),
        ([2], list(range(2, 39)), 2, "2025-26", "GW2 is the initial draft"),
        ([1], _SEASON, None, "2025-26", r"GW1 is outside every Wildcard window"),
        ([3, 5], _SEASON, 1, "2025-26", r"'first' grants 1 Wildcard.*\[3, 5\]"),
        ([10, 12], _SEASON, 1, "2024-25", r"'first_wildcard' grants 1"),
    ],
)
def test_validate_rejects_bad_pins(
    pin: list[int],
    gameweeks: list[int],
    draft_gw: int | None,
    rules_season: str,
    match: str,
) -> None:
    rules = ChipRules.for_season(rules_season)
    with pytest.raises(ValueError, match=match):
        validate_wildcard_pin(pin, rules, gameweeks=gameweeks, draft_gw=draft_gw)


@pytest.mark.parametrize(
    ("pin", "message"),
    [([1], "GW1 is the initial draft"), ([12], "GW12 is not a simulated gameweek")],
)
def test_board_validates_pin_before_simulating(
    tmp_path: Path, pin: list[int], message: str
) -> None:
    """The up-front check uses staged deadlines (the chip world stages GW1-9)."""
    stage_chip_world(tmp_path)
    with (
        patch("fplt.optimise.decisions.run_decisions") as run_mock,
        pytest.raises(ValueError, match=message),
    ):
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            CHIP_WORLD_SEASON,
            1,
            12,
            1,
            chip_rules_season="2025-26",
            pin_wildcard=pin,
        )
    run_mock.assert_not_called()


def test_board_reads_only_pinned_rows(tmp_path: Path) -> None:
    stage_chip_world(tmp_path)
    base = decisions_mod.load_model_specs()[_MODEL].model_id
    pinned = pinned_wildcard_model_id(base, [5])
    rows = pl.DataFrame(
        {
            "model_id": [base, chip_arm_model_id(base, "optimised"), pinned],
            "season": [CHIP_WORLD_SEASON] * 3,
            "gw": [2, 2, 2],
        }
    )
    seen: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> Path:
        seen[str(kwargs["chip_arm"])] = kwargs["pin_wildcard"]
        return tmp_path

    def fake_summary(frame: pl.DataFrame, **_kwargs: object) -> pl.DataFrame:
        seen["read"] = frame["model_id"].to_list()
        return pl.DataFrame()

    with (
        patch("fplt.optimise.decisions.run_decisions", side_effect=fake_run),
        patch("fplt.optimise.decisions.read_decisions", return_value=rows),
        patch(
            "fplt.optimise.decisions.summarise_chip_decisions",
            side_effect=fake_summary,
        ),
    ):
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            CHIP_WORLD_SEASON,
            1,
            9,
            1,
            arms=["off", "optimised"],
            chip_rules_season="2025-26",
            pin_wildcard=[5],
        )
    assert seen == {"off": [5], "optimised": [5], "read": [pinned]}


def test_chip_arm_policies_pin_non_off_arms_only() -> None:
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    policies = chip_arm_policies(
        preds, base_model_id="m", arms=["off", "optimised"], pin_wildcard=[5, 25]
    )
    assert [(p.policy_id, p.pin_wildcard) for p in policies] == [
        ("m", None),
        ("m::chip_optimised", (5, 25)),
    ]


def test_sim_eval_forwards_policy_pin_to_simulate() -> None:
    seen: dict[str, object] = {}

    def spy(*_args: object, **kwargs: object) -> pl.DataFrame:
        seen[str(kwargs["model_id"])] = kwargs["pin_wildcard"]
        return pl.DataFrame()

    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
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
                DecisionPolicy("m::chip_optimised", preds, pin_wildcard=(5,)),
            ],
            load_squad_state().model_copy(update={"owned": [], "bank": 1000}),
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
    assert seen == {"m": None, "m::chip_optimised": (5,)}


def test_sim_season_validates_pin_and_tags_policy_ids(tmp_path: Path) -> None:
    stage_chip_world(tmp_path)
    write_chip_world_predictions(tmp_path, _MODEL)
    with pytest.raises(ValueError, match="GW12 is not a simulated gameweek"):
        run_chip_arm_sim_season(
            tmp_path, _MODEL, CHIP_WORLD_SEASON, 1, 9, 1, pin_wildcard=[12]
        )
    actuals = pl.DataFrame(
        {"gw": [1], "player_key": [1], "actual_pts": [2], "actual_minutes": [90]}
    )
    with (
        patch(
            "fplt.backtest.simulated_season.actual_rows_from_ledger",
            return_value=actuals,
        ),
        patch("fplt.backtest.simulated_season.run_simulated_season_eval") as eval_mock,
    ):
        run_chip_arm_sim_season(
            tmp_path,
            _MODEL,
            CHIP_WORLD_SEASON,
            1,
            9,
            1,
            arms=["off", "optimised"],
            chip_rules_season="2025-26",
            pin_wildcard=[5],
        )
    policies = eval_mock.call_args.args[1]
    base = decisions_mod.load_model_specs()[_MODEL].model_id
    assert [(p.policy_id, p.pin_wildcard) for p in policies] == [
        (f"{base}::wc_pin_5", None),
        (f"{base}::wc_pin_5::chip_optimised", (5,)),
    ]


def test_no_pin_never_touches_windows(tmp_path: Path) -> None:
    """``pin_wildcard=None`` keeps today's ledger ids and never adjusts windows."""
    stage_chip_world(tmp_path)
    write_chip_world_predictions(tmp_path, _MODEL)
    with patch(
        "fplt.optimise.decisions.apply_wildcard_pin", side_effect=AssertionError
    ):
        run_decisions(
            tmp_path,
            _MODEL,
            CHIP_WORLD_SEASON,
            1,
            3,
            1,
            chip_arm="optimised",
            chip_rules_season="2025-26",
        )
    base = decisions_mod.load_model_specs()[_MODEL].model_id
    assert read_decisions(tmp_path)["model_id"].unique().to_list() == [
        chip_arm_model_id(base, "optimised")
    ]


def _gate() -> ChipHoldGate:
    """Hold BB / TC / FH so the pin is the only chip the gated arm can play.

    A zero gate treats every gain as worth taking, and the gated MILP then
    spends the solve proving which symmetric chip week is optimal. This test
    only checks the Wildcard pin, which is a hard constraint. A threshold no
    squad gain reaches keeps the other chips held.
    """
    # Same "no gain reaches" level as the gated-arm hold test.
    pair = {"normal": [1000.0] * 3, "landmark": [1000.0] * 3}
    return ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {
                chip: {w: pair for w in ("first", "second")}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


@pytest.mark.slow
@pytest.mark.timeout(60)
def test_board_plays_every_arm_wildcard_in_the_pinned_week(tmp_path: Path) -> None:
    """Every chip arm plays its Wildcard exactly in GW5; ``off`` plays none."""
    copy_chip_world(tmp_path)
    gate_path = write_chip_hold_gate(_gate(), tmp_path / "gate.yaml")
    arms = ("off", "rule_based", "optimised", "gated")
    board = run_chip_decision_board(
        tmp_path,
        [_MODEL],
        CHIP_WORLD_SEASON,
        1,
        9,
        2,
        arms=arms,
        chip_rules_season="2025-26",
        chip_hold_gate_path=gate_path,
        pin_wildcard=[5],
        # The pin is a chip constraint. The post-MILP XI re-opt does not move it.
        lineup_reopt=False,
    )
    base = decisions_mod.load_model_specs()[_MODEL].model_id
    pinned = pinned_wildcard_model_id(base, [5])
    assert set(board["base_model_id"].to_list()) == {pinned}
    assert set(board["model_name"].to_list()) == {_MODEL}
    ledger = read_decisions(tmp_path)
    assert set(ledger["model_id"].unique().to_list()) == {
        pinned if arm == "off" else chip_arm_model_id(pinned, arm) for arm in arms
    }
    for arm in arms:
        model_id = pinned if arm == "off" else chip_arm_model_id(pinned, arm)
        weeks = (
            ledger.filter(
                (pl.col("model_id") == model_id) & (pl.col("chip") == "wildcard")
            )["gw"]
            .unique()
            .to_list()
        )
        assert weeks == ([] if arm == "off" else [5]), arm
    # At GW4 (horizon 2) the pinned week is already forced at step 1.
    logged = read_chip_windows(tmp_path).filter(
        (pl.col("model_id") == chip_arm_model_id(pinned, "optimised"))
        & (pl.col("gw") == 4)
    )
    assert json.loads(logged["forced"][0])["wildcard"] == [5]
    # ``fplt chip-report --models <pinned base>`` reads the pinned board.
    report = run_chip_report(
        tmp_path, [pinned], CHIP_WORLD_SEASON, chip_rules_season="2025-26"
    )
    assert set(report.summary["arm"].to_list()) == set(arms)


@pytest.mark.parametrize(
    ("argv", "target", "formatter"),
    [
        (
            ["decisions", "--chip-board", "--season", "2025-26", "--models", _MODEL],
            "fplt.cli.run_chip_decision_board",
            "fplt.cli.format_chip_decision_scoreboard",
        ),
        (
            ["sim-season", "--season", "2025-26"],
            "fplt.cli.run_chip_arm_sim_season",
            "fplt.cli.format_simulated_season_report",
        ),
    ],
)
def test_cli_pin_wildcard_flag_passes_through(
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
            for extra in ([], ["--pin-wildcard", "5", "25"]):
                main([*argv, *extra])
        finally:
            get_settings.cache_clear()
    first, second = run_mock.call_args_list
    assert first.kwargs["pin_wildcard"] is None
    assert second.kwargs["pin_wildcard"] == [5, 25]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (
            ["decisions", "--season", "2025-26", "--pin-wildcard", "5"],
            "--pin-wildcard needs --chip-board",
        ),
        (
            ["decisions", "--chip-board", "--season", CHIP_WORLD_SEASON]
            + ["--models", _MODEL, "--chip-rules-season", "2025-26"]
            + ["--pin-wildcard", "1"],
            "GW1 is the initial draft",
        ),
        (
            ["decisions", "--chip-board", "--season", CHIP_WORLD_SEASON]
            + ["--models", _MODEL, "--chip-rules-season", "2025-26"]
            + ["--from-gw", "1", "--to-gw", "9", "--pin-wildcard", "3", "5"],
            "'first' grants 1 Wildcard",
        ),
        (
            ["sim-season", "--season", "2025-26", "--pin-wildcard", "GW5"],
            "invalid int value: 'GW5'",
        ),
    ],
)
def test_cli_pin_wildcard_errors_exit_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    message: str,
) -> None:
    stage_chip_world(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        with (
            patch("fplt.optimise.decisions.run_decisions") as run_mock,
            pytest.raises(SystemExit) as exc,
        ):
            main(argv)
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert message in capsys.readouterr().err
    run_mock.assert_not_called()


def test_cli_sim_season_pin_error_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stage_chip_world(tmp_path)
    write_chip_world_predictions(tmp_path, _MODEL)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main(
                ["sim-season", "--season", CHIP_WORLD_SEASON, "--models", _MODEL]
                + ["--to-gw", "9", "--pin-wildcard", "12"]
            )
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert "GW12 is not a simulated gameweek" in capsys.readouterr().err
