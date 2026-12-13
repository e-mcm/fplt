"""The ``gated`` chip arm: optimised scheduler plus the points hold gate."""

from __future__ import annotations

import json
from pathlib import Path
from typing import get_args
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
from fplt.optimise.chip_gate import (
    ChipGateConfigError,
    ChipHoldGate,
    chip_hold_gate_config_path,
    load_chip_hold_gate,
    write_chip_hold_gate,
)
from fplt.optimise.chip_windows import (
    ChipArm,
    chip_arm_model_id,
    parse_chip_arm_model_id,
)
from fplt.optimise.decisions import (
    DEFAULT_CHIP_ARMS,
    DEFAULT_LIVE_CHIP_ARM,
    DEFAULT_LIVE_CHIP_HOLD_GATE,
    gated_arm_gate,
    read_chip_windows,
    read_decisions,
    run_chip_decision_board,
    run_plan,
)
from fplt.optimise.state import SquadState, load_squad_state
from fplt.settings import get_settings
from tests.builders import CHIP_WORLD_SEASON
from tests.squad_builder import copy_chip_world, install_decision_plan_memo

_MODEL = "rolling_mean_v1"
_GATED = ("bboost", "3xc", "freehit")


@pytest.fixture(autouse=True)
def _reuse_identical_decision_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated ``run_plan`` / board solves share a plan when inputs match."""
    install_decision_plan_memo(monkeypatch)


def _gate(value: float, windows: tuple[str, ...] = ("first", "second")) -> ChipHoldGate:
    pair = {"normal": [value] * 3, "landmark": [value] * 3}
    return ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {chip: {w: pair for w in windows} for chip in _GATED},
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


@pytest.mark.parametrize("arm", get_args(ChipArm))
def test_chip_arm_model_id_round_trips_every_arm(arm: ChipArm) -> None:
    encoded = chip_arm_model_id("abc", arm)
    assert parse_chip_arm_model_id(encoded) == ("abc", arm)


def test_gated_id_suffix_and_defaults() -> None:
    assert chip_arm_model_id("abc", "gated") == "abc::chip_gated"
    assert parse_chip_arm_model_id("abc::chip_bogus") == ("abc::chip_bogus", None)
    assert "gated" not in DEFAULT_CHIP_ARMS


def test_gated_arm_gate_loads_only_for_gated(tmp_path: Path) -> None:
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    assert gated_arm_gate(["off", "optimised"], "2025-26", tmp_path / "nope") is None
    assert gated_arm_gate(["gated"], "2025-26", path) == _gate(5.0)
    with pytest.raises(FileNotFoundError):
        gated_arm_gate(["gated"], "2025-26", tmp_path / "missing.yaml")
    season_only = write_chip_hold_gate(_gate(5.0, ("season",)), tmp_path / "s.yaml")
    with pytest.raises(ChipGateConfigError, match=r"bboost/first"):
        gated_arm_gate(["gated"], "2025-26", season_only)
    # The shipped default is fitted under 2025/26 (two-half) chip rules only:
    # p_landmark is pooled within those windows, so one-window rules refuse it.
    assert gated_arm_gate(["gated"], "2025-26", None) is not None
    with pytest.raises(ChipGateConfigError, match=r"bboost/season"):
        gated_arm_gate(["gated"], "2024-25", None)


# --- live run_plan opt-in --------------------------------------------------------

# A legal fifteen from the chip world (club * 10 + slot; slots GK, DEF, DEF,
# MID, FWD): 2 GK, 5 DEF, 5 MID, 3 FWD, at most three per club.
_OWNED_KEYS = (10, 20, 11, 21, 31, 61, 62, 13, 23, 33, 43, 53, 44, 54, 64)


def _owned_state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 100,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "hit_cost": 4,
            "decay": 0.9,
            "bench_weight": 0.0,
            "owned": [
                {"player_key": key, "selling_price": 40 + key // 10}
                for key in _OWNED_KEYS
            ],
        }
    )


def _plan(root: Path, **kwargs: object):
    return run_plan(
        root,
        _MODEL,
        CHIP_WORLD_SEASON,
        5,
        2,
        squad=_owned_state(),
        chip_rules_season="2025-26",
        price_forecast_method=None,
        **kwargs,  # type: ignore[arg-type]
    )


def _logged_windows(root: Path, arm: str) -> dict[str, list[int]]:
    frame = read_chip_windows(root).filter(
        pl.col("model_id").str.ends_with(f"::chip_{arm}")
    )
    assert frame.height == 1
    return json.loads(frame["allowed"].item())


def test_run_plan_gate_arguments_fail_before_planning(tmp_path: Path) -> None:
    """A gate path without ``gated``, or a bad calibration, fails up front."""
    with patch("fplt.optimise.decisions.DataStore") as store:
        with pytest.raises(ValueError, match="chip_hold_gate_path needs"):
            run_plan(
                tmp_path,
                _MODEL,
                "2024-25",
                1,
                1,
                chip_arm="optimised",
                chip_hold_gate_path=tmp_path,
            )
        with pytest.raises(FileNotFoundError):
            run_plan(
                tmp_path,
                _MODEL,
                "2024-25",
                1,
                1,
                chip_arm="gated",
                chip_rules_season="2025-26",
                chip_hold_gate_path=tmp_path / "missing.yaml",
            )
        # The shipped calibration has no one-window (2024/25) quantiles.
        with pytest.raises(ChipGateConfigError, match="bboost/season"):
            run_plan(tmp_path, _MODEL, "2024-25", 1, 1, chip_arm="gated")
    store.assert_not_called()


@pytest.mark.slow
def test_run_plan_gated_arm_holds_what_the_gate_blocks(tmp_path: Path) -> None:
    """A hold value (1000) no gain reaches empties BB / TC / FH; WC unchanged.

    The ``optimised`` arm plays BB and TC in the same two weeks.
    """
    copy_chip_world(tmp_path)
    path = write_chip_hold_gate(_gate(1000.0), tmp_path / "gate.yaml")
    optimised, *_ = _plan(tmp_path, chip_arm="optimised")
    gated, _path, report, _run = _plan(
        tmp_path, chip_arm="gated", chip_hold_gate_path=path
    )
    held = _logged_windows(tmp_path, "gated")
    assert all(held[chip] == [] for chip in _GATED)
    assert held["wildcard"] == _logged_windows(tmp_path, "optimised")["wildcard"]
    assert not set(gated.chips) & set(_GATED)
    assert "## Chip windows" in report
    assert set(optimised.chips) & set(_GATED)  # the default arm plays them


@pytest.mark.slow
def test_run_plan_squad_centred_gate_runs_on_live_path(tmp_path: Path) -> None:
    """The shipped calibration with ``centre: squad`` plans end to end."""
    copy_chip_world(tmp_path)
    body = load_chip_hold_gate().model_dump() | {"centre": "squad"}
    path = write_chip_hold_gate(
        ChipHoldGate.model_validate(body), tmp_path / "squad.yaml"
    )
    _plan(tmp_path, chip_arm="gated", chip_hold_gate_path=path)
    allowed = _logged_windows(tmp_path, "gated")
    assert set(allowed) == {*_GATED, "wildcard"}


@pytest.mark.slow
def test_run_plan_default_arm_is_valued_with_the_live_gate(
    tmp_path: Path,
) -> None:
    """No chip arguments == ``valued`` with the live gate; ``optimised`` reads none."""
    assert DEFAULT_LIVE_CHIP_ARM == "valued"
    copy_chip_world(tmp_path)
    default, *_ = _plan(tmp_path)
    explicit, *_ = _plan(
        tmp_path,
        chip_arm="valued",
        chip_hold_gate_path=chip_hold_gate_config_path(DEFAULT_LIVE_CHIP_HOLD_GATE),
    )
    assert default.chips == explicit.chips
    assert default.points == pytest.approx(explicit.points)
    assert default.picks.equals(explicit.picks)
    with patch(
        "fplt.optimise.decisions.load_chip_hold_gate",
        side_effect=AssertionError("optimised arm read the hold gate"),
    ):
        _plan(tmp_path, chip_arm="optimised")


def test_cli_plan_forwards_gated_arm_and_gate_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    get_settings.cache_clear()
    gate_path = tmp_path / "gate.yaml"
    base = ["plan", "--model", _MODEL, "--season", "2025-26", "--gw", "3"]
    with patch(
        "fplt.cli.run_plan", return_value=(None, tmp_path, "report", "run")
    ) as run_mock:
        try:
            main(base)
            main([*base, "--chip-arm", "gated", "--chip-hold-gate", str(gate_path)])
        finally:
            get_settings.cache_clear()
    default, gated = run_mock.call_args_list
    assert default.kwargs["chip_arm"] == DEFAULT_LIVE_CHIP_ARM
    assert default.kwargs["chip_hold_gate_path"] is None
    assert gated.kwargs["chip_arm"] == "gated"
    assert gated.kwargs["chip_hold_gate_path"] == gate_path


@pytest.mark.slow
def test_board_gated_arm_holds_chips_the_optimised_arm_plays(tmp_path: Path) -> None:
    """A gate whose hold value (1000) no gain reaches keeps BB / TC / FH unplayed."""
    copy_chip_world(tmp_path)
    path = write_chip_hold_gate(_gate(1000.0), tmp_path / "gate.yaml")
    board = run_chip_decision_board(
        tmp_path,
        [_MODEL],
        CHIP_WORLD_SEASON,
        1,
        9,
        1,
        arms=["optimised", "gated"],
        chip_rules_season="2025-26",
        chip_hold_gate_path=path,
    )
    assert sorted(board["chip_arm"].to_list()) == ["gated", "optimised"]
    chips = {
        arm: set(part["chip"].drop_nulls().to_list())
        for (arm,), part in read_decisions(tmp_path)
        .with_columns(pl.col("model_id").str.split("::chip_").list.last().alias("arm"))
        .group_by(["arm"])
    }
    assert chips["optimised"] & set(_GATED)
    assert not chips["gated"] & set(_GATED)


def test_board_gated_missing_file_fails_before_simulating(tmp_path: Path) -> None:
    with (
        patch("fplt.optimise.decisions.run_decisions") as run_mock,
        pytest.raises(FileNotFoundError),
    ):
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            "2025-26",
            1,
            2,
            1,
            arms=["off", "gated"],
            chip_hold_gate_path=tmp_path / "missing.yaml",
        )
    run_mock.assert_not_called()


def test_board_passes_gate_to_gated_arm_only(tmp_path: Path) -> None:
    path = write_chip_hold_gate(_gate(5.0), tmp_path / "gate.yaml")
    seen: dict[str, object] = {}

    def fake_run(*_args: object, **kwargs: object) -> Path:
        seen[str(kwargs["chip_arm"])] = kwargs["chip_hold_gate"]
        return tmp_path

    with (
        patch("fplt.optimise.decisions.run_decisions", side_effect=fake_run),
        patch(
            "fplt.optimise.decisions.read_decisions",
            return_value=pl.DataFrame(
                schema={"model_id": pl.Utf8, "season": pl.Utf8, "gw": pl.Int64}
            ),
        ),
        patch(
            "fplt.optimise.decisions.summarise_chip_decisions",
            return_value=pl.DataFrame(),
        ),
    ):
        run_chip_decision_board(
            tmp_path,
            [_MODEL],
            "2025-26",
            1,
            2,
            1,
            arms=["optimised", "gated"],
            chip_hold_gate_path=path,
        )
    assert seen == {"optimised": None, "gated": _gate(5.0)}


def test_chip_arm_policies_give_gate_to_gated_only() -> None:
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    gate = _gate(5.0)
    policies = chip_arm_policies(
        preds, base_model_id="m", arms=["optimised", "gated"], chip_hold_gate=gate
    )
    assert [(p.policy_id, p.chip_hold_gate) for p in policies] == [
        ("m::chip_optimised", None),
        ("m::chip_gated", gate),
    ]
    with pytest.raises(ValueError, match="'gated' needs chip_hold_gate"):
        chip_arm_policies(preds, base_model_id="m", arms=["gated"])


def test_sim_eval_forwards_policy_gate_to_simulate() -> None:
    gate = _gate(5.0)
    seen: dict[str, object] = {}

    def spy(*_args: object, **kwargs: object) -> pl.DataFrame:
        seen[str(kwargs["model_id"])] = kwargs["chip_hold_gate"]
        return pl.DataFrame()

    candidates = pl.DataFrame(
        {
            "gw": [1],
            "player_key": [1],
            "position": ["MID"],
            "team_key": [1],
            "price": [50],
        }
    )
    paths = pl.DataFrame(
        {
            "path_id": [0],
            "gw": [1],
            "player_key": [1],
            "actual_pts": [2],
            "actual_minutes": [90],
        }
    )
    preds = pl.DataFrame(
        {"as_of_gw": [1], "target_gw": [1], "player_key": [1], "xpts": [1.0]}
    )
    policies = [
        DecisionPolicy("m", preds),
        DecisionPolicy("m::chip_gated", preds, chip_arm="gated", chip_hold_gate=gate),
    ]
    state = _draft_state()
    with (
        patch("fplt.backtest.simulated_season.simulate_decisions", side_effect=spy),
        patch(
            "fplt.backtest.simulated_season.summarise_decisions",
            return_value=pl.DataFrame(),
        ),
    ):
        run_simulated_season_eval(
            candidates,
            policies,
            state,
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            path_actuals=paths,
            fixtures=pl.DataFrame({"season": ["2025-26"]}),
        )
    assert seen == {"m": None, "m::chip_gated": gate}


def test_sim_season_gated_missing_file_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_chip_arm_sim_season(
            tmp_path,
            _MODEL,
            "2025-26",
            1,
            2,
            1,
            arms=["gated"],
            chip_hold_gate_path=tmp_path / "missing.yaml",
        )


def _draft_state() -> SquadState:
    return load_squad_state().model_copy(
        update={"owned": [], "bank": 1000, "free_transfers": 1}
    )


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
                "gated",
                "--summarise-only",
            ],
            "fplt.cli.run_chip_decision_board",
            "fplt.cli.format_chip_decision_scoreboard",
        ),
        (
            ["sim-season", "--season", "2025-26", "--chip-arms", "off", "gated"],
            "fplt.cli.run_chip_arm_sim_season",
            "fplt.cli.format_simulated_season_report",
        ),
    ],
)
def test_cli_chip_hold_gate_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    target: str,
    formatter: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    gate_path = tmp_path / "gate.yaml"
    with patch(target) as run_mock, patch(formatter, return_value="board"):
        try:
            for extra in ([], ["--chip-hold-gate", str(gate_path)]):
                main([*argv, *extra])
        finally:
            get_settings.cache_clear()
    first, second = run_mock.call_args_list
    assert first.kwargs["chip_hold_gate_path"] is None
    assert second.kwargs["chip_hold_gate_path"] == gate_path
    assert list(second.kwargs["arms"])[-1] == "gated"


@pytest.mark.parametrize(
    ("argv", "target"),
    [
        (
            ["decisions", "--chip-board", "--season", "2025-26", "--models", _MODEL],
            "fplt.cli.run_chip_decision_board",
        ),
        (["sim-season", "--season", "2025-26"], "fplt.cli.run_chip_arm_sim_season"),
    ],
)
def test_cli_missing_gate_file_exits_2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
    target: str,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    missing = tmp_path / "missing.yaml"
    try:
        with (
            patch(target, side_effect=FileNotFoundError(str(missing))),
            pytest.raises(SystemExit) as exc,
        ):
            main(
                [
                    *argv,
                    "--chip-arms",
                    "gated",
                    "--chip-hold-gate",
                    str(missing),
                ]
            )
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert str(missing) in capsys.readouterr().err
