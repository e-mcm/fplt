"""The Wildcard hold value in the ``valued`` arm: simulate, run_plan, policy, ops."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.automation.ops_data import chip_policy_identity
from fplt.cli import main
from fplt.models.pipeline_spec import PipelineSpec, PolicyChips, pipeline_hash
from fplt.optimise.chip_gate import ChipHoldGate
from fplt.optimise.decisions import run_plan, simulate_decisions
from fplt.optimise.state import SquadState
from fplt.optimise.wildcard_hold import (
    WildcardHold,
    WildcardHoldError,
    write_wildcard_hold,
)
from fplt.scoring.chips import ChipGrant
from fplt.settings import get_settings
from tests.builders import staged_fixtures

_SEASON = "2025-26"
_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
_OWNED = list(range(1, 16))
_BETTER = list(range(101, 116))
_WC_ONLY = {"wildcard": 1, "freehit": 0, "bboost": 0, "3xc": 0}


def _hold(value: float, *, horizon: int = 3) -> WildcardHold:
    return WildcardHold.model_validate(
        {
            "horizon": horizon,
            "provenance": {"placeholder": False},
            "quantiles": {"first": [value] * 3, "second": [value] * 3},
        }
    )


def _gate() -> ChipHoldGate:
    pair = {"normal": [5.0] * 3, "landmark": [5.0] * 3}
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


def _candidates() -> pl.DataFrame:
    """Owned fifteen on clubs 1-5; a better fifteen, same prices, on 6-10."""
    return pl.DataFrame(
        {
            "player_key": _OWNED + _BETTER,
            "team_key": [1 + i // 3 for i in range(15)]
            + [6 + i // 3 for i in range(15)],
            "position": _POSITIONS * 2,
            "price": [50] * 30,
        }
    )


def _forecasts(as_of: int) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"as_of_gw": as_of, "target_gw": gw, "player_key": key, "xpts": xpts}
            for gw in (as_of, as_of + 1, as_of + 2)
            for key, xpts in [(k, 2.0) for k in _OWNED] + [(k, 5.0) for k in _BETTER]
        ]
    )


def _fixtures() -> pl.DataFrame:
    rows = [
        {"season": _SEASON, "gw": gw, "team_h_key": home, "team_a_key": home + 1}
        for gw in range(1, 39)
        for home in (1, 3, 5, 7, 9)
    ]
    return staged_fixtures(rows)


def _state() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 0,
            "free_transfers": 1,
            "ft_bank_cap": 2,
            "hit_cost": 4,
            "decay": 0.9,
            "owned": [{"player_key": k, "selling_price": 50} for k in _OWNED],
            "chips": {"remaining": _WC_ONLY, "played": []},
        }
    )


def _simulate(hold: WildcardHold | None, *, arm: str = "valued", first: int = 5):
    weeks = list(range(first, 20))
    frame = simulate_decisions(
        pl.concat(_candidates().with_columns(pl.lit(gw).alias("gw")) for gw in weeks),
        pl.concat(_forecasts(gw) for gw in weeks),
        pl.DataFrame(
            {
                "gw": [gw for gw in weeks for _ in _OWNED + _BETTER],
                "player_key": (_OWNED + _BETTER) * len(weeks),
                "actual_pts": [2] * (30 * len(weeks)),
            }
        ),
        _state(),
        model_id="m",
        season=_SEASON,
        gameweeks=weeks,
        horizon=3,
        chip_arm=arm,  # type: ignore[arg-type]
        fixtures=_fixtures(),
        chip_hold_gate=_gate() if arm in ("valued", "gated") else None,
        wildcard_hold=hold,
    )
    played = frame.filter(pl.col("chip").is_not_null()).select("gw", "chip").unique()
    return sorted(played.rows())


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_held_wildcard_value_delays_the_rebuild() -> None:
    """Without a value the first allowed week wins; with one it waits.

    The rebuild gains 3 xPts per player per week, far below a held value of
    1000, so the Wildcard waits until its window ends inside the horizon
    (GW17-19, where the value is 0) and is played there.
    """
    assert _simulate(None) == [(5, "wildcard")]
    late = _simulate(_hold(1000.0), first=14)
    assert len(late) == 1
    assert late[0][1] == "wildcard"
    assert 17 <= late[0][0] <= 19
    # A small value does not stop a large gain.
    assert _simulate(_hold(0.5), first=14) == [(14, "wildcard")]


def test_simulate_refuses_hold_on_other_arms_and_longer_horizons() -> None:
    with pytest.raises(ValueError, match="wildcard_hold needs chip_arm"):
        _simulate(_hold(1.0), arm="optimised", first=19)
    with pytest.raises(WildcardHoldError, match="2 steps"):
        _simulate(_hold(1.0, horizon=2), first=5)


def test_run_plan_loads_the_hold_and_refuses_other_arms(tmp_path: Path) -> None:
    path = write_wildcard_hold(_hold(1.0), tmp_path / "wc.yaml")
    with patch("fplt.optimise.decisions.DataStore") as store:
        with pytest.raises(ValueError, match="wildcard_hold needs chip_arm"):
            run_plan(
                tmp_path,
                "rolling_mean_v1",
                _SEASON,
                5,
                3,
                chip_arm="optimised",
                wildcard_hold_path=path,
            )
        with pytest.raises(FileNotFoundError):
            run_plan(
                tmp_path,
                "rolling_mean_v1",
                _SEASON,
                5,
                3,
                wildcard_hold_path=tmp_path / "missing.yaml",
            )
    store.assert_not_called()


@pytest.mark.slow
def test_run_plan_adds_the_wildcard_value_to_the_milp(tmp_path: Path) -> None:
    from tests.builders import CHIP_WORLD_SEASON
    from tests.squad_builder import copy_chip_world, memo_plan_squad

    copy_chip_world(tmp_path)
    path = write_wildcard_hold(_hold(7.0, horizon=2), tmp_path / "wc.yaml")
    seen: list[Any] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs["chip_terminal_values"])
        return memo_plan_squad(*args, **kwargs)

    owned = (10, 20, 11, 21, 31, 61, 62, 13, 23, 33, 43, 53, 44, 54, 64)
    squad = SquadState.model_validate(
        {
            "bank": 100,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "decay": 0.9,
            "owned": [
                {"player_key": key, "selling_price": 40 + key // 10} for key in owned
            ],
        }
    )
    with patch("fplt.optimise.decisions.plan_squad", side_effect=spy):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            CHIP_WORLD_SEASON,
            5,
            2,
            squad=squad,
            chip_arm="valued",
            chip_rules_season="2025-26",
            price_forecast_method=None,
            wildcard_hold_path=path,
        )
    wildcard = ChipGrant(name="wildcard", window="first")
    # Horizon GW5-6 of a window ending GW19: 13 weeks of value 7 left.
    assert seen[-1][wildcard] == pytest.approx(7.0)
    assert ChipGrant(name="bboost", window="first") in seen[-1]


def test_cli_plan_forwards_the_wildcard_hold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    get_settings.cache_clear()
    argv = ["plan", "--model", "rolling_mean_v1", "--season", _SEASON, "--gw", "3"]
    with patch(
        "fplt.cli.run_plan", return_value=(None, tmp_path, "report", "run")
    ) as run_mock:
        try:
            main([*argv, "--wildcard-hold", str(tmp_path / "wc.yaml")])
        finally:
            get_settings.cache_clear()
    assert run_mock.call_args.kwargs["wildcard_hold_path"] == tmp_path / "wc.yaml"


def test_policy_chips_wildcard_hold_validation_and_lookup() -> None:
    chips = PolicyChips(
        arm="valued",
        hold_gate="chip_hold_gate_squad.yaml",
        wildcard_hold="wildcard_hold_h3.yaml",
    )
    # The shipped file was fitted at H3: only H3 plans get it.
    assert chips.wildcard_hold_for(3) == "wildcard_hold_h3.yaml"
    assert chips.wildcard_hold_for(5) is None
    assert PolicyChips(arm="valued").wildcard_hold_for(3) is None
    # Regression (bug:workflow): a dict-valued field made PolicyChips
    # unhashable, which broke every decision experiment on the live base.
    assert len({chips, chips.model_copy()}) == 1
    with pytest.raises(ValidationError, match="needs arm 'valued'"):
        PolicyChips(arm="optimised", wildcard_hold="wildcard_hold_h3.yaml")
    for bad in ("dir/x.yaml", "x.json"):
        with pytest.raises(ValidationError, match="file name under"):
            PolicyChips(arm="valued", wildcard_hold=bad)
    with pytest.raises(FileNotFoundError):
        PolicyChips(arm="valued", wildcard_hold="missing.yaml").wildcard_hold_for(3)


def test_live_policy_carries_the_wildcard_hold_and_hashes_track_it() -> None:
    from fplt.automation.production import load_production_pipeline
    from fplt.models.pipeline_spec import live_policy_chips

    live = live_policy_chips()
    assert live.wildcard_hold == "wildcard_hold_h3.yaml"
    assert load_production_pipeline().policy.chips == live
    plain = live.model_copy(update={"wildcard_hold": None})
    assert "wildcard_hold" not in chip_policy_identity(plain)
    assert len(str(chip_policy_identity(live)["wildcard_hold"])) == 64
    base = PipelineSpec(model="rolling_mean_v1")
    without = base.model_copy(
        update={"policy": base.policy.model_copy(update={"chips": plain})}
    )
    assert pipeline_hash(base) != pipeline_hash(without)


def test_arm_patch_clears_the_wildcard_hold_and_experiments_pass_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fplt.automation.production import load_production_pipeline
    from fplt.backtest.decision_series import (
        _chip_kwargs,  # pyright: ignore[reportPrivateUsage]
    )
    from fplt.models.pipeline_patch import apply_patch

    production = load_production_pipeline()
    patched = apply_patch(production, {"policy.chips.arm": "optimised"})
    assert patched.pipeline.policy.chips.wildcard_hold is None
    assert patched.patch["policy.chips.wildcard_hold"] is None
    monkeypatch.setattr(
        "fplt.backtest.decision_series.fixture_cutoffs_for", lambda *_a: {}
    )
    store = _FakeStore()
    kwargs = _chip_kwargs(store, production.policy.chips, _SEASON, [20], 3)  # type: ignore[arg-type]
    assert isinstance(kwargs["wildcard_hold"], WildcardHold)
    longer = _chip_kwargs(store, production.policy.chips, _SEASON, [20], 5)  # type: ignore[arg-type]
    assert longer["wildcard_hold"] is None


class _FakeStore:
    def read(self, _table: str) -> pl.DataFrame:
        return _fixtures()


def test_slate_plan_passes_the_hold_for_the_line_horizon_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.official_slate import _slate_plan
    from fplt.automation.production import OfficialLine
    from fplt.types import GWKey

    seen: dict[int, object] = {}

    def fake(*args: Any, **kwargs: Any) -> tuple[None, None, None, str]:
        seen[int(args[4])] = kwargs["wildcard_hold_path"]
        return None, None, None, "plan"

    monkeypatch.setattr("fplt.automation.official_slate.run_plan", fake)
    chips = PolicyChips(
        arm="valued",
        hold_gate="chip_hold_gate_squad.yaml",
        wildcard_hold="wildcard_hold_h3.yaml",
    )
    squad = SquadState(bank=1000, free_transfers=1, ft_bank_cap=5, owned=[])
    for horizon in (3, 5):
        line = OfficialLine(
            line=f"v4_h{horizon}",
            spec="rolling_mean_v1",
            horizon=horizon,
            role="primary" if horizon == 3 else "candidate",
            squad_mode="real" if horizon == 3 else "virtual",
        )
        _slate_plan(
            tmp_path,
            line,
            key=GWKey(_SEASON, 20),
            parent_run_id="p",
            checkpoint="T-90m",
            squad=squad,
            chips=chips,
            build_id="b",
            fp="f" * 64,
            prod_tag=None,
            kind="official",
            purpose=None,
        )
    assert isinstance(seen[3], Path)
    assert seen[3].name == "wildcard_hold_h3.yaml"
    assert seen[5] is None
    # Regression (bug:workflow): a policy copied to ``arm="off"`` keeps its
    # hold file; the slate must not pass it to an arm without terminal values.
    off = chips.model_copy(update={"arm": "off", "hold_gate": None})
    _slate_plan(
        tmp_path,
        OfficialLine(
            line="v4_h3",
            spec="rolling_mean_v1",
            horizon=3,
            role="primary",
            squad_mode="real",
        ),
        key=GWKey(_SEASON, 20),
        parent_run_id="p",
        checkpoint="T-90m",
        squad=squad,
        chips=off,
        build_id="b",
        fp="f" * 64,
        prod_tag=None,
        kind="official",
        purpose=None,
    )
    assert seen[3] is None


def test_slate_arm_override_keeps_the_hold_only_on_terminal_value_arms() -> None:
    from fplt.automation.official_slate import (
        _resolved_chips,  # pyright: ignore[reportPrivateUsage]
    )
    from fplt.automation.production import load_production_ops

    ops = load_production_ops()
    assert _resolved_chips(ops, "forecast_valued").wildcard_hold == (
        "wildcard_hold_h3.yaml"
    )
    assert _resolved_chips(ops, "gated").wildcard_hold is None
    assert _resolved_chips(ops, "off").wildcard_hold is None
