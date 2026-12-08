"""Chip outlook: per-week chip gains and the reason each chip was played or held."""

from __future__ import annotations

import pandera.errors
import polars as pl
import pytest

from fplt.optimise.chip_gate import ChipHoldGate
from fplt.optimise.chip_outlook import build_chip_outlook
from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.state import ChipInventory
from fplt.schemas.chip_outlook import ChipOutlookSchema
from fplt.scoring.chips import ChipRules
from tests.builders import staged_fixtures

_SEASON = "2025-26"
_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI = 51; bench = 8 (BB gain); best player 7 (TC gain).
_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0, 7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))
_POOL_FWD = 101  # 10 xPts (FH gain 7); 13 in GW17 (FH gain 10)
_HORIZON = [14, 15, 16]
# BB first half already played in GW5: no first-half BB rows.
_INVENTORY = ChipInventory.model_validate(
    {
        "remaining": {"wildcard": 2, "freehit": 2, "bboost": 1, "3xc": 2},
        "played": [{"name": "bboost", "gw": 5}],
    }
)
_WINDOWS = ChipUseWindows(
    allowed={"freehit": frozenset({14, 15, 16}), "3xc": frozenset({16})},
    forced={"wildcard": frozenset({19})},
)


def _fixtures() -> pl.DataFrame:
    """1v2 and 3v4 every week to GW19; GW17 blank (no 3v4), GW18 double (1v3)."""
    rows = [
        {"season": _SEASON, "gw": gw, "team_h_key": home, "team_a_key": away}
        for gw in range(1, 20)
        for home, away in ((1, 2), (3, 4))
        if not (gw == 17 and home == 3)
    ]
    rows.append({"season": _SEASON, "gw": 18, "team_h_key": 1, "team_a_key": 3})
    return staged_fixtures(rows)


def _candidates() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "player_key": [*_OWNED, _POOL_FWD],
            "position": [*_POSITIONS, "FWD"],
            "team_key": [1 + i // 4 for i in range(16)],
            "price": [50] * 16,
        }
    )


def _forecasts(gws: range = range(14, 19)) -> pl.DataFrame:
    """Forecasts made at GW14 for GW14-18 (none for GW19)."""
    rows = [
        {"player_key": key, "gw": gw, "xpts": xpts}
        for gw in gws
        for key, xpts in zip(_OWNED, _XPTS, strict=True)
    ]
    rows += [
        {"player_key": _POOL_FWD, "gw": gw, "xpts": 13.0 if gw == 17 else 10.0}
        for gw in gws
    ]
    return pl.DataFrame(rows)


def _outlook(**overrides: object) -> pl.DataFrame:
    kwargs: dict[str, object] = {
        "season": _SEASON,
        "as_of_gw": 14,
        "rules": ChipRules.for_season(_SEASON),
        "inventory": _INVENTORY,
        "forecasts": _forecasts(),
        "candidates": _candidates(),
        "owned_player_keys": _OWNED,
        "fixtures": _fixtures(),
        "windows": _WINDOWS,
        "horizon": _HORIZON,
        "plan_chips": [None, "freehit", None],
    }
    kwargs.update(overrides)
    return build_chip_outlook(**kwargs)  # type: ignore[arg-type]


def _rows(frame: pl.DataFrame, chip: str, window: str = "first") -> list[dict]:
    part = frame.filter((pl.col("chip") == chip) & (pl.col("window") == window))
    return part.sort("gw").to_dicts()


def _gate(value: float) -> ChipHoldGate:
    """Point-mass gains: the hold value is ``value`` before the window's end."""
    pair = {"normal": [value] * 3, "landmark": [value] * 3}
    return ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {
                chip: {"first": pair, "second": pair}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )


def test_free_hit_rows_carry_gain_landmark_and_status() -> None:
    rows = _rows(_outlook(), "freehit")
    assert [r["gw"] for r in rows] == [14, 15, 16, 17, 18, 19]
    assert [r["gain"] for r in rows] == pytest.approx([7.0, 7.0, 7.0, 10.0, 7.0, None])
    assert [r["is_landmark"] for r in rows] == [False, False, False, True, False, False]
    assert [r["in_horizon"] for r in rows] == [True] * 3 + [False] * 3
    assert [r["status"] for r in rows] == [
        "allowed",
        "played",
        "allowed",
        "beyond_horizon",
        "beyond_horizon",
        "beyond_horizon",
    ]
    assert all(r["threshold"] is None for r in rows)
    assert {r["as_of_gw"] for r in rows} == {14}


def test_held_chip_bench_boost_and_triple_captain_gains() -> None:
    frame = _outlook()
    tc = _rows(frame, "3xc")
    assert [r["status"] for r in tc[:3]] == ["held", "held", "allowed"]
    assert [r["gain"] for r in tc[:5]] == pytest.approx([7.0] * 5)
    assert [r["is_landmark"] for r in tc] == [False] * 4 + [True, False]
    # First-half BB is spent: no rows; second-half BB covers GW20-38, no forecast.
    assert _rows(frame, "bboost") == []
    second = _rows(frame, "bboost", "second")
    assert [r["gw"] for r in second] == list(range(20, 39))
    assert all(r["gain"] is None for r in second)
    assert {r["status"] for r in second} == {"beyond_horizon"}


def test_wildcard_rows_have_no_gain_and_show_forced_week() -> None:
    rows = _rows(_outlook(), "wildcard")
    assert all(r["gain"] is None and r["is_landmark"] is None for r in rows)
    # No allowed key: unrestricted in the horizon; GW19 forced by the scheduler.
    assert [r["status"] for r in rows] == ["allowed"] * 3 + ["beyond_horizon"] * 2 + [
        "forced"
    ]
    assert [r["forced"] for r in rows] == [False] * 5 + [True]


def test_forced_week_played_or_skipped() -> None:
    allowed = frozenset({14, 15, 16})
    played = ChipUseWindows(
        allowed={"freehit": allowed}, forced={"freehit": frozenset({15})}
    )
    frame = _outlook(windows=played)
    fh = _rows(frame, "freehit")
    assert [r["forced"] for r in fh[:3]] == [False, True, False]
    assert fh[1]["status"] == "played"
    # A forced week the plan did not play (e.g. a draft step skips FH).
    skipped = ChipUseWindows(
        allowed={"freehit": allowed}, forced={"freehit": frozenset({14})}
    )
    frame = _outlook(windows=skipped, plan_chips=[None, None, None])
    assert _rows(frame, "freehit")[0]["status"] == "forced"


def test_no_chip_week_holds_every_chip() -> None:
    windows = ChipUseWindows(no_chip=frozenset({14, 15, 16}))
    frame = _outlook(windows=windows, plan_chips=[None, None, None])
    near = frame.filter(pl.col("in_horizon"))
    assert set(near["status"].to_list()) == {"held"}


def test_draft_deadline_leaves_gains_null() -> None:
    frame = _outlook(owned_player_keys=[], hold_gate=_gate(3.0))
    assert frame["gain"].null_count() == frame.height
    assert frame["threshold"].null_count() == frame.height


def test_hold_gate_threshold_fills_in_horizon_gated_weeks() -> None:
    frame = _outlook(hold_gate=_gate(3.0))
    fh = _rows(frame, "freehit")
    assert [r["threshold"] for r in fh] == pytest.approx([3.0] * 3 + [None] * 3)
    assert all(r["threshold"] is None for r in _rows(frame, "wildcard"))


def test_spent_inventory_gives_empty_outlook() -> None:
    spent = ChipInventory.model_validate(
        {"remaining": {"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 0}}
    )
    frame = _outlook(inventory=spent)
    assert frame.is_empty()


def test_plan_chips_must_match_horizon() -> None:
    with pytest.raises(ValueError, match="2 plan chips for 3 horizon weeks"):
        _outlook(plan_chips=[None, None])


def test_duplicate_forecasts_are_rejected() -> None:
    doubled = pl.concat([_forecasts(), _forecasts()])
    with pytest.raises(pandera.errors.SchemaError):
        _outlook(forecasts=doubled)


def test_schema_rejects_bad_status_and_duplicate_key() -> None:
    frame = _outlook()
    with pytest.raises(pandera.errors.SchemaError):
        ChipOutlookSchema.validate(frame.with_columns(pl.lit("maybe").alias("status")))
    with pytest.raises(pandera.errors.SchemaError):
        ChipOutlookSchema.validate(pl.concat([frame.head(1), frame.head(1)]))
