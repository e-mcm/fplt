"""Chip hold-gate calibration: gain series, fit, hold-value report."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from fplt.optimise.chip_calibration import (
    ChipGateCalibrationError,
    chip_gain_series,
    fit_chip_hold_gate,
    format_calibration_report,
    hold_value_table,
)
from fplt.optimise.chip_gate import ChipGateConfigError, ChipHoldGate
from fplt.optimise.chip_scheduler import schedule_chip_windows
from fplt.optimise.free_hit_gain import FreeHitMarket, FreeHitMarketError
from fplt.optimise.state import ChipInventory
from fplt.scoring.chips import ChipRules
from tests.builders import staged_fixtures

_SEASON = "2024-25"
_POSITIONS = ["GK"] * 2 + ["DEF"] * 5 + ["MID"] * 5 + ["FWD"] * 3
# Best XI 51, bench 8, best player 7 (as in test_chip_hold_gate).
_XPTS = [4.0, 2.0, 5.0, 4.0, 4.0, 3.0, 2.0, 6.0, 5.0, 5.0, 3.0, 2.0, 7.0, 5.0, 2.0]
_OWNED = list(range(1, 16))
_POOL = {101: ("FWD", 10.0), 102: ("MID", 9.0)}  # FH: +7 and +6 over the XI
_START = datetime(2024, 7, 1, tzinfo=UTC)
_RULES = ChipRules.for_season("2025-26")


def _decision_rows(
    gw: int, owned: list[int], *, bought: set[int] | None = None
) -> list[dict[str, object]]:
    return [
        {
            "model_id": "m",
            "season": _SEASON,
            "gw": gw,
            "player_key": key,
            "position": _POSITIONS[(key - 1) % 15],
            "in_xi": True,
            "captain": False,
            "vice": False,
            "bought": key in (bought or set()),
            "sold": False,
            "xpts": 1.0,
            "actual_pts": None,
            "actual_minutes": None,
            "hit": 0.0,
            "free_transfers": 1,
            "chip": None,
        }
        for key in owned
    ]


def _decisions(gws: range = range(2, 6)) -> pl.DataFrame:
    """GW1 draft (all bought), then the same fifteen; GW3 sells 15 for 16."""
    rows = _decision_rows(1, _OWNED, bought=set(_OWNED))
    for gw in gws:
        rows += _decision_rows(gw, _OWNED)
    # The GW3 buy is not owned entering GW3: only pre-transfer rows count.
    rows += _decision_rows(3, [16], bought={16})
    return pl.DataFrame(
        rows, schema_overrides={"actual_pts": pl.Int64, "chip": pl.Utf8}
    )


def _predictions(gws: range = range(1, 6)) -> pl.DataFrame:
    rows = [
        {"as_of_gw": gw, "target_gw": gw, "player_key": key, "xpts": xpts}
        for gw in gws
        for key, xpts in [*zip(_OWNED, _XPTS, strict=True)]
        + [(k, v) for k, (_, v) in _POOL.items()]
    ]
    # Forecasts made at other deadlines must be ignored.
    rows += [
        {"as_of_gw": gw - 1, "target_gw": gw, "player_key": 1, "xpts": 99.0}
        for gw in gws
        if gw > 1
    ]
    return pl.DataFrame(rows)


def _candidates(gws: range = range(1, 6)) -> pl.DataFrame:
    positions = dict(zip(_OWNED, _POSITIONS, strict=True)) | {
        k: pos for k, (pos, _) in _POOL.items()
    }
    return pl.DataFrame(
        [
            {"gw": gw, "player_key": key, "position": pos, "team_key": 1, "price": 50}
            for gw in gws
            for key, pos in positions.items()
        ]
    )


def _fixtures() -> pl.DataFrame:
    """GW3 double (team 1); GW4 blank (teams 3, 4); GW5 double seen late."""
    rows = [
        {"season": _SEASON, "gw": gw, "team_h_key": 1, "team_a_key": 2}
        for gw in range(1, 6)
    ]
    rows += [
        {"season": _SEASON, "gw": gw, "team_h_key": 3, "team_a_key": 4}
        for gw in (1, 2, 3, 5)
    ]
    rows.append({"season": _SEASON, "gw": 3, "team_h_key": 1, "team_a_key": 3})
    early = staged_fixtures(rows, available_at=_START)
    late = staged_fixtures(
        [{"season": _SEASON, "gw": 5, "team_h_key": 2, "team_a_key": 4}],
        available_at=_START + timedelta(days=200),
    ).with_columns(pl.lit(99).cast(pl.Int64).alias("fixture_id"))
    return pl.concat([early, late])


def _cutoffs(gws: range = range(1, 6)) -> dict[int, datetime]:
    return {gw: _START + timedelta(days=30 + 7 * gw) for gw in gws}


def _series(**kwargs: object) -> pl.DataFrame:
    args: dict[str, object] = {
        "decisions": _decisions(),
        "predictions": _predictions(),
        "candidates": _candidates(),
        "fixtures": _fixtures(),
        "rules": _RULES,
        "season": _SEASON,
        "fixture_cutoffs": _cutoffs(),
    }
    args.update(kwargs)
    return chip_gain_series(**args)  # type: ignore[arg-type]


# --- gain series ---------------------------------------------------------------


def test_gain_series_reproduces_gate_gains() -> None:
    gains = _series()
    assert gains.height == 12  # GW2-5 × 3 chips; the GW1 draft is skipped
    by_chip = {
        chip: part.sort("gw")["gain"].to_list()
        for (chip,), part in gains.group_by(["chip"])
    }
    assert by_chip == {"bboost": [8.0] * 4, "3xc": [7.0] * 4, "freehit": [13.0] * 4}
    assert set(gains["window"].to_list()) == {"first"}
    assert set(gains["model_id"].to_list()) == {"m"}


@pytest.mark.parametrize(("bb", "allowed"), [(8.0, {2}), (8.01, set())])
def test_scheduler_sees_the_same_bench_boost_gain(bb: float, allowed: set[int]) -> None:
    """The gate allows GW2 iff the calibrated gain (8) reaches the hold value."""
    pair = {"normal": [bb] * 3, "landmark": [bb] * 3}
    gate = ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": True},
            "quantiles": {
                chip: {"first": pair, "second": pair}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )
    windows = schedule_chip_windows(
        _fixtures().filter(pl.col("fixture_id") != 99),
        season=_SEASON,
        rules=_RULES,
        as_of_gw=2,
        short_horizon=1,
        predictions=_predictions(range(2, 3)).filter(pl.col("as_of_gw") == 2),
        player_teams=_candidates(range(2, 3)).drop("gw"),
        owned_player_keys=_OWNED,
        inventory=ChipInventory.model_validate(
            {
                "remaining": {"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
                "played": [],
            }
        ),
        force_play=False,
        hold_gate=gate,
    )
    assert windows.allowed["bboost"] == frozenset(allowed)


def test_landmark_flags_use_deadline_visible_fixtures() -> None:
    gains = _series()
    flags = {
        (chip, gw): mark
        for chip, gw, mark in gains.select("chip", "gw", "is_landmark").iter_rows()
    }
    assert [gw for (chip, gw), m in flags.items() if m and chip == "bboost"] == [3]
    assert [gw for (chip, gw), m in flags.items() if m and chip == "3xc"] == [3]
    assert [gw for (chip, gw), m in flags.items() if m and chip == "freehit"] == [4]
    # Without cutoffs the late GW5 double counts.
    every_row = _series(fixture_cutoffs=None)
    late = every_row.filter((pl.col("gw") == 5) & (pl.col("chip") == "bboost"))
    assert late["is_landmark"].to_list() == [True]


def test_gain_series_skips_weeks_outside_chip_windows() -> None:
    """GW1 is in no 2025-26 window, so an owned GW1 squad adds no rows."""
    decisions = pl.concat(
        [
            _decisions().filter(pl.col("gw") > 1),
            pl.DataFrame(_decision_rows(1, _OWNED), schema=_decisions().schema),
        ]
    )
    gains = _series(decisions=decisions)
    assert sorted(set(gains["gw"].to_list())) == [2, 3, 4, 5]


def test_gain_series_errors() -> None:
    decisions = _decisions()
    with pytest.raises(ChipGateCalibrationError, match="no decisions for season"):
        _series(season="2023-24")
    mixed = pl.concat(
        [decisions, decisions.head(1).with_columns(pl.lit("other").alias("model_id"))]
    )
    with pytest.raises(ChipGateCalibrationError, match="mix model ids"):
        _series(decisions=mixed)
    chipped = decisions.with_columns(
        pl.when(pl.col("gw") == 4).then(pl.lit("bboost")).otherwise(None).alias("chip")
    )
    with pytest.raises(ChipGateCalibrationError, match="chips-off"):
        _series(decisions=chipped)
    short = decisions.filter(~((pl.col("gw") == 4) & (pl.col("player_key") == 1)))
    with pytest.raises(ChipGateCalibrationError, match="GW4: 14 players"):
        _series(decisions=short)
    doubled = pl.concat([_predictions(), _predictions().head(1)])
    with pytest.raises(ChipGateCalibrationError, match="one row per"):
        _series(predictions=doubled)
    with pytest.raises(ChipGateCalibrationError, match="no GW5 forecasts"):
        _series(predictions=_predictions(range(1, 5)))
    with pytest.raises(ChipGateCalibrationError, match="no fixture cutoff"):
        _series(fixture_cutoffs=_cutoffs(range(1, 4)))
    with pytest.raises(ValueError, match="no GK/DEF/MID/FWD position"):
        _series(candidates=_candidates().filter(pl.col("player_key") != 3))


# --- fit -------------------------------------------------------------------------


def _gain_rows(
    season: str, chip: str, window: str, gws: range, gains: list[float], mark: bool
) -> list[dict[str, object]]:
    return [
        {
            "model_id": "m",
            "season": season,
            "gw": gw,
            "window": window,
            "chip": chip,
            "gain": gain,
            "is_landmark": mark,
        }
        for gw, gain in zip(gws, gains, strict=True)
    ]


def _two_season_gains() -> pl.DataFrame:
    """Normal gains 0..20 split over two seasons; landmarks only in 'second'."""
    rows: list[dict[str, object]] = []
    for chip in ("bboost", "3xc", "freehit"):
        rows += _gain_rows(
            "2024-25", chip, "first", range(2, 13), [*range(0, 11)], False
        )
        rows += _gain_rows(
            "2025-26", chip, "first", range(2, 12), [*range(11, 21)], False
        )
        rows += _gain_rows("2024-25", chip, "second", range(20, 30), [5.0] * 10, False)
        rows += _gain_rows("2025-26", chip, "second", range(25, 27), [30.0, 40.0], True)
    return pl.DataFrame(rows)


def _season_fixtures(season: str, doubles: dict[int, int], blanks: set[int]):
    rows = [
        {"season": season, "gw": gw, "team_h_key": 1, "team_a_key": 2}
        for gw in range(1, 39)
    ]
    rows += [
        {"season": season, "gw": gw, "team_h_key": 3, "team_a_key": 4}
        for gw in range(1, 39)
        if gw not in blanks
    ]
    rows += [
        {"season": season, "gw": gw, "team_h_key": 1, "team_a_key": 3} for gw in doubles
    ]
    return rows


def _final_fixtures() -> pl.DataFrame:
    rows = _season_fixtures("2024-25", {25: 1}, {30})
    rows += _season_fixtures("2025-26", {10: 1, 30: 1}, set())
    return staged_fixtures(rows)


def test_fit_two_season_series() -> None:
    created = datetime(2026, 12, 7, tzinfo=UTC)
    gate = fit_chip_hold_gate(
        _two_season_gains(),
        _final_fixtures(),
        rules=_RULES,
        chip_rules_season="2025-26",
        margin=1.1,
        created_at=created,
    )
    bb = gate.quantiles["bboost"]
    assert bb["first"].normal == tuple(float(v) for v in range(21))
    assert bb["second"].normal == (5.0,) * 21
    assert bb["second"].landmark[0] == 30.0
    assert bb["second"].landmark[-1] == 40.0
    assert bb["second"].landmark[10] == pytest.approx(35.0)
    # No landmark weeks in 'first': pooled from every window, and recorded.
    assert bb["first"].landmark == bb["second"].landmark
    assert gate.provenance.pooled_landmark == (
        "bboost/first",
        "3xc/first",
        "freehit/first",
    )
    assert gate.provenance.seasons == ("2024-25", "2025-26")
    assert gate.provenance.model_id == "m"
    assert gate.provenance.created_at == created
    assert gate.provenance.placeholder is False
    assert gate.margin == 1.1
    double, blank = gate.p_landmark["double"], gate.p_landmark["blank"]
    assert double[0] == 0.0  # GW1 is outside every window: its own rate
    assert set(double[1:19]) == {round(1 / 36, 4)}  # GW10 (2025-26) over 2 × 18
    assert set(double[19:]) == {round(2 / 38, 4)}  # GW25 + GW30 over 2 × 19
    assert set(blank[1:19]) == {0.0}
    assert set(blank[19:]) == {round(1 / 38, 4)}


def test_fit_without_created_at_stamps_now() -> None:
    gate = fit_chip_hold_gate(
        _two_season_gains(), _final_fixtures(), rules=_RULES, chip_rules_season="x"
    )
    assert gate.provenance.created_at is not None
    assert gate.provenance.created_at.tzinfo is not None


def test_fit_errors() -> None:
    gains = _two_season_gains()
    fixtures = _final_fixtures()
    kwargs = {"rules": _RULES, "chip_rules_season": "2025-26"}
    with pytest.raises(ChipGateCalibrationError, match="no chip gains"):
        fit_chip_hold_gate(gains.head(0), fixtures, **kwargs)  # type: ignore[arg-type]
    mixed = pl.concat(
        [gains, gains.head(1).with_columns(pl.lit("o").alias("model_id"))]
    )
    with pytest.raises(ChipGateCalibrationError, match="mix model ids"):
        fit_chip_hold_gate(mixed, fixtures, **kwargs)  # type: ignore[arg-type]
    no_tc_marks = gains.filter(~((pl.col("chip") == "3xc") & pl.col("is_landmark")))
    with pytest.raises(ChipGateCalibrationError, match="no double weeks for 3xc"):
        fit_chip_hold_gate(no_tc_marks, fixtures, **kwargs)  # type: ignore[arg-type]
    no_second = gains.filter(
        ~((pl.col("chip") == "freehit") & (pl.col("window") == "second"))
        | pl.col("is_landmark")
    )
    with pytest.raises(ChipGateCalibrationError, match="freehit window 'second'"):
        fit_chip_hold_gate(no_second, fixtures, **kwargs)  # type: ignore[arg-type]
    one_season = fixtures.filter(pl.col("season") == "2024-25")
    with pytest.raises(ChipGateCalibrationError, match="no final fixtures for 2025-26"):
        fit_chip_hold_gate(gains, one_season, **kwargs)  # type: ignore[arg-type]
    overlapping = ChipRules.model_validate(
        {
            "one_chip_per_gameweek": True,
            "wildcard_keeps_free_transfers": True,
            "free_hit_keeps_free_transfers": True,
            "windows": [
                {"id": "a", "start_event": 2, "stop_event": 20},
                {"id": "b", "start_event": 19, "stop_event": 38},
            ],
            "grants": [
                {"name": "bboost", "window": "a"},
                {"name": "3xc", "window": "b"},
            ],
        }
    )
    with pytest.raises(ChipGateCalibrationError, match="overlap"):
        fit_chip_hold_gate(gains, fixtures, rules=overlapping, chip_rules_season="x")


# --- report ----------------------------------------------------------------------


def _fitted() -> ChipHoldGate:
    return fit_chip_hold_gate(
        _two_season_gains(),
        _final_fixtures(),
        rules=_RULES,
        chip_rules_season="2025-26",
        margin=2.0,
    )


def test_hold_value_table() -> None:
    gate = _fitted()
    table = hold_value_table(gate, _RULES)
    assert table.height == 3 * (18 + 19)
    last = table.filter(pl.col("weeks_left") == 0)
    assert last["threshold"].to_list() == [0.0] * 6
    bb = table.filter((pl.col("chip") == "bboost") & (pl.col("window") == "first"))
    values = bb.sort("gw")["hold_value"].to_list()
    assert all(a >= b for a, b in zip(values, values[1:], strict=False))
    assert bb["threshold"].to_list() == [2.0 * v for v in bb["hold_value"].to_list()]
    gw2 = bb.filter(pl.col("gw") == 2)
    assert gw2["hold_value"].item() == pytest.approx(
        gate.hold_value("bboost", "first", gameweek=2, stop=19)
    )


def test_calibration_report_markdown() -> None:
    gains = _two_season_gains()
    gate = _fitted()
    text = format_calibration_report(gate, _RULES, gains)
    assert text.startswith("# Chip hold-gate calibration\n")
    assert "- model_id: m; seasons: 2024-25, 2025-26" in text
    assert "bboost/first, 3xc/first, freehit/first" in text
    assert "| bboost | first | 21 / 0 | 2.0 / 10.0 / 18.0 / 10.0 |" in text
    assert "| bboost | second | 10 / 2 |" in text
    assert "### freehit / second" in text
    assert "| 38 | 0 | 0.00 |" in text
    no_counts = format_calibration_report(gate, _RULES)
    assert "| bboost | first | - |" in no_counts


def test_report_needs_calibration_for_every_window() -> None:
    """Rules whose windows the gate was not fitted on fail loudly."""
    with pytest.raises(ChipGateConfigError, match="window 'season'"):
        format_calibration_report(_fitted(), ChipRules.for_season("2024-25"))


# --- Free Hit gain measure -------------------------------------------------------


def _markets(pool_price: int) -> dict[int, FreeHitMarket]:
    """Owned on clubs 1-5 (three each) at 50; the two pool stars on club 6."""
    clubs = {key: 1 + (key - 1) % 5 for key in _OWNED} | dict.fromkeys(_POOL, 6)
    prices = {key: 50 for key in _OWNED} | dict.fromkeys(_POOL, pool_price)
    market = FreeHitMarket(
        prices=prices,
        clubs=clubs,
        selling=dict.fromkeys(_OWNED, 50),
        bank=0,
    )
    return dict.fromkeys(range(1, 6), market)


def test_gain_series_feasible_measure() -> None:
    def free_hit(**kwargs: object) -> list[float]:
        gains = _series(**kwargs).filter(pl.col("chip") == "freehit")
        return gains.sort("gw")["gain"].to_list()

    assert free_hit() == [13.0] * 4
    # Stars at the selling price: both fit, the bound is attained.
    assert free_hit(free_hit_gain="feasible", markets=_markets(50)) == [13.0] * 4
    # Ten more than the bank plus a sale: neither fits.
    assert free_hit(free_hit_gain="feasible", markets=_markets(60)) == [0.0] * 4
    # Bench Boost and Triple Captain do not depend on the measure.
    other = _series(free_hit_gain="feasible", markets=_markets(60))
    assert other.filter(pl.col("chip") != "freehit").equals(
        _series().filter(pl.col("chip") != "freehit")
    )
    with pytest.raises(FreeHitMarketError, match="2024-25 GW2 squad"):
        _series(free_hit_gain="feasible")
    with pytest.raises(FreeHitMarketError, match="GW3 squad"):
        markets = _markets(50)
        del markets[3]
        _series(free_hit_gain="feasible", markets=markets)


def test_fit_records_the_free_hit_measure() -> None:
    gains, fixtures = _two_season_gains(), _final_fixtures()
    default = fit_chip_hold_gate(gains, fixtures, rules=_RULES, chip_rules_season="x")
    assert default.free_hit_gain == "unconstrained"
    gate = fit_chip_hold_gate(
        gains, fixtures, rules=_RULES, chip_rules_season="x", free_hit_gain="feasible"
    )
    assert gate.free_hit_gain == "feasible"
    assert gate.quantiles == default.quantiles
    assert "- Free Hit gain: feasible" in format_calibration_report(gate, _RULES)
