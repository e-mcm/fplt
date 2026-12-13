"""End to end: ``run_chip_gate_calibration`` from a staged data dir."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fplt.models.spec import load_model_specs
from fplt.optimise.chip_calibration import (
    ChipGateCalibrationError,
    run_chip_gate_calibration,
)
from fplt.optimise.chip_gate import load_chip_hold_gate
from fplt.optimise.decisions import read_decisions, run_decisions
from fplt.scoring.chips import ChipRules
from tests.squad_builder import copy_chip_world, install_decision_plan_memo

_SEASON = "2024-25"
_MODEL = "rolling_mean_v1"
# Windows inside the nine staged GWs: first GW2-5, second GW6-9.
_RULES = ChipRules.model_validate(
    {
        "one_chip_per_gameweek": True,
        "wildcard_keeps_free_transfers": True,
        "free_hit_keeps_free_transfers": True,
        "windows": [
            {"id": "first", "start_event": 2, "stop_event": 5},
            {"id": "second", "start_event": 6, "stop_event": 9},
        ],
        "grants": [
            {"name": chip, "window": window}
            for window in ("first", "second")
            for chip in ("wildcard", "freehit", "bboost", "3xc")
        ],
    }
)


@pytest.fixture(autouse=True)
def _reuse_identical_decision_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """Calibration and ``run_decisions`` share a chips-off plan per gameweek."""
    install_decision_plan_memo(monkeypatch)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    copy_chip_world(tmp_path)
    monkeypatch.setattr(
        "fplt.optimise.chip_calibration.ChipRules.for_season",
        lambda season: _RULES,
    )
    return tmp_path


@pytest.mark.slow
def test_run_calibration_end_to_end(world: Path) -> None:
    out = world / "cfg" / "gate.yaml"
    report = world / "report" / "gate.md"
    result = run_chip_gate_calibration(
        world,
        _MODEL,
        [_SEASON],
        out,
        chip_rules_season="2025-26",
        margin=1.25,
        report_path=report,
    )
    gains = result.gains
    assert gains.height == 8 * 3  # GW2-9 × BB / TC / FH; GW1 is the draft
    marks = gains.filter(pl.col("is_landmark")).select("chip", "gw").rows()
    # GW4 double (BB, TC) and GW7 blank (FH); the late GW8 double is unseen.
    assert sorted(marks) == [("3xc", 4), ("bboost", 4), ("freehit", 7)]
    assert set(gains.filter(pl.col("gw") <= 5)["window"].to_list()) == {"first"}
    assert gains["gain"].min() >= 0.0
    gate = load_chip_hold_gate(out)
    assert gate == result.gate
    assert gate.margin == 1.25
    assert gate.provenance.seasons == (_SEASON,)
    assert gate.provenance.model_id == load_model_specs()[_MODEL].model_id
    assert gate.provenance.chip_rules_season == "2025-26"
    assert set(gate.provenance.pooled_landmark) == {
        "bboost/second",
        "3xc/second",
        "freehit/first",
    }
    # Final fixtures: GW4 double in 'first' (1/4) and GW8 in 'second' (1/4).
    assert gate.p_landmark["double"][1:9] == (0.25,) * 8
    assert gate.p_landmark["blank"][1:5] == (0.0,) * 4
    assert gate.p_landmark["blank"][5:9] == (0.25,) * 4
    assert report.read_text(encoding="utf-8") == result.report
    assert "### bboost / first" in result.report

    # Reusing the chips-off ledger from ``fplt decisions`` gives the same gains.
    run_decisions(world, _MODEL, _SEASON, 1, 9, 1)
    decisions = world / "ledger" / "decisions" / "part.parquet"
    assert not read_decisions(world).is_empty()
    reused = run_chip_gate_calibration(
        world,
        _MODEL,
        [_SEASON],
        world / "again.yaml",
        chip_rules_season="2025-26",
        decisions_path=decisions,
    )
    assert reused.gains.equals(gains)


def test_run_calibration_errors(world: Path) -> None:
    out = world / "gate.yaml"
    with pytest.raises(ChipGateCalibrationError, match="at least one"):
        run_chip_gate_calibration(world, _MODEL, [], out, chip_rules_season="x")
    with pytest.raises(ChipGateCalibrationError, match="no rolling_mean_v1"):
        run_chip_gate_calibration(
            world, _MODEL, ["2023-24"], out, chip_rules_season="x"
        )
    empty = world / "decisions.parquet"
    pl.DataFrame({"model_id": ["other"], "season": [_SEASON]}).write_parquet(empty)
    with pytest.raises(ChipGateCalibrationError, match="no chips-off decisions"):
        run_chip_gate_calibration(
            world, _MODEL, [_SEASON], out, chip_rules_season="x", decisions_path=empty
        )
    with pytest.raises(KeyError):
        run_chip_gate_calibration(
            world, "missing", [_SEASON], out, chip_rules_season="x"
        )
    assert not out.exists()


@pytest.mark.slow
def test_run_calibration_feasible_free_hit(world: Path) -> None:
    """Fit on the feasible Free Hit gain: same BB / TC, FH never above the bound."""
    loose = run_chip_gate_calibration(
        world, _MODEL, [_SEASON], world / "loose.yaml", chip_rules_season="2025-26"
    )
    feasible = run_chip_gate_calibration(
        world,
        _MODEL,
        [_SEASON],
        world / "feasible.yaml",
        chip_rules_season="2025-26",
        free_hit_gain="feasible",
    )
    assert loose.gate.free_hit_gain == "unconstrained"
    assert load_chip_hold_gate(world / "feasible.yaml").free_hit_gain == "feasible"
    assert "- Free Hit gain: feasible" in feasible.report
    key = ["gw", "chip"]
    both = loose.gains.join(
        feasible.gains, on=key, how="inner", suffix="_feasible", validate="1:1"
    )
    assert both.height == loose.gains.height
    other = both.filter(pl.col("chip") != "freehit")
    assert other["gain"].to_list() == other["gain_feasible"].to_list()
    fh = both.filter(pl.col("chip") == "freehit")
    assert (fh["gain_feasible"] <= fh["gain"] + 1e-9).all()
    assert (fh["gain_feasible"] < fh["gain"] - 1e-9).any()


def test_feasible_calibration_refuses_a_decision_ledger(world: Path) -> None:
    with pytest.raises(ChipGateCalibrationError, match="omit decisions_path"):
        run_chip_gate_calibration(
            world,
            _MODEL,
            [_SEASON],
            world / "gate.yaml",
            chip_rules_season="2025-26",
            decisions_path=world / "decisions.parquet",
            free_hit_gain="feasible",
        )
