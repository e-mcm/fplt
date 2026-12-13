"""``run_plan`` appends a chip outlook to report.md when chips are on."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from fplt.optimise.chip_gate import ChipHoldGate, write_chip_hold_gate
from fplt.optimise.chip_outlook import CHIP_LABELS
from fplt.optimise.decisions import run_plan
from fplt.optimise.state import ChipInventory, SquadState
from fplt.optimise.wildcard_value import WildcardUnavailableError
from tests.builders import (
    CHIP_WORLD_SEASON,
    stage_chip_world,
    write_chip_world_predictions,
)

_MODEL = "rolling_mean_v1"
# Two GKs, five DEF, five MID, three FWD; at most three per club.
_OWNED = [10, 20, 31, 32, 41, 51, 61, 13, 23, 33, 43, 63, 14, 24, 54]


def _squad() -> SquadState:
    return SquadState.model_validate(
        {
            "bank": 300,
            "free_transfers": 1,
            "ft_bank_cap": 5,
            "owned": [
                {"player_key": key, "selling_price": 40 + key // 10} for key in _OWNED
            ],
        }
    )


def _plan(root: Path, **kwargs: object):
    """Plan GW3-4 of the chip world under two-half (2025/26) chip rules."""
    return run_plan(
        root,
        _MODEL,
        CHIP_WORLD_SEASON,
        3,
        2,
        squad=_squad(),
        chip_rules_season="2025-26",
        price_forecast_method=None,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.fixture
def world(tmp_path: Path) -> Path:
    stage_chip_world(tmp_path)
    write_chip_world_predictions(tmp_path, _MODEL)
    return tmp_path


def _table_rows(section: str, label: str) -> list[list[str]]:
    """Cells of the outlook table under ``label``'s first-half reason line."""
    block = section.split(f"**{label} (first): ", 1)[1].split("\n\n**", 1)[0]
    return [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in block.splitlines()
        if line.startswith("| ") and not line.startswith(("| GW", "| ---"))
    ]


@pytest.mark.slow
def test_run_plan_writes_chip_outlook_section(
    world: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.optimise.chip_outlook"):
        solved, path, report, _run_id = _plan(world)
    assert path.read_text(encoding="utf-8").rstrip() == report.rstrip()
    assert report.index("## Chip windows") < report.index("## Chip outlook")
    section = report.split("## Chip outlook\n\n", 1)[1].split("\n## ", 1)[0]
    for chip, label in CHIP_LABELS.items():
        rows = _table_rows(section, label)
        # Horizon weeks GW3-4 lead each table; GW4 is the visible double.
        assert [row[0] for row in rows[:2]] == ["3", "4"]
        played = [
            gw for gw, step in zip((3, 4), solved.chips, strict=True) if step == chip
        ]
        for row in rows[:2]:
            assert row[3].startswith("played") == (int(row[0]) in played)
            # GW3-deadline forecasts cover the horizon: every gated gain is set.
            assert (row[1] == "—") == (chip == "wildcard")
        if chip in ("bboost", "3xc"):
            assert rows[1][2] == "yes"
    messages = [r.getMessage() for r in caplog.records]
    assert sum(m.startswith("chip outlook gw=3 ") for m in messages) == 8


@pytest.mark.slow
def test_chip_outlook_does_not_change_the_plan(
    world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with_outlook = _plan(world)[0]
    monkeypatch.setattr(
        "fplt.optimise.decisions._chip_outlook_section", lambda **_kwargs: ""
    )
    without = _plan(world)[0]
    assert with_outlook.chips == without.chips
    assert with_outlook.points == pytest.approx(without.points)
    key = ["step", "player_key"]
    assert with_outlook.picks.sort(key).equals(without.picks.sort(key))


def test_chips_off_has_no_chip_outlook(world: Path) -> None:
    _solved, _path, report, _run_id = _plan(world, chip_arm="off")
    assert "## Chip outlook" not in report
    assert "## Chip windows" not in report


@pytest.mark.slow
def test_gated_plan_outlook_shows_hold_gate_thresholds(world: Path) -> None:
    """The outlook is given the plan's hold gate, so held weeks show why."""
    pair = {"normal": [1000.0] * 3, "landmark": [1000.0] * 3}
    gate = ChipHoldGate.model_validate(
        {
            "provenance": {"placeholder": False},
            "quantiles": {
                chip: {"first": pair, "second": pair}
                for chip in ("bboost", "3xc", "freehit")
            },
            "p_landmark": {"double": [0.0] * 38, "blank": [0.0] * 38},
        }
    )
    path = write_chip_hold_gate(gate, world / "gate.yaml")
    solved, _path, report, _run_id = _plan(
        world, chip_arm="gated", chip_hold_gate_path=path
    )
    assert not {"bboost", "3xc", "freehit"} & set(solved.chips)
    section = report.split("## Chip outlook\n\n", 1)[1].split("\n## ", 1)[0]
    for chip in ("bboost", "3xc", "freehit"):
        rows = _table_rows(section, CHIP_LABELS[chip])
        # No gain reaches 1000 points: both horizon weeks are held at it.
        assert [row[4] for row in rows[:2]] == ["1000.0", "1000.0"]
    assert all(row[4] == "" for row in _table_rows(section, CHIP_LABELS["wildcard"]))


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_wildcard_value_is_reported_and_never_changes_the_plan(
    world: Path, caplog: pytest.LogCaptureFixture
) -> None:
    off, _path, off_report, _run_id = _plan(world)
    with caplog.at_level(logging.INFO, logger="fplt.optimise.wildcard_value"):
        on, path, on_report, _run_id = _plan(world, wildcard_value=True)
    assert on.chips == off.chips
    assert on.points == pytest.approx(off.points)
    key = ["step", "player_key"]
    assert on.picks.sort(key).equals(off.picks.sort(key))
    assert path.read_text(encoding="utf-8").rstrip() == on_report.rstrip()
    # GW3-deadline forecasts cover GW3-4: the measurement horizon is 2.
    lines = [r.getMessage() for r in caplog.records if r.name.endswith("value")]
    assert len(lines) == 1
    assert lines[0].startswith("wildcard value gw=3 horizon=2 gain=")
    gain = float(lines[0].split("gain=", 1)[1].split()[0])
    # Default off: only the Wildcard's GW3 reason and row change.
    changed = set(on_report.splitlines()) ^ set(off_report.splitlines())
    assert {line.startswith(("**Wildcard (first)", "| 3 |")) for line in changed} == {
        True
    }
    section = on_report.split("## Chip outlook\n\n", 1)[1].split("\n## ", 1)[0]
    row = _table_rows(section, CHIP_LABELS["wildcard"])[0]
    assert row[:2] == ["3", f"{gain:.1f}"]
    assert f"forecast gain {gain:.1f} in GW3 over 2 weeks" in section
    assert "forecast gain" not in off_report


def test_wildcard_value_needs_chips_on(world: Path) -> None:
    with pytest.raises(ValueError, match="wildcard_value needs chips on"):
        _plan(world, chip_arm="off", wildcard_value=True)


def test_wildcard_value_without_a_wildcard_fails_before_solving(
    world: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_solve(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("plan_squad must not run")

    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", no_solve)
    spent = _squad().model_copy(
        update={
            "chips": ChipInventory.model_validate(
                {
                    "remaining": {"wildcard": 1, "freehit": 2, "bboost": 2, "3xc": 2},
                    "played": [{"name": "wildcard", "gw": 2}],
                }
            )
        }
    )
    with pytest.raises(WildcardUnavailableError, match="no Wildcard left"):
        run_plan(
            world,
            _MODEL,
            CHIP_WORLD_SEASON,
            3,
            2,
            squad=spent,
            chip_rules_season="2025-26",
            price_forecast_method=None,
            wildcard_value=True,
        )
