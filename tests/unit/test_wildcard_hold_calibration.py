"""End to end: ``run_wildcard_hold_calibration`` and its CLI from a chip world."""

from __future__ import annotations

from pathlib import Path

import pytest

from fplt.cli import main
from fplt.models.spec import load_model_specs
from fplt.optimise.wildcard_hold import WildcardHoldError, load_wildcard_hold
from fplt.optimise.wildcard_hold_calibration import run_wildcard_hold_calibration
from fplt.scoring.chips import ChipRules
from tests.squad_builder import copy_chip_world, install_decision_plan_memo

_SEASON = "2024-25"
_MODEL_ID = load_model_specs()["rolling_mean_v1"].model_id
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


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    install_decision_plan_memo(monkeypatch)
    copy_chip_world(tmp_path)
    for target in (
        "fplt.optimise.wildcard_hold_calibration.ChipRules.for_season",
        "fplt.optimise.wildcard_value.ChipRules.for_season",
    ):
        monkeypatch.setattr(target, lambda season: _RULES)
    return tmp_path


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_run_calibration_end_to_end(world: Path) -> None:
    out = world / "cfg" / "wc.yaml"
    result = run_wildcard_hold_calibration(
        world,
        _MODEL_ID,
        [_SEASON],
        out,
        chip_rules_season="2025-26",
        horizon=2,
        margin=1.5,
    )
    gains = result.gains
    # GW1 is the draft; GW2-9 each measured, GW9 over one step only.
    assert gains["gw"].to_list() == list(range(2, 10))
    assert gains.filter(gains["gw"] <= 5)["window"].unique().to_list() == ["first"]
    assert gains.filter(gains["gw"] == 9)["horizon"].to_list() == [1]
    hold = load_wildcard_hold(out)
    assert hold == result.hold
    assert hold.horizon == 2
    assert hold.margin == 1.5
    assert hold.provenance.model_id == _MODEL_ID
    assert hold.provenance.seasons == (_SEASON,)
    assert set(hold.quantiles) == {"first", "second"}


def test_run_calibration_errors(world: Path) -> None:
    out = world / "wc.yaml"
    with pytest.raises(WildcardHoldError, match="at least one"):
        run_wildcard_hold_calibration(
            world, _MODEL_ID, [], out, chip_rules_season="2025-26", horizon=3
        )
    with pytest.raises(WildcardHoldError, match="no .* predictions for 2023-24"):
        run_wildcard_hold_calibration(
            world, _MODEL_ID, ["2023-24"], out, chip_rules_season="2025-26", horizon=3
        )


def test_cli_wires_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import polars as pl

    from fplt.optimise.wildcard_hold import WildcardHold
    from fplt.optimise.wildcard_hold_calibration import WildcardHoldCalibration

    seen: dict[str, object] = {}
    hold = WildcardHold.model_validate(
        {
            "horizon": 3,
            "provenance": {"placeholder": False},
            "quantiles": {"first": (1.0, 2.0, 3.0)},
        }
    )

    def fake(data_dir: Path, model_id: str, seasons: list[str], out: Path, **kw):
        seen.update(data_dir=data_dir, model_id=model_id, seasons=seasons, **kw)
        gains = pl.DataFrame({"window": ["first", "first"]})
        return WildcardHoldCalibration(hold=hold, gains=gains, path=out)

    monkeypatch.setattr("fplt.cli.run_wildcard_hold_calibration", fake)
    main(
        [
            "calibrate-wildcard-hold",
            "--data-dir",
            str(tmp_path),
            "--model-id",
            "abc",
            "--season",
            "2024-25",
            "--season",
            "2025-26",
            "--chip-rules-season",
            "2025-26",
            "--horizon",
            "3",
            "--out",
            str(tmp_path / "wc.yaml"),
            "--margin",
            "1.2",
        ]
    )
    assert seen == {
        "data_dir": tmp_path,
        "model_id": "abc",
        "seasons": ["2024-25", "2025-26"],
        "chip_rules_season": "2025-26",
        "horizon": 3,
        "margin": 1.2,
    }
    printed = capsys.readouterr().out
    assert "first: n=2 median=2.00 max=3.00" in printed
    assert "wrote" in printed

    def broken(*args: object, **kwargs: object) -> None:
        raise WildcardHoldError("no gains")

    monkeypatch.setattr("fplt.cli.run_wildcard_hold_calibration", broken)
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "calibrate-wildcard-hold",
                "--model-id",
                "abc",
                "--season",
                "2024-25",
                "--chip-rules-season",
                "2025-26",
                "--horizon",
                "3",
                "--out",
                str(tmp_path / "wc.yaml"),
            ]
        )
    assert exc.value.code == 2
    assert "no gains" in capsys.readouterr().err
