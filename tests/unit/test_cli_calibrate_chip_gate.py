"""``fplt calibrate-chip-gate`` wiring (the library run is tested end to end in
``test_chip_calibration_run``)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fplt.cli import main
from fplt.optimise.chip_calibration import (
    ChipGateCalibration,
    ChipGateCalibrationError,
)
from fplt.settings import get_settings

_MODEL = "rolling_mean_v1"


def test_cli_wires_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, object] = {}

    def fake(
        data_dir: Path, model: str, seasons: list[str], out: Path, **kwargs: object
    ):
        seen.update(data_dir=data_dir, model=model, seasons=seasons, out=out, **kwargs)
        return ChipGateCalibration(
            gate=None,  # type: ignore[arg-type]
            gains=pl.DataFrame(),
            path=out,
            report="# report\n",
        )

    monkeypatch.setattr("fplt.cli.run_chip_gate_calibration", fake)
    main(
        [
            "calibrate-chip-gate",
            "--data-dir",
            str(tmp_path),
            "--model",
            _MODEL,
            "--season",
            "2024-25",
            "--season",
            "2025-26",
            "--chip-rules-season",
            "2025-26",
            "--out",
            str(tmp_path / "gate.yaml"),
            "--decisions",
            str(tmp_path / "d.parquet"),
            "--margin",
            "1.5",
            "--report",
            str(tmp_path / "r.md"),
            "--free-hit-gain",
            "feasible",
        ]
    )
    assert seen == {
        "data_dir": tmp_path,
        "model": _MODEL,
        "seasons": ["2024-25", "2025-26"],
        "out": tmp_path / "gate.yaml",
        "chip_rules_season": "2025-26",
        "decisions_path": tmp_path / "d.parquet",
        "margin": 1.5,
        "report_path": tmp_path / "r.md",
        "free_hit_gain": "feasible",
    }
    printed = capsys.readouterr().out
    assert "# report" in printed
    assert f"wrote {tmp_path / 'gate.yaml'}" in printed


def test_cli_defaults_data_dir_and_fails_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    seen: dict[str, object] = {}

    def fail(data_dir: Path, *_args: object, **kwargs: object):
        seen.update(data_dir=data_dir, **kwargs)
        raise ChipGateCalibrationError("no landmark weeks")

    monkeypatch.setattr("fplt.cli.run_chip_gate_calibration", fail)
    try:
        with pytest.raises(SystemExit) as exc:
            main(
                [
                    "calibrate-chip-gate",
                    "--model",
                    _MODEL,
                    "--season",
                    "2024-25",
                    "--chip-rules-season",
                    "2025-26",
                    "--out",
                    str(tmp_path / "gate.yaml"),
                ]
            )
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert seen["data_dir"] == tmp_path
    assert seen["decisions_path"] is None
    assert seen["margin"] == 1.0
    assert "no landmark weeks" in capsys.readouterr().err
