"""The ``gated`` chip arm: optimised scheduler plus the points hold gate."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest

from fplt.optimise.chip_windows import (
    ChipArm,
    chip_arm_model_id,
    parse_chip_arm_model_id,
)
from fplt.optimise.decisions import (
    DEFAULT_CHIP_ARMS,
    run_plan,
)

_MODEL = "rolling_mean_v1"


@pytest.mark.parametrize("arm", get_args(ChipArm))
def test_chip_arm_model_id_round_trips_every_arm(arm: ChipArm) -> None:
    encoded = chip_arm_model_id("abc", arm)
    assert parse_chip_arm_model_id(encoded) == ("abc", arm)


def test_gated_id_suffix_and_defaults() -> None:
    assert chip_arm_model_id("abc", "gated") == "abc::chip_gated"
    assert parse_chip_arm_model_id("abc::chip_bogus") == ("abc::chip_bogus", None)
    assert "gated" not in DEFAULT_CHIP_ARMS


def test_run_plan_refuses_gated(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="gated is backtest-only"):
        run_plan(tmp_path, _MODEL, "2024-25", 1, 1, chip_arm="gated")
