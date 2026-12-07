"""``ChipGainSchema``: the chip hold-gate calibration gain series."""

from __future__ import annotations

import polars as pl
import pytest
from pandera.errors import SchemaError

from fplt.schemas.chip_calibration import ChipGainSchema


def _rows(**overrides: list[object]) -> pl.DataFrame:
    data: dict[str, list[object]] = {
        "model_id": ["m", "m", "m"],
        "season": ["2024-25", "2024-25", "2024-25"],
        "gw": [2, 2, 3],
        "window": ["first", "first", "first"],
        "chip": ["bboost", "freehit", "bboost"],
        "gain": [4.5, 12.0, 3.0],
        "is_landmark": [False, True, False],
    }
    data.update(overrides)
    return pl.DataFrame(data)


def test_valid_series_passes_and_coerces() -> None:
    frame = _rows(gain=[4, 12, 3])
    out = ChipGainSchema.validate(frame)
    assert isinstance(out, pl.DataFrame)
    assert out.schema["gain"] == pl.Float64
    assert out.height == 3


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"chip": ["bboost", "wildcard", "bboost"]}, id="wildcard"),
        pytest.param({"gw": [0, 2, 3]}, id="gw-below-1"),
        pytest.param({"gw": [2, 2, 39]}, id="gw-above-38"),
        pytest.param({"chip": ["bboost", "bboost", "bboost"]}, id="duplicate-key"),
    ],
)
def test_invalid_series_raises(overrides: dict[str, list[object]]) -> None:
    with pytest.raises(SchemaError):
        ChipGainSchema.validate(_rows(**overrides))


def test_strict_rejects_extra_and_missing_columns() -> None:
    with pytest.raises(SchemaError):
        ChipGainSchema.validate(_rows().with_columns(pl.lit(1).alias("extra")))
    # Coercion runs first, so polars reports the missing column itself.
    with pytest.raises((SchemaError, pl.exceptions.ColumnNotFoundError)):
        ChipGainSchema.validate(_rows().drop("window"))
