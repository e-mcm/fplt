"""Tests for ``fplt.utils.prob.unit_interval``."""

from __future__ import annotations

import math

import numpy as np
from hypothesis import given
from hypothesis import strategies as st

from fplt.utils.prob import unit_interval


def test_unit_interval_clamps_round_off_to_exact_bounds() -> None:
    out = unit_interval([1.0000000000000002, -1e-17, 0.0, 0.25, 1.0])
    assert out.tolist() == [1.0, 0.0, 0.0, 0.25, 1.0]
    assert out.dtype == np.float64


def test_unit_interval_scalar_and_nan_passthrough() -> None:
    assert float(unit_interval(1.0000000000000002)) == 1.0
    assert unit_interval(0.4).shape == ()
    assert math.isnan(float(unit_interval([math.nan])[0]))


def test_unit_interval_preserves_shape_and_handles_empty() -> None:
    assert unit_interval(np.ones((2, 3)) * 2).tolist() == [[1.0] * 3] * 2
    assert unit_interval([]).shape == (0,)


@given(st.lists(st.floats(allow_nan=False, width=64), max_size=20))
def test_unit_interval_always_in_bounds(values: list[float]) -> None:
    out = unit_interval(values)
    assert np.all((out >= 0.0) & (out <= 1.0))
    inside = [v for v in values if 0.0 <= v <= 1.0]
    assert sorted(inside) == sorted(
        o for o, v in zip(out, values, strict=True) if 0.0 <= v <= 1.0
    )
