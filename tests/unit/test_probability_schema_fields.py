"""Probability columns tolerate float round-off but still reject real errors.

Ops-tick predict failed three times on ``1.0000000000000002`` in a
``le=1`` column (#543 ``pit_u``, #572 ``p_blank``, then ``p_played`` on
``ComponentMinutesSchema``). These tests pin the tolerance and guard every
schema so a new strict ``le=1`` float column cannot reintroduce the failure.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pandera.errors
import pandera.polars as pa
import polars as pl
import pytest

import fplt
import fplt.schemas
import fplt.store
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.probability import (
    PROBABILITY_LOWER,
    PROBABILITY_UPPER,
    probability_field,
)
from fplt.schemas.run_components import (
    COMPONENT_MINUTES_COLUMNS,
    ComponentMinutesSchema,
)
from fplt.utils.prob import PROBABILITY_TOLERANCE

ROUND_OFF_HIGH = 1.0000000000000002  # the value seen in the failing ops tick
ROUND_OFF_LOW = -1e-17

# [0, 1]-bounded float columns that are not probabilities, so stay strict.
_STRICT_ALLOWED = {"fplt.schemas.squad_state_table.SquadStateTableSchema.decay"}


class _P(pa.DataFrameModel):
    p: float = probability_field()


class _PNullable(pa.DataFrameModel):
    p: float = probability_field(nullable=True)


class _PPositive(pa.DataFrameModel):
    p: float = probability_field(positive=True)


def _frame(*values: float | None) -> pl.DataFrame:
    return pl.DataFrame({"p": list(values)}, schema={"p": pl.Float64})


def test_tolerance_constants_are_tight() -> None:
    assert PROBABILITY_TOLERANCE == 1e-9
    assert PROBABILITY_UPPER == 1.0 + PROBABILITY_TOLERANCE
    assert PROBABILITY_LOWER == -PROBABILITY_TOLERANCE


def test_probability_field_accepts_bounds_and_round_off() -> None:
    frame = _frame(0.0, 0.5, 1.0, ROUND_OFF_HIGH, ROUND_OFF_LOW)
    assert _P.validate(frame).height == 5


@pytest.mark.parametrize("bad", [1.000001, 1.5, -1e-6, -0.5])
def test_probability_field_rejects_real_out_of_range(bad: float) -> None:
    with pytest.raises(pandera.errors.SchemaError):
        _P.validate(_frame(0.5, bad))


def test_probability_field_nullability() -> None:
    assert _PNullable.validate(_frame(None, 0.3)).height == 2
    with pytest.raises(pandera.errors.SchemaError):
        _P.validate(_frame(None, 0.3))


def test_probability_field_positive_rejects_zero_but_tolerates_top() -> None:
    assert _PPositive.validate(_frame(1e-12, ROUND_OFF_HIGH)).height == 2
    with pytest.raises(pandera.errors.SchemaError):
        _PPositive.validate(_frame(0.0))
    with pytest.raises(pandera.errors.SchemaError):
        _PPositive.validate(_frame(1.000001))


def test_component_minutes_schema_accepts_round_off_p_played() -> None:
    """Regression: the exact ops-tick failure (predict phase, GW14)."""
    row = {
        "run_id": "r_test",
        "as_of_season": "2026-27",
        "as_of_gw": 14,
        "deadline_utc": datetime(2026, 12, 5, 11, 0, tzinfo=UTC),
        "target_season": "2026-27",
        "target_gw": 14,
        "horizon": 0,
        "fixture_id": 1,
        "player_key": 7,
        "team_key": 3,
        "schema_version": SCHEMA_VERSION,
        "xmins": 80.0,
        "p_played": ROUND_OFF_HIGH,
        "p_60": ROUND_OFF_HIGH,
    }
    frame = pl.DataFrame([row], schema=COMPONENT_MINUTES_COLUMNS)
    assert ComponentMinutesSchema.validate(frame).height == 1


def _all_models() -> Iterator[type[pa.DataFrameModel]]:
    for package in (fplt.schemas, fplt.store):
        for info in pkgutil.walk_packages(package.__path__, f"{package.__name__}."):
            module = importlib.import_module(info.name)
            for _, cls in inspect.getmembers(module, inspect.isclass):
                if (
                    issubclass(cls, pa.DataFrameModel)
                    and cls is not pa.DataFrameModel
                    and cls.__module__ == module.__name__
                ):
                    yield cls


def test_no_schema_has_strict_unit_upper_bound_on_a_float() -> None:
    """Every float column capped at 1 must use ``probability_field``."""
    strict: list[str] = []
    checked = 0
    for model in _all_models():
        for name, column in model.to_schema().columns.items():
            if "Float" not in str(column.dtype):
                continue
            for check in column.checks:
                if check.statistics.get("max_value") == 1:
                    strict.append(f"{model.__module__}.{model.__qualname__}.{name}")
                if check.statistics.get("max_value") == PROBABILITY_UPPER:
                    checked += 1
    assert sorted(set(strict) - _STRICT_ALLOWED) == []
    assert checked >= 60  # the guard really saw the probability columns


_STRICT_FIELD = re.compile(
    r":\s*float\b[^=\n]*=\s*pa\.Field\([^)\n]*\ble=1(?:\.0)?\s*[,)]"
)


def test_no_source_declares_strict_float_probability_field() -> None:
    """Text scan of all of ``src/fplt`` (catches models outside schemas/store)."""
    root = Path(fplt.__file__).parent
    hits = [
        f"{path.relative_to(root)}:{lineno}"
        for path in sorted(root.rglob("*.py"))
        for lineno, line in enumerate(path.read_text().splitlines(), start=1)
        if _STRICT_FIELD.search(line) and "decay:" not in line
    ]
    assert hits == []


def test_source_scan_pattern_matches_strict_fields() -> None:
    assert _STRICT_FIELD.search("    p: float = pa.Field(ge=0, le=1)")
    assert _STRICT_FIELD.search(
        "    p: float = pa.Field(nullable=True, ge=0.0, le=1.0)"
    )
    assert _STRICT_FIELD.search("    p: float = pa.Field(ge=0, le=1, nullable=True)")
    assert not _STRICT_FIELD.search("    y: int = pa.Field(ge=0, le=1)")
    assert not _STRICT_FIELD.search("    gw: float = pa.Field(ge=1, le=15)")
    assert not _STRICT_FIELD.search("    p: float = probability_field()")
