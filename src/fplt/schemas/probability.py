"""Pandera field factory for probability columns.

Use :func:`probability_field` for every float column that holds a
probability, share or rate in ``[0, 1]``, never ``pa.Field(ge=0, le=1)``.
The bounds carry :data:`fplt.utils.prob.PROBABILITY_TOLERANCE` of slack so
float round-off (``1.0000000000000002`` from a PMF tail sum) cannot fail a
run, while a genuine out-of-range value still raises ``SchemaError``.
``tests/unit/test_probability_schema_fields.py`` enforces this across every
schema.
"""

from __future__ import annotations

from typing import Any

import pandera.polars as pa

from fplt.utils.prob import PROBABILITY_TOLERANCE

PROBABILITY_UPPER = 1.0 + PROBABILITY_TOLERANCE
PROBABILITY_LOWER = -PROBABILITY_TOLERANCE


def probability_field(*, nullable: bool = False, positive: bool = False) -> Any:
    """Return a ``pa.Field`` bounded to ``[0, 1]`` with round-off tolerance.

    Args:
        nullable: Allow nulls in the column.
        positive: Require strictly positive values (``gt=0``), e.g. the
            nonzero cells of a sparse PMF. No lower tolerance applies then.

    Returns:
        A pandera field for a ``float`` column annotation.
    """
    if positive:
        return pa.Field(gt=0, le=PROBABILITY_UPPER, nullable=nullable)
    return pa.Field(ge=PROBABILITY_LOWER, le=PROBABILITY_UPPER, nullable=nullable)
