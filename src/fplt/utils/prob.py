"""Probability round-off guards shared by producers and schemas.

A probability derived by summing part of a renormalised PMF can land one ULP
outside ``[0, 1]`` (e.g. ``1.0000000000000002``) purely from float
round-off. Producers clamp with :func:`unit_interval`; schemas accept
:data:`PROBABILITY_TOLERANCE` of slack (``fplt.schemas.probability``) so a
producer that forgets to clamp cannot fail a run on noise, while a genuine
modelling bug (off by ≥ 1e-6) still fails validation.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

# Float64 sums over a few thousand PMF bins err by ~1e-13 at most; 1e-9 leaves
# four orders of headroom yet is far below any real modelling error.
PROBABILITY_TOLERANCE = 1e-9


def unit_interval(values: ArrayLike) -> NDArray[np.float64]:
    """Clamp probabilities to ``[0, 1]`` to remove float round-off.

    NaN passes through unchanged so callers that use NaN for "missing" keep
    that meaning.

    Args:
        values: Scalar or array of probabilities.

    Returns:
        Float64 array of the same shape, clipped to ``[0, 1]``.
    """
    return np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
