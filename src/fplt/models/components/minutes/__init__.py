"""Minutes components. Importing this module registers them."""

from fplt.models.components.minutes.bench import BenchMinutes
from fplt.models.components.minutes.empirical import EmpiricalMinutes
from fplt.models.components.minutes.empirical_v2 import (
    EmpiricalMinutesV2,
    EmpiricalMinutesV3,
)
from fplt.models.components.minutes.isotonic import IsotonicMinutes
from fplt.models.components.minutes.lgbm import LGBMMinutes
from fplt.models.components.minutes.tabicl import TabICLMinutes

__all__ = [
    "BenchMinutes",
    "EmpiricalMinutes",
    "EmpiricalMinutesV2",
    "EmpiricalMinutesV3",
    "IsotonicMinutes",
    "LGBMMinutes",
    "TabICLMinutes",
]
