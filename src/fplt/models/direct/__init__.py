"""All-in-one points predictors."""

from fplt.models.direct.lgbm import LGBMDirectPredictor
from fplt.models.direct.tabicl import TabICLDirectPredictor

__all__ = ["LGBMDirectPredictor", "TabICLDirectPredictor"]
