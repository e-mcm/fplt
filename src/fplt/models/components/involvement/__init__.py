"""Involvement components. Importing this module registers them."""

from fplt.models.components.involvement.shares import InvolvementShares
from fplt.models.components.involvement.xg import InvolvementXg, InvolvementXgV2

__all__ = ["InvolvementShares", "InvolvementXg", "InvolvementXgV2"]
