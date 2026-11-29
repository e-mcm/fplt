"""Pydantic schema for the weekly experiment-loop brief (#441 / loop §2)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

BRIEF_SCHEMA_VERSION = 1

GapKind = Literal[
    "component_share",
    "calibration",
    "signal",
    "predictable_misses",
    "line_gap",
    "selection_bias",
]

GAP_KINDS: tuple[str, ...] = (
    "component_share",
    "calibration",
    "signal",
    "predictable_misses",
    "line_gap",
    "selection_bias",
)

GapComponent = Literal[
    "minutes",
    "scoreline",
    "involvement",
    "other",
    "planner",
]


class GapEvidence(BaseModel):
    """Statistic, CI and provenance for one ranked gap."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    statistic: float
    ci_lo: float
    ci_hi: float
    n: int = Field(ge=0)
    q_value: float | None = Field(default=None, ge=0.0, le=1.0)
    table: str = Field(min_length=1)
    row_keys: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _ci_ordered(self) -> GapEvidence:
        if self.ci_lo > self.ci_hi:
            raise ValueError("ci_lo must be ≤ ci_hi")
        return self


class BriefGap(BaseModel):
    """One ranked modelling / decision gap from season-to-date evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gap_id: str = Field(min_length=1)
    kind: GapKind
    component: GapComponent
    evidence: GapEvidence
    season_to_date: bool = True
    prior_attempts: list[str] = Field(default_factory=list)
    approx_ev: float
    oracle_share: float = Field(ge=0.0)
    effect_size: float = Field(ge=0.0)
    ci_width: float = Field(ge=0.0)
    rank: int = Field(ge=1)


class LoopBrief(BaseModel):
    """Deterministic weekly brief written into a ``purpose=post_gw`` run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=BRIEF_SCHEMA_VERSION, ge=1)
    season: str = Field(min_length=1)
    gw: int = Field(ge=1, le=38)
    run_id: str | None = None
    gaps: list[BriefGap] = Field(default_factory=lambda: [])


__all__ = [
    "BRIEF_SCHEMA_VERSION",
    "GAP_KINDS",
    "BriefGap",
    "GapComponent",
    "GapEvidence",
    "GapKind",
    "LoopBrief",
]
