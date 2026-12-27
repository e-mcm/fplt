"""Pydantic schema for the weekly experiment-loop brief (#441 / loop §2)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# 2: one-sided gaps must be in production's disfavour (``LoopBrief`` checks it).
BRIEF_SCHEMA_VERSION = 2

GapKind = Literal[
    "component_share",
    "calibration",
    "signal",
    "predictable_misses",
    "line_gap",
    "selection_bias",
    "decision_regret",
]

GAP_KINDS: tuple[str, ...] = (
    "component_share",
    "calibration",
    "signal",
    "predictable_misses",
    "line_gap",
    "selection_bias",
    "decision_regret",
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

    @property
    def one_sided(self) -> bool:
        """Whether only a positive statistic is a deficiency.

        An oracle gain, points lost to hindsight, or a decision line's lead
        over the primary is a gap in one direction only. Bias, calibration and
        signal gaps (including the ``other`` line gaps, which are calibration)
        are failures either way.
        """
        return self.kind in ("component_share", "decision_regret") or (
            self.kind == "line_gap" and self.component == "planner"
        )


class LoopBrief(BaseModel):
    """Deterministic weekly brief written into a ``purpose=post_gw`` run.

    From schema version 2 a one-sided gap must have a positive statistic, so a
    result that favours production cannot be listed as a gap. Version 1 briefs
    are write-once and still load.

    ``planner_losses`` are hindsight points lost per GW by the primary line's
    captain and line-up. They include luck, so they are ranked among
    themselves only, never against ``gaps``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=BRIEF_SCHEMA_VERSION, ge=1)
    season: str = Field(min_length=1)
    gw: int = Field(ge=1, le=38)
    run_id: str | None = None
    gaps: list[BriefGap] = Field(default_factory=lambda: [])
    planner_losses: list[BriefGap] = Field(default_factory=lambda: [])

    @property
    def citable(self) -> list[BriefGap]:
        """Every entry a proposal's ``gap_ids`` may name."""
        return [*self.gaps, *self.planner_losses]

    @model_validator(mode="after")
    def _gaps_are_deficiencies(self) -> LoopBrief:
        if self.schema_version < 2:
            return self
        for gap in self.citable:
            if gap.one_sided and gap.evidence.statistic <= 0.0:
                raise ValueError(
                    f"{gap.gap_id}: statistic {gap.evidence.statistic} favours "
                    "production, so it is not a gap"
                )
        return self


__all__ = [
    "BRIEF_SCHEMA_VERSION",
    "GAP_KINDS",
    "BriefGap",
    "GapComponent",
    "GapEvidence",
    "GapKind",
    "LoopBrief",
]
