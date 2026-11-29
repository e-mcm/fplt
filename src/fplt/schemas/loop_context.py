"""Pydantic schema for the idea-generation context pack (#509 / loop §2-§3)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fplt.schemas.loop_brief import LoopBrief

CONTEXT_SCHEMA_VERSION = 1


class PatchPath(BaseModel):
    """One dotted ``PipelineSpec`` leaf path a proposal may patch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    path: str = Field(min_length=1)
    value: Any = None


class ContextPipeline(BaseModel):
    """Resolved primary pipeline and what a proposal may patch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base: str = Field(min_length=1)
    pipeline_name: str | None = None
    pipeline_hash: str = Field(min_length=1)
    component_slots: dict[str, str] = Field(default_factory=dict[str, str])
    n_patchable_paths: int = Field(ge=0)
    patchable_paths: list[PatchPath] = Field(default_factory=list[PatchPath])


class ContextScore(BaseModel):
    """One season-to-date forecast-score or calibration aggregate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slice: str
    metric: str
    value: float
    ci_lo: float | None = None
    ci_hi: float | None = None
    n: int = Field(ge=0)


class ContextLine(BaseModel):
    """Latest cumulative paired difference of a decision line vs the primary."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    line: str
    chip_adjusted: bool
    through_gw: int = Field(ge=1, le=38)
    n_gw: int = Field(ge=0)
    cumulative_diff: int
    ci_lo: float | None = None
    ci_hi: float | None = None


class ContextMissCluster(BaseModel):
    """Aggregate of this GW's biggest misses by reason (no player rows)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: str
    predictable_at_T90: bool
    n: int = Field(ge=1)
    mean_abs_error: float = Field(ge=0.0)
    mean_signed_error: float


class ContextIdea(BaseModel):
    """One idea-register row, trimmed for the pack."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    idea_id: str
    hypothesis: str
    gap_ids: list[str] = Field(default_factory=list[str])
    spec: str
    status: str
    reason: str | None = None
    decided_at: str | None = None


class ContextBudget(BaseModel):
    """Remaining weekly GHA-minute budget (``status/experiments/budget.json``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    week: str
    budget_minutes: float = Field(ge=0.0)
    used_minutes: float = Field(ge=0.0)
    remaining_minutes: float = Field(ge=0.0)


class LoopContext(BaseModel):
    """Deterministic, bounded context pack for one manual idea-generation run.

    Holds no outcome data from the standing holdout season: when the pack's
    season is the holdout, every outcome-derived section is empty and
    ``holdout_excluded`` is true.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=CONTEXT_SCHEMA_VERSION, ge=1)
    season: str = Field(min_length=1)
    gw: int = Field(ge=1, le=38)
    run_id: str | None = None
    holdout_season: str
    holdout_excluded: bool
    pipeline: ContextPipeline | None = None
    scores: list[ContextScore] = Field(default_factory=list[ContextScore])
    calibration: list[ContextScore] = Field(default_factory=list[ContextScore])
    lines: list[ContextLine] = Field(default_factory=list[ContextLine])
    miss_clusters: list[ContextMissCluster] = Field(
        default_factory=list[ContextMissCluster]
    )
    brief: LoopBrief | None = None
    attempts_by_gap: dict[str, int] = Field(default_factory=dict[str, int])
    recent_verdicts: list[ContextIdea] = Field(default_factory=list[ContextIdea])
    open_ideas: list[ContextIdea] = Field(default_factory=list[ContextIdea])
    budget: ContextBudget | None = None
    caps: dict[str, Any] = Field(default_factory=dict[str, Any])


__all__ = [
    "CONTEXT_SCHEMA_VERSION",
    "ContextBudget",
    "ContextIdea",
    "ContextLine",
    "ContextMissCluster",
    "ContextPipeline",
    "ContextScore",
    "LoopContext",
    "PatchPath",
]
