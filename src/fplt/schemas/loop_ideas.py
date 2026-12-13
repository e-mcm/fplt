"""Pydantic schemas for the idea register and proposal specs (#443)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

REGISTER_SCHEMA_VERSION = 1

IdeaStatus = Literal[
    "proposed",
    "queued",
    "running",
    "keep",
    "revert",
    "inconclusive",
    "inert",
    "rejected",
]

IDEA_STATUSES: tuple[str, ...] = (
    "proposed",
    "queued",
    "running",
    "keep",
    "revert",
    "inconclusive",
    "inert",
    "rejected",
)

# Forward edges only; terminal statuses have no outgoing transitions.
STATUS_TRANSITIONS: dict[str, frozenset[str]] = {
    "proposed": frozenset({"queued", "rejected"}),
    "queued": frozenset({"running", "rejected"}),
    "running": frozenset({"keep", "revert", "inconclusive", "inert", "rejected"}),
    "keep": frozenset(),
    "revert": frozenset(),
    "inconclusive": frozenset(),
    "inert": frozenset(),
    "rejected": frozenset(),
}

EffectDirection = Literal["improve", "worsen", "none"]


class ComponentSwap(BaseModel):
    """Swap one layered component slot to a registered ModelSpec name."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    slot: str = Field(min_length=1)
    to: str = Field(min_length=1)


class InterventionSpec(BaseModel):
    """Config-only intervention: flat patch, component swap, or sweep grid.

    Exactly one of ``patch``, ``component_swap``, or ``sweep`` must be set.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    patch: dict[str, Any] | None = None
    component_swap: ComponentSwap | None = None
    sweep: dict[str, list[Any]] | None = None

    @model_validator(mode="after")
    def _exactly_one(self) -> InterventionSpec:
        present = [
            name
            for name, value in (
                ("patch", self.patch),
                ("component_swap", self.component_swap),
                ("sweep", self.sweep),
            )
            if value is not None
        ]
        if len(present) != 1:
            raise ValueError(
                "intervention requires exactly one of patch, component_swap, sweep; "
                f"got {present or 'none'}"
            )
        if self.patch is not None and not self.patch:
            raise ValueError("intervention.patch must be non-empty")
        if self.sweep is not None:
            if not self.sweep:
                raise ValueError("intervention.sweep must be non-empty")
            for path, values in self.sweep.items():
                if not path.strip():
                    raise ValueError("intervention.sweep paths must be non-empty")
                if not values:
                    raise ValueError(
                        f"intervention.sweep[{path!r}] must list at least one value"
                    )
        return self


class MeasureSpec(BaseModel):
    """One (stage, metrics[, slices]) measurement block on a proposal."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: str = Field(min_length=1)
    metrics: list[str] = Field(min_length=1)
    slices: list[str] = Field(default_factory=list)


class ExpectedEffect(BaseModel):
    """Direction and rough size the proposer expects from the intervention."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    direction: EffectDirection
    rough_size: float = Field(ge=0.0)


class GateEntry(BaseModel):
    """One stage gate declared on a proposal (frozen into DecisionSpec later)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    stage: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    rule: str | None = None
    short_circuit: bool = True
    window: Literal["primary", "confirm", "holdout"] = "primary"


class ProposalGates(BaseModel):
    """Decision/gates block required on every proposal spec."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["none", "superiority", "non_inferiority", "equivalence"] = (
        "superiority"
    )
    primary: dict[str, Any] | None = None
    gates: list[GateEntry] = Field(default_factory=list[GateEntry])
    alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    margin: float | None = Field(default=None, gt=0.0)
    allow_underpowered: str | None = Field(
        default=None,
        min_length=1,
        description=(
            "Reason to run although the primary window cannot resolve the "
            "effect or margin (fplt.backtest.power_gate); verdict capped at "
            "inconclusive."
        ),
    )

    @model_validator(mode="after")
    def _require_gates_or_primary(self) -> ProposalGates:
        if self.type != "none" and self.primary is None and not self.gates:
            raise ValueError(
                "gates must declare primary and/or at least one stage gate "
                f"when type={self.type!r}"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_unset_override(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # Keeps the hash of every payload written before the field existed.
        data = handler(self)
        if self.allow_underpowered is None:
            data.pop("allow_underpowered", None)
        return data


class ProposalWindows(BaseModel):
    """Screening windows (primary / confirm). Holdout is never screening."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    primary: str = Field(min_length=1)
    confirm: str | None = None


class ProposalSpec(BaseModel):
    """Config-only experiment proposal under ``configs/experiments/proposals/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    hypothesis: str = Field(min_length=1)
    gap_ids: list[str] = Field(min_length=1)
    base: str = Field(default="production", min_length=1)
    intervention: InterventionSpec
    measures: list[MeasureSpec] = Field(min_length=1)
    expected_effect: ExpectedEffect
    gates: ProposalGates
    est_cost_minutes: int = Field(ge=1)
    windows: ProposalWindows
    rerun_reason: str | None = None
    stage2_horizon: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Planning horizon (weeks, incl. the deadline) stage 2 plays the "
            "decision simulation at; frozen as the manifest horizon. Unset: 1."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_unset_horizon(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        # Keeps the proposal_hash of every proposal written before the field.
        data = handler(self)
        if self.stage2_horizon is None:
            data.pop("stage2_horizon", None)
        return data


class IdeaEntry(BaseModel):
    """One idea-register row (git-tracked in ``configs/experiments/register.yaml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    idea_id: str = Field(min_length=1)
    hypothesis: str = Field(min_length=1)
    gap_ids: list[str] = Field(default_factory=list)
    spec: str = Field(min_length=1)
    status: IdeaStatus = "proposed"
    base: str = Field(default="production", min_length=1)
    pipeline_hashes: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    decided_at: datetime | None = None
    reason: str | None = None


class IdeaRegister(BaseModel):
    """Git-tracked idea register document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=REGISTER_SCHEMA_VERSION, ge=1)
    ideas: list[IdeaEntry] = Field(default_factory=list[IdeaEntry])


class RegisterUpdate(BaseModel):
    """One ``register_updates.jsonl`` row appended by ``fplt exp publish`` (#447)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    idea_id: str = Field(min_length=1)
    status: IdeaStatus
    experiment_id: str | None = None
    decided_at: datetime
    reason: str | None = None
    # B4: seed for a spec that was run without a register entry (an EvalSpec,
    # or a proposal whose entry was never appended). ``fplt loop ideas sync``
    # adds it at ``proposed`` before applying the status, instead of rejecting
    # the row as an unknown idea. Omitted (None) on rows for registered ideas.
    entry: IdeaEntry | None = None

    @model_validator(mode="after")
    def _entry_matches_idea(self) -> RegisterUpdate:
        if self.entry is not None and self.entry.idea_id != self.idea_id:
            raise ValueError(
                f"entry.idea_id {self.entry.idea_id!r} != idea_id {self.idea_id!r}"
            )
        return self


__all__ = [
    "IDEA_STATUSES",
    "REGISTER_SCHEMA_VERSION",
    "STATUS_TRANSITIONS",
    "ComponentSwap",
    "EffectDirection",
    "ExpectedEffect",
    "GateEntry",
    "IdeaEntry",
    "IdeaRegister",
    "IdeaStatus",
    "InterventionSpec",
    "MeasureSpec",
    "ProposalGates",
    "ProposalSpec",
    "ProposalWindows",
    "RegisterUpdate",
]
