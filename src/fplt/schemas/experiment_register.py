"""One experiment register: runner lifecycle and written calls (model review B2c).

``configs/experiments/register.yaml`` is the single source of truth for
experiments. Each ``ExperimentRecord`` can carry:

- the runner lifecycle of an idea (``status``: proposed → queued → running →
  keep / revert / inconclusive / inert / rejected, ``STATUS_TRANSITIONS``),
  written by ``fplt exp publish`` → ``fplt loop ideas sync``;
- a human-written promote call (``written``: verdict keep / tune / drop / ...,
  ``provisional``, windows with committed audits and data hashes), formerly
  ``configs/evals/results/registry.yaml``.

Keeping both on one record means the machine verdict and the written call are
never mixed into one vocabulary (``revert`` vs ``drop``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.schemas.loop_ideas import IdeaStatus

EXPERIMENT_REGISTER_VERSION = 2
"""``schema_version`` of the unified register (v1 was the idea-only file)."""

WrittenVerdict = Literal[
    "keep",
    "tune",
    "drop",
    "inconclusive",
    "inert",
    "blocked",
    "aborted",
]
PromotePath = Literal["modelspec", "decision_policy"]


class DataDigest(BaseModel):
    """SHA-256 digest for one staged parquet named in an audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    table: str
    sha256: str = Field(min_length=64, max_length=64)


class PromoteWindow(BaseModel):
    """One primary / confirm / combined window for a promote call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(min_length=1)
    seasons: list[str] = Field(default_factory=list)
    from_gw: int | None = Field(default=None, ge=1)
    to_gw: int | None = Field(default=None, ge=1)
    audit: str | None = None
    git_sha: str | None = None
    git_dirty: bool | None = None
    uv_lock_sha256: str | None = None
    runner_verdict: str | None = None
    control_model_id: str | None = None
    treatment_model_id: str | None = None
    control_spec_sha256: str | None = None
    treatment_spec_sha256: str | None = None
    model_id: str | None = None
    data_sha256: dict[str, str] = Field(default_factory=dict)
    reconstructed_from: str | None = None
    notes: str | None = None
    note: str | None = None

    @field_validator("seasons")
    @classmethod
    def _season_names(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip() for s in value]
        if any(not s for s in cleaned):
            raise ValueError("seasons entries must be non-empty")
        return cleaned

    @field_validator("data_sha256")
    @classmethod
    def _digest_hex(cls, value: dict[str, str]) -> dict[str, str]:
        for table, digest in value.items():
            if not table.strip():
                raise ValueError("data_sha256 keys must be non-empty table names")
            if len(digest) != 64:
                raise ValueError(
                    f"data_sha256[{table!r}] must be a 64-char sha256 hex digest"
                )
        return value

    @model_validator(mode="after")
    def _gw_order(self) -> PromoteWindow:
        if (
            self.from_gw is not None
            and self.to_gw is not None
            and self.from_gw > self.to_gw
        ):
            raise ValueError("from_gw must be <= to_gw")
        return self


class WrittenCall(BaseModel):
    """A human-written promote call on one experiment record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    date: str = Field(min_length=1)
    task: str | None = None
    path: PromotePath
    verdict: WrittenVerdict
    provisional: bool = False
    provisional_reason: str | None = None
    eval_spec: str | None = None
    control: str | None = None
    treatment: str | None = None
    store_doc: str | None = None
    windows: list[PromoteWindow] = Field(default_factory=list[PromoteWindow])
    notes: str | None = None

    @model_validator(mode="after")
    def _provisional_reason(self) -> WrittenCall:
        if self.provisional and not (self.provisional_reason or "").strip():
            raise ValueError("provisional entries require provisional_reason")
        if not self.provisional and self.provisional_reason:
            raise ValueError("provisional_reason requires provisional: true")
        return self


WRITTEN_TO_STATUS: dict[str, IdeaStatus] = {
    "keep": "keep",
    "drop": "revert",
    "tune": "inconclusive",
    "inconclusive": "inconclusive",
    "inert": "inert",
    "blocked": "rejected",
    "aborted": "rejected",
}
"""Closest runner status for a written verdict (used by the v1 → v2 migration)."""


class ExperimentRecord(BaseModel):
    """One experiment: an idea's runner lifecycle, a written call, or both."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    hypothesis: str | None = None
    gap_ids: list[str] = Field(default_factory=list)
    spec: str | None = None
    status: IdeaStatus = "proposed"
    base: str = Field(default="production", min_length=1)
    pipeline_hashes: list[str] = Field(default_factory=list)
    experiment_id: str | None = None
    decided_at: datetime | None = None
    reason: str | None = None
    written: WrittenCall | None = None

    @field_validator("id")
    @classmethod
    def _id_slug(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned or any(ch.isspace() for ch in cleaned):
            raise ValueError("id must be a non-empty slug without whitespace")
        return cleaned

    @model_validator(mode="after")
    def _idea_or_call(self) -> ExperimentRecord:
        if self.spec is None and self.written is None:
            raise ValueError(f"record {self.id!r} needs a spec (idea) or written call")
        if self.spec is not None and not (self.hypothesis or "").strip():
            raise ValueError(f"record {self.id!r}: an idea (spec) needs a hypothesis")
        return self


class ExperimentRegister(BaseModel):
    """The committed experiment register document."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = Field(default=EXPERIMENT_REGISTER_VERSION)
    description: str = ""
    entries: list[ExperimentRecord] = Field(default_factory=list[ExperimentRecord])

    @field_validator("schema_version")
    @classmethod
    def _version(cls, value: int) -> int:
        if value != EXPERIMENT_REGISTER_VERSION:
            raise ValueError(
                f"experiment register schema_version {value} is not "
                f"{EXPERIMENT_REGISTER_VERSION}; migrate with "
                "scripts/migrate_registers.py"
            )
        return value

    @model_validator(mode="after")
    def _unique_ids(self) -> ExperimentRegister:
        seen: set[str] = set()
        for entry in self.entries:
            if entry.id in seen:
                raise ValueError(f"duplicate register id: {entry.id!r}")
            seen.add(entry.id)
        return self


__all__ = [
    "EXPERIMENT_REGISTER_VERSION",
    "WRITTEN_TO_STATUS",
    "DataDigest",
    "ExperimentRecord",
    "ExperimentRegister",
    "PromotePath",
    "PromoteWindow",
    "WrittenCall",
    "WrittenVerdict",
]
