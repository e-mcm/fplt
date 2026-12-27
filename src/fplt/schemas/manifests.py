"""Pydantic manifests for runs, curated builds, official pointers, experiments.

Stage B2 contracts plus Stage C experiment / batch manifests and write-once
events from ``docs/proposals/fplt-data-model.md`` §3.8.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

RunKind = Literal["official", "adhoc", "experiment", "benchmark", "legacy"]
RunMode = Literal["live", "backtest"]
RunType = Literal["predict", "plan", "eval", "component"]
RunStatus = Literal["running", "succeeded", "failed"]
SquadMode = Literal["real", "virtual"]
LineRole = Literal["primary", "candidate", "shadow_predict"]
ExperimentFlavour = Literal["comparison", "ab", "proposal"]
ArmRole = Literal["control", "treatment", "dose", "baseline"]
"""Arm role on an experiment manifest.

``dose`` (an EvalSpec ``dose_arms`` entry) is a stage-2 candidate like
``treatment``. ``baseline`` (an EvalSpec ``baselines`` entry, or the third and
later specs of a comparison) is readout only: never selected at stage 2, never
the keep candidate or challenger. Manifests written before ``dose`` existed
tag every EvalSpec extra arm ``baseline``; they still load, and their extras
are treated as baselines.
"""
READOUT_ONLY_ROLES: frozenset[str] = frozenset({"baseline"})
"""Arm roles that are compared but never selected at stage 2."""
ExperimentEventKind = Literal[
    "submitted",
    "arm_started",
    "arm_succeeded",
    "arm_failed",
    "analysed",
    "aborted",
]
ExperimentStatusName = Literal["planned", "running", "analysed", "failed", "aborted"]


class AsOfDeadline(BaseModel):
    """One deadline a run predicted or planned against."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    season: str = Field(min_length=1)
    gw: int = Field(ge=1, le=38)
    deadline_utc: datetime


class RunManifest(BaseModel):
    """Immutable identity and provenance for one analytic run.

    Written as ``runs/run=<run_id>/manifest.json``. Ops reuse identity is the
    run fingerprint ``fp`` (#346 / #374 / AGENTS.md §7): sha256 of spec_hash,
    prod_tag, target GW, run_type, kind, and content shas of
    ``required_tables(spec)``. ``build_id`` names the curated build the
    PITView was made from; the write-once index ``runs/by_fp/fp=<fp>.json``
    maps ``fp`` → ``run_id``. ``raw_manifest_hash`` / ``staged_digests`` remain
    for migration / debug. Legacy imports may omit ``fp``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str = Field(min_length=1)
    kind: RunKind
    mode: RunMode
    purpose: str = ""
    experiment_id: str | None = None
    arm: str | None = None
    run_type: RunType  # predict | plan | eval | component (#405 / experiments §7)
    spec_hash: str = Field(min_length=1)
    spec_label: str = Field(min_length=1)
    model_id: str = Field(min_length=1)
    config_hashes: dict[str, str] = Field(default_factory=dict)
    line: str | None = None
    plan_horizon: int | None = Field(default=None, ge=1)
    squad_mode: SquadMode | None = None
    prev_run_id: str | None = None
    code_sha: str = Field(min_length=1)
    code_dirty: bool = False
    prod_tag: str | None = None
    fplt_mc_version: str | None = None
    lockfile_hash: str = Field(min_length=1)
    build_id: str | None = None
    fp: str | None = None
    raw_manifest_hash: str | None = None
    staged_digests: dict[str, str] = Field(default_factory=dict)
    as_of: list[AsOfDeadline] = Field(min_length=1)
    horizon: int = Field(ge=1)
    checkpoint: str | None = None
    seeds: dict[str, int] = Field(default_factory=dict)
    host: str = Field(min_length=1)
    started_at: datetime
    finished_at: datetime | None = None
    status: RunStatus
    parent_run_id: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)

    @field_validator("config_hashes", "staged_digests", "tags")
    @classmethod
    def _non_empty_keys(cls, value: dict[str, str]) -> dict[str, str]:
        for key in value:
            if not key.strip():
                raise ValueError("dict keys must be non-empty")
        return value

    @model_validator(mode="after")
    def _status_timestamps(self) -> RunManifest:
        if self.status == "running" and self.finished_at is not None:
            raise ValueError("running manifests must not set finished_at")
        if self.status in ("succeeded", "failed") and self.finished_at is None:
            raise ValueError(f"{self.status} manifests require finished_at")
        if self.run_type == "plan" and self.plan_horizon is None:
            raise ValueError("plan runs require plan_horizon")
        if self.squad_mode == "virtual" and self.run_type == "plan":
            pass  # prev_run_id may be null on the first week of a line
        return self


class BuildTableEntry(BaseModel):
    """One curated table pointer inside a build manifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sha: str = Field(min_length=1)
    rows: int = Field(ge=0)
    schema_hash: str = Field(min_length=1)


class TableCoverage(BaseModel):
    """Rows of one required input table in a curated build (A0 / B1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rows: int = Field(ge=0)
    min_rows: int = Field(ge=1)

    @property
    def ok(self) -> bool:
        """True when the build holds at least ``min_rows`` rows."""
        return self.rows >= self.min_rows


class InputCoverage(BaseModel):
    """Coverage of the tables production decision lines read (A0 / B1).

    ``tables`` has one entry per required table (absent tables have
    ``rows=0``). ``missing`` lists those below ``min_rows``; ``degraded`` is
    true when any is missing. Both are derived from ``tables`` and checked on
    load, so a manifest cannot claim a healthy build with a missing input.
    Build with ``InputCoverage.from_tables``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    tables: dict[str, TableCoverage]
    missing: list[str] = Field(default_factory=list)
    degraded: bool = False

    @classmethod
    def from_tables(cls, tables: dict[str, TableCoverage]) -> InputCoverage:
        """Derive ``missing`` / ``degraded`` from per-table coverage."""
        missing = sorted(name for name, entry in tables.items() if not entry.ok)
        return cls(tables=tables, missing=missing, degraded=bool(missing))

    @model_validator(mode="after")
    def _derived_fields_match(self) -> InputCoverage:
        expected = sorted(n for n, entry in self.tables.items() if not entry.ok)
        if self.missing != expected or self.degraded != bool(expected):
            raise ValueError(
                f"missing/degraded must match tables: expected missing={expected}"
            )
        return self


class InputCoverageStatus(BaseModel):
    """Production input coverage of the latest curated build (A0 / B1).

    Path: ``status/curated/input_coverage.json`` (rewritable, next to the
    latest pointer). It is a sidecar, not a ``BuildManifest`` /
    ``CuratedLatestPointer`` field, because ops on the ``prod`` tag parse
    those with ``extra="forbid"``: a new field written by curate (``main``)
    would break live ops until the next release. It is also curate's
    alert-once state: ntfy fires only when ``coverage.missing`` changes.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    build_id: str = Field(min_length=1)
    checked_at: datetime
    on_missing: Literal["degraded", "fail"]
    coverage: InputCoverage


class BuildManifest(BaseModel):
    """Content-addressed curated build: table digests plus raw provenance.

    Written as ``curated/builds/build=<build_id>.json``. ``build_id`` is
    ``hash(raw manifest, staging_version, schema versions)``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    build_id: str = Field(min_length=1)
    created_at: datetime
    staging_version: int = Field(ge=1)
    code_sha: str = Field(min_length=1)
    raw_manifest_hash: str = Field(min_length=1)
    raw_cutoff: datetime
    tables: dict[str, BuildTableEntry] = Field(min_length=1)
    quarantined_captures: list[str] = Field(default_factory=list)

    @field_validator("tables")
    @classmethod
    def _table_names(
        cls, value: dict[str, BuildTableEntry]
    ) -> dict[str, BuildTableEntry]:
        for name in value:
            if not name.strip():
                raise ValueError("table names must be non-empty")
        return value


class CuratedLatestPointer(BaseModel):
    """Mutable pointer to the latest curated build under ``status/``.

    Path: ``status/curated/latest.json`` (rewritable; ``curated/`` stays
    write-once). ``raw_cutoff`` is the incremental watermark (#345).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    build_id: str = Field(min_length=1)
    created_at: datetime
    raw_cutoff: datetime
    code_sha: str = Field(min_length=1)


class OfficialPointer(BaseModel):
    """Write-once official line pointer for one season/GW/checkpoint/line.

    Path: ``official/season=<s>/gw=<gw>/checkpoint=<cp>/line=<line>.json``.
    Written only after the run's ``_SUCCESS``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    predict_run_id: str = Field(min_length=1)
    plan_run_id: str = Field(min_length=1)
    role: LineRole
    squad_mode: SquadMode
    written_at: datetime


class PlanCheckpointMarker(BaseModel):
    """Write-once done marker for a plan checkpoint (T−24h / T−6h / T−30m).

    Same path as an ``OfficialPointer`` (``…/checkpoint=<cp>/line=<line>.json``)
    but it names no run: ``plan_deadline`` only checks that some plan for the
    deadline exists. ``fplt data pull --official`` resolves the plan it stood
    for from the run catalog (``fplt.store.pull_official``).
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    checkpoint: str = Field(min_length=1)
    line: str = Field(min_length=1)
    kind: Literal["plan_checkpoint"]
    written_at: datetime


class SlateFailedMarker(BaseModel):
    """Write-once record that an official slate failed for one line (F6 / F7).

    Path: ``official/season=<s>/gw=<gw>/checkpoint=<cp>/slate_failed=<line>.json``,
    beside the line's pointer path. Not at the pointer path itself: ``line=*.json``
    marks T−90m done (no retry) and its readers expect run ids. post_gw reads a
    GW with this marker and no pointer as "no decision for that line", not a gap.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["slate_failed"] = "slate_failed"
    season: str = Field(min_length=1)
    gw: int = Field(ge=1)
    checkpoint: str = Field(min_length=1)
    line: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    missing_tables: list[str] = Field(default_factory=list)
    failed_at: datetime


class AppliedRecord(BaseModel):
    """Which official line was actually applied for a gameweek checkpoint.

    Path: ``official/season=<s>/gw=<gw>/checkpoint=<cp>/applied.json``.
    Separate from the per-line official pointers so the record keeps both the
    system's official output and what was acted on.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    line: str = Field(min_length=1)
    plan_run_id: str = Field(min_length=1)
    submitted_at: datetime


class InterventionRecord(BaseModel):
    """Manual veto, edit, or chip override beside an applied record.

    Path: ``official/…/intervention.json`` (or a timestamped sibling). Without
    this, the official record would claim the model made decisions it did not.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    who: str = Field(min_length=1)
    intervened_at: datetime
    what_changed: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    line: str | None = None
    plan_run_id: str | None = None


class SubmittedRecord(BaseModel):
    """What FPL actually held after apply (ops-05 verification).

    Path: ``official/season=<s>/gw=<gw>/checkpoint=<cp>/submitted.json``.
    Separate from ``applied.json`` (intent) so the record keeps both.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    line: str = Field(min_length=1)
    plan_run_id: str = Field(min_length=1)
    submitted_at: datetime
    entry_id: int | None = None


class ExperimentArm(BaseModel):
    """One arm declared on an experiment manifest at submit time."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    arm: str = Field(min_length=1)
    role: ArmRole
    spec_hash: str = Field(min_length=1)
    spec_label: str = Field(min_length=1)
    env: dict[str, str] = Field(default_factory=dict)
    run_id: str | None = None

    @property
    def readout_only(self) -> bool:
        """Whether the arm is compared but never selectable (``baseline``)."""
        return self.role in READOUT_ONLY_ROLES

    @field_validator("env")
    @classmethod
    def _env_keys(cls, value: dict[str, str]) -> dict[str, str]:
        for key in value:
            if not key.strip():
                raise ValueError("env keys must be non-empty")
        return value


CONFIRM_RETEST_ROLE = "confirm_retest"
"""Window role of an EvalSpec ``protocol: confirm`` confirmation window.

The selected arm is re-tested there in place of the standing holdout. Holdout
overlap is then checked per (season, GW) rather than per season. Proposal
``confirm`` windows are selection windows instead.
"""

RETEST_ROLES: tuple[str, ...] = ("holdout", CONFIRM_RETEST_ROLE)
"""Window roles the selected arm is re-tested on (never used for selection)."""


class ExperimentWindow(BaseModel):
    """One primary / confirm / holdout window pinned at experiment submit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    role: str = Field(min_length=1)
    seasons: list[str] = Field(min_length=1)
    from_gw: int = Field(ge=1, le=38)
    to_gw: int = Field(ge=1, le=38)

    @field_validator("seasons")
    @classmethod
    def _seasons_nonempty(cls, value: list[str]) -> list[str]:
        cleaned = [s.strip() for s in value]
        if any(not s for s in cleaned):
            raise ValueError("seasons entries must be non-empty")
        return cleaned

    @model_validator(mode="after")
    def _gw_order(self) -> ExperimentWindow:
        if self.from_gw > self.to_gw:
            raise ValueError("from_gw must be <= to_gw")
        return self


class ExperimentManifest(BaseModel):
    """Immutable experiment identity written at submit under ``experiments/``.

    Gates, metrics, windows and the EvalSpec hash are frozen here so later
    edits to the YAML cannot change a submitted experiment's verdict rule.
    Status is derived from write-once event files, not a mutable field.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(min_length=1)
    flavour: ExperimentFlavour
    question: str = Field(min_length=1)
    batch_id: str | None = None
    eval_spec: str | None = None
    eval_spec_hash: str | None = None
    # ``proposal`` flavour: the ProposalSpec file stem and the SHA-256 of its
    # canonical payload, frozen at submit. The pre-registered DecisionSpec
    # lives under ``gates["decision"]`` (read by ``load_frozen_decision``).
    proposal_spec: str | None = None
    proposal_hash: str | None = None
    arms: list[ExperimentArm] = Field(min_length=1)
    build_id: str | None = None
    windows: list[ExperimentWindow] = Field(min_length=1)
    as_of: list[AsOfDeadline] = Field(default_factory=list[AsOfDeadline])
    horizon: int = Field(ge=1)
    seeds: dict[str, int] = Field(default_factory=dict)
    metrics: list[str] = Field(default_factory=list)
    gates: dict[str, Any] = Field(default_factory=dict)
    # Toolkit §4 screening fidelity: stage 1 may use a reduced n_sims; stage 2
    # always uses production. Both are frozen here when a screening run submits.
    stage1_n_sims: int | None = Field(default=None, ge=1)
    production_n_sims: int | None = Field(default=None, ge=1)
    code_sha: str = Field(min_length=1)
    lockfile_hash: str = Field(min_length=1)
    submitted_by: str = Field(min_length=1)
    host: str = Field(min_length=1)
    submitted_at: datetime

    def readout_only_arms(self) -> frozenset[str]:
        """Return arm names stage 2 must never select (role ``baseline``)."""
        return frozenset(arm.arm for arm in self.arms if arm.readout_only)

    @field_validator("question")
    @classmethod
    def _question_strip(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must be non-blank")
        return cleaned

    @field_validator("seeds")
    @classmethod
    def _seed_keys(cls, value: dict[str, int]) -> dict[str, int]:
        for key in value:
            if not key.strip():
                raise ValueError("seed keys must be non-empty")
        return value

    @model_validator(mode="after")
    def _ab_requires_eval(self) -> ExperimentManifest:
        if self.flavour == "ab" and not (self.eval_spec and self.eval_spec_hash):
            raise ValueError("ab experiments require eval_spec and eval_spec_hash")
        if self.flavour == "proposal":
            if not (self.proposal_spec and self.proposal_hash):
                raise ValueError(
                    "proposal experiments require proposal_spec and proposal_hash"
                )
            if "decision" not in self.gates:
                raise ValueError("proposal experiments require gates['decision']")
        elif self.proposal_spec or self.proposal_hash:
            raise ValueError("proposal_spec / proposal_hash require flavour=proposal")
        names = [arm.arm for arm in self.arms]
        if len(names) != len(set(names)):
            raise ValueError("arm names must be unique")
        return self


class ExperimentEvent(BaseModel):
    """One write-once progress event under ``experiments/exp=…/events/``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event: ExperimentEventKind
    at: datetime
    arm: str | None = None
    run_id: str | None = None
    detail: str | None = None

    @model_validator(mode="after")
    def _arm_events_need_arm(self) -> ExperimentEvent:
        if self.event.startswith("arm_") and not (self.arm and self.arm.strip()):
            raise ValueError(f"{self.event} events require arm")
        return self


class BatchManifest(BaseModel):
    """Immutable batch of experiments submitted together.

    Path: ``batches/batch=<batch_id>/manifest.json``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    batch_id: str = Field(min_length=1)
    label: str = Field(min_length=1)
    experiment_ids: list[str] = Field(min_length=1)
    submitted_at: datetime
    submitted_by: str = Field(min_length=1)
    host: str = Field(min_length=1)

    @field_validator("experiment_ids")
    @classmethod
    def _unique_experiments(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value]
        if any(not item for item in cleaned):
            raise ValueError("experiment_ids must be non-empty")
        if len(cleaned) != len(set(cleaned)):
            raise ValueError("experiment_ids must be unique")
        return cleaned


class ExperimentVerdict(BaseModel):
    """Computed verdict under ``experiments/exp=…/results/verdict.json``.

    Distinct from the human keep/drop decision in ``registry.yaml``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    overall: str = Field(min_length=1)
    gates: list[dict[str, Any]] = Field(default_factory=list[dict[str, Any]])
    computed_at: datetime
    eval_spec_hash: str | None = None
    # Loop #446 (all optional; absent on pre-loop verdicts).
    selected_arm: str | None = None
    holdout_season: str | None = None
    holdout_touches: int | None = None
    stopped_at: str | None = None
    reason: str | None = None
    # ``stage/metric`` stage 1 screened on; absent on older verdicts.
    screen_metric: str | None = None
