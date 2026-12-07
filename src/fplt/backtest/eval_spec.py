"""EvalSpec schema, loader, and shared promote/exp helpers.

``EvalSpec`` YAMLs under ``configs/evals/`` drive ``fplt exp run``. The legacy
``fplt promote-eval`` runner is retired (#463); this module keeps the schema and
the helpers ``exp_run``, coverage, and governance still need.
"""

from __future__ import annotations

import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl
import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

from fplt.backtest.equivalence import (
    EquivalenceSpec,
    diff_lockfiles,
    is_equivalence_kind,
    resolve_git_sha,
)
from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.inert import InertSpec
from fplt.backtest.intervals import HAUL_INTERVAL_METRICS, MetricName
from fplt.backtest.produce_ledger import (
    repo_root,
    resolved_spec_sha256,
)
from fplt.data.store import DataStore
from fplt.models.spec import (
    ModelSpec,
    load_model_specs,
    registered_components,
    registered_kinds,
)
from fplt.models.spec_patch import SpecPatch, materialise_patch
from fplt.optimise.plan import DEFAULT_PLAN_HORIZON
from fplt.optimise.realised import DEFAULT_MAX_MEAN_PPG
from fplt.scoring.rules import Rules
from fplt.utils.process import run_command

logger = logging.getLogger(__name__)

SCREEN_STAGES: tuple[str, ...] = ("components", "prediction")
"""``arm_metrics`` stages a stage-1 screen metric can name."""

EvalKind = Literal[
    "data",
    "feature",
    "config",
    "component",
    "model",
    "environment",
    "refactor",
]
Lever = Literal[
    "data_table",
    "feature_version",
    "hyperparam",
    "component_swap",
    "model_fork",
    "dependency_upgrade",
    "no_behaviour_change",
]
Tier = Literal["S0", "S1", "S2", "S3", "S4"]
CompareModeName = Literal["walk_forward", "fixed"]
Orientation = Literal["opt_in", "opt_out"]
CoverageMetric = Literal[
    "odds_join",
    "odds_history_join",
    "penalties_order_non_null",
    "set_piece_order_non_null",
    "dc_season_eligible",
    "injury_overlay_mapped",
    "predicted_lineups_pit",
    "fpl_api_status_share",
    "forecast_combine_member_join",
]
CoverageRead = Literal["strict_pit", "closing_proxy_labelled", "prematch_scheduled"]
Verdict = Literal["keep", "tune", "drop", "inconclusive", "inert"]
ClaimKind = Literal["forecasts", "squad_points"]
EvalProtocol = Literal["holdout", "confirm"]
Track = Literal["correctness", "improvement"]

# ``fixes:`` names the issue or PR carrying the bug's regression test (G1).
_FIXES_PATTERN = re.compile(
    r"^(#\d+|https://github\.com/[\w.-]+/[\w.-]+/(issues|pull)/\d+)$"
)

# Prose that asserts a season / squad points outcome without ``claim: squad_points``.
_POINTS_CLAIM_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bseason\s+points?\b", re.IGNORECASE), "season points"),
    (re.compile(r"\bsquad\s+points?\b", re.IGNORECASE), "squad points"),
    (re.compile(r"\bmean[\s_-]?ppg\b", re.IGNORECASE), "mean ppg"),
    (re.compile(r"\brealis[ee]d\s+points?\b", re.IGNORECASE), "realised points"),
)

_TIER_TO_GW: dict[Tier, int] = {
    "S0": 1,
    "S1": 10,
    "S2": 20,
    "S3": 10,
    "S4": 38,
}

# Absent key → code default (design §2 / §3).
_BOOL_DEFAULTS: dict[str, bool] = {
    "use_penalties_order": True,
    "use_defensive_contribution": True,
    "use_availability_gate": True,
    "use_injury_overlay": False,
    "predicted_xi": False,
}
_FLOAT_DEFAULTS: dict[str, float] = {
    "market_prior_strength": 0.0,
    "market_cs_strength": 0.0,
    # Mid-season DC covariates (FDB-243); absent → vanilla.
    "rest_coef": 0.0,
    "congestion_coef": 0.0,
    "form_strength": 0.0,
}
_ORIENTATION_PARAMS = frozenset({*_BOOL_DEFAULTS, *_FLOAT_DEFAULTS})

_ODDS_COLS = ("home_odds", "draw_odds", "away_odds")
_RAW_DE_VIG_ARM = "raw_de_vig_1x2"
_SLOT_CLI_FLAGS = {
    "score": "--score-models",
    "minutes": "--minutes-model",
    "involvement": "--involvement-model",
}


class ChangeSpec(BaseModel):
    """What differs between control and treatment (one lever)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lever: Lever
    orientation: Orientation | None = None
    slot: str | None = None
    control_kind: str | None = None
    treatment_kind: str | None = None
    tables: list[str] = Field(default_factory=list)
    features: list[str] = Field(default_factory=list)
    packages: list[str] = Field(default_factory=list)
    control_ref: str | None = None
    treatment_ref: str | None = None
    allow_multi_lever: bool = False
    diff: list[str] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _slot_rules(self) -> ChangeSpec:
        if self.lever == "component_swap" and not self.slot:
            raise ValueError("component_swap requires change.slot")
        if self.lever == "model_fork" and self.slot is not None:
            raise ValueError("model_fork must leave change.slot null")
        if self.lever == "data_table" and not self.tables:
            raise ValueError("data_table requires change.tables")
        if self.lever == "feature_version" and not self.features:
            raise ValueError("feature_version requires change.features")
        if self.lever == "dependency_upgrade":
            if not self.packages:
                raise ValueError("dependency_upgrade requires change.packages")
            if not self.control_ref or not self.treatment_ref:
                raise ValueError(
                    "dependency_upgrade requires change.control_ref and "
                    "change.treatment_ref (lock_ref per arm)"
                )
            if self.orientation is not None:
                raise ValueError("dependency_upgrade must leave orientation null")
        if self.lever == "no_behaviour_change":
            if not self.control_ref or not self.treatment_ref:
                raise ValueError(
                    "no_behaviour_change requires change.control_ref and "
                    "change.treatment_ref"
                )
            if self.orientation is not None:
                raise ValueError("no_behaviour_change must leave orientation null")
            if self.packages:
                raise ValueError("no_behaviour_change must leave packages empty")
        return self


class WindowSpec(BaseModel):
    """Shared walk-forward window for both arms."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    seasons: list[str] = Field(default_factory=lambda: ["2024-25"])
    from_gw: int = Field(default=1, ge=1, le=38)
    to_gw: int = Field(default=20, ge=1, le=38)
    seasons_back: int = Field(default=4, ge=1)
    fit_gw: int | None = Field(default=None, ge=1, le=38)
    modes: list[CompareModeName] = Field(default_factory=lambda: ["walk_forward"])
    note: str = Field(
        default="",
        description=(
            "Pre-registered window caveat (e.g. GW1–10 is thin/S1 smoke, "
            "never a keep/confirmation window)."
        ),
    )

    @model_validator(mode="after")
    def _gw_order(self) -> WindowSpec:
        if self.from_gw > self.to_gw:
            raise ValueError("window.from_gw must be <= window.to_gw")
        if not self.seasons:
            raise ValueError("window.seasons must be non-empty")
        if not self.modes:
            raise ValueError("window.modes must be non-empty")
        return self


class ConfirmWindowSpec(BaseModel):
    """Confirmation window of an EvalSpec run under ``protocol: confirm``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    season: str = Field(min_length=1)
    from_gw: int = Field(ge=1, le=38)
    to_gw: int = Field(ge=1, le=38)

    @model_validator(mode="after")
    def _gw_order(self) -> ConfirmWindowSpec:
        if self.from_gw > self.to_gw:
            raise ValueError("confirm_window.from_gw must be <= confirm_window.to_gw")
        return self


class SuitesSpec(BaseModel):
    """Which metric suites to run."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prediction: bool = True
    components: bool = False
    decisions: bool = False
    steps: int = Field(default=1, ge=1)
    decisions_horizon: int = Field(default=DEFAULT_PLAN_HORIZON, ge=1)
    max_mean_ppg: float = Field(default=DEFAULT_MAX_MEAN_PPG, ge=0)


class KeepIfSpec(BaseModel):
    """Optional metric-name hints for the recommendation phase."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prediction_any: list[str] = Field(default_factory=list)
    components_any: list[str] = Field(default_factory=list)


class DropIfSpec(BaseModel):
    """Hard gate flags."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    coverage_below_min: bool = True
    mean_ppg_gate_fail: bool = True


class CoverageSpec(BaseModel):
    """Named coverage formula (numerator is not free text)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: CoverageMetric | None = None
    read: CoverageRead | None = None


class GatesSpec(BaseModel):
    """Coverage and keep/drop hints."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    min_coverage: float | None = Field(default=None, ge=0.0, le=1.0)
    allow_low_coverage: bool = False
    coverage: CoverageSpec = Field(default_factory=CoverageSpec)
    keep_if: KeepIfSpec = Field(default_factory=KeepIfSpec)
    drop_if: DropIfSpec = Field(default_factory=DropIfSpec)
    inert: InertSpec | None = Field(
        default=None,
        description=(
            "Override the inert-lever abort (tolerances, pre-check GWs, or "
            "enabled: false). Unset uses configs/loop.yaml."
        ),
    )

    @model_serializer(mode="wrap")
    def _omit_unset_inert(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        """Drop ``inert: null`` so specs without it keep their frozen hashes."""
        data = cast(dict[str, Any], handler(self))
        if self.inert is None:
            data.pop("inert", None)
        return data


def parse_screen_metric(raw: str) -> tuple[str, str]:
    """Split a ``stage/metric`` stage-1 screen metric (e.g. ``prediction/log_goal``).

    Args:
        raw: ``<stage>/<metric>`` with ``stage`` in ``SCREEN_STAGES``.

    Returns:
        ``(stage, metric)``.

    Raises:
        ValueError: Not ``stage/metric``, unknown stage, or empty metric.
    """
    stage, sep, metric = raw.strip().partition("/")
    if not sep or not metric.strip() or "/" in metric:
        raise ValueError(f"screen_metric must be '<stage>/<metric>', got {raw!r}")
    if stage not in SCREEN_STAGES:
        raise ValueError(
            f"screen_metric stage must be one of {SCREEN_STAGES}, got {stage!r}"
        )
    return stage, metric.strip()


class ReportSpec(BaseModel):
    """Human-facing report metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str = ""
    store_doc: str | None = None


LEGACY_ARMS_MESSAGE = (
    "EvalSpec 'arms:' was split: list stage-2 candidates (e.g. doses) under "
    "'dose_arms:' and comparison-only readout arms under 'baselines:' (never "
    "selectable at stage 2). Move each entry to one of them."
)


class EvalSpec(BaseModel):
    """One control-vs-treatment promote evaluation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    kind: EvalKind
    question: str
    description: str = ""
    claim: ClaimKind = Field(
        default="forecasts",
        description=(
            "What the EvalSpec is allowed to assert. ``forecasts`` is the "
            "default (prediction / component suites). ``squad_points`` means "
            "any season-points or squad-points claim and requires "
            "``suites.decisions: true`` (S3+)."
        ),
    )
    change: ChangeSpec
    control: str
    treatment: str = Field(
        description=(
            "Treatment ModelSpec name. In YAML it may instead be a patched arm "
            "``{base: <spec name>, patch: {...}}`` (B3c): no ModelSpec file or "
            "lock entry; the loader replaces it with the deterministic patched "
            "name and records the patch under ``patched_arms``."
        ),
    )
    dose_arms: list[str] = Field(
        default_factory=list,
        description=(
            "Optional extra candidate ModelSpec names (e.g. doses of one "
            "knob). They share the compare window, and ``fplt exp run`` "
            "stage 2 may select one of them in place of ``treatment`` "
            "(manifest role ``dose``). Entries may be patched arms like "
            "``treatment``. Left out of the dump when empty."
        ),
    )
    baselines: list[str] = Field(
        default_factory=list,
        description=(
            "Optional comparison-only ModelSpec names. They share the compare "
            "window and appear in readouts (SPA/MCS, the stage-1 screen, the "
            "report) but are never selectable at stage 2, never the keep "
            "candidate and never minted or installed as challenger (manifest "
            "role ``baseline``). Left out of the dump when empty; with both "
            "lists empty the dump keeps the legacy ``arms: []`` so the "
            "eval_spec_hash of such specs does not change."
        ),
    )
    patched_arms: dict[str, SpecPatch] = Field(
        default_factory=dict[str, SpecPatch],
        description=(
            "Patched arm name → ``{base, patch}``. Filled by the loader from "
            "inline ``treatment`` / ``dose_arms`` / ``baselines`` patches; "
            "materialised in memory "
            "by ``eval_spec_models``. Minted to a ModelSpec file only on "
            "promotion (``fplt spec mint``)."
        ),
    )
    window: WindowSpec = Field(default_factory=WindowSpec)
    suites: SuitesSpec = Field(default_factory=SuitesSpec)
    gates: GatesSpec = Field(default_factory=GatesSpec)
    report: ReportSpec = Field(default_factory=ReportSpec)
    equivalence: EquivalenceSpec = Field(default_factory=EquivalenceSpec)
    gate: EvalGateSpec | None = Field(
        default=None,
        description=(
            "Optional pre-registered numeric gate (FDB-73): primary metric, "
            "min_effect, alpha and guardrails. promote-eval then decides keep / "
            "drop / inconclusive itself. Unset: the auto-verdict stays "
            "inconclusive and the call is written by hand. Left out of the "
            "dump when unset, so existing eval_spec_hash values do not change."
        ),
    )
    protocol: EvalProtocol | None = Field(
        default=None,
        description=(
            "``fplt exp run`` re-test protocol. Unset or ``holdout``: the "
            "selected arm is re-tested on the standing holdout. ``confirm``: "
            "it is re-tested on ``confirm_window`` instead (eval-protocol §1.1 "
            "development / confirmation split), and the holdout-overlap rule "
            "becomes per (season, GW) disjointness. Left out of the dump when "
            "unset."
        ),
    )
    confirm_window: ConfirmWindowSpec | None = Field(
        default=None,
        description=(
            "Confirmation window for ``protocol: confirm``; must share no "
            "(season, GW) with ``window``. Left out of the dump when unset."
        ),
    )
    track: Track = Field(
        default="improvement",
        description=(
            "Promotion track (G1, eval-protocol §2.8). ``improvement`` keeps "
            "the superiority gate; ``correctness`` (a bug fix) decides on "
            "non-inferiority against ``loop.non_inferiority_margin`` and needs "
            "``fixes`` and a ``gate:`` block. Left out of the dump when "
            "``improvement``, so existing eval_spec_hash values do not change."
        ),
    )
    fixes: str | None = Field(
        default=None,
        description=(
            "Correctness track only: the issue or PR (``#N`` or its GitHub "
            "URL) whose regression test shows the bug. Left out of the dump "
            "when unset."
        ),
    )
    screen_metric: str | None = Field(
        default=None,
        description=(
            "``fplt exp run`` stage-1 screen metric as ``<stage>/<metric>`` "
            "(stage ``components`` or ``prediction``), e.g. "
            "``prediction/log_goal``. Unset: the default follows the slot(s) "
            "the treatment changes. Left out of the dump when unset, so "
            "existing eval_spec_hash values do not change."
        ),
    )

    @field_validator("screen_metric")
    @classmethod
    def _screen_metric_shape(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stage, metric = parse_screen_metric(value)
        return f"{stage}/{metric}"

    @model_serializer(mode="wrap")
    def _omit_unset_optional_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        data = handler(self)
        for key in ("gate", "screen_metric", "protocol", "confirm_window", "fixes"):
            if getattr(self, key) is None:
                data.pop(key, None)
        if self.track == "improvement":
            data.pop("track", None)
        for key in ("dose_arms", "baselines"):
            if not getattr(self, key):
                data.pop(key, None)
        if not self.extra_arms:
            # The pre-split dump carried ``arms: []``; keeping it holds the
            # eval_spec_hash of every spec without extra arms.
            data["arms"] = []
        return data

    @property
    def extra_arms(self) -> list[str]:
        """Dose arms then baselines: every arm beyond control and treatment."""
        return [*self.dose_arms, *self.baselines]

    @model_validator(mode="after")
    def _confirm_protocol(self) -> EvalSpec:
        confirm = self.confirm_window
        if self.protocol != "confirm":
            if confirm is not None:
                raise ValueError("confirm_window needs protocol: confirm")
            return self
        if confirm is None:
            raise ValueError("protocol: confirm needs a confirm_window")
        window = self.window
        dev = range(window.from_gw, window.to_gw + 1)
        if confirm.season in window.seasons and any(
            gw in dev for gw in range(confirm.from_gw, confirm.to_gw + 1)
        ):
            raise ValueError(
                f"confirm_window {confirm.season} GW{confirm.from_gw}-"
                f"{confirm.to_gw} overlaps the development window"
            )
        return self

    @model_validator(mode="after")
    def _gate_needs_prediction(self) -> EvalSpec:
        if self.gate is None:
            return self
        if is_equivalence_kind(self.kind):
            raise ValueError(
                f"kind {self.kind!r} decides by equivalence; remove the gate block"
            )
        if not self.suites.prediction:
            raise ValueError("gate (suite prediction) needs suites.prediction: true")
        return self

    @model_validator(mode="after")
    def _track_fields(self) -> EvalSpec:
        if self.track == "improvement":
            if self.fixes is not None:
                raise ValueError("fixes is only for track: correctness")
            return self
        if self.fixes is None:
            raise ValueError(
                "track: correctness needs fixes: <issue or PR> (the regression test)"
            )
        if not _FIXES_PATTERN.match(self.fixes):
            raise ValueError(
                f"fixes {self.fixes!r} must be '#<number>' or a GitHub issue / "
                "pull request URL"
            )
        if self.gate is None:
            raise ValueError(
                "track: correctness needs a gate: block (metric and guardrails "
                "to test for non-inferiority)"
            )
        if self.gate.min_effect > 0:
            raise ValueError(
                "track: correctness decides on non-inferiority; remove "
                "gate.min_effect (superiority is the improvement track)"
            )
        return self

    @model_validator(mode="before")
    @classmethod
    def _inline_patched_arms(cls, data: Any) -> Any:
        """Replace inline ``{base, patch}`` arms by their deterministic names."""
        if not isinstance(data, dict):
            return data
        raw = dict(cast(dict[str, Any], data))
        if "arms" in raw:
            if raw["arms"] not in ([], None):
                raise ValueError(LEGACY_ARMS_MESSAGE)
            del raw["arms"]  # empty legacy key: the dump of a spec with no extras
        patched_obj: object = raw.get("patched_arms") or {}
        if not isinstance(patched_obj, dict):
            return raw  # field validation reports the bad type
        patched: dict[str, Any] = dict(cast(dict[str, Any], patched_obj))

        def _name(ref: Any) -> Any:
            if not isinstance(ref, dict):
                return ref
            arm = SpecPatch.model_validate(ref)
            patched[arm.name] = arm.model_dump(mode="json")
            return arm.name

        if "treatment" in raw:
            raw["treatment"] = _name(raw["treatment"])
        for key in ("dose_arms", "baselines"):
            arms_obj: object = raw.get(key)
            if isinstance(arms_obj, list):
                raw[key] = [_name(ref) for ref in cast(list[Any], arms_obj)]
        if patched:
            raw["patched_arms"] = patched
        return raw

    @field_validator("question")
    @classmethod
    def _question_nonblank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question must be non-blank")
        return cleaned

    @model_validator(mode="after")
    def _patched_arms_consistent(self) -> EvalSpec:
        """Patched names must match their patch and be used by an arm."""
        used = {self.treatment, *self.extra_arms}
        for name, arm in self.patched_arms.items():
            if name != arm.name:
                raise ValueError(
                    f"patched_arms key {name!r} does not match its patch "
                    f"(expected {arm.name!r})"
                )
            if name not in used:
                raise ValueError(f"patched arm {name!r} is not treatment or an arm")
        if self.control in self.patched_arms:
            raise ValueError("control must be a registered ModelSpec, not a patch")
        return self

    @model_validator(mode="after")
    def _kind_lever_align(self) -> EvalSpec:
        expected: dict[EvalKind, set[Lever]] = {
            "data": {"data_table"},
            "feature": {"feature_version"},
            "config": {"hyperparam"},
            "component": {"component_swap"},
            "model": {"model_fork"},
            "environment": {"dependency_upgrade"},
            "refactor": {"no_behaviour_change"},
        }
        allowed = expected[self.kind]
        if self.change.lever not in allowed:
            raise ValueError(
                f"kind {self.kind!r} expects change.lever in {sorted(allowed)}, "
                f"got {self.change.lever!r}"
            )
        if is_equivalence_kind(self.kind):
            if self.control != self.treatment:
                raise ValueError(
                    "equivalence kinds require control == treatment ModelSpec name"
                )
            if self.extra_arms:
                raise ValueError(
                    "equivalence kinds must leave dose_arms and baselines empty"
                )
            if self.claim == "squad_points":
                raise ValueError(
                    "claim=squad_points is incompatible with equivalence kinds "
                    "(environment/refactor force the decisions suite off)"
                )
        elif self.control == self.treatment:
            raise ValueError("control and treatment must differ")
        for key in ("dose_arms", "baselines"):
            for arm in getattr(self, key):
                if arm in {self.control, self.treatment}:
                    raise ValueError(
                        f"{key} entry {arm!r} duplicates control or treatment; "
                        f"omit it from {key}"
                    )
        failures = decisions_claim_failures(self)
        if failures:
            raise ValueError("; ".join(failures))
        for key in ("dose_arms", "baselines"):
            values = getattr(self, key)
            if len(set(values)) != len(values):
                raise ValueError(f"{key} must be unique")
        both = sorted(set(self.dose_arms) & set(self.baselines))
        if both:
            raise ValueError(
                f"{both} listed in both dose_arms and baselines; an arm is "
                "either a stage-2 candidate or a comparison-only baseline"
            )
        return self


def detect_points_claim_phrase(text: str) -> str | None:
    """Return the first season/squad-points phrase found in ``text``, if any.

    Args:
        text: Free-text EvalSpec prose (question, description, notes, title).

    Returns:
        A short label such as ``"season points"``, or ``None``.
    """
    for pattern, label in _POINTS_CLAIM_PATTERNS:
        if pattern.search(text):
            return label
    return None


def decisions_claim_failures(
    spec: EvalSpec, *, decisions_enabled: bool | None = None
) -> list[str]:
    """Return structural failures for the decisions / points-claim gate.

    ``claim: squad_points`` (any season-points or squad-points assertion) requires
    ``suites.decisions: true``. Forecast claims may leave decisions off. Prose that
    names season/squad points while ``claim`` stays ``forecasts`` also fails so
    authors cannot smuggle a points keep past a prediction-only suite.

    Args:
        spec: Loaded EvalSpec.
        decisions_enabled: Effective decisions flag after tier / ``--skip-decisions``
            / equivalence clamps. Defaults to ``spec.suites.decisions``.

    Returns:
        Human-readable failure strings (empty when the gate passes).
    """
    enabled = spec.suites.decisions if decisions_enabled is None else decisions_enabled
    failures: list[str] = []
    if spec.claim == "squad_points" and not enabled:
        failures.append(
            "claim=squad_points requires suites.decisions: true "
            "(season/squad points cannot be asserted from prediction-only suites; "
            "use tier S3+ and do not pass --skip-decisions)"
        )
    if spec.claim == "forecasts" and not enabled:
        blob = " ".join(
            [
                spec.question,
                spec.description,
                spec.change.notes,
                spec.report.title,
            ]
        )
        hit = detect_points_claim_phrase(blob)
        if hit is not None:
            failures.append(
                f"prose claims {hit!r} but claim is forecasts and "
                "suites.decisions is false; set claim: squad_points and "
                "suites.decisions: true, or reword to a forecast metric"
            )
    return failures


def eval_spec_models(
    spec: EvalSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
    models_dir: Path | None = None,
) -> dict[str, ModelSpec]:
    """Return registered ModelSpecs plus the EvalSpec's patched arms (B3c).

    Patched arms are materialised in memory under their deterministic names,
    so name lookups (submit, stage 1, stage 2, preflight) treat them like
    registered specs without a YAML file or lock entry.

    Args:
        spec: EvalSpec whose ``patched_arms`` to add.
        specs: Pre-loaded registry; defaults to ``load_model_specs(models_dir)``.
        models_dir: Registry folder override.

    Returns:
        A new mapping: the registry plus every materialised patched arm.

    Raises:
        SpecPatchError: A patched arm cannot be materialised.
    """
    loaded = dict(specs if specs is not None else load_model_specs(models_dir))
    for name, arm in spec.patched_arms.items():
        loaded[name] = materialise_patch(arm, loaded)
    return loaded


def compare_arm_names(spec: EvalSpec) -> list[str]:
    """Return ModelSpec names passed to ``compare`` / ``decisions``.

    Control and treatment first, then any ``dose_arms``, then ``baselines``
    (feature-eval §9).
    """
    names = [spec.control, spec.treatment, *spec.extra_arms]
    # Preserve order while dropping accidental duplicates.
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


class PromoteEvalPlan(BaseModel):
    """Resolved dry-run plan for one EvalSpec."""

    model_config = ConfigDict(frozen=True)

    eval_name: str
    kind: EvalKind
    lever: Lever
    control: str
    treatment: str
    dose_arms: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    seasons: list[str]
    from_gw: int
    to_gw: int
    seasons_back: int
    modes: list[CompareModeName]
    suites: SuitesSpec
    commands: list[str]
    diff: list[str]
    notes: str
    window_note: str = ""
    warnings: list[str] = Field(default_factory=list)
    dry_run: bool = True

    @property
    def extra_arms(self) -> list[str]:
        """Dose arms then baselines (every compared arm beyond the pair)."""
        return [*self.dose_arms, *self.baselines]


@dataclass
class CoverageResult:
    """One named coverage measurement."""

    metric: str
    numerator: int
    denominator: int
    rate: float
    min_coverage: float | None
    passed: bool
    extras: dict[str, Any] = field(default_factory=dict[str, Any])


def default_evals_dir() -> Path:
    """Return ``configs/evals`` at the repo root."""
    return Path(__file__).resolve().parents[3] / "configs" / "evals"


def load_eval_spec(name: str, directory: Path | None = None) -> EvalSpec:
    """Load one EvalSpec YAML by ``name``.

    Args:
        name: Stem of ``configs/evals/<name>.yaml`` (or a path stem).
        directory: Override evals folder (tests).

    Returns:
        Validated ``EvalSpec``.

    Raises:
        FileNotFoundError: No matching YAML.
        ValueError: YAML is empty, not a mapping, or fails validation.
    """
    folder = directory if directory is not None else default_evals_dir()
    path = folder / f"{name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path.name} must contain a mapping")
    spec = EvalSpec.model_validate(raw)
    if spec.name != name:
        raise ValueError(
            f"EvalSpec name {spec.name!r} does not match file stem {name!r}"
        )
    return spec


def git_is_dirty(*, cwd: Path | None = None) -> bool:
    """Return whether the working tree has uncommitted changes."""
    try:
        completed = run_command(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            cwd=cwd or repo_root(),
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(completed.stdout.strip())


def effective_param(spec: ModelSpec, slot: str | None, key: str) -> Any:
    """Return a component (or top-level) param with code defaults applied.

    Args:
        spec: Loaded ModelSpec.
        slot: Component slot, or ``None`` for top-level ``params``.
        key: Parameter name.

    Returns:
        The effective value (YAML value or code default).
    """
    params = (
        dict(spec.params)
        if slot is None
        else dict(spec.components[slot].params)
        if slot in spec.components
        else {}
    )
    if key in params:
        return params[key]
    if key in _BOOL_DEFAULTS:
        return _BOOL_DEFAULTS[key]
    if key in _FLOAT_DEFAULTS:
        return _FLOAT_DEFAULTS[key]
    return None


def is_effectively_on(key: str, value: Any) -> bool:
    """Whether an orientation param is in the on state."""
    if key in _BOOL_DEFAULTS:
        return bool(value)
    if key in _FLOAT_DEFAULTS:
        return float(value) > 0.0
    return bool(value)


def format_structural_failures(failures: list[str]) -> str:
    """Render structural failures as a block appended to a plan (``""`` if none)."""
    if not failures:
        return ""
    lines = ["", "  structural preflight FAILED (fix the EvalSpec before running):"]
    lines.extend(f"    - {item}" for item in failures)
    return "\n".join(lines)


def format_structural_warnings(warnings: list[str]) -> str:
    """Render structural warnings as a block appended to a plan (``""`` if none)."""
    if not warnings:
        return ""
    lines = ["", "  structural preflight warnings:"]
    lines.extend(f"    - {item}" for item in warnings)
    return "\n".join(lines)


def _ensure_model_registry() -> None:
    # Side-effect imports so registered_kinds / components resolve.
    import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.involvement.shares  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.involvement.xg  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.minutes.empirical  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.minutes.empirical_v2  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.other.player  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.other.priors  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.score.dixon_coles  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.score.odds_1x2  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.components.score.odds_poisson  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.direct  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.ensemble  # noqa: F401  # pyright: ignore[reportUnusedImport]
    import fplt.models.external.openfpl  # noqa: F401  # pyright: ignore[reportUnusedImport]


def _check_registered(control: ModelSpec, treatment: ModelSpec) -> list[str]:
    failures: list[str] = []
    kinds = set(registered_kinds())
    comps = set(registered_components())
    for arm in (control, treatment):
        if arm.kind not in kinds:
            failures.append(f"kind {arm.kind!r} not in registered_kinds()")
        for slot, child in arm.components.items():
            if child.kind not in comps and child.kind not in kinds:
                failures.append(
                    f"component {slot}.{child.kind!r} not registered (arm={arm.name})"
                )
    return failures


def _check_kinds(spec: EvalSpec, control: ModelSpec, treatment: ModelSpec) -> list[str]:
    failures: list[str] = []
    slot = spec.change.slot
    if spec.change.control_kind is not None:
        got = (
            control.kind
            if slot is None or spec.change.lever == "model_fork"
            else control.components.get(
                slot, ModelSpec(name="missing", kind="missing")
            ).kind
        )
        if slot is not None and slot not in control.components:
            failures.append(f"control missing components.{slot}")
        elif got != spec.change.control_kind:
            failures.append(
                f"control_kind {spec.change.control_kind!r} != loaded {got!r}"
            )
    if spec.change.treatment_kind is not None:
        got = (
            treatment.kind
            if slot is None or spec.change.lever == "model_fork"
            else treatment.components.get(
                slot, ModelSpec(name="missing", kind="missing")
            ).kind
        )
        if slot is not None and slot not in treatment.components:
            failures.append(f"treatment missing components.{slot}")
        elif got != spec.change.treatment_kind:
            failures.append(
                f"treatment_kind {spec.change.treatment_kind!r} != loaded {got!r}"
            )
    return failures


def _check_equivalence_preflight(
    spec: EvalSpec, control: ModelSpec, treatment: ModelSpec
) -> tuple[list[str], list[str], dict[str, str]]:
    """Preflight checks unique to ``environment`` / ``refactor`` (§8)."""
    failures: list[str] = []
    warnings: list[str] = []
    meta: dict[str, str] = {}
    root = repo_root()
    control_ref = spec.change.control_ref
    treatment_ref = spec.change.treatment_ref
    if not control_ref or not treatment_ref:
        failures.append(
            "equivalence kinds require change.control_ref and treatment_ref"
        )
        return failures, warnings, meta
    if control_ref == treatment_ref:
        failures.append(
            f"control_ref and treatment_ref are identical ({control_ref!r})"
        )

    try:
        control_sha = resolve_git_sha(control_ref, cwd=root)
        treatment_sha = resolve_git_sha(treatment_ref, cwd=root)
    except (OSError, subprocess.CalledProcessError) as exc:
        failures.append(f"could not resolve git refs: {exc}")
        return failures, warnings, meta
    meta["control_ref_sha"] = control_sha
    meta["treatment_ref_sha"] = treatment_sha

    control_hash = resolved_spec_sha256(control)
    treatment_hash = resolved_spec_sha256(treatment)
    specs_differ = control_hash != treatment_hash

    # Materialise lockfiles at each ref via git show (no worktree yet).
    control_lock_text = _git_show_file(control_ref, "uv.lock", cwd=root)
    treatment_lock_text = _git_show_file(treatment_ref, "uv.lock", cwd=root)
    if control_lock_text is None or treatment_lock_text is None:
        failures.append("uv.lock missing on control_ref or treatment_ref")
        return failures, warnings, meta
    pyproject = root / "pyproject.toml"
    with tempfile.TemporaryDirectory(prefix="fplt-equiv-lock-") as tmp_name:
        tmp = Path(tmp_name)
        control_lock_path = tmp / "control.uv.lock"
        treatment_lock_path = tmp / "treatment.uv.lock"
        control_lock_path.write_text(control_lock_text, encoding="utf-8")
        treatment_lock_path.write_text(treatment_lock_text, encoding="utf-8")
        lock_diff = diff_lockfiles(
            control_lock_path,
            treatment_lock_path,
            pyproject=pyproject,
            declared_packages=list(spec.change.packages),
        )
    meta["control_lock_sha256"] = lock_diff.control_sha256
    meta["treatment_lock_sha256"] = lock_diff.treatment_sha256

    if specs_differ and not lock_diff.identical and not spec.change.allow_multi_lever:
        failures.append(
            "spec and environment both differ (two levers); set allow_multi_lever "
            "only for scaffolds"
        )

    if spec.kind == "environment":
        if specs_differ:
            failures.append(
                "kind: environment and the resolved spec hashes differ "
                "(not an environment lever)"
            )
        if lock_diff.identical:
            failures.append(
                "kind: environment and the lockfiles are identical (no contrast)"
            )
        if lock_diff.missing_packages:
            failures.append(
                "kind: environment and a changed direct dependency is missing "
                f"from change.packages: {list(lock_diff.missing_packages)}"
            )
        if lock_diff.transitive_changed:
            warnings.append(
                "transitive dependency changes on environment lever: "
                + "; ".join(lock_diff.transitive_changed[:8])
            )
    elif spec.kind == "refactor":
        if specs_differ:
            failures.append(
                "kind: refactor and the resolved specs differ (not a refactor)"
            )
        if not lock_diff.identical:
            failures.append("kind: refactor and the lockfile differs (not a refactor)")

    return failures, warnings, meta


def _git_show_file(ref: str, path: str, *, cwd: Path) -> str | None:
    try:
        completed = run_command(
            ["git", "show", f"{ref}:{path}"],
            check=True,
            capture_output=True,
            text=True,
            cwd=cwd,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return completed.stdout


def _check_one_lever(
    spec: EvalSpec, control: ModelSpec, treatment: ModelSpec
) -> list[str]:
    if is_equivalence_kind(spec.kind):
        return []
    if spec.change.allow_multi_lever or spec.change.lever == "model_fork":
        return []
    diffs = _component_param_diffs(control, treatment)
    slot = spec.change.slot
    failures: list[str] = []
    if spec.change.lever == "component_swap":
        other = [path for path in diffs if not path.startswith(f"components.{slot}.")]
        if other:
            failures.append(f"multi-lever: diffs outside slot {slot!r}: {other[:5]}")
        return failures
    if spec.change.lever in {"hyperparam", "data_table", "feature_version"}:
        if slot is None:
            # Top-level / multi-slot scaffold without allow_multi_lever.
            if len(diffs) > 1:
                failures.append(f"multi-lever: multiple diffs {diffs[:5]}")
            return failures
        outside = [path for path in diffs if not path.startswith(f"components.{slot}.")]
        if outside:
            failures.append(f"multi-lever: diffs outside slot {slot!r}: {outside[:5]}")
        param_keys = sorted(
            {
                path.split(".params.", 1)[1]
                for path in diffs
                if f"components.{slot}.params." in path
            }
        )
        # Allow component .name to differ alongside one param family.
        if len(param_keys) > 1:
            failures.append(
                f"config diff touches more than one param family: {param_keys}"
            )
        kind_paths = [path for path in diffs if path == f"components.{slot}.kind"]
        if kind_paths and spec.change.lever == "hyperparam":
            failures.append(
                f"hyperparam lever changed components.{slot}.kind (use component_swap)"
            )
    return failures


def _component_param_diffs(control: ModelSpec, treatment: ModelSpec) -> list[str]:
    """Diff paths excluding top-level and nested ``name`` fields."""
    left = control.model_dump(mode="json")
    right = treatment.model_dump(mode="json")
    left.pop("name", None)
    right.pop("name", None)
    return _dict_diff_paths(left, right)


def _dict_diff_paths(left: Any, right: Any, prefix: str = "") -> list[str]:
    if type(left) is not type(right):
        return [prefix or "<root>"]
    if isinstance(left, dict) and isinstance(right, dict):
        left_map = cast(dict[str, Any], left)
        right_map = cast(dict[str, Any], right)
        keys = sorted(set(left_map) | set(right_map))
        paths: list[str] = []
        for key in keys:
            if key == "name":
                continue
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in left_map or key not in right_map:
                paths.append(path)
            else:
                paths.extend(_dict_diff_paths(left_map[key], right_map[key], path))
        return paths
    if isinstance(left, list):
        if left != right:
            return [prefix or "<root>"]
        return []
    if left != right:
        return [prefix or "<root>"]
    return []


def _check_orientation(
    spec: EvalSpec, control: ModelSpec, treatment: ModelSpec
) -> tuple[list[str], dict[str, Any]]:
    effective: dict[str, Any] = {}
    orientation = spec.change.orientation
    slot = spec.change.slot
    keys = _orientation_keys(control, treatment, slot)
    for key in keys:
        c_val = effective_param(control, slot, key)
        t_val = effective_param(treatment, slot, key)
        effective[f"control.{key}"] = c_val
        effective[f"treatment.{key}"] = t_val
    # market_prior_source is audit-only when present
    for role, arm in (("control", control), ("treatment", treatment)):
        if slot and slot in arm.components:
            src = arm.components[slot].params.get("market_prior_source")
            if src is not None:
                effective[f"{role}.market_prior_source"] = src
        src = arm.params.get("market_prior_source")
        if src is not None:
            effective[f"{role}.market_prior_source"] = src

    if orientation is None or not keys:
        return [], effective
    failures: list[str] = []
    for key in keys:
        c_on = is_effectively_on(key, effective[f"control.{key}"])
        t_on = is_effectively_on(key, effective[f"treatment.{key}"])
        if c_on == t_on:
            failures.append(
                f"no contrast on {key}: both arms effective {'on' if c_on else 'off'}"
            )
        elif c_on and not t_on:
            failures.append(
                f"arms inverted on {key}: control on, treatment off "
                f"(orientation={orientation})"
            )
        # Both orientations require control off / treatment on.
    return failures, effective


def _orientation_keys(
    control: ModelSpec, treatment: ModelSpec, slot: str | None
) -> list[str]:
    """Return orientation params whose effective values differ between arms.

    Shared production knobs that resolve to the same effective value on both
    arms (e.g. ``market_cs_strength=0.5`` after FDB-267 on production and on a
    score fork that deep-merges parent params) are not the lever under test and
    must not fail preflight with ``no contrast``.
    """
    found: list[str] = []
    for key in sorted(_ORIENTATION_PARAMS):
        c_val = effective_param(control, slot, key)
        t_val = effective_param(treatment, slot, key)
        if c_val != t_val:
            found.append(key)
    return found


def _check_tables(spec: EvalSpec, store: DataStore) -> list[str]:
    failures: list[str] = []
    from fplt.schemas.staged import STAGED_SCHEMAS

    for name in spec.change.tables:
        if name not in STAGED_SCHEMAS:
            failures.append(f"table {name!r} is not a staged schema")
            continue
        path = store.path(name)
        if not path.is_file():
            failures.append(f"table {name!r} missing under staged storage")
            continue
        frame = store.read(name)
        if "available_at" not in frame.columns:
            failures.append(f"table {name!r} has no available_at column")
        elif frame.is_empty():
            # Empty is a warn-level concern for optional tables; still fail when
            # the consumer listed it as required for the lever.
            failures.append(f"table {name!r} is empty")
    return failures


def measure_eval_coverage(
    spec: EvalSpec,
    *,
    data_dir: Path,
    treatment: ModelSpec,
    models_dir: Path | None = None,
) -> CoverageResult | None:
    """Measure ``gates.coverage`` on ``spec.window`` (``None`` without a metric).

    The same formula preflight uses, without the git / lever / leak checks, so
    ``fplt exp run`` can apply the inert-lever coverage rule before stage 1.

    Args:
        spec: Loaded EvalSpec.
        data_dir: Staged data root.
        treatment: Treatment ModelSpec (odds coverage reads its params).
        models_dir: Optional models override.

    Returns:
        Coverage result, or ``None`` when the spec declares no metric.

    Raises:
        ValueError: The coverage formula rejects the spec / window.
    """
    # Lazy import: plan_promote_eval still lives on the legacy runner module.
    from fplt.backtest.promote_eval import plan_promote_eval

    plan = plan_promote_eval(spec, dry_run=True, models_dir=models_dir)
    coverage, _, _ = _measure_coverage(spec, plan, DataStore(data_dir), treatment)
    return coverage


def _measure_coverage(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    treatment: ModelSpec,
) -> tuple[CoverageResult | None, list[str], str | None]:
    metric = spec.gates.coverage.metric
    if metric is None:
        if spec.gates.min_coverage is not None:
            raise ValueError("gates.min_coverage set but gates.coverage.metric is null")
        return None, [], None
    warnings: list[str] = []
    pit_caveat: str | None = None
    fixtures = _target_fixtures(store, plan.seasons, plan.from_gw, plan.to_gw)
    if metric == "odds_join":
        coverage, odds_warnings, pit_caveat = _coverage_odds_join(
            spec, plan, store, fixtures, treatment
        )
        warnings.extend(odds_warnings)
        return coverage, warnings, pit_caveat
    if metric == "penalties_order_non_null":
        return (
            _coverage_penalties_order(spec, plan, store, fixtures),
            warnings,
            None,
        )
    if metric == "set_piece_order_non_null":
        return (
            _coverage_set_piece_order(spec, plan, store, fixtures),
            warnings,
            None,
        )
    if metric == "dc_season_eligible":
        return _coverage_dc_season(spec, fixtures), warnings, None
    if metric == "injury_overlay_mapped":
        return (
            _coverage_injury_overlay_mapped(spec, plan, store),
            warnings,
            None,
        )
    if metric == "predicted_lineups_pit":
        return (
            _coverage_predicted_lineups_pit(spec, plan, store, fixtures),
            warnings,
            None,
        )
    if metric == "fpl_api_status_share":
        return (
            _coverage_fpl_api_status_share(spec, plan, store),
            warnings,
            None,
        )
    if metric == "forecast_combine_member_join":
        return (
            _coverage_forecast_combine_member_join(
                spec, plan, store, treatment, data_dir=store.root
            ),
            warnings,
            None,
        )
    if metric == "odds_history_join":
        raise ValueError(
            "odds_history_join is not implemented in P1+P2 (history prior package)"
        )
    raise ValueError(f"unknown coverage metric {metric!r}")


def _target_fixtures(
    store: DataStore, seasons: list[str], from_gw: int, to_gw: int
) -> pl.DataFrame:
    frame = (
        store.table("fixtures")
        .filter(
            pl.col("season").is_in(seasons)
            & pl.col("gw").is_between(from_gw, to_gw, closed="both")
        )
        .sort(["season", "gw", "fixture_id", "available_at"])
        .unique(subset=["season", "fixture_id"], keep="last")
        .collect()
    )
    return frame


def _coverage_odds_join(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    fixtures: pl.DataFrame,
    treatment: ModelSpec,
) -> tuple[CoverageResult, list[str], str | None]:
    warnings: list[str] = []
    read = spec.gates.coverage.read or "strict_pit"
    use_proxy = False
    score = treatment.components.get("score")
    if score is not None:
        use_proxy = bool(score.params.get("use_closing_proxy", False))
    if read == "closing_proxy_labelled" and not use_proxy:
        raise ValueError(
            "coverage.read=closing_proxy_labelled but treatment "
            "use_closing_proxy is not true"
        )
    if read == "prematch_scheduled" and use_proxy:
        raise ValueError(
            "coverage.read=prematch_scheduled but treatment "
            "use_closing_proxy is true (CS-only / prematch boards must "
            "keep use_closing_proxy: false)"
        )
    odds = store.read("match_odds")
    denom = fixtures.height
    if denom == 0:
        return (
            CoverageResult(
                metric="odds_join",
                numerator=0,
                denominator=0,
                rate=0.0,
                min_coverage=spec.gates.min_coverage,
                passed=spec.gates.min_coverage is None or spec.gates.min_coverage == 0,
                extras={},
            ),
            warnings,
            None,
        )

    # Per-fixture deadline for strict PIT / prematch coverage.
    deadlines = (
        store.table("gameweeks")
        .filter(pl.col("season").is_in(plan.seasons))
        .sort("available_at")
        .unique(subset=["season", "gw"], keep="last")
        .select(["season", "gw", "deadline_time"])
        .collect()
    )
    targets = fixtures.join(deadlines, on=["season", "gw"], how="left", validate="m:1")

    fixture_id_rate, team_rate, strict_rate, proxy_rate = _odds_join_rates(
        targets, odds, read=read
    )
    prematch_rate = 0.0
    prematch_dropped: tuple[int, ...] = ()
    if read == "prematch_scheduled":
        from fplt.data.football_data import check_prematch_deadline_coverage

        prematch = check_prematch_deadline_coverage(targets, odds, min_coverage=None)
        prematch_rate = prematch.rate
        prematch_dropped = prematch.dropped_fixture_ids
        if not prematch.passed and prematch.message:
            warnings.append(prematch.message)
    if team_rate - fixture_id_rate > 0.05 + 1e-12:
        warnings.append(
            f"team-key odds rate {team_rate:.3f} exceeds fixture_id rate "
            f"{fixture_id_rate:.3f} by >5pp"
        )
    if not odds.is_empty() and (odds["odds_kind"] == "closing_proxy").any():
        warnings.append("closing-proxy odds rows present")
    if (
        not odds.is_empty()
        and "odds_kind" in odds.columns
        and (odds["odds_kind"] == "prematch_scheduled").any()
    ):
        warnings.append("prematch_scheduled odds rows present")

    if read == "strict_pit":
        rate = strict_rate
    elif read == "closing_proxy_labelled":
        rate = proxy_rate
    else:
        rate = prematch_rate
    numerator = int(round(rate * denom))
    min_cov = spec.gates.min_coverage
    passed = True if min_cov is None else rate + 1e-12 >= min_cov
    mps = "latest"
    mcs = None
    if score is not None:
        mps = str(score.params.get("market_prior_source", "latest"))
        if "market_cs_strength" in score.params:
            mcs = score.params.get("market_cs_strength")
    caveat = (
        "Closing lines are stamped available_at=kickoff, after the FPL deadline. "
        "This run did not move the PIT cutoff. "
        f"Strict-PIT odds join = {strict_rate:.1%}. "
        "Closing-proxy join (labelled; used only by specs with "
        f"use_closing_proxy: true) = {proxy_rate:.1%}. "
        f"Prematch-scheduled deadline coverage = {prematch_rate:.1%}. "
        f"market_prior_source = {mps}."
    )
    if mcs is not None:
        caveat += f" market_cs_strength = {mcs}."
    # Always print caveat when match_odds is involved or closing_proxy exists.
    if "match_odds" in spec.change.tables or (
        not odds.is_empty() and (odds["odds_kind"] == "closing_proxy").any()
    ):
        pit_caveat: str | None = caveat
    else:
        pit_caveat = caveat if read in {"strict_pit", "prematch_scheduled"} else None

    extras: dict[str, Any] = {
        "fixture_id_join_rate": fixture_id_rate,
        "team_key_join_rate": team_rate,
        "strict_pit_rate": strict_rate,
        "closing_proxy_rate": proxy_rate,
        "prematch_scheduled_rate": prematch_rate,
        "read": read,
    }
    if prematch_dropped:
        extras["prematch_dropped_fixture_ids"] = list(prematch_dropped)

    return (
        CoverageResult(
            metric="odds_join",
            numerator=numerator,
            denominator=denom,
            rate=rate,
            min_coverage=min_cov,
            passed=passed,
            extras=extras,
        ),
        warnings,
        pit_caveat,
    )


def _odds_join_rates(
    targets: pl.DataFrame, odds: pl.DataFrame, *, read: CoverageRead
) -> tuple[float, float, float, float]:
    if targets.is_empty():
        return 0.0, 0.0, 0.0, 0.0
    denom = targets.height

    # Fixture-id join (season + fixture_id), ignoring available_at.
    with_id = odds.filter(pl.col("fixture_id").is_not_null())
    via_id = targets.select(["season", "fixture_id"]).join(
        with_id.sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
        .select(["season", "fixture_id", *_ODDS_COLS]),
        on=["season", "fixture_id"],
        how="left",
        validate="m:1",
    )
    fixture_id_rate = (
        via_id.filter(
            pl.col("home_odds").is_not_null()
            & pl.col("draw_odds").is_not_null()
            & pl.col("away_odds").is_not_null()
        ).height
        / denom
    )

    team_keys = ["season", "team_h_key", "team_a_key"]
    via_team = targets.select(["season", "team_h_key", "team_a_key"]).join(
        odds.sort("available_at")
        .unique(subset=team_keys, keep="last")
        .select([*team_keys, *_ODDS_COLS]),
        on=team_keys,
        how="left",
        validate="m:1",
    )
    team_rate = (
        via_team.filter(
            pl.col("home_odds").is_not_null()
            & pl.col("draw_odds").is_not_null()
            & pl.col("away_odds").is_not_null()
        ).height
        / denom
    )

    # Strict PIT: odds.available_at <= deadline_time, prefer fixture_id then teams.
    strict_odds = odds
    proxy_odds = (
        odds.filter(pl.col("odds_kind") == "closing_proxy")
        if "odds_kind" in odds.columns
        else odds.clear()
    )

    strict_joined = _join_odds_for_targets(targets, strict_odds, pit=True)
    proxy_joined = _join_odds_for_targets(targets, proxy_odds, pit=False)
    strict_rate = (
        strict_joined.filter(
            pl.col("home_odds").is_not_null()
            & pl.col("draw_odds").is_not_null()
            & pl.col("away_odds").is_not_null()
        ).height
        / denom
    )
    proxy_rate = (
        proxy_joined.filter(
            pl.col("home_odds").is_not_null()
            & pl.col("draw_odds").is_not_null()
            & pl.col("away_odds").is_not_null()
        ).height
        / denom
    )
    del read  # rate selection happens in caller
    return fixture_id_rate, team_rate, strict_rate, proxy_rate


def _join_odds_for_targets(
    targets: pl.DataFrame, odds: pl.DataFrame, *, pit: bool
) -> pl.DataFrame:
    if targets.is_empty() or odds.is_empty():
        return targets.select(
            pl.col("season"),
            pl.col("fixture_id"),
            pl.lit(None).cast(pl.Float64).alias("home_odds"),
            pl.lit(None).cast(pl.Float64).alias("draw_odds"),
            pl.lit(None).cast(pl.Float64).alias("away_odds"),
        )
    indexed = targets.with_row_index("_row")
    working = odds
    if pit and "deadline_time" in targets.columns:
        # Join deadline onto odds via fixture season/gw through targets later.
        pass
    # fixture_id path
    id_keys = ["season", "fixture_id"]
    with_id = working.filter(pl.col("fixture_id").is_not_null())
    if pit:
        via_id = (
            # 1:m on purpose: each target fixture pairs with every odds
            # snapshot; the filter and unique on _row keep the latest one
            # visible at the deadline.
            indexed.select(["_row", "season", "fixture_id", "deadline_time"])
            .join(
                with_id.select(["season", "fixture_id", "available_at", *_ODDS_COLS]),
                on=["season", "fixture_id"],
                how="left",
                validate="1:m",
            )
            .filter(
                pl.col("home_odds").is_null()
                | (pl.col("available_at") <= pl.col("deadline_time"))
            )
            .sort("available_at")
            .unique(subset=["_row"], keep="last")
            .select(["_row", *_ODDS_COLS])
        )
    else:
        via_id = (
            indexed.select(["_row", "season", "fixture_id"])
            .join(
                with_id.sort("available_at")
                .unique(subset=id_keys, keep="last")
                .select([*id_keys, *_ODDS_COLS]),
                on=id_keys,
                how="left",
                validate="m:1",
            )
            .select(["_row", *_ODDS_COLS])
        )
    team_keys = ["season", "team_h_key", "team_a_key"]
    if pit:
        via_teams = (
            indexed.select(
                ["_row", "season", "team_h_key", "team_a_key", "deadline_time"]
            )
            # m:m on purpose: each target row pairs with every odds snapshot
            # for its team pair; the filter and unique on _row keep the
            # latest one visible at the deadline.
            .join(
                working.select([*team_keys, "available_at", *_ODDS_COLS]),
                on=team_keys,
                how="left",
                validate="m:m",
            )
            .filter(
                pl.col("home_odds").is_null()
                | (pl.col("available_at") <= pl.col("deadline_time"))
            )
            .sort("available_at")
            .unique(subset=["_row"], keep="last")
            .select(["_row", *_ODDS_COLS])
        )
    else:
        via_teams = (
            indexed.select(["_row", *team_keys])
            .join(
                working.sort("available_at")
                .unique(subset=team_keys, keep="last")
                .select([*team_keys, *_ODDS_COLS]),
                on=team_keys,
                how="left",
                validate="m:1",
            )
            .select(["_row", *_ODDS_COLS])
        )
    merged = (
        indexed.select("_row")
        .join(via_id, on="_row", how="left", validate="1:1")
        .join(via_teams, on="_row", how="left", suffix="_team", validate="1:1")
        .sort("_row")
    )
    return merged.select(
        [
            pl.coalesce([pl.col(name), pl.col(f"{name}_team")]).alias(name)
            for name in _ODDS_COLS
        ]
    )


def _coverage_penalties_order(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    fixtures: pl.DataFrame,
) -> CoverageResult:
    stats = (
        store.table("player_fixture_stats")
        .filter(
            pl.col("season").is_in(plan.seasons)
            & pl.col("gw").is_between(plan.from_gw, plan.to_gw, closed="both")
        )
        .collect()
    )
    # Player–fixtures scored: prefer stats rows; fall back to fixture×players.
    if stats.is_empty():
        denom = 0
        numerator = 0
        extras: dict[str, Any] = {
            "penalties_order_eq_1_rate": 0.0,
            "source_fpl_api_share": 0.0,
        }
    else:
        deadlines = (
            store.table("gameweeks")
            .filter(pl.col("season").is_in(plan.seasons))
            .sort("available_at")
            .unique(subset=["season", "gw"], keep="last")
            .select(["season", "gw", "deadline_time"])
            .collect()
        )
        keyed = stats.select(["season", "gw", "player_key", "fixture_id"]).unique()
        keyed = keyed.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
        status = store.read("player_status")
        # Latest status per player with available_at <= deadline.
        joined = (
            # m:m on purpose: each player-fixture pairs with every status snapshot
            # of that player; the filter and unique below keep the latest
            # one visible at the deadline.
            keyed.join(
                status.select(
                    [
                        "season",
                        "player_key",
                        "penalties_order",
                        "available_at",
                        "source",
                    ]
                ),
                on=["season", "player_key"],
                how="left",
                validate="m:m",
            )
            .filter(
                pl.col("available_at").is_null()
                | (pl.col("available_at") <= pl.col("deadline_time"))
            )
            .sort("available_at")
            .unique(subset=["season", "fixture_id", "player_key"], keep="last")
        )
        denom = keyed.height
        non_null = joined.filter(pl.col("penalties_order").is_not_null())
        numerator = non_null.height
        eq1 = joined.filter(pl.col("penalties_order") == 1).height
        fpl = joined.filter(pl.col("source") == "fpl_api").height
        extras = {
            "penalties_order_eq_1_rate": (eq1 / denom) if denom else 0.0,
            "source_fpl_api_share": (fpl / denom) if denom else 0.0,
        }
    rate = (numerator / denom) if denom else 0.0
    min_cov = spec.gates.min_coverage
    passed = True if min_cov is None else rate + 1e-12 >= min_cov
    del fixtures
    return CoverageResult(
        metric="penalties_order_non_null",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=passed,
        extras=extras,
    )


def _coverage_set_piece_order(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    fixtures: pl.DataFrame,
) -> CoverageResult:
    """Share of player–fixtures with any non-null set-piece order at deadline."""
    stats = (
        store.table("player_fixture_stats")
        .filter(
            pl.col("season").is_in(plan.seasons)
            & pl.col("gw").is_between(plan.from_gw, plan.to_gw, closed="both")
        )
        .collect()
    )
    if stats.is_empty():
        denom = 0
        numerator = 0
        extras: dict[str, Any] = {
            "corners_order_eq_1_rate": 0.0,
            "direct_freekicks_order_eq_1_rate": 0.0,
            "source_fpl_api_share": 0.0,
        }
    else:
        deadlines = (
            store.table("gameweeks")
            .filter(pl.col("season").is_in(plan.seasons))
            .sort("available_at")
            .unique(subset=["season", "gw"], keep="last")
            .select(["season", "gw", "deadline_time"])
            .collect()
        )
        keyed = stats.select(["season", "gw", "player_key", "fixture_id"]).unique()
        keyed = keyed.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
        status = store.read("player_status")
        order_cols = [
            "corners_and_indirect_freekicks_order",
            "direct_freekicks_order",
        ]
        present = [col for col in order_cols if col in status.columns]
        select_cols = ["season", "player_key", "available_at", "source", *present]
        joined = (
            # m:m on purpose: each player-fixture pairs with every status snapshot
            # of that player; the filter and unique below keep the latest
            # one visible at the deadline.
            keyed.join(
                status.select(select_cols),
                on=["season", "player_key"],
                how="left",
                validate="m:m",
            )
            .filter(
                pl.col("available_at").is_null()
                | (pl.col("available_at") <= pl.col("deadline_time"))
            )
            .sort("available_at")
            .unique(subset=["season", "fixture_id", "player_key"], keep="last")
        )
        denom = keyed.height
        if present:
            any_order = pl.any_horizontal(
                [pl.col(col).is_not_null() for col in present]
            )
            numerator = joined.filter(any_order).height
        else:
            numerator = 0
        corners_eq1 = (
            joined.filter(pl.col("corners_and_indirect_freekicks_order") == 1).height
            if "corners_and_indirect_freekicks_order" in joined.columns
            else 0
        )
        freekick_eq1 = (
            joined.filter(pl.col("direct_freekicks_order") == 1).height
            if "direct_freekicks_order" in joined.columns
            else 0
        )
        fpl = joined.filter(pl.col("source") == "fpl_api").height
        extras = {
            "corners_order_eq_1_rate": (corners_eq1 / denom) if denom else 0.0,
            "direct_freekicks_order_eq_1_rate": (freekick_eq1 / denom)
            if denom
            else 0.0,
            "source_fpl_api_share": (fpl / denom) if denom else 0.0,
        }
    rate = (numerator / denom) if denom else 0.0
    min_cov = spec.gates.min_coverage
    passed = True if min_cov is None else rate + 1e-12 >= min_cov
    del fixtures
    return CoverageResult(
        metric="set_piece_order_non_null",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=passed,
        extras=extras,
    )


def _coverage_dc_season(spec: EvalSpec, fixtures: pl.DataFrame) -> CoverageResult:
    denom = fixtures.height
    if denom == 0:
        rate = 0.0
        numerator = 0
    else:
        seasons = fixtures["season"].unique().to_list()
        eligible = {
            season
            for season in seasons
            if Rules.for_season(str(season)).defensive_contributions
        }
        mask = fixtures["season"].is_in(sorted(eligible))
        numerator = int(mask.sum())
        rate = numerator / denom
    min_cov = spec.gates.min_coverage
    passed = True if min_cov is None else rate + 1e-12 >= min_cov
    return CoverageResult(
        metric="dc_season_eligible",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=passed,
        extras={},
    )


def _scored_player_fixtures(store: DataStore, plan: PromoteEvalPlan) -> pl.DataFrame:
    """Player–fixtures in the test window from ``player_fixture_stats``."""
    return (
        store.table("player_fixture_stats")
        .filter(
            pl.col("season").is_in(plan.seasons)
            & pl.col("gw").is_between(plan.from_gw, plan.to_gw, closed="both")
        )
        .select(["season", "gw", "player_key", "fixture_id"])
        .unique()
        .collect()
    )


def _deadline_frame(store: DataStore, plan: PromoteEvalPlan) -> pl.DataFrame:
    """Latest deadline per season/gw in the plan window."""
    return (
        store.table("gameweeks")
        .filter(pl.col("season").is_in(plan.seasons))
        .sort("available_at")
        .unique(subset=["season", "gw"], keep="last")
        .select(["season", "gw", "deadline_time"])
        .collect()
    )


def _coverage_pass(rate: float, min_cov: float | None) -> bool:
    return True if min_cov is None else rate + 1e-12 >= min_cov


def _coverage_injury_overlay_mapped(
    spec: EvalSpec, plan: PromoteEvalPlan, store: DataStore
) -> CoverageResult:
    """Share of scored player–fixtures with a mapped PIT injury row."""
    scored = _scored_player_fixtures(store, plan)
    denom = scored.height
    extras: dict[str, Any] = {"mapped_injury_players": 0}
    if denom == 0:
        return CoverageResult(
            metric="injury_overlay_mapped",
            numerator=0,
            denominator=0,
            rate=0.0,
            min_coverage=spec.gates.min_coverage,
            passed=_coverage_pass(0.0, spec.gates.min_coverage),
            extras=extras,
        )
    deadlines = _deadline_frame(store, plan)
    keyed = scored.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
    injuries = store.read("player_injuries")
    if injuries.is_empty() or "player_key" not in injuries.columns:
        numerator = 0
    else:
        mapped = injuries.filter(pl.col("player_key").is_not_null())
        extras["mapped_injury_players"] = (
            mapped.select("player_key").unique().height if not mapped.is_empty() else 0
        )
        joined = (
            # m:m on purpose: each player-fixture pairs with every injury row
            # of that player; the filter and unique below keep those visible
            # at the deadline.
            keyed.join(
                mapped.select(["season", "player_key", "available_at"]),
                on=["season", "player_key"],
                how="left",
                validate="m:m",
            )
            .filter(
                pl.col("available_at").is_not_null()
                & (pl.col("available_at") <= pl.col("deadline_time"))
            )
            .unique(subset=["season", "fixture_id", "player_key"])
        )
        numerator = joined.height
    rate = (numerator / denom) if denom else 0.0
    min_cov = spec.gates.min_coverage
    return CoverageResult(
        metric="injury_overlay_mapped",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=_coverage_pass(rate, min_cov),
        extras=extras,
    )


def _coverage_predicted_lineups_pit(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    fixtures: pl.DataFrame,
) -> CoverageResult:
    """Share of target fixtures with a PIT ``predicted_lineups`` row."""
    denom = fixtures.height
    extras: dict[str, Any] = {"lineup_rows_pit": 0}
    if denom == 0:
        return CoverageResult(
            metric="predicted_lineups_pit",
            numerator=0,
            denominator=0,
            rate=0.0,
            min_coverage=spec.gates.min_coverage,
            passed=_coverage_pass(0.0, spec.gates.min_coverage),
            extras=extras,
        )
    deadlines = _deadline_frame(store, plan)
    targets = fixtures.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
    lineups = store.read("predicted_lineups")
    if lineups.is_empty():
        numerator = 0
    else:
        pit = lineups.filter(
            pl.col("player_key").is_not_null() & pl.col("fixture_id").is_not_null()
        )
        joined = (
            # 1:m on purpose: each target fixture pairs with all of its lineup
            # rows; the filter keeps those visible at the deadline.
            targets.select(["season", "fixture_id", "deadline_time"])
            .join(
                pit.select(["season", "fixture_id", "available_at"]),
                on=["season", "fixture_id"],
                how="left",
                validate="1:m",
            )
            .filter(
                pl.col("available_at").is_not_null()
                & (pl.col("available_at") <= pl.col("deadline_time"))
            )
        )
        extras["lineup_rows_pit"] = joined.height
        numerator = joined.unique(subset=["season", "fixture_id"]).height
    rate = (numerator / denom) if denom else 0.0
    min_cov = spec.gates.min_coverage
    return CoverageResult(
        metric="predicted_lineups_pit",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=_coverage_pass(rate, min_cov),
        extras=extras,
    )


def _coverage_fpl_api_status_share(
    spec: EvalSpec, plan: PromoteEvalPlan, store: DataStore
) -> CoverageResult:
    """Share of scored player–fixtures with PIT ``source=fpl_api`` status."""
    scored = _scored_player_fixtures(store, plan)
    denom = scored.height
    extras: dict[str, Any] = {"source_fpl_api_share": 0.0}
    if denom == 0:
        return CoverageResult(
            metric="fpl_api_status_share",
            numerator=0,
            denominator=0,
            rate=0.0,
            min_coverage=spec.gates.min_coverage,
            passed=_coverage_pass(0.0, spec.gates.min_coverage),
            extras=extras,
        )
    deadlines = _deadline_frame(store, plan)
    keyed = scored.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
    status = store.read("player_status")
    joined = (
        # m:m on purpose: each player-fixture pairs with every status snapshot
        # of that player; the filter and unique below keep the latest one
        # visible at the deadline.
        keyed.join(
            status.select(["season", "player_key", "available_at", "source"]),
            on=["season", "player_key"],
            how="left",
            validate="m:m",
        )
        .filter(
            pl.col("available_at").is_null()
            | (pl.col("available_at") <= pl.col("deadline_time"))
        )
        .sort("available_at")
        .unique(subset=["season", "fixture_id", "player_key"], keep="last")
    )
    numerator = joined.filter(pl.col("source") == "fpl_api").height
    rate = (numerator / denom) if denom else 0.0
    extras["source_fpl_api_share"] = rate
    min_cov = spec.gates.min_coverage
    return CoverageResult(
        metric="fpl_api_status_share",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=_coverage_pass(rate, min_cov),
        extras=extras,
    )


def _member_prediction_keys(
    data_dir: Path, member: ModelSpec, scored: pl.DataFrame
) -> tuple[pl.DataFrame, str]:
    """Keys a member covers on the scored pool.

    Prefer predict-run ``player_fixture`` rows for ``member.model_id`` when
    present. Otherwise fall back to the ``player_fixtures`` universe from
    staged players/fixtures (what both blend members ``predict`` on).
    """
    keys = ["season", "gw", "player_key", "fixture_id"]
    empty = scored.clear()
    from fplt.store.catalog import scan_succeeded_runs
    from fplt.store.runs import run_dir

    catalog = scan_succeeded_runs(data_dir)
    if not catalog.is_empty():
        run_ids = (
            catalog.filter(
                (pl.col("run_type") == "predict")
                & (pl.col("model_id") == member.model_id)
            )
            .get_column("run_id")
            .to_list()
        )
        frames: list[pl.DataFrame] = []
        for run_id in run_ids:
            path = (
                run_dir(data_dir, str(run_id))
                / "predictions"
                / "player_fixture.parquet"
            )
            if not path.is_file():
                continue
            try:
                frame = pl.read_parquet(path)
            except Exception:  # noqa: BLE001 - skip corrupt/partial prediction parts
                continue
            if "xpts" not in frame.columns:
                continue
            if {"season", "gw", "player_key", "fixture_id"}.issubset(frame.columns):
                frames.append(
                    frame.filter(pl.col("xpts").is_not_null()).select(keys).unique()
                )
            elif {
                "target_season",
                "target_gw",
                "player_key",
                "fixture_id",
            }.issubset(frame.columns):
                frames.append(
                    frame.filter(pl.col("xpts").is_not_null())
                    .select(
                        pl.col("target_season").alias("season"),
                        pl.col("target_gw").alias("gw"),
                        "player_key",
                        "fixture_id",
                    )
                    .unique()
                )
        if frames:
            covered = pl.concat(frames).unique(subset=keys)
            return covered, "predictions"
    # Universe fallback: players who have a fixture in the scored GWs.
    players = DataStore(data_dir).read("players")
    fixtures = DataStore(data_dir).read("fixtures")
    if players.is_empty() or fixtures.is_empty() or scored.is_empty():
        return empty, "universe"
    roster = (
        players.sort("available_at")
        .unique(subset=["season", "player_key"], keep="last")
        .select(["season", "player_key", "team_key"])
    )
    fix = (
        fixtures.sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
        .select(["season", "fixture_id", "gw", "team_h_key", "team_a_key"])
    )
    wanted = scored.select(["season", "gw"]).unique()
    selected = fix.join(wanted, on=["season", "gw"], how="inner", validate="m:1")
    # m:m on purpose: each fixture pairs with every rostered player of its
    # home (then away) team, and a team has several fixtures in the window.
    home = selected.join(
        roster,
        left_on=["season", "team_h_key"],
        right_on=["season", "team_key"],
        validate="m:m",
    )
    away = selected.join(
        roster,
        left_on=["season", "team_a_key"],
        right_on=["season", "team_key"],
        validate="m:m",
    )
    universe = (
        pl.concat([home, away], how="diagonal_relaxed").select(keys).unique(subset=keys)
    )
    return universe, "universe"


def _coverage_forecast_combine_member_join(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    store: DataStore,
    treatment: ModelSpec,
    *,
    data_dir: Path,
) -> CoverageResult:
    """Share of scored PF in the inner join of both blend members' rows."""
    scored = _scored_player_fixtures(store, plan)
    denom = scored.height
    if treatment.kind != "forecast_combine":
        raise ValueError(
            "forecast_combine_member_join requires treatment.kind=forecast_combine"
        )
    members = list(treatment.components.items())
    extras: dict[str, Any] = {
        "members": [name for name, _ in members],
        "member_rates": {},
        "member_sources": {},
        "member_missing": [],
    }
    if denom == 0 or len(members) < 2:
        rate = 0.0
        if len(members) < 2:
            extras["member_missing"] = ["<2 members on treatment"]
        return CoverageResult(
            metric="forecast_combine_member_join",
            numerator=0,
            denominator=denom,
            rate=rate,
            min_coverage=spec.gates.min_coverage,
            passed=_coverage_pass(rate, spec.gates.min_coverage),
            extras=extras,
        )

    covered_frames: list[pl.DataFrame] = []
    keys = ["season", "gw", "player_key", "fixture_id"]
    for name, member_spec in members:
        covered, source = _member_prediction_keys(data_dir, member_spec, scored)
        on_scored = scored.join(covered, on=keys, how="inner", validate="1:1")
        member_rate = on_scored.height / denom
        extras["member_rates"][name] = member_rate
        extras["member_sources"][name] = source
        if on_scored.height == 0:
            extras["member_missing"].append(name)
        covered_frames.append(on_scored.select(keys).unique())

    joined = covered_frames[0]
    for frame in covered_frames[1:]:
        joined = joined.join(frame, on=keys, how="inner", validate="1:1")
    numerator = joined.height
    rate = numerator / denom
    min_cov = spec.gates.min_coverage
    return CoverageResult(
        metric="forecast_combine_member_join",
        numerator=numerator,
        denominator=denom,
        rate=rate,
        min_coverage=min_cov,
        passed=_coverage_pass(rate, min_cov),
        extras=extras,
    )


def _check_leak(
    spec: EvalSpec,
    plan: PromoteEvalPlan,
    data_dir: Path,
    store: DataStore,
) -> str | None:
    """Fail when a feature for a predicted fixture is after the deadline."""
    feature_names = list(spec.change.features)
    if not feature_names and spec.kind != "feature":
        return None
    fixtures = _target_fixtures(store, plan.seasons, plan.from_gw, plan.to_gw)
    if fixtures.is_empty():
        return None
    deadlines = (
        store.table("gameweeks")
        .filter(pl.col("season").is_in(plan.seasons))
        .sort("available_at")
        .unique(subset=["season", "gw"], keep="last")
        .select(["season", "gw", "deadline_time"])
        .collect()
    )
    targets = fixtures.join(deadlines, on=["season", "gw"], how="left", validate="m:1")
    feature_root = data_dir / "features"
    if not feature_root.is_dir():
        return None
    for path in feature_root.glob("**/part.parquet"):
        try:
            frame = pl.read_parquet(path)
        except Exception:  # noqa: BLE001 - skip corrupt/partial feature parts
            continue
        if "fixture_id" not in frame.columns or "available_at" not in frame.columns:
            continue
        if "season" not in frame.columns:
            continue
        merged = frame.join(
            targets.select(["season", "fixture_id", "deadline_time"]),
            on=["season", "fixture_id"],
            how="inner",
            validate="m:1",
        )
        bad = merged.filter(pl.col("available_at") > pl.col("deadline_time"))
        if not bad.is_empty():
            return (
                f"leak: {path} has {bad.height} predicted-fixture row(s) with "
                "available_at after the deadline"
            )
    return None


def haul_interval_metrics(spec: EvalSpec) -> tuple[MetricName, ...]:
    """Haul / captaincy metrics ``spec`` names in ``keep_if.prediction_any``.

    Those get paired per-GW HAC / bootstrap intervals next to RMSE / MAE /
    Spearman. Other specs keep the cheaper three-metric interval set.

    Args:
        spec: Loaded EvalSpec.

    Returns:
        The named subset of ``HAUL_INTERVAL_METRICS``, in that order.
    """
    named = set(spec.gates.keep_if.prediction_any)
    return tuple(metric for metric in HAUL_INTERVAL_METRICS if metric in named)


def is_scoreline_lever(spec: EvalSpec) -> bool:
    """Whether this eval should write the scoreline per-match board."""
    return spec.change.slot == "score" or "match_odds" in spec.change.tables


def is_n_sims_lever(spec: EvalSpec) -> bool:
    """Whether ``n_sims`` is the declared lever (keep the sims sweep)."""
    if any("n_sims" in item for item in spec.change.diff):
        return True
    notes = spec.change.notes.lower()
    return "n_sims" in notes and "unchanged" not in notes


def slot_component_names(
    control: ModelSpec,
    treatment: ModelSpec,
    slot: str | None,
) -> tuple[str, str] | None:
    """Return ``(control_slot_name, treatment_slot_name)`` for ``slot``.

    Args:
        control: Control parent ModelSpec.
        treatment: Treatment parent ModelSpec.
        slot: Component slot such as ``score`` / ``minutes`` / ``involvement``.

    Returns:
        The nested ``components.<slot>.name`` values, or ``None`` when the slot
        is missing on either arm.
    """
    if slot is None:
        return None
    if slot not in control.components or slot not in treatment.components:
        return None
    return control.components[slot].name, treatment.components[slot].name


def raw_de_vig_spec(*, coverage_read: CoverageRead | None) -> ModelSpec:
    """Build the raw proportional de-vig 1X2 market arm for scoreline boards.

    Uses the same clock as ``coverage.read``: ``closing_proxy_labelled`` admits
    kickoff-stamped closes; ``strict_pit`` (default) does not. This is not
    ``odds_poisson_v1``.
    """
    use_proxy = coverage_read == "closing_proxy_labelled"
    return ModelSpec(
        name=_RAW_DE_VIG_ARM,
        kind="odds_1x2",
        params={
            "use_closing_proxy": use_proxy,
            "fallback_p_home": 1.0 / 3.0,
            "fallback_p_draw": 1.0 / 3.0,
            "fallback_p_away": 1.0 / 3.0,
        },
        refit="never",
        seed=0,
    )


def suites_needs_slot_flags(spec: EvalSpec) -> bool:
    """Whether the components suite should name the two slot specs."""
    return spec.suites.components and spec.change.slot in _SLOT_CLI_FLAGS


# Referenced by ``promote_eval`` preflight and unit tests (legacy runner).
_PROMOTE_EVAL_HELPERS = (
    _ensure_model_registry,
    _check_registered,
    _check_kinds,
    _check_equivalence_preflight,
    _check_one_lever,
    _check_orientation,
    _check_tables,
    _check_leak,
)

__all__ = [
    "ChangeSpec",
    "ConfirmWindowSpec",
    "CoverageResult",
    "CoverageSpec",
    "EvalSpec",
    "GatesSpec",
    "PromoteEvalPlan",
    "ReportSpec",
    "SuitesSpec",
    "WindowSpec",
    "compare_arm_names",
    "decisions_claim_failures",
    "default_evals_dir",
    "detect_points_claim_phrase",
    "effective_param",
    "eval_spec_models",
    "format_structural_failures",
    "format_structural_warnings",
    "git_is_dirty",
    "haul_interval_metrics",
    "is_effectively_on",
    "is_n_sims_lever",
    "is_scoreline_lever",
    "load_eval_spec",
    "measure_eval_coverage",
    "parse_screen_metric",
    "raw_de_vig_spec",
    "slot_component_names",
    "suites_needs_slot_flags",
]
