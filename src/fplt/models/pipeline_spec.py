"""PipelineSpec: data / model / planner / policy / env, hashed like ModelSpec.

Experiments and official lines identify an arm by the full pipeline, not the
model alone (``docs/proposals/fplt-experiments.md`` §3 / §9 step 1). Planner
and policy knobs that previously lived only in CLI flags and code defaults
are typed here so they can be hashed and patched.

``pipeline_hash`` is sha256 of the fully resolved payload: section defaults
filled, ``name`` excluded, and ``model`` expanded to the nameless resolved
ModelSpec payload (typed component defaults included). ModelSpec
``spec_hash`` remains for component / model caching.
"""

from __future__ import annotations

import hashlib
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import (
    canonical_spec_json,
    resolved_spec_payload,
    without_data_sources,
)
from fplt.optimise.candidate_prune import DEFAULT_TARGET_POOL
from fplt.optimise.chip_windows import HOLD_GATE_ARMS, TERMINAL_VALUE_ARMS
from fplt.optimise.decisions import (
    DEFAULT_LIVE_CHIP_ARM,
    DEFAULT_LIVE_CHIP_HOLD_GATE,
    DEFAULT_LIVE_PRICE_FORECAST_METHOD,
)
from fplt.optimise.highs_options import DEFAULT_HIGHS_OPTIONS
from fplt.optimise.plan import DEFAULT_PLAN_HORIZON
from fplt.optimise.wildcard_hold import load_wildcard_hold, wildcard_hold_config_path

CaptureCheckpoint = Literal["T-90m"]
PlannerObjective = Literal["mean", "mean_minus_sd"]
ChipScheduler = Literal["season_v1"]
ChipArmName = Literal[
    "off", "rule_based", "optimised", "gated", "valued", "forecast", "forecast_valued"
]
CaptainPolicy = Literal["max_xpts"]
PriceForecastName = Literal["flat", "mean_gw_delta"]
McBackend = Literal["python", "native"]


class DataSources(BaseModel):
    """Which optional data feeds the pipeline may consume."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    odds_capture: bool = False
    fplcache: bool = False
    api_football_injuries: bool = True


class DataSpec(BaseModel):
    """Data stage of a pipeline: sources and official capture checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    sources: DataSources = Field(default_factory=DataSources)
    capture_checkpoint: CaptureCheckpoint = "T-90m"


class PlannerPool(BaseModel):
    """Candidate-pool size for the transfer MILP."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    target: int = Field(default=DEFAULT_TARGET_POOL, ge=15)


class PlannerSpec(BaseModel):
    """Planner stage: horizon, decay, pool, HiGHS, and objective levers.

    ``shrinkage`` / ``objective`` / ``risk_lambda`` are toolkit §3 optimiser
    levers (EB shrink toward position × price prior; mean − λ·sd). Defaults
    leave the MILP on raw μ̂. Patchable for sweeps.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    horizon: int = Field(default=DEFAULT_PLAN_HORIZON, ge=1)
    decay: float = Field(default=0.9, gt=0.0, le=1.0)
    pool: PlannerPool = Field(default_factory=PlannerPool)
    mip_gap: float = Field(default=DEFAULT_HIGHS_OPTIONS.mip_rel_gap, ge=0.0)
    time_limit_s: float = Field(default=600.0, gt=0.0)
    objective: PlannerObjective = "mean"
    shrinkage: float = Field(default=0.0, ge=0.0)
    risk_lambda: float = Field(default=0.0, ge=0.0)


class PolicyChips(BaseModel):
    """Chip scheduler identity, live arm, force-play flag and hold-gate file.

    ``hold_gate`` names a calibration file under ``configs/optimise/`` for
    ``arm: gated``, ``valued`` or ``forecast_valued`` (``None``: the default
    ``chip_hold_gate.yaml``). It is
    left out of ``pipeline_hash`` when unset, so pipelines written before
    the field existed keep their hash.

    ``wildcard_hold`` names a Wildcard hold calibration file under
    ``configs/optimise/`` (``fplt.optimise.wildcard_hold``) for ``valued`` /
    ``forecast_valued``. The file records the plan horizon its gains were
    measured over; only lines of that horizon get the value
    (``wildcard_hold_for``), so the longer paper lines plan as before.
    ``None`` (default) is left out of ``pipeline_hash`` too.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scheduler: ChipScheduler = "season_v1"
    arm: ChipArmName = DEFAULT_LIVE_CHIP_ARM
    force_play: bool = True
    hold_gate: str | None = None
    wildcard_hold: str | None = None

    @model_validator(mode="after")
    def _hold_gate_is_a_gated_file_name(self) -> Self:
        if self.hold_gate is None:
            return self
        if self.arm not in HOLD_GATE_ARMS:
            raise ValueError(
                "policy.chips.hold_gate needs arm 'gated', 'valued' or "
                "'forecast_valued' "
                f"(got arm {self.arm!r})"
            )
        name = self.hold_gate
        if "/" in name or "\\" in name or not name.endswith(".yaml"):
            raise ValueError(
                "policy.chips.hold_gate must be a .yaml file name under "
                f"configs/optimise/ (got {name!r})"
            )
        return self

    @model_validator(mode="after")
    def _wildcard_hold_file(self) -> Self:
        if self.wildcard_hold is None:
            return self
        if self.arm not in TERMINAL_VALUE_ARMS:
            raise ValueError(
                "policy.chips.wildcard_hold needs arm 'valued' or "
                f"'forecast_valued' (got arm {self.arm!r})"
            )
        name = self.wildcard_hold
        if "/" in name or "\\" in name or not name.endswith(".yaml"):
            raise ValueError(
                "policy.chips.wildcard_hold must be a .yaml file name under "
                f"configs/optimise/ (got {name!r})"
            )
        return self

    def wildcard_hold_for(self, horizon: int) -> str | None:
        """Return the Wildcard hold file when it was fitted for ``horizon``.

        Raises:
            FileNotFoundError: The named file is missing.
        """
        if self.wildcard_hold is None:
            return None
        hold = load_wildcard_hold(wildcard_hold_config_path(self.wildcard_hold))
        return self.wildcard_hold if hold.horizon == horizon else None


# Live Wildcard hold value (2027-01-01, provisional keep
# ``wildcard_hold_live``): fitted at H3, so the H3 line prices an unused Wildcard.
DEFAULT_LIVE_WILDCARD_HOLD = "wildcard_hold_h3.yaml"


def live_policy_chips() -> PolicyChips:
    """Return the live chip policy: the live arm with its hold-gate file."""
    return PolicyChips(
        arm=DEFAULT_LIVE_CHIP_ARM,
        hold_gate=(
            DEFAULT_LIVE_CHIP_HOLD_GATE
            if DEFAULT_LIVE_CHIP_ARM in HOLD_GATE_ARMS
            else None
        ),
        wildcard_hold=(
            DEFAULT_LIVE_WILDCARD_HOLD
            if DEFAULT_LIVE_CHIP_ARM in TERMINAL_VALUE_ARMS
            else None
        ),
    )


class PolicySpec(BaseModel):
    """Decision-policy stage: hits, chips, captain, lineup, and prices."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_hits: int = Field(default=1, ge=0)
    hit_min_gain: float = Field(default=4.0, ge=0.0)
    chips: PolicyChips = Field(default_factory=lambda: live_policy_chips())
    captain: CaptainPolicy = "max_xpts"
    lineup_reopt: bool = True
    price_forecast: PriceForecastName = DEFAULT_LIVE_PRICE_FORECAST_METHOD
    bench_weight: float = Field(default=0.0, ge=0.0)


class EnvSpec(BaseModel):
    """Runtime environment that can change results (e.g. MC backend)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mc_backend: McBackend = "native"


class PipelineSpec(BaseModel):
    """Fully typed pipeline: data, model, planner, policy, and env.

    ``model`` is a registered ModelSpec name. Inline ModelSpec objects are
    accepted for hashing / tests; YAML production lines use names.
    ``name`` is a human label excluded from ``pipeline_hash``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str | None = None
    data: DataSpec = Field(default_factory=DataSpec)
    model: str | ModelSpec
    planner: PlannerSpec = Field(default_factory=PlannerSpec)
    policy: PolicySpec = Field(default_factory=PolicySpec)
    env: EnvSpec = Field(default_factory=EnvSpec)

    @field_validator("model", mode="before")
    @classmethod
    def _model_not_blank(cls, value: object) -> object:
        if isinstance(value, str):
            cleaned = value.strip()
            if not cleaned:
                raise ValueError("model must be a non-empty ModelSpec name")
            return cleaned
        return value

    @property
    def model_name(self) -> str:
        """Registered ModelSpec name, or the inline spec's ``name``."""
        if isinstance(self.model, str):
            return self.model
        return self.model.name


def live_pipeline_defaults(
    *,
    model: str,
    horizon: int | None = None,
    mc_backend: McBackend | None = None,
    name: str | None = None,
) -> PipelineSpec:
    """Build a PipelineSpec that matches today's live ops behaviour.

    Section defaults mirror ``run_plan`` / automation / ``squad_state.yaml`` /
    ``DEFAULT_HIGHS_OPTIONS`` / ``DEFAULT_TARGET_POOL``. Callers that only
    know the production model name and horizon get a fully typed pipeline.

    Args:
        model: Registered ModelSpec name (e.g. ``dc_layered_v4_native``).
        horizon: Planner horizon. Defaults to ``DEFAULT_PLAN_HORIZON``.
        mc_backend: Optional env override. Defaults to ``native`` for the
            live production stack; pass ``python`` for the parent model.
        name: Optional human label (excluded from the hash).

    Returns:
        A ``PipelineSpec`` with live defaults filled in.
    """
    backend: McBackend = "native" if mc_backend is None else mc_backend
    steps = DEFAULT_PLAN_HORIZON if horizon is None else horizon
    return PipelineSpec(
        name=name,
        data=DataSpec(),
        model=model,
        planner=PlannerSpec(horizon=steps),
        policy=PolicySpec(),
        env=EnvSpec(mc_backend=backend),
    )


def resolve_pipeline_model(
    pipeline: PipelineSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> ModelSpec:
    """Resolve ``pipeline.model`` to a loaded ``ModelSpec``.

    Args:
        pipeline: Pipeline whose model field is a name or inline spec.
        specs: Optional name → ModelSpec map. Defaults to ``load_model_specs()``.

    Returns:
        The resolved ``ModelSpec``.

    Raises:
        KeyError: Named model is not in the registry.
    """
    if isinstance(pipeline.model, ModelSpec):
        return pipeline.model
    loaded = specs if specs is not None else load_model_specs()
    try:
        return loaded[pipeline.model]
    except KeyError:
        raise KeyError(f"no ModelSpec registered for {pipeline.model!r}") from None


def resolved_pipeline_payload(
    pipeline: PipelineSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> dict[str, Any]:
    """Return the nameless, defaults-filled payload used for ``pipeline_hash``.

    The ``model`` field is replaced by the resolved ModelSpec payload (same
    shape as ``resolved_spec_payload``), so two names that resolve to one
    model hash to the same pipeline when other sections match.

    Args:
        pipeline: Spec to resolve.
        specs: Optional ModelSpec registry for name lookup.

    Returns:
        A JSON-serialisable mapping suitable for hashing.
    """
    model = resolve_pipeline_model(pipeline, specs=specs)
    dump = pipeline.model_dump(mode="json")
    dump.pop("name", None)
    # Unset since before the field existed: omit so those hashes are stable.
    if dump["policy"]["chips"]["hold_gate"] is None:
        del dump["policy"]["chips"]["hold_gate"]
    if dump["policy"]["chips"]["wildcard_hold"] is None:
        del dump["policy"]["chips"]["wildcard_hold"]
    dump["model"] = resolved_spec_payload(model)
    return dump


def pipeline_hash(
    pipeline: PipelineSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> str:
    """Sha256 of the fully resolved, name-excluded PipelineSpec payload.

    Args:
        pipeline: Pipeline to identify.
        specs: Optional ModelSpec registry for name lookup.

    Returns:
        64-character lowercase hex digest.
    """
    raw = canonical_spec_json(resolved_pipeline_payload(pipeline, specs=specs))
    return hashlib.sha256(raw.encode()).hexdigest()


def behaviour_pipeline_hash(
    pipeline: PipelineSpec,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> str:
    """``pipeline_hash`` with the model's ``data_sources`` cleared.

    The pipeline form of ``behaviour_hash``: the loop's inert-arm check
    compares it, since an arm that changes only declarations predicts the
    same as its control.

    Args:
        pipeline: Pipeline to identify.
        specs: Optional ModelSpec registry for name lookup.

    Returns:
        64-character lowercase hex digest.
    """
    model = without_data_sources(resolve_pipeline_model(pipeline, specs=specs))
    return pipeline_hash(pipeline.model_copy(update={"model": model}), specs=specs)
