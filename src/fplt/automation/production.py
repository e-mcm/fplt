"""Load the live production model list, plan horizon, and PipelineSpec.

Committed defaults live in ``configs/ops/production.yaml``. Operators can
override without editing Python via ``FPLT_PRODUCTION_MODELS`` (comma-
separated spec names) and ``FPLT_PLAN_HORIZON``. Env wins over YAML.

Stage B11 expresses production as a typed ``PipelineSpec`` (data / model /
planner / policy / env). ``models`` and ``plan_horizon`` stay as the short
form automation reads; when ``pipeline:`` is present they must match.

Stage B12 adds ``lines:`` — named official lines (primary + candidates) that
share one predict per distinct spec and one plan per line
(``fplt-data-model.md`` §4.1 / step 6). ``shadow_predict`` lines (#389) are
predict-only (no plan / PMF / pointer) and do not join the decision slate.
Candidate (virtual) shadow decision lines are capped at
``MAX_CANDIDATE_LINES`` (#391 / weekly-lines §1.1).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.models.pipeline_spec import PipelineSpec, live_pipeline_defaults
from fplt.schemas.manifests import LineRole, SquadMode

_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ops" / "production.yaml"
)
_MODELS_ENV = "FPLT_PRODUCTION_MODELS"
_HORIZON_ENV = "FPLT_PLAN_HORIZON"
# Shadow decision lines (role=candidate): v4 h5/h7/h9, baseline, challenger…
MAX_CANDIDATE_LINES = 6


class OfficialLine(BaseModel):
    """One official production line: model spec, plan horizon, and role.

    ``squad_mode`` defaults to ``real`` for the primary line and ``virtual``
    for candidates / ``shadow_predict`` (data model §4.1 / #389). Changing a
    line's spec or horizon means a new ``line`` name. ``shadow_predict``
    horizons are predict-only — they never drive a plan.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    line: str = Field(min_length=1)
    spec: str = Field(min_length=1)
    horizon: int = Field(ge=1)
    role: LineRole
    squad_mode: SquadMode = "virtual"

    @field_validator("line", "spec")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("line and spec must be non-empty")
        return cleaned

    @model_validator(mode="before")
    @classmethod
    def _default_squad_mode(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        raw = cast(dict[str, Any], data)
        role = raw.get("role")
        mode = raw.get("squad_mode")
        if mode is None:
            raw = {**raw, "squad_mode": "real" if role == "primary" else "virtual"}
        elif role == "primary" and mode != "real":
            raise ValueError("primary line must use squad_mode=real")
        return raw


class ProductionOps(BaseModel):
    """Live models, planner horizon, PipelineSpec, and official lines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    models: list[str] = Field(min_length=1)
    plan_horizon: int = Field(ge=1)
    pipeline: PipelineSpec
    lines: list[OfficialLine] = Field(min_length=1)
    # #439: GHA ops-tick / ops-catchup gate. Missing key → not live.
    # Flip to true in a reviewed PR, then move the prod tag; never via a
    # repo variable. Emergency stop is OPS_PAUSE (see ops_gate).
    live: bool = False
    min_prior_seasons: int = Field(ge=1, default=3)
    # #346: outside checkpoints, at most one run per line per this interval.
    min_run_interval_minutes: int = Field(ge=1, default=60)
    # #346: T−90m / T−30m refuse builds older than this (ntfy instead).
    max_build_age_minutes: int = Field(ge=1, default=30)
    # #374: skip mid-week fingerprint runs when a checkpoint is due within
    # this many minutes (avoids colliding with T−90m / T−30m / …).
    background_quiet_minutes: int = Field(ge=1, default=45)
    # #369: catch-up only fills current-season GWs from this GW onwards
    # (never staged history such as vaastav seasons).
    catch_up_from_gw: int = Field(ge=1, le=38, default=1)
    # #369: bound catch-up work per tick; the rest continues next tick.
    max_catch_up_per_tick: int = Field(ge=1, default=4)

    @field_validator("models")
    @classmethod
    def _non_empty_names(cls, value: list[str]) -> list[str]:
        cleaned = [name.strip() for name in value]
        if not cleaned or any(not name for name in cleaned):
            raise ValueError("models must be a non-empty list of non-empty names")
        return cleaned

    @model_validator(mode="after")
    def _pipeline_and_lines(self) -> ProductionOps:
        if self.pipeline.model_name != self.models[0]:
            raise ValueError(
                f"pipeline.model {self.pipeline.model_name!r} must equal "
                f"models[0] {self.models[0]!r}"
            )
        if self.pipeline.planner.horizon != self.plan_horizon:
            raise ValueError(
                f"pipeline.planner.horizon {self.pipeline.planner.horizon} "
                f"must equal plan_horizon {self.plan_horizon}"
            )
        names = [entry.line for entry in self.lines]
        if len(names) != len(set(names)):
            raise ValueError(f"line names must be unique, got {names}")
        primaries = [entry for entry in self.lines if entry.role == "primary"]
        if len(primaries) != 1:
            raise ValueError(
                f"lines must contain exactly one primary, got {len(primaries)}"
            )
        primary = primaries[0]
        if primary.spec != self.models[0]:
            raise ValueError(
                f"primary line spec {primary.spec!r} must equal "
                f"models[0] {self.models[0]!r}"
            )
        if primary.horizon != self.plan_horizon:
            raise ValueError(
                f"primary line horizon {primary.horizon} must equal "
                f"plan_horizon {self.plan_horizon}"
            )
        candidates = [entry for entry in self.lines if entry.role == "candidate"]
        if len(candidates) > MAX_CANDIDATE_LINES:
            raise ValueError(
                f"at most {MAX_CANDIDATE_LINES} candidate (virtual) lines, "
                f"got {len(candidates)}"
            )
        # shadow_predict horizons are predict-only (#389); they must not
        # lengthen the decision slate's shared predict for a shared spec.
        decision_specs = {entry.spec for entry in self.decision_lines()}
        for entry in self.shadow_predict_lines():
            if entry.spec in decision_specs:
                decision_h = self.predict_groups().get(entry.spec, 0)
                if entry.horizon > decision_h:
                    raise ValueError(
                        f"shadow_predict line {entry.line!r} horizon "
                        f"{entry.horizon} exceeds decision predict horizon "
                        f"{decision_h} for shared spec {entry.spec!r}; "
                        "shadow_predict must not extend the decision slate"
                    )
        return self

    def primary_line(self) -> OfficialLine:
        """Return the single primary official line."""
        for entry in self.lines:
            if entry.role == "primary":
                return entry
        raise RuntimeError("ProductionOps invariant broken: no primary line")

    def decision_lines(self) -> tuple[OfficialLine, ...]:
        """Return primary + candidate lines (plan + pointer slate)."""
        return tuple(entry for entry in self.lines if entry.role != "shadow_predict")

    def shadow_predict_lines(self) -> tuple[OfficialLine, ...]:
        """Return prediction-only shadow lines (#389)."""
        return tuple(entry for entry in self.lines if entry.role == "shadow_predict")

    def predict_groups(self) -> dict[str, int]:
        """Map each distinct decision-line ModelSpec to its longest horizon.

        Official decision ops run one predict per key at the returned horizon,
        then one plan per decision line (data model §4.1). ``shadow_predict``
        lines are excluded (#389).
        """
        groups: dict[str, int] = {}
        for entry in self.decision_lines():
            current = groups.get(entry.spec, 0)
            if entry.horizon > current:
                groups[entry.spec] = entry.horizon
        return groups

    def shadow_predict_groups(self) -> dict[str, int]:
        """Map each distinct ``shadow_predict`` ModelSpec to its predict horizon.

        Prediction-only lines never plan; each distinct spec gets one predict
        at the longest horizon among its shadow_predict lines (#389).
        """
        groups: dict[str, int] = {}
        for entry in self.shadow_predict_lines():
            current = groups.get(entry.spec, 0)
            if entry.horizon > current:
                groups[entry.spec] = entry.horizon
        return groups

    def official_slate(
        self, *, checkpoint: str = "T-90m"
    ) -> tuple[dict[str, int], tuple[OfficialLine, ...], str]:
        """Return ``(predict_horizons, decision_lines, checkpoint)`` for ops.

        Callers run one predict per ``predict_horizons`` entry, then one plan
        per decision line, then ``fplt.store.official.finalize_official_checkpoint``.
        ``shadow_predict`` lines are omitted — they run after pointers via
        ``run_shadow_predicts`` (#389).
        """
        return dict(self.predict_groups()), self.decision_lines(), checkpoint


def default_production_path() -> Path:
    """Return the repo-root path to ``configs/ops/production.yaml``."""
    return _DEFAULT_PATH


def load_production_ops(
    path: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> ProductionOps:
    """Load production ops from YAML, then apply env overrides.

    Args:
        path: Config file. Defaults to ``configs/ops/production.yaml``.
        environ: Environment mapping. Defaults to ``os.environ``.

    Returns:
        Validated ``ProductionOps`` (``models``, ``plan_horizon``,
        ``pipeline``, ``lines``).

    Raises:
        FileNotFoundError: The YAML path does not exist.
        ValueError: The file is empty, not a mapping, or fails validation /
            env parsing.
    """
    source = default_production_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"production ops config not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    raw = cast(dict[str, Any], loaded)
    ops = _ops_from_mapping(raw)

    env = os.environ if environ is None else environ
    models = _models_from_env(env.get(_MODELS_ENV))
    horizon = _horizon_from_env(env.get(_HORIZON_ENV))
    if models is None and horizon is None:
        return ops
    # Emergency env override collapses to a single primary line so we never
    # silently multi-arm live (AGENTS / design §8.5).
    new_models = models if models is not None else list(ops.models)
    new_horizon = horizon if horizon is not None else ops.plan_horizon
    pipeline = ops.pipeline.model_copy(
        update={
            "model": new_models[0],
            "planner": ops.pipeline.planner.model_copy(update={"horizon": new_horizon}),
        }
    )
    lines = [
        OfficialLine(
            line="env_override",
            spec=new_models[0],
            horizon=new_horizon,
            role="primary",
            squad_mode="real",
        )
    ]
    return ProductionOps(
        models=new_models,
        plan_horizon=new_horizon,
        pipeline=pipeline,
        lines=lines,
        live=ops.live,
        min_prior_seasons=ops.min_prior_seasons,
        min_run_interval_minutes=ops.min_run_interval_minutes,
        max_build_age_minutes=ops.max_build_age_minutes,
        background_quiet_minutes=ops.background_quiet_minutes,
        catch_up_from_gw=ops.catch_up_from_gw,
        max_catch_up_per_tick=ops.max_catch_up_per_tick,
    )


def load_production_pipeline(
    path: Path | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> PipelineSpec:
    """Return the primary production ``PipelineSpec`` (after env overrides).

    Args:
        path: Config file. Defaults to ``configs/ops/production.yaml``.
        environ: Environment mapping. Defaults to ``os.environ``.

    Returns:
        The validated primary pipeline.
    """
    return load_production_ops(path, environ=environ).pipeline


def _ops_from_mapping(raw: dict[str, Any]) -> ProductionOps:
    models_obj = raw.get("models")
    horizon_obj = raw.get("plan_horizon")
    if not isinstance(models_obj, list):
        raise ValueError("production ops must set models: [name, ...]")
    models = [str(item) for item in cast(list[object], models_obj)]
    if not models:
        raise ValueError("models must be a non-empty list of non-empty names")
    if horizon_obj is None:
        raise ValueError("production ops must set plan_horizon")
    horizon = int(horizon_obj)

    pipeline_obj = raw.get("pipeline")
    if pipeline_obj is None:
        pipeline = live_pipeline_defaults(model=models[0], horizon=horizon)
    elif isinstance(pipeline_obj, dict):
        pipeline = PipelineSpec.model_validate(cast(dict[str, Any], pipeline_obj))
    else:
        raise ValueError("pipeline must be a mapping when set")

    lines = _lines_from_mapping(raw, models=models, horizon=horizon)
    min_prior_raw = raw.get("min_prior_seasons", 3)
    if isinstance(min_prior_raw, bool) or not isinstance(
        min_prior_raw, int | float | str
    ):
        raise ValueError("min_prior_seasons must be an integer >= 1")
    min_prior = int(min_prior_raw)
    if min_prior < 1:
        raise ValueError("min_prior_seasons must be >= 1")
    min_interval = _positive_int(
        raw.get("min_run_interval_minutes", 60),
        name="min_run_interval_minutes",
    )
    max_age = _positive_int(
        raw.get("max_build_age_minutes", 30),
        name="max_build_age_minutes",
    )
    quiet = _positive_int(
        raw.get("background_quiet_minutes", 45),
        name="background_quiet_minutes",
    )
    catch_up_from_gw = _positive_int(
        raw.get("catch_up_from_gw", 1),
        name="catch_up_from_gw",
    )
    max_catch_up = _positive_int(
        raw.get("max_catch_up_per_tick", 4),
        name="max_catch_up_per_tick",
    )
    live = _live_from_mapping(raw)
    return ProductionOps(
        models=models,
        plan_horizon=horizon,
        pipeline=pipeline,
        lines=lines,
        live=live,
        min_prior_seasons=min_prior,
        min_run_interval_minutes=min_interval,
        max_build_age_minutes=max_age,
        background_quiet_minutes=quiet,
        catch_up_from_gw=catch_up_from_gw,
        max_catch_up_per_tick=max_catch_up,
    )


def _live_from_mapping(raw: dict[str, Any]) -> bool:
    """Parse ``live:``; missing key → False; non-bool → ValueError."""
    if "live" not in raw:
        return False
    value = raw["live"]
    if not isinstance(value, bool):
        raise ValueError("live must be a boolean")
    return value


def _positive_int(raw: object, *, name: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int | float | str):
        raise ValueError(f"{name} must be an integer >= 1")
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be >= 1")
    return value


def _lines_from_mapping(
    raw: dict[str, Any], *, models: list[str], horizon: int
) -> list[OfficialLine]:
    lines_obj = raw.get("lines")
    if lines_obj is None:
        return [
            OfficialLine(
                line="primary",
                spec=models[0],
                horizon=horizon,
                role="primary",
                squad_mode="real",
            )
        ]
    if not isinstance(lines_obj, list):
        raise ValueError("lines must be a list when set")
    if not lines_obj:
        raise ValueError("lines must be a non-empty list when set")
    parsed: list[OfficialLine] = []
    for item in cast(list[object], lines_obj):
        if not isinstance(item, dict):
            raise ValueError("each lines entry must be a mapping")
        parsed.append(OfficialLine.model_validate(cast(dict[str, Any], item)))
    return parsed


def _models_from_env(raw: str | None) -> list[str] | None:
    """Parse ``FPLT_PRODUCTION_MODELS``; empty / whitespace means unset."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        # GitHub Actions passes "" for unset repository variables.
        return None
    names = [part.strip() for part in text.split(",")]
    if not names or any(not name for name in names):
        raise ValueError(
            f"{_MODELS_ENV} must be a comma-separated list of non-empty names"
        )
    return names


def _horizon_from_env(raw: str | None) -> int | None:
    """Parse ``FPLT_PLAN_HORIZON``; empty / whitespace means unset."""
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        # GitHub Actions passes "" for unset repository variables.
        return None
    try:
        value = int(text)
    except ValueError as exc:
        raise ValueError(f"{_HORIZON_ENV} must be an integer, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{_HORIZON_ENV} must be >= 1, got {value}")
    return value
