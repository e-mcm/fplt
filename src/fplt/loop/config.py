"""Load ``configs/loop.yaml`` thresholds for the weekly experiment loop."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fplt.schemas.error_attribution import ATTRIBUTION_METRICS

_DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "loop.yaml"


class LoopConfig(BaseModel):
    """Caps and thresholds for brief ranking and later loop stages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    top_n: int = Field(ge=1, default=8)
    max_proposals: int = Field(ge=1, default=3)
    budget_gha_minutes_per_week: int = Field(ge=1, default=360)
    auto_run: bool = False
    promotion_min_weeks: int = Field(ge=1, default=6)
    max_holdout_touches: int = Field(ge=1, default=10)
    signal_q_max: float = Field(ge=0.0, le=1.0, default=0.1)
    oracle_share_metric: str = "mse_mean"
    stage1_n_sims: int | None = Field(default=2000, ge=1)
    stage1_min_gws: int = Field(default=8, ge=2)
    stage1_guardrail_max_worsening: float = Field(default=0.001, gt=0.0)
    inert_xpts_abs: float = Field(default=1.0e-6, ge=0.0)
    inert_prob_abs: float = Field(default=1.0e-9, ge=0.0)
    inert_precheck_gws: int = Field(default=3, ge=0)
    power_alpha: float = Field(default=0.05, gt=0.0, lt=1.0)
    power_target: float = Field(default=0.8, gt=0.0, lt=1.0)

    @field_validator("oracle_share_metric")
    @classmethod
    def _known_metric(cls, value: str) -> str:
        if value not in ATTRIBUTION_METRICS:
            raise ValueError(
                f"oracle_share_metric must be one of {ATTRIBUTION_METRICS}, "
                f"got {value!r}"
            )
        return value


def default_loop_path() -> Path:
    """Return the repo-default ``configs/loop.yaml`` path."""
    return _DEFAULT_PATH


def load_loop_config(path: Path | None = None) -> LoopConfig:
    """Load and validate loop config from YAML.

    Args:
        path: Config file. Defaults to ``configs/loop.yaml``.

    Returns:
        Validated ``LoopConfig``.

    Raises:
        FileNotFoundError: The YAML path does not exist.
        ValueError: The file is empty, not a mapping, or fails validation.
    """
    source = default_loop_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"loop config not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return LoopConfig.model_validate(cast(dict[str, Any], loaded))


__all__ = [
    "LoopConfig",
    "default_loop_path",
    "load_loop_config",
]
