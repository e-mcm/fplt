"""Shared ModelSpec registry and YAML parses for proposal-validation tests.

``validate_proposal`` reloads every model spec and re-parses the experiment
register on each call when those inputs are omitted. The proposals under
``configs/experiments/proposals`` are still validated one by one; only the
unchanged inputs are reused. Cache keys include the file text, so an edit is
parsed again.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fplt.backtest.component_experiment import load_base_pipeline
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.experiment_register import (
    default_experiment_register_path,
    load_experiment_register,
)
from fplt.loop.config import LoopConfig, load_loop_config
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.validate import validate_proposal_path
from fplt.models.pipeline_spec import PipelineSpec
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.schemas.experiment_register import ExperimentRegister
from fplt.schemas.loop_ideas import ProposalSpec

_SPECS: dict[str, ModelSpec] | None = None
_LOOP_CONFIG: LoopConfig | None = None
_HOLDOUT: str | None = None
_PROPOSALS: dict[tuple[str, str], ProposalSpec] = {}
_REGISTERS: dict[tuple[str, str], ExperimentRegister] = {}


def cached_model_specs() -> dict[str, ModelSpec]:
    """Return the repo ModelSpec registry, loaded once per process.

    The mapping and its specs are shared. Do not mutate them.
    """
    global _SPECS
    if _SPECS is None:
        _SPECS = load_model_specs()
    return _SPECS


def cached_loop_config() -> LoopConfig:
    """Return ``configs/loop.yaml``, loaded once per process."""
    global _LOOP_CONFIG
    if _LOOP_CONFIG is None:
        _LOOP_CONFIG = load_loop_config()
    return _LOOP_CONFIG


def cached_holdout_season() -> str:
    """Return the standing holdout season, read once per process."""
    global _HOLDOUT
    if _HOLDOUT is None:
        _HOLDOUT = standing_holdout_season()
    return _HOLDOUT


def cached_base_loader(base: str) -> PipelineSpec:
    """Resolve ``base`` with :func:`cached_model_specs`."""
    return load_base_pipeline(base, specs=cached_model_specs())


def shared_validator_inputs() -> dict[str, Any]:
    """Keyword args that match ``validate_proposal``'s defaults, loaded once.

    ``specs``, ``base_loader``, ``loop_config`` and ``holdout_season`` are the
    values ``validate_proposal`` would load itself when they are omitted.
    """
    return {
        "specs": cached_model_specs(),
        "base_loader": cached_base_loader,
        "loop_config": cached_loop_config(),
        "holdout_season": cached_holdout_season(),
    }


def cached_load_proposal_spec(path: Path) -> ProposalSpec:
    """Load ``path``, reusing a prior parse of the same bytes.

    A missing file still raises from ``load_proposal_spec``.
    """
    if not path.is_file():
        return load_proposal_spec(path)
    text = path.read_text(encoding="utf-8")
    key = (str(path.resolve()), text)
    hit = _PROPOSALS.get(key)
    if hit is None:
        hit = load_proposal_spec(path)
        _PROPOSALS[key] = hit
    return hit


def cached_load_experiment_register(path: Path | None = None) -> ExperimentRegister:
    """Load the experiment register, reusing a prior parse of the same bytes.

    A missing or invalid file still raises from ``load_experiment_register``.
    """
    source = default_experiment_register_path() if path is None else Path(path)
    if not source.is_file():
        return load_experiment_register(source)
    text = source.read_text(encoding="utf-8")
    key = (str(source.resolve()), text)
    hit = _REGISTERS.get(key)
    if hit is None:
        hit = load_experiment_register(source)
        _REGISTERS[key] = hit
    return hit


def install_shared_parses(monkeypatch: pytest.MonkeyPatch) -> None:
    """Point proposal validation at the text-keyed YAML caches.

    Also fills the CLI validator's omitted registry inputs from
    :func:`shared_validator_inputs`. Explicit arguments still win, and every
    proposal is still passed through ``validate_proposal``.
    """
    monkeypatch.setattr(
        "fplt.loop.ideas.load_experiment_register",
        cached_load_experiment_register,
    )
    monkeypatch.setattr(
        "fplt.backtest.results_registry.load_experiment_register",
        cached_load_experiment_register,
    )
    monkeypatch.setattr(
        "fplt.loop.ideas.load_proposal_spec",
        cached_load_proposal_spec,
    )
    monkeypatch.setattr(
        "fplt.loop.validate.load_proposal_spec",
        cached_load_proposal_spec,
    )
    monkeypatch.setattr(
        "fplt.loop.proposal_run.load_proposal_spec",
        cached_load_proposal_spec,
    )

    def _validate_path(spec_path: Path, **kwargs: Any) -> Any:
        shared = shared_validator_inputs()
        kwargs.setdefault("specs", shared["specs"])
        if kwargs.get("base_loader") is None:
            kwargs["base_loader"] = shared["base_loader"]
        kwargs.setdefault("loop_config", shared["loop_config"])
        if kwargs.get("holdout_season") is None:
            kwargs["holdout_season"] = shared["holdout_season"]
        return validate_proposal_path(spec_path, **kwargs)

    monkeypatch.setattr(
        "fplt.loop.exp_validate_cli.validate_proposal_path",
        _validate_path,
    )
