"""Experiment speed helpers (toolkit §4).

Stage-1 screening may run with a reduced ``n_sims`` (config) while stage 2
always uses production ``n_sims``; both values are frozen onto the experiment
manifest. Arms that share an upstream component reuse its fit via the same
fingerprint address as ``fit_fp`` (#346) — a minutes arm never refits
Dixon–Coles. Every experiment run records per-phase wall times under
``experiments/exp=…/logs/timing.json``; the nightly bench tracks
``exp_component`` (toolkit §2.4 ≤10 min/season target).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

from fplt.models.component_cache import component_cache_key
from fplt.types import GWKey
from fplt.utils.timing import (
    TimingSession,
    run_timing_path,
    write_timing_record,
)

ScreeningStage = Literal["stage1", "stage2"]

# Default cheap stage-1 Monte Carlo count (toolkit §4 example).
DEFAULT_STAGE1_N_SIMS = 2000

EXPERIMENT_TIMING_KIND = "experiment"


def n_sims_for_screening_stage(
    stage: ScreeningStage,
    *,
    production_n_sims: int,
    stage1_n_sims: int | None = None,
) -> int:
    """Resolve Monte Carlo count for a screening stage.

    Stage 2 always returns ``production_n_sims``. Stage 1 uses
    ``stage1_n_sims`` when set, otherwise production.

    Args:
        stage: ``stage1`` (cheap) or ``stage2`` (production fidelity).
        production_n_sims: ModelSpec / production ``n_sims``.
        stage1_n_sims: Optional reduced count for stage 1.

    Returns:
        Positive sim count for the stage.

    Raises:
        ValueError: Non-positive production or stage-1 counts.
    """
    if production_n_sims < 1:
        raise ValueError(
            f"production_n_sims must be a positive int, got {production_n_sims!r}"
        )
    if stage == "stage2":
        return int(production_n_sims)
    if stage1_n_sims is None:
        return int(production_n_sims)
    if stage1_n_sims < 1:
        raise ValueError(f"stage1_n_sims must be a positive int, got {stage1_n_sims!r}")
    return int(stage1_n_sims)


def production_n_sims_from_params(params: Mapping[str, Any]) -> int:
    """Read production ``n_sims`` from ModelSpec params (default 10_000)."""
    raw = params.get("n_sims", 10_000)
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_sims must be an int, got {raw!r}") from exc
    if value < 1:
        raise ValueError(f"n_sims must be a positive int, got {value!r}")
    return value


def upstream_fit_fp(
    *,
    component_spec_hash: str,
    upstream_hashes: Mapping[str, str],
    code_fingerprint: str,
    lockfile_hash: str,
    data_digest: str,
    deadline: GWKey,
) -> str:
    """Fit fingerprint for a reusable upstream component (toolkit §4 / #346).

    Same digest as ``component_cache_key``: arms that share this address
    inject the cached fit and never call the component's ``fit``.
    """
    return component_cache_key(
        component_spec_hash=component_spec_hash,
        upstream_hashes=upstream_hashes,
        code_fingerprint=code_fingerprint,
        lockfile_hash=lockfile_hash,
        data_digest=data_digest,
        deadline=deadline,
    )


def reuse_fitted_component(
    *,
    precomputed: Any,
    fit: Callable[[], Any],
) -> tuple[Any, bool]:
    """Return ``precomputed`` without calling ``fit`` (no Dixon–Coles refit).

    Args:
        precomputed: Fitted component from the control arm.
        fit: Fit callable that must not run when reuse succeeds.

    Returns:
        ``(component, reused=True)``.

    Raises:
        ValueError: ``precomputed`` is ``None``.
    """
    if precomputed is None:
        raise ValueError("precomputed fit is required for upstream reuse")
    # Intentionally never call ``fit`` — minutes arms keep control scoreline.
    del fit
    return precomputed, True


def experiment_timing_path(data_dir: Path, experiment_id: str) -> Path:
    """Return ``experiments/exp=<id>/logs/timing.json``."""
    return run_timing_path(Path(data_dir) / "experiments" / f"exp={experiment_id}")


def write_experiment_timing(
    data_dir: Path,
    experiment_id: str,
    session: TimingSession,
    *,
    meta: Mapping[str, Any] | None = None,
) -> Path | None:
    """Persist per-phase timing for one experiment run (write-once).

    Args:
        data_dir: Local data / lab root.
        experiment_id: Submitted experiment id.
        session: Accumulated phase durations.
        meta: Optional identity (component, window, n_sims, …).

    Returns:
        Path written, or ``None`` when the session recorded no phases.
    """
    return write_timing_record(
        EXPERIMENT_TIMING_KIND,
        session,
        meta={
            "experiment_id": experiment_id,
            **dict(meta or {}),
        },
        path=experiment_timing_path(data_dir, experiment_id),
    )


__all__ = [
    "DEFAULT_STAGE1_N_SIMS",
    "EXPERIMENT_TIMING_KIND",
    "ScreeningStage",
    "experiment_timing_path",
    "n_sims_for_screening_stage",
    "production_n_sims_from_params",
    "reuse_fitted_component",
    "upstream_fit_fp",
    "write_experiment_timing",
]
