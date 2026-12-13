"""Two-stage experiment screening (toolkit §2.6).

Stage 1 scores many arms on component / forecast measures; an arm passes when
it beats control by a pre-declared margin with Benjamini–Hochberg q < 0.1.
Stage 2 runs decision-level measures (decisions suite / ``simulated_season``)
only for survivors, subject to a per-batch ``stage2_cap``. Each arm records
the stage it stopped at and why.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from fplt.backtest.intervals import paired_interval
from fplt.backtest.signal_screen import DEFAULT_FDR_ALPHA, benjamini_hochberg
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.measure import MEASURE_STAGES
from fplt.schemas.two_stage_screening import (
    TWO_STAGE_SCREEN_COLUMNS,
    TwoStageScreenSchema,
)
from fplt.utils.frames import require_dataframe

StopStage = Literal["control", "stage1", "stage2"]
StopReason = Literal[
    "control",
    "baseline",
    "stage1_fail",
    "stage1_guardrail",
    "stage1_insufficient_gws",
    "stage2_cap",
    "stage2_complete",
    "stage1_skipped",
]

STAGE1_MEASURE_STAGES: tuple[str, ...] = ("components", "prediction")
STAGE2_MEASURE_STAGES: tuple[str, ...] = ("decision", "season")


class ScreeningConfig(BaseModel):
    """Per-batch two-stage screening configuration.

    ``stage1_n_sims`` is the optional cheap Monte Carlo count for stage 1
    (toolkit §4). Stage 2 always uses production ``n_sims`` from the ModelSpec;
    both values are recorded on the experiment manifest when a screening run
    submits.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    margin: float = Field(default=0.0, ge=0.0)
    fdr_alpha: float = Field(default=DEFAULT_FDR_ALPHA, gt=0.0, le=1.0)
    stage2_cap: int = Field(default=5, ge=0)
    control_arm: str = "control"
    stage1_stages: tuple[str, ...] = STAGE1_MEASURE_STAGES
    stage2_stages: tuple[str, ...] = STAGE2_MEASURE_STAGES
    stage1_n_sims: int | None = Field(default=None, ge=1)


@dataclass(frozen=True)
class ArmStageScore:
    """Point estimate and raw p-value for one arm at one screening stage.

    ``effect`` is oriented so larger is better (treatment − control on a
    benefit metric, or control − treatment on a loss). ``p_value`` is the
    one-sided raw p for ``H0: effect <= margin`` at stage 1 (or ``H0: effect
    <= 0`` at stage 2 when no margin applies).
    """

    arm: str
    effect: float
    p_value: float
    insufficient: bool = False
    """True when the paired series was too short to test (``p_value`` is NaN)."""


def is_stage1_measure_stage(stage: str) -> bool:
    """Return whether ``stage`` is a cheap component/forecast measure stage."""
    return stage in STAGE1_MEASURE_STAGES


def is_stage2_measure_stage(stage: str) -> bool:
    """Return whether ``stage`` is a decision/season measure stage."""
    return stage in STAGE2_MEASURE_STAGES


def one_sided_margin_pvalue(
    d_t: Sequence[float],
    *,
    margin: float = 0.0,
    bootstrap_reps: int = 200,
    bootstrap_seed: int = 0,
) -> tuple[float, float]:
    """One-sided p-value for ``H0: mean(d_t) <= margin``.

    Shifts the paired series by ``margin`` and converts the two-sided HAC
    p-value from ``paired_interval`` into a one-sided superiority p.

    Args:
        d_t: Paired per-GW differentials (positive ⇒ treatment better).
        margin: Pre-declared superiority margin.
        bootstrap_reps: Bootstrap reps (passed through; HAC p drives the
            screen).
        bootstrap_seed: Bootstrap seed.

    Returns:
        ``(effect, p_value)`` where ``effect`` is ``mean(d_t)`` and
        ``p_value`` is in ``[0, 1]`` (NaN when the series is unusable).
    """
    if margin < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin!r}")
    series = np.asarray(list(d_t), dtype=np.float64).reshape(-1)
    if series.size == 0 or not np.isfinite(series).all():
        return float("nan"), float("nan")
    effect = float(np.mean(series))
    shifted = (series - float(margin)).tolist()
    interval = paired_interval(
        shifted,
        metric="screen",
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
    )
    two_sided = interval.hac_pvalue
    if two_sided is None or not np.isfinite(two_sided):
        return effect, float("nan")
    # One-sided H1: mean(shifted) > 0.
    if interval.mean > 0.0:
        p = float(two_sided) / 2.0
    else:
        p = 1.0 - float(two_sided) / 2.0
    return effect, float(np.clip(p, 0.0, 1.0))


def scores_from_paired_series(
    series_by_arm: Mapping[str, Sequence[float]],
    *,
    margin: float = 0.0,
    bootstrap_reps: int = 200,
    bootstrap_seed: int = 0,
    min_gws: int = 0,
) -> tuple[ArmStageScore, ...]:
    """Build ``ArmStageScore`` rows from paired per-GW series.

    Args:
        series_by_arm: Treatment arm → paired ``d_t`` vs control.
        margin: Superiority margin for the one-sided p-value.
        bootstrap_reps: Bootstrap reps for the interval helper.
        bootstrap_seed: Base seed; offset per arm for independence.
        min_gws: Minimum paired GWs to test. A shorter series is not tested:
            the score carries ``insufficient=True`` and a NaN p-value (a HAC
            p-value on a handful of GWs is not meaningful).

    Returns:
        Sorted tuple of scores (by arm name).
    """
    rows: list[ArmStageScore] = []
    for i, arm in enumerate(sorted(series_by_arm)):
        if len(series_by_arm[arm]) < min_gws:
            effect = _mean_or_nan(series_by_arm[arm])
            rows.append(
                ArmStageScore(
                    arm=arm, effect=effect, p_value=float("nan"), insufficient=True
                )
            )
            continue
        effect, p_value = one_sided_margin_pvalue(
            series_by_arm[arm],
            margin=margin,
            bootstrap_reps=bootstrap_reps,
            bootstrap_seed=bootstrap_seed + i,
        )
        rows.append(ArmStageScore(arm=arm, effect=effect, p_value=p_value))
    return tuple(rows)


def _mean_or_nan(values: Sequence[float]) -> float:
    """Mean of ``values``, NaN when empty or non-finite."""
    series = np.asarray(list(values), dtype=np.float64)
    if series.size == 0 or not np.isfinite(series).all():
        return float("nan")
    return float(np.mean(series))


def select_stage2_arms(
    survivors: Sequence[ArmStageScore],
    *,
    stage2_cap: int,
) -> tuple[str, ...]:
    """Pick up to ``stage2_cap`` stage-1 survivors for decision-level scoring.

    Ranks by ascending ``p_value`` (proxy for q-order before BH is applied
    externally) then descending ``effect``, breaking ties by arm name.

    Args:
        survivors: Arms that already passed the stage-1 FDR gate.
        stage2_cap: Maximum arms promoted to stage 2.

    Returns:
        Ordered arm names selected for stage 2.
    """
    if stage2_cap < 0:
        raise ValueError(f"stage2_cap must be >= 0, got {stage2_cap!r}")
    if stage2_cap == 0 or not survivors:
        return ()
    ranked = sorted(
        survivors,
        key=lambda s: (s.p_value, -s.effect, s.arm),
    )
    return tuple(s.arm for s in ranked[:stage2_cap])


def run_two_stage_screen(
    stage1_scores: Sequence[ArmStageScore],
    *,
    config: ScreeningConfig,
    stage2_scores: Sequence[ArmStageScore] | None = None,
    readout_arms: Collection[str] = (),
) -> pl.DataFrame:
    """Screen arms in two stages and record stop stage / reason per arm.

    Stage 1 applies BH-FDR at ``config.fdr_alpha`` to one-sided margin
    p-values. Survivors are capped at ``config.stage2_cap`` before stage-2
    decision scores are attached. Missing stage-2 scores for a selected arm
    still record ``stage2_complete`` with null stage-2 metrics (caller may
    fill later).

    Readout arms (EvalSpec ``baselines``) keep their raw stage-1 effect and p
    for the report but sit outside the BH family, never pass and never take a
    stage-2 slot: they stop at stage 1 with reason ``baseline``.

    Args:
        stage1_scores: Treatment-arm stage-1 (component/forecast) scores.
            Must not include the control arm.
        config: Screening margins, FDR level, and stage-2 cap.
        stage2_scores: Optional decision-level scores for selected arms.
        readout_arms: Comparison-only arm names (never selected).

    Returns:
        ``TwoStageScreenSchema`` table, one row per treatment arm plus a
        control row.

    Raises:
        ValueError: Duplicate arms, control listed in scores, or unknown
            stage-2 arm.
    """
    _validate_stage_lists(config)
    stage1_by_arm = _index_scores(stage1_scores, label="stage1")
    if config.control_arm in stage1_by_arm:
        raise ValueError(
            f"control arm {config.control_arm!r} must not appear in stage1_scores"
        )
    stage2_by_arm = (
        _index_scores(stage2_scores, label="stage2") if stage2_scores else {}
    )
    unknown_stage2 = set(stage2_by_arm) - set(stage1_by_arm)
    if unknown_stage2:
        raise ValueError(
            f"stage2_scores arms not in stage1_scores: {sorted(unknown_stage2)}"
        )
    readout = set(readout_arms)
    scored_readout = sorted(readout & set(stage2_by_arm))
    if scored_readout:
        raise ValueError(f"stage2_scores given for readout arms: {scored_readout}")

    arms = sorted(set(stage1_by_arm) - readout)
    p_values = [stage1_by_arm[a].p_value for a in arms]
    q_values, rejected = benjamini_hochberg(p_values, alpha=config.fdr_alpha)

    survivors: list[ArmStageScore] = []
    stage1_pass: dict[str, bool] = {}
    stage1_q: dict[str, float] = {}
    for i, arm in enumerate(arms):
        score = stage1_by_arm[arm]
        q = float(q_values[i]) if np.isfinite(q_values[i]) else float("nan")
        stage1_q[arm] = q
        # Pass requires BH reject and beating the pre-declared margin in
        # point estimate (guards NaN / flat series that sneak a tiny p).
        passed = (
            bool(rejected[i])
            and np.isfinite(score.effect)
            and (score.effect > config.margin)
        )
        stage1_pass[arm] = passed
        if passed:
            # Rank stage-2 candidates by q then effect (use q for ordering).
            survivors.append(ArmStageScore(arm=arm, effect=score.effect, p_value=q))

    selected = set(select_stage2_arms(survivors, stage2_cap=config.stage2_cap))

    rows: list[dict[str, object]] = [
        {
            "arm": config.control_arm,
            "stop_stage": "control",
            "stop_reason": "control",
            "stage1_effect": None,
            "stage1_p": None,
            "stage1_q": None,
            "stage1_pass": False,
            "stage2_selected": False,
            "stage2_effect": None,
            "stage2_p": None,
            "schema_version": SCHEMA_VERSION,
        }
    ]
    for arm in sorted(readout & set(stage1_by_arm)):
        score = stage1_by_arm[arm]
        rows.append(
            {
                "arm": arm,
                "stop_stage": "stage1",
                "stop_reason": "baseline",
                "stage1_effect": _finite_or_none(score.effect),
                "stage1_p": _finite_or_none(score.p_value),
                "stage1_q": None,
                "stage1_pass": False,
                "stage2_selected": False,
                "stage2_effect": None,
                "stage2_p": None,
                "schema_version": SCHEMA_VERSION,
            }
        )
    for arm in arms:
        score = stage1_by_arm[arm]
        passed = stage1_pass[arm]
        in_stage2 = arm in selected
        if not passed:
            stop_stage: StopStage = "stage1"
            stop_reason: StopReason = (
                "stage1_insufficient_gws" if score.insufficient else "stage1_fail"
            )
        elif not in_stage2:
            stop_stage = "stage1"
            stop_reason = "stage2_cap"
        else:
            stop_stage = "stage2"
            stop_reason = "stage2_complete"
        s2 = stage2_by_arm.get(arm)
        rows.append(
            {
                "arm": arm,
                "stop_stage": stop_stage,
                "stop_reason": stop_reason,
                "stage1_effect": _finite_or_none(score.effect),
                "stage1_p": _finite_or_none(score.p_value),
                "stage1_q": _finite_or_none(stage1_q[arm]),
                "stage1_pass": passed,
                "stage2_selected": in_stage2,
                "stage2_effect": (
                    _finite_or_none(s2.effect) if s2 is not None else None
                ),
                "stage2_p": (_finite_or_none(s2.p_value) if s2 is not None else None),
                "schema_version": SCHEMA_VERSION,
            }
        )

    frame = pl.DataFrame(rows, schema=TWO_STAGE_SCREEN_COLUMNS)
    return require_dataframe(TwoStageScreenSchema.validate(frame))


def _validate_stage_lists(config: ScreeningConfig) -> None:
    """Reject unknown measure stages on the screening config."""
    known = set(MEASURE_STAGES)
    for stage in config.stage1_stages:
        if stage not in known:
            raise ValueError(f"unknown stage1 measure stage {stage!r}")
        if not is_stage1_measure_stage(stage):
            raise ValueError(
                f"stage1_stages must be component/forecast stages, got {stage!r}"
            )
    for stage in config.stage2_stages:
        if stage not in known:
            raise ValueError(f"unknown stage2 measure stage {stage!r}")
        if not is_stage2_measure_stage(stage):
            raise ValueError(
                f"stage2_stages must be decision/season stages, got {stage!r}"
            )


def _index_scores(
    scores: Sequence[ArmStageScore],
    *,
    label: str,
) -> dict[str, ArmStageScore]:
    """Index scores by arm; reject duplicates."""
    out: dict[str, ArmStageScore] = {}
    for score in scores:
        if score.arm in out:
            raise ValueError(f"duplicate {label} arm {score.arm!r}")
        out[score.arm] = score
    return out


def _finite_or_none(value: float) -> float | None:
    """Convert non-finite floats to ``None`` for nullable schema fields."""
    if not np.isfinite(value):
        return None
    return float(value)


def skipped_stage1_screen(
    arms: Sequence[str], *, control_arm: str = "control"
) -> pl.DataFrame:
    """Return the screen of a run that skipped stage 1 (decision-only lever).

    Every treatment arm goes to stage 2 with ``stop_reason`` ``stage1_skipped``,
    ``stage1_pass`` false and no stage-1 effect / p / q, so the record never
    reads as a stage-1 pass. No ``stage2_cap`` applies: the arms were not
    ranked.

    Args:
        arms: Treatment arm labels.
        control_arm: Control label (a ``control`` row is written first).

    Returns:
        ``TwoStageScreenSchema`` rows.
    """
    empty: dict[str, object] = {
        "stage1_effect": None,
        "stage1_p": None,
        "stage1_q": None,
        "stage1_pass": False,
        "stage2_effect": None,
        "stage2_p": None,
        "schema_version": SCHEMA_VERSION,
    }
    rows: list[dict[str, object]] = [
        {
            "arm": control_arm,
            "stop_stage": "control",
            "stop_reason": "control",
            "stage2_selected": False,
            **empty,
        }
    ]
    rows += [
        {
            "arm": arm,
            "stop_stage": "stage2",
            "stop_reason": "stage1_skipped",
            "stage2_selected": True,
            **empty,
        }
        for arm in arms
    ]
    frame = pl.DataFrame(rows, schema=TWO_STAGE_SCREEN_COLUMNS)
    return require_dataframe(TwoStageScreenSchema.validate(frame))


__all__ = [
    "STAGE1_MEASURE_STAGES",
    "STAGE2_MEASURE_STAGES",
    "ArmStageScore",
    "ScreeningConfig",
    "StopReason",
    "StopStage",
    "is_stage1_measure_stage",
    "is_stage2_measure_stage",
    "one_sided_margin_pvalue",
    "run_two_stage_screen",
    "scores_from_paired_series",
    "select_stage2_arms",
    "skipped_stage1_screen",
]
