"""Seeded noisy initial draft for decision replays (backtest only, never live).

A season replay (``simulate_decisions``) always drafts the planner's own best
GW1 squad, so chip and planner policies are compared from one start. With a
draft seed the GW1 squad is solved instead on forecasts times one positive
factor per player, so each seed starts from a different but sensible, legal,
within-budget squad. Everything after the squad pick uses the real forecasts.

The factor depends only on (seed, season, player): never on the arm or model
id, so every arm of one run drafts on the same noise and stays paired.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from fplt.optimise.lineup import reoptimize_plan_lineups
from fplt.optimise.plan import GameweekPlan
from fplt.optimise.scenarios import ScenarioBundle
from fplt.optimise.wildcard_pin import pinned_wildcard_model_id
from fplt.schemas.plan import HorizonPickSchema, HorizonPointsSchema
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.rng import seed_for

__all__ = [
    "DRAFT_GW",
    "DraftNoise",
    "DraftNoiseConfig",
    "DraftNoiseError",
    "draft_noise_factors",
    "load_draft_noise_config",
    "perturb_draft_points",
    "replay_base_model_id",
    "require_seeded_draft_start",
    "resolve_draft_noise",
    "restore_draft_forecasts",
]

DRAFT_GW = 1
_DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[3] / "configs" / "optimise" / "draft_noise.yaml"
)


class DraftNoiseError(ValueError):
    """A seeded noisy draft was asked for with bad input or on the wrong run."""


class DraftNoiseConfig(BaseModel):
    """Noise size for seeded drafts (``configs/optimise/draft_noise.yaml``).

    ``scale`` is the sd of the log of each player's multiplicative factor.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scale: float = Field(gt=0.0, allow_inf_nan=False)


@dataclass(frozen=True)
class DraftNoise:
    """A resolved draft seed: seed, noise scale and its ledger-id label."""

    seed: int
    scale: float
    label: str


def load_draft_noise_config(path: Path | None = None) -> DraftNoiseConfig:
    """Load the draft noise config.

    Args:
        path: YAML file. Defaults to ``configs/optimise/draft_noise.yaml``.

    Returns:
        The validated config.

    Raises:
        FileNotFoundError: The file is missing.
        DraftNoiseError: The document is not a mapping.
        pydantic.ValidationError: ``scale`` is missing, not positive or not
            finite.
    """
    source = _DEFAULT_CONFIG if path is None else path
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise DraftNoiseError(f"{source} must contain a mapping")
    return DraftNoiseConfig.model_validate(cast(dict[str, Any], loaded))


def resolve_draft_noise(
    draft_seed: int | None,
    draft_noise: float | None = None,
    *,
    config_path: Path | None = None,
) -> DraftNoise | None:
    """Resolve a replay's draft seed and noise override.

    The label is ``draft_seed_<seed>``, plus ``_noise_<scale>`` when the scale
    differs from the config, so runs of different seeds or sizes never share
    a ledger id.

    Args:
        draft_seed: Seed (``>= 0``); ``None`` keeps the planner's own draft.
        draft_noise: Optional scale override (``> 0``); ``None`` uses the
            config.
        config_path: Config file (default ``configs/optimise/draft_noise.yaml``).

    Returns:
        The resolved noise, or ``None`` without a seed.

    Raises:
        DraftNoiseError: A noise override without a seed, a negative seed, or
            a scale that is not a positive finite number.
    """
    if draft_seed is None:
        if draft_noise is not None:
            raise DraftNoiseError("draft_noise needs draft_seed (--draft-seed)")
        return None
    if draft_seed < 0:
        raise DraftNoiseError(f"draft_seed must be >= 0, got {draft_seed}")
    default = load_draft_noise_config(config_path).scale
    scale = default if draft_noise is None else float(draft_noise)
    _require_scale(scale)
    label = f"draft_seed_{draft_seed}"
    if scale != default:
        label += f"_noise_{scale:g}"
    return DraftNoise(seed=int(draft_seed), scale=scale, label=label)


def draft_noise_factors(
    player_keys: Iterable[int], *, seed: int, season: str, scale: float
) -> dict[int, float]:
    """Return each player's draft factor ``exp(scale * z - scale**2 / 2)``.

    ``z`` is one standard normal from ``seed_for("draft_seed_<seed>",
    GWKey(season, 1), player_key)``: it depends only on seed, season and
    player, so adding a player or changing the arm never moves another
    player's factor. The factor is positive (a forecast keeps its sign) and
    lognormal with mean exactly 1, so the noise does not lift or lower the
    pool as a whole.

    Args:
        player_keys: Players to draw for.
        seed: Draft seed (``>= 0``).
        season: Season being replayed.
        scale: sd of ``log(factor)`` (``> 0``).

    Returns:
        ``player_key -> factor``.

    Raises:
        DraftNoiseError: ``seed`` is negative or ``scale`` is not a positive
            finite number.
    """
    if seed < 0:
        raise DraftNoiseError(f"draft_seed must be >= 0, got {seed}")
    _require_scale(scale)
    label = f"draft_seed_{seed}"
    as_of = GWKey(season, DRAFT_GW)
    shift = scale * scale / 2.0
    return {
        int(key): math.exp(
            scale * float(seed_for(label, as_of, int(key)).standard_normal()) - shift
        )
        for key in player_keys
    }


def perturb_draft_points(
    points: pl.DataFrame, noise: DraftNoise, *, season: str
) -> pl.DataFrame:
    """Scale a draft deadline's horizon points by each player's factor.

    One factor per player covers every horizon step (``xpts`` and, when
    present, ``xpts_sd``), so the noise shifts a player's level, not the
    shape of their fixtures.

    Args:
        points: ``HorizonPointsSchema`` rows, optionally with ``xpts_sd``.
        noise: The resolved draft seed.
        season: Season being replayed.

    Returns:
        ``points`` with the same columns, scaled.
    """
    HorizonPointsSchema.validate(points.select("player_key", "step", "xpts"))
    factors = draft_noise_factors(
        points["player_key"].unique().to_list(),
        seed=noise.seed,
        season=season,
        scale=noise.scale,
    )
    factor = pl.col("player_key").replace_strict(factors, return_dtype=pl.Float64())
    scaled = [c for c in ("xpts", "xpts_sd") if c in points.columns]
    return points.with_columns([(pl.col(c) * factor).alias(c) for c in scaled])


def restore_draft_forecasts(
    plan: GameweekPlan,
    points: pl.DataFrame,
    *,
    lineup_reopt: bool,
    scenarios: ScenarioBundle | None = None,
) -> GameweekPlan:
    """Put the real forecasts back on a plan solved on noisy draft points.

    The squad (picks, buys, bank) stays as drafted. Pick ``xpts`` become the
    real forecasts (zero when a player has none), and with ``lineup_reopt``
    the XI / captain / vice are re-chosen on them (``reoptimize_plan_lineups``,
    joint ``scenarios`` on step 0 when given). Without it the noisy MILP
    lineup is kept, as in the raw-MILP ablation.

    Args:
        plan: Draft plan from ``plan_squad`` on ``perturb_draft_points``.
        points: The same deadline's real ``HorizonPointsSchema`` points.
        lineup_reopt: Re-choose the lineups on the real forecasts.
        scenarios: Optional step-0 joint samples.

    Returns:
        The plan with ``HorizonPickSchema`` picks on real forecasts.
    """
    real = HorizonPointsSchema.validate(points.select("player_key", "step", "xpts"))
    picks = (
        plan.picks.drop("xpts")
        .join(
            require_dataframe(real),
            on=["player_key", "step"],
            how="left",
            validate="m:1",
        )
        .with_columns(pl.col("xpts").fill_null(0.0))
        .select(plan.picks.columns)
    )
    if lineup_reopt:
        picks = reoptimize_plan_lineups(picks, scenarios=scenarios, scenario_step=0)
    checked = require_dataframe(HorizonPickSchema.validate(picks))
    return replace(plan, picks=checked)


def require_seeded_draft_start(gameweeks: Sequence[int], *, owned: int) -> None:
    """Refuse a seeded draft on a run that does not draft at GW1.

    Args:
        gameweeks: Deadlines the replay plays, in order.
        owned: Players owned at the first deadline.

    Raises:
        DraftNoiseError: No gameweeks, the first is not GW1, or the squad is
            not empty.
    """
    first = gameweeks[0] if gameweeks else None
    if first != DRAFT_GW or owned:
        raise DraftNoiseError(
            f"draft_seed needs a replay that drafts at GW{DRAFT_GW} from an "
            f"empty squad; got first gameweek {first} with {owned} owned players"
        )


def replay_base_model_id(
    model_id: str,
    *,
    pin_wildcard: Sequence[int] | None = None,
    draft: DraftNoise | None = None,
) -> str:
    """Tag a replay's base ledger id with its Wildcard pin and draft seed.

    Composes as ``<model_id>::wc_pin_<gws>::draft_seed_<seed>``; chip arms
    add ``::chip_<arm>`` after it (``chip_arm_model_id``). Without either
    option the id is ``model_id`` unchanged.
    """
    base = (
        model_id
        if pin_wildcard is None
        else pinned_wildcard_model_id(model_id, pin_wildcard)
    )
    return base if draft is None else f"{base}::{draft.label}"


def _require_scale(scale: float) -> None:
    if not math.isfinite(scale) or scale <= 0.0:
        raise DraftNoiseError(f"draft noise must be a positive number, got {scale}")
