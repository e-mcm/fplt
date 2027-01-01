"""Per-GW decision series rows for ``fplt exp run`` stage 2 (issue #494).

``decide_experiment`` reads decision-stage rows of ``results/per_unit.parquet``
(``PerUnitDiffSchema``). This module turns simulated decision ledgers (one per
arm, from ``simulate_decisions``) into those rows: per-GW realised net points,
then treatment minus control diffs (positive means the treatment is better).
Points come from the scoring rules inside ``summarise_decisions``; nothing is
hardcoded here.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, get_args

import polars as pl

from fplt.backtest.produce_ledger import produce_ledger
from fplt.data.pit import PITData, horizon_gameweeks
from fplt.data.store import DataStore
from fplt.models.contracts import PointsPredictor
from fplt.models.pipeline_patch import flat_diff
from fplt.models.pipeline_spec import PipelineSpec, PolicyChips
from fplt.models.spec import ModelSpec
from fplt.optimise.actuals_guard import require_realised_points
from fplt.optimise.chip_gate import chip_hold_gate_config_path, load_chip_hold_gate
from fplt.optimise.chip_windows import HOLD_GATE_ARMS, ChipArm
from fplt.optimise.decisions import (
    actual_rows_from_ledger,
    candidates_as_of,
    fixture_cutoffs_for,
    prediction_rows_from_ledger,
    simulate_decisions,
)
from fplt.optimise.realised import summarise_decisions
from fplt.optimise.state import load_squad_state
from fplt.optimise.wildcard_hold import load_wildcard_hold, wildcard_hold_config_path
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.types import GWKey

DECISION_STAGE = "decision"
DECISION_METRIC = "season_points"

# PipelineSpec leaves the decision simulation reads (besides ``model``, which
# ``model_for_pipeline`` resolves together with ``env.mc_backend``). Arms that
# differ anywhere else would run as if they were the same pipeline.
HONOURED_CHIP_PATHS = (
    "policy.chips.arm",
    "policy.chips.force_play",
    "policy.chips.hold_gate",
    "policy.chips.wildcard_hold",
)
_HONOURED_PATHS = frozenset({"env.mc_backend", *HONOURED_CHIP_PATHS})


class UnhonouredPipelineFieldError(ValueError):
    """An experiment arm sets a pipeline field the decision simulation ignores.

    Named so the harness never plays such an arm as if it were the control.
    """


def decision_chip_policies(
    pipelines: Mapping[str, PipelineSpec],
    *,
    control: str,
) -> dict[str, PolicyChips] | None:
    """Return the chip policy each arm plays at stage 2, or ``None`` (chips off).

    The chip policy is honoured when it is the experiment's lever: when the
    arms' resolved ``policy.chips`` are not all equal, every arm (control
    included) plays its own ``arm`` / ``force_play`` / ``hold_gate``, with the
    same meaning as automation (``official_slate._slate_plan``). When every arm
    shares one chip policy it is not under test, and stage 2 keeps playing
    every arm chips off, as it always has, so model experiments and their
    recorded results are unchanged.

    Args:
        pipelines: Arm label to resolved ``PipelineSpec`` (control included).
        control: Control arm label.

    Returns:
        Arm label to ``PolicyChips`` when the chip policy varies across arms,
        else ``None``.

    Raises:
        UnhonouredPipelineFieldError: An arm differs from the control at a
            path stage 2 does not read (anything but ``model``,
            ``env.mc_backend`` and ``HONOURED_CHIP_PATHS``), or plays a chip
            arm ``simulate_decisions`` does not implement. The message names
            the arm and the dotted paths.
        KeyError: ``control`` is not in ``pipelines``.
    """
    base = _policy_payload(pipelines[control])
    for label, pipeline in pipelines.items():
        ignored = sorted(
            path
            for path in flat_diff(base, _policy_payload(pipeline))
            if path not in _HONOURED_PATHS
        )
        if ignored:
            raise UnhonouredPipelineFieldError(
                f"experiment arm {label!r} sets {', '.join(ignored)}, which the "
                "stage-2 decision simulation does not read; it would play as "
                "the control"
            )
    chips = {label: pipeline.policy.chips for label, pipeline in pipelines.items()}
    if len(set(chips.values())) <= 1:
        return None
    supported = get_args(ChipArm)
    for label, policy in chips.items():
        if policy.arm not in supported:
            raise UnhonouredPipelineFieldError(
                f"experiment arm {label!r} sets policy.chips.arm={policy.arm!r}, "
                f"which the stage-2 decision simulation does not implement "
                f"(supports {list(supported)})"
            )
    return chips


class HorizonNotHonouredError(ValueError):
    """Stage 2 was asked to plan further ahead than the arm's forecasts reach.

    Without it the planner would score the missing weeks as zero points and
    the arm would play a shorter horizon than the manifest records.
    """


def require_horizon_forecasts(
    predictions: pl.DataFrame,
    fixtures: pl.DataFrame,
    *,
    model_id: str,
    season: str,
    gameweeks: list[int],
    horizon: int,
) -> None:
    """Refuse a stage-2 sim whose forecasts do not cover ``horizon`` weeks.

    Every deadline's forecasts (``as_of_gw == gw``) must reach each target of
    ``horizon_gameweeks(gw, horizon)`` that has a fixture; a blank target has
    no rows by construction (``horizon_gameweeks``).

    Args:
        predictions: ``as_of_gw`` / ``target_gw`` rows for one model-season.
        fixtures: Staged fixtures of ``season`` (blank targets are exempt).
        model_id: Named in the error.
        season: Season simulated.
        gameweeks: Deadlines played.
        horizon: Planning horizon stage 2 was asked for.

    Raises:
        HorizonNotHonouredError: A deadline lacks forecasts for a target week
            with fixtures; names the model, season, deadline and week.
    """
    played = {int(gw) for gw in fixtures["gw"].unique().to_list()}
    pairs = {
        (int(a), int(t))
        for a, t in predictions.select("as_of_gw", "target_gw").unique().iter_rows()
    }
    for deadline in gameweeks:
        if (deadline, deadline) not in pairs:
            continue  # no forecasts at all: require_forecasts names it
        for target in horizon_gameweeks(deadline, horizon):
            if target in played and (deadline, target) not in pairs:
                raise HorizonNotHonouredError(
                    f"stage 2 plans {horizon} weeks ahead but model_id="
                    f"{model_id!r} has no {season} GW{target} forecasts made at "
                    f"the GW{deadline} deadline; the model does not forecast "
                    "that far, so lower stage2_horizon"
                )


def _policy_payload(pipeline: PipelineSpec) -> dict[str, Any]:
    """Every pipeline section but ``model`` (and the label), as JSON."""
    return pipeline.model_dump(mode="json", exclude={"name", "model"})


def _chip_kwargs(
    store: DataStore,
    chips: PolicyChips | None,
    season: str,
    gameweeks: list[int],
    horizon: int,
) -> dict[str, Any]:
    """``simulate_decisions`` chip arguments for ``chips`` (empty: chips off)."""
    if chips is None or chips.arm == "off":
        return {}
    wildcard_hold = chips.wildcard_hold_for(horizon)
    return {
        "wildcard_hold": None
        if wildcard_hold is None
        else load_wildcard_hold(wildcard_hold_config_path(wildcard_hold)),
        "chip_arm": chips.arm,
        "fixtures": store.read("fixtures").filter(pl.col("season") == season),
        "fixture_cutoffs": fixture_cutoffs_for(store, season, gameweeks),
        "force_play": chips.force_play,
        "chip_hold_gate": (
            load_chip_hold_gate(chip_hold_gate_config_path(chips.hold_gate))
            if chips.arm in HOLD_GATE_ARMS
            else None
        ),
    }


def gw_net_points(decisions: pl.DataFrame) -> pl.DataFrame:
    """Return realised net points per gameweek for one simulated model-season.

    Args:
        decisions: ``DecisionSchema``-shaped rows for exactly one
            ``model_id`` x ``season`` (as returned by ``simulate_decisions``).

    Returns:
        ``gw``, ``net_points`` sorted by ``gw`` (empty for empty input).

    Raises:
        ValueError: ``decisions`` mixes several models or seasons.
    """
    if decisions.is_empty():
        return pl.DataFrame(schema={"gw": pl.Int64(), "net_points": pl.Int64()})
    if decisions.select("model_id", "season").unique().height != 1:
        raise ValueError("decisions must hold exactly one model_id and season")
    weeks = sorted(int(g) for g in decisions["gw"].unique().to_list())
    nets = summarise_decisions(decisions)["per_gw"][0]
    return pl.DataFrame({"gw": weeks, "net_points": nets}).cast(pl.Int64)


# ``player_fixture_outcomes`` column -> ledger actual it fills (same mapping
# as the ``Store.ledger`` join).
_OUTCOME_ACTUALS: tuple[tuple[str, str], ...] = (
    ("pts", "actual_pts"),
    ("minutes", "actual_minutes"),
    ("goals", "actual_goals"),
    ("assists", "actual_assists"),
    ("clean_sheets", "actual_cs"),
)


def attach_outcomes(predictions: pl.DataFrame, outcomes: pl.DataFrame) -> pl.DataFrame:
    """Fill ledger actuals from staged ``player_fixture_outcomes`` rows.

    Mirrors the ``Store.ledger`` join (``target_season``, ``target_gw``,
    ``player_key``, ``fixture_id``) for an in-memory prediction frame; the
    newest outcomes row per key wins. Outcomes score decisions only, they
    never feed a model.

    Args:
        predictions: ``LedgerSchema`` rows with null actuals.
        outcomes: Staged ``player_fixture_outcomes`` rows (may be empty).

    Returns:
        ``predictions`` with ``actual_pts`` / ``actual_minutes`` and, when both
        frames carry them, ``actual_goals`` / ``actual_assists`` / ``actual_cs``
        filled where an outcomes row exists; unchanged when ``outcomes`` is
        empty. Without the event actuals the per-GW goal / assist / CS gate
        metrics had no series, so those gates and guardrails were always
        inconclusive.
    """
    if outcomes.is_empty():
        return predictions
    latest = outcomes.sort("available_at").unique(
        subset=["season", "gw", "player_key", "fixture_id"], keep="last"
    )
    pairs = [
        (source, target)
        for source, target in _OUTCOME_ACTUALS
        if source in latest.columns and target in predictions.columns
    ]
    joined = predictions.drop([target for _, target in pairs]).join(
        latest.select(
            pl.col("season").alias("target_season"),
            pl.col("gw").alias("target_gw"),
            "player_key",
            "fixture_id",
            *(pl.col(source).alias(target) for source, target in pairs),
        ),
        on=["target_season", "target_gw", "player_key", "fixture_id"],
        how="left",
        validate="m:1",
    )
    return joined.select(predictions.columns)


def simulate_arm_gw_nets(
    data_dir: Path,
    spec: ModelSpec,
    season: str,
    from_gw: int,
    to_gw: int,
    horizon: int,
    *,
    eval_seed: int | None = None,
    model: PointsPredictor | None = None,
    chips: PolicyChips | None = None,
) -> pl.DataFrame:
    """Play one arm through ``from_gw..to_gw`` and return per-GW net points.

    Predictions come from ``produce_ledger`` (walk-forward, PIT via ``PITData``,
    content-addressed cache; ``eval_seed`` shares fixture noise across arms),
    candidates from ``candidates_as_of(PITView)``, and the season is played with
    ``simulate_decisions`` from an empty 1000-bank draft, as ``run_decisions``
    does: chips off unless ``chips`` (``decision_chip_policies``) turns them
    on, in which case the season's staged fixtures, their PIT cutoffs, the
    arm's ``force_play`` and (``HOLD_GATE_ARMS``) its hold-gate file are passed. Scoring
    uses the season's rules via ``summarise_decisions``.

    Args:
        data_dir: Local data root with ``staged/``.
        spec: Resolved arm ``ModelSpec``.
        season: Season to play (``primary`` or ``holdout`` window).
        from_gw: First gameweek.
        to_gw: Last gameweek, inclusive.
        horizon: Planner look-ahead (also the prediction ``steps``).
        eval_seed: Paired-evaluation seed (``paired_eval_seed``); ``None`` keeps
            the production ``seed_for`` streams.
        model: Optional pre-built predictor (tests, or stage 2's
            ``CachedFitPredictor`` that reuses stage-1 component fits).
        chips: The arm's chip policy; ``None`` (or arm ``off``) plays chips
            off with exactly the pre-chip-policy arguments.

    Raises:
        HorizonNotHonouredError: ``horizon > 1`` and the forecasts do not
            reach that far (``require_horizon_forecasts``).
        MissingRealisedPointsError: Staged stats show a forecast player
            played a replayed gameweek the outcomes join left without
            realised points (``require_realised_points``).

    Returns:
        ``gw``, ``net_points`` (see ``gw_net_points``); empty when the arm has
        no predictions or no scored outcomes.
    """
    produced = produce_ledger(
        data_dir,
        spec,
        season,
        mode="walk_forward",
        test_from_gw=from_gw,
        test_to_gw=to_gw,
        steps=horizon,
        eval_seed=eval_seed,
        model=model,
    )
    store = DataStore(data_dir)
    ledger = attach_outcomes(produced.frame, store.read("player_fixture_outcomes"))
    predictions = prediction_rows_from_ledger(ledger, spec.model_id, season)
    actuals = actual_rows_from_ledger(ledger, spec.model_id, season)
    if predictions.is_empty() or actuals.is_empty():
        return gw_net_points(pl.DataFrame())
    gameweeks = [key.gw for key in PITData(store).window(season, from_gw, to_gw)]
    require_realised_points(
        ledger,
        store.read("player_fixture_stats"),
        model_id=spec.model_id,
        season=season,
        gameweeks=gameweeks,
    )
    pit = PITData(store)
    pools = [
        candidates_as_of(pit.view(GWKey(season, gw))).with_columns(
            pl.lit(gw).alias("gw")
        )
        for gw in gameweeks
    ]
    if horizon > 1:
        require_horizon_forecasts(
            predictions,
            store.read("fixtures").filter(pl.col("season") == season),
            model_id=spec.model_id,
            season=season,
            gameweeks=gameweeks,
            horizon=horizon,
        )
    draft = load_squad_state().model_copy(
        update={"owned": [], "bank": 1000, "free_transfers": 1}
    )
    decisions = simulate_decisions(
        pl.concat(pools),
        predictions,
        actuals,
        draft,
        model_id=spec.model_id,
        season=season,
        gameweeks=gameweeks,
        horizon=horizon,
        **_chip_kwargs(store, chips, season, gameweeks, horizon),
    )
    return gw_net_points(decisions)


def per_unit_decision_rows(
    *,
    treatment_arm: str,
    control_arm: str,
    window: str,
    season: str,
    treatment: pl.DataFrame,
    control: pl.DataFrame,
) -> pl.DataFrame:
    """Build ``PerUnitDiffSchema`` rows of treatment minus control per-GW points.

    Only gameweeks present in both frames are paired.

    Args:
        treatment_arm: Arm label written to ``treatment_arm``.
        control_arm: Arm label written to ``control_arm``.
        window: ``primary`` (selection) or ``holdout``.
        season: Season of the decisions (``unit_season``).
        treatment: ``gw_net_points`` output for the treatment arm.
        control: ``gw_net_points`` output for the control arm.

    Returns:
        Validated ``PerUnitDiffSchema`` frame, stage ``decision``, metric
        ``season_points``, sorted by gameweek.

    Raises:
        ValueError: ``window`` is not ``primary`` or ``holdout``.
    """
    if window not in ("primary", "holdout"):
        raise ValueError(f"window must be 'primary' or 'holdout', got {window!r}")
    paired = treatment.join(control, on="gw", suffix="_control", validate="1:1").sort(
        "gw"
    )
    rows = paired.select(
        pl.lit(treatment_arm).alias("treatment_arm"),
        pl.lit(control_arm).alias("control_arm"),
        pl.lit(window).alias("window"),
        pl.lit(DECISION_METRIC).alias("metric"),
        pl.lit(season).alias("unit_season"),
        pl.col("gw").alias("unit_gw"),
        pl.lit(None, dtype=pl.Int64).alias("player_key"),
        (pl.col("net_points") - pl.col("net_points_control"))
        .cast(pl.Float64)
        .alias("diff"),
        pl.lit(DECISION_STAGE).alias("stage"),
        pl.lit(SCHEMA_VERSION).alias("schema_version"),
    )
    return PerUnitDiffSchema.validate(rows)


__all__ = [
    "DECISION_METRIC",
    "DECISION_STAGE",
    "HONOURED_CHIP_PATHS",
    "HorizonNotHonouredError",
    "UnhonouredPipelineFieldError",
    "attach_outcomes",
    "decision_chip_policies",
    "gw_net_points",
    "per_unit_decision_rows",
    "require_horizon_forecasts",
    "simulate_arm_gw_nets",
]
