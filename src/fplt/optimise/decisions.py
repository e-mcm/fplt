"""Season decisions from a plan, and the reads that feed ``fplt plan``.

A decision backtest starts from an optimal GW1 draft. Only the first step of
each plan is played; later steps exist so a free transfer can be banked.
Predictions are whatever the ledger recorded at that deadline.

Chip policy is selected per run: ``off`` (chips-off MILP), ``rule_based``
(forced BB/TC/FH/WC on double/blank landmarks), or ``optimised``
(season-level ``schedule_chip_windows`` → short-horizon MILP under
``ChipRules``). Live ``run_plan`` / automation defaults to ``optimised``
(``DEFAULT_LIVE_CHIP_ARM``). The chips-off decision backtest
(``run_decisions`` / ``fplt decisions`` without ``--chip-board``) stays
``off`` for continuity. See ``run_chip_decision_board``.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import cast

import polars as pl

from fplt.backtest.ledger import read_predictions
from fplt.data.fpl_client import (
    CurrentTeam,
    FPLAPIError,
    is_auth_failure,
    load_current_team,
)
from fplt.data.pit import PITData, PITView, horizon_gameweeks
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import load_model_id_aliases
from fplt.optimise.actuals_guard import (
    require_realised_points,
    require_whole_gameweek_actuals,
)
from fplt.optimise.chip_gate import (
    ChipGateConfigError,
    ChipHoldGate,
    chip_hold_gate_config_path,
    load_chip_hold_gate,
)
from fplt.optimise.chip_outlook import (
    build_chip_outlook,
    format_chip_outlook,
    log_chip_outlook,
)
from fplt.optimise.chip_scheduler import schedule_chip_windows
from fplt.optimise.chip_terminal import chip_terminal_values
from fplt.optimise.chip_windows import (
    FORECAST_SCORE_ARMS,
    HOLD_GATE_ARMS,
    TERMINAL_VALUE_ARMS,
    ChipArm,
    ChipUseWindows,
    chip_arm_model_id,
    chip_use_windows_payload,
    format_chip_use_windows,
    is_counterfactual_rules,
    parse_chip_arm_model_id,
    rule_based_chip_windows,
    rules_label,
)
from fplt.optimise.draft_noise import (
    perturb_draft_points,
    replay_base_model_id,
    require_seeded_draft_start,
    resolve_draft_noise,
    restore_draft_forecasts,
)
from fplt.optimise.free_hit_gain import FreeHitMarket, free_hit_market
from fplt.optimise.highs_options import HighsSolveOptions
from fplt.optimise.objective_levers import PlannerObjectiveName
from fplt.optimise.plan import (
    GameweekPlan,
    next_free_transfers,
    plan_squad,
    plan_table,
    render_report,
)
from fplt.optimise.price_forecast import (
    PriceForecastMethod,
    forecast_list_prices_from_view,
)
from fplt.optimise.prices import (
    apply_market_prices,
    fpl_selling_price,
    market_prices_from_candidates,
)
from fplt.optimise.public_squad import (
    PublicSquadState,
    ResolvedSquad,
    compare_public_to_my_team,
    public_squad_state,
)
from fplt.optimise.realised import (
    assert_sane_mean_ppg,
    explain_gameweek,
    format_decision_scoreboard,
    model_board_label,
    summarise_decisions,
)
from fplt.optimise.sanity import check_player_gw_actuals, check_squad_gw_points
from fplt.optimise.scenarios import ScenarioBundle
from fplt.optimise.state import (
    ChipInventory,
    ChipPlay,
    OwnedPlayer,
    SquadState,
    apply_entry_picks,
    load_squad_state,
)
from fplt.optimise.wildcard_hold import (
    WildcardHold,
    load_wildcard_hold,
    wildcard_terminal_values,
)
from fplt.optimise.wildcard_pin import apply_wildcard_pin, validate_wildcard_pin
from fplt.optimise.wildcard_value import (
    DEFAULT_WILDCARD_VALUE_HORIZON,
    WildcardValue,
    measure_wildcard_value,
    require_wildcard_playable,
)
from fplt.schemas.plan import CandidateSchema, ChipWindowsSchema, DecisionSchema
from fplt.scoring.chips import ChipGrant, ChipName, ChipRules, empty_remaining
from fplt.settings import Settings, get_settings, secret_value
from fplt.store.runs import run_dir, write_plan_run
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe, require_not_none
from fplt.utils.locked_io import update_parquet
from fplt.utils.timing import (
    TimingSession,
    binds_timing_artifacts,
    format_kind_summary,
    timed_phase,
    timing_session,
    write_timing_record,
)

TeamLoader = Callable[..., CurrentTeam]
PublicSquadLoader = Callable[..., PublicSquadState]
logger = logging.getLogger(__name__)

# A blank gameweek drops a couple of clubs. Below half the candidate pool,
# the missing rows are being treated as zero and the plan is not usable.
_MIN_COVERAGE = 0.5
_CHIP_ARMS: tuple[ChipArm, ...] = (
    "off",
    "rule_based",
    "optimised",
    "gated",
    "valued",
    "forecast",
    "forecast_valued",
)
# Default board arms. ``gated`` (the optimised arm with the points hold gate),
# ``valued`` (the optimised arm with the gate's hold values as MILP chip
# terminal values), ``forecast`` (the optimised arm with BB / FH scored
# from the deadline's forecasts) and ``forecast_valued`` (``forecast``'s
# scheduler plus ``valued``'s terminal values) are opt-in: boards add them
# with ``--chip-arms``, ``run_plan`` with ``chip_arm=...``. The live default
# (``DEFAULT_LIVE_CHIP_ARM``) is ``valued``; boards keep these opt-in.
DEFAULT_CHIP_ARMS: tuple[ChipArm, ...] = ("off", "rule_based", "optimised")

# Live ``fplt plan`` / automation ``pre_deadline`` / checkpoints. ``valued``
# since 2026-12-13 (owner-approved fix, provisional keep
# ``chip_valued_live_ab``): the ``optimised`` scheduler (C6 board winner)
# plus an end-of-horizon value for each unused BB / TC / FH, so a chip the
# plan does not play is no longer worth nothing. Keep ``DEFAULT_PLAN_HORIZON``
# at 3. Catch-up past GWs is predict-only (#381) and never reaches this arm.
DEFAULT_LIVE_CHIP_ARM: ChipArm = "valued"
# Hold-gate file (under ``configs/optimise/``) the live arm takes its chip
# values from: the squad-centred copy of the fitted gate.
DEFAULT_LIVE_CHIP_HOLD_GATE = "chip_hold_gate_squad.yaml"

# Live within-horizon list prices. Kept off until the FDB-218 season-points
# promote (both seasons ≥ control); ``mean_gw_delta`` is the kept treatment.
# Decision boards still default off (omit ``--price-forecast``) for A/B.
DEFAULT_LIVE_PRICE_FORECAST_METHOD: PriceForecastMethod = "mean_gw_delta"

__all__ = [
    "DEFAULT_LIVE_CHIP_ARM",
    "DEFAULT_LIVE_CHIP_HOLD_GATE",
    "DEFAULT_LIVE_PRICE_FORECAST_METHOD",
    "MissingForecastsError",
    "PastGameweekSquadError",
    "advance_squad_from_plan",
    "assert_sane_mean_ppg",
    "candidates_as_of",
    "explain_decision_gameweek",
    "fixture_cutoffs_for",
    "format_chip_decision_scoreboard",
    "format_decision_scoreboard",
    "model_board_label",
    "points_from_ledger",
    "read_chip_windows",
    "read_decisions",
    "require_forecasts",
    "ResolvedSquad",
    "resolve_squad_state",
    "run_chip_decision_board",
    "run_decision_bakeoff",
    "run_decisions",
    "run_plan",
    "simulate_decisions",
    "summarise_chip_decisions",
    "summarise_decisions",
    "write_chip_windows",
    "write_decisions",
    "prediction_rows_from_ledger",
    "actual_rows_from_ledger",
]


class PastGameweekSquadError(ValueError):
    """Refused to resolve a finished gameweek from the live / public squad.

    The live squad (``my-team`` / ``public_squad_state``) always reflects
    ``last_finished``. Planning or replaying a past ``as_of_gw`` against it
    silently uses the wrong fifteen, bank, FTs, and chips (#381). Catch-up
    for past GWs is predict-only; plans use the live squad only for the
    upcoming deadline.
    """

    def __init__(self, as_of_gw: int, last_finished: int) -> None:
        """Record the requested and live gameweeks.

        Args:
            as_of_gw: Deadline the caller asked to resolve for.
            last_finished: Latest finished event on the live / public squad.
        """
        super().__init__(
            f"refusing to resolve as_of_gw={as_of_gw} from the live squad "
            f"(last_finished={last_finished}); catch-up past GWs is "
            "predict-only — plan only the upcoming deadline"
        )
        self.as_of_gw = as_of_gw
        self.last_finished = last_finished


class MissingForecastsError(ValueError):
    """A decision sim found no forecasts for its model at a deadline.

    Without this check a decision board, decision sim or sim-season planned
    on empty points and wrote seasons scoring zero (bug kind ``workflow``):
    the forecasts sat under the model's pre-migration id, so the reader
    returned nothing for the current one.
    """

    def __init__(
        self,
        model_id: str,
        season: str,
        gameweek: int,
        *,
        any_rows: bool,
        aliased_id: str | None = None,
    ) -> None:
        """Name the model, season and deadline, and the alias when there is one.

        Args:
            model_id: Model id the forecasts were read under.
            season: Season simulated.
            gameweek: First deadline that has no forecasts.
            any_rows: Whether the model has forecasts at other deadlines.
            aliased_id: The other id of ``model_id``'s row in
                ``configs/models/model_id_aliases.yaml``, if any.
        """
        where = (
            f"made at the GW{gameweek} deadline"
            if any_rows
            else f"at all (first simulated deadline GW{gameweek})"
        )
        message = (
            f"no forecasts for model_id={model_id!r} season={season} {where}; "
            "run the backtest / predict for this model first"
        )
        if aliased_id is not None:
            message += (
                f"; forecasts may be stored under its aliased model_id "
                f"{aliased_id!r} (configs/models/model_id_aliases.yaml), which "
                "decision readers do not resolve"
            )
        super().__init__(message)
        self.model_id = model_id
        self.season = season
        self.gameweek = gameweek
        self.aliased_id = aliased_id


def require_forecasts(
    predictions: pl.DataFrame,
    *,
    model_id: str,
    season: str,
    gameweeks: Sequence[int],
    fixtures: pl.DataFrame | None = None,
    fixture_cutoffs: Mapping[int, datetime] | None = None,
) -> None:
    """Refuse a decision sim whose deadlines have no forecasts, before any solve.

    Every simulated deadline needs forecasts made at it (``as_of_gw == gw``).
    A blank deadline (no fixture in that gameweek among the ``fixtures`` rows
    visible by its cutoff) has none by construction and is exempt. The draft
    is an ordinary deadline: it needs its own forecasts and nothing else.

    Args:
        predictions: ``as_of_gw`` (and planner columns) for one model/season,
            from ``prediction_rows_from_ledger``.
        model_id: Id the predictions were read under; named in the error.
        season: Season simulated.
        gameweeks: Deadlines to play.
        fixtures: Staged fixtures used to find blank deadlines. ``None``
            exempts none.
        fixture_cutoffs: Deadline per gameweek (``fixture_cutoffs_for``);
            ``None`` uses every fixture row.

    Raises:
        MissingForecastsError: A non-blank deadline has no forecasts.
    """
    blank: set[int] = set()
    if fixtures is not None:
        for gameweek in gameweeks:
            visible = require_not_none(
                _visible_fixtures(fixtures, fixture_cutoffs, gameweek),
                what="fixtures",
            )
            if visible.filter(
                (pl.col("season") == season) & (pl.col("gw") == gameweek)
            ).is_empty():
                blank.add(gameweek)
    made: set[int] = (
        set()
        if predictions.is_empty()
        else {int(gw) for gw in predictions["as_of_gw"].unique().to_list()}
    )
    for gameweek in gameweeks:
        if gameweek not in blank and gameweek not in made:
            raise MissingForecastsError(
                model_id,
                season,
                gameweek,
                any_rows=bool(made),
                aliased_id=_aliased_model_id(model_id),
            )


def _aliased_model_id(model_id: str) -> str | None:
    """Other id of ``model_id``'s alias row (old ↔ new), or ``None``."""
    for row in load_model_id_aliases():
        if model_id == row.old_model_id:
            return row.new_model_id
        if model_id == row.new_model_id:
            return row.old_model_id
    return None


def candidates_as_of(view: PITView) -> pl.DataFrame:
    """Players and prices visible at ``view``'s deadline.

    Args:
        view: Point-in-time view for one gameweek.

    Returns:
        A frame matching ``CandidateSchema``.
    """
    season = view.as_of.season
    players = (
        view.latest("players", ["season", "player_key"])
        .filter(pl.col("season") == season)
        .select("player_key", "position", "team_key")
        .collect()
    )
    status = (
        view.latest("player_status", ["season", "player_key"])
        .filter(pl.col("season") == season)
        .select("player_key", "price")
        .collect()
    )
    joined = players.join(status, on="player_key", how="inner", validate="1:1")
    checked = CandidateSchema.validate(
        joined.select("player_key", "position", "team_key", "price")
    )
    checked = require_dataframe(checked)
    return checked


def points_from_ledger(
    ledger: pl.DataFrame,
    model_id: str,
    season: str,
    as_of_gw: int,
    gameweeks: list[int],
) -> pl.DataFrame:
    """Sum a deadline's predictions onto horizon steps.

    Args:
        ledger: Prediction ledger, possibly empty.
        model_id: Predictor whose rows to keep.
        season: Season of both the deadline and the targets.
        as_of_gw: Deadline the predictions were issued at.
        gameweeks: Target gameweeks, in horizon order.

    Returns:
        ``player_key``, ``step``, and ``xpts``. When the ledger has
        ``xpts_sd``, also ``xpts_sd`` (RSS across fixtures). Players with
        no row are absent.
    """
    empty_schema: dict[str, pl.DataType] = {
        "player_key": pl.Int64(),
        "step": pl.Int64(),
        "xpts": pl.Float64(),
    }
    if ledger.is_empty():
        return pl.DataFrame(schema=empty_schema)
    chosen = ledger.filter(
        (pl.col("model_id") == model_id)
        & (pl.col("as_of_season") == season)
        & (pl.col("as_of_gw") == as_of_gw)
        & (pl.col("target_season") == season)
        & pl.col("target_gw").is_in(gameweeks)
    )
    if chosen.is_empty():
        return pl.DataFrame(schema=empty_schema)
    # Re-running backtest appends the same fixture; sum only distinct fixtures
    # so DGWs still accumulate while duplicate ledger rows do not inflate xpts.
    if "fixture_id" in chosen.columns:
        chosen = chosen.unique(
            subset=["as_of_gw", "target_gw", "player_key", "fixture_id"],
            keep="last",
        )
    step_of = {gameweek: step for step, gameweek in enumerate(gameweeks)}
    aggs: list[pl.Expr] = [pl.col("xpts").sum()]
    keep = ["player_key", "step", "xpts"]
    if "xpts_sd" in chosen.columns:
        aggs.append(
            pl.col("xpts_sd").fill_null(0.0).pow(2).sum().sqrt().alias("xpts_sd")
        )
        keep.append("xpts_sd")
    return (
        chosen.group_by("player_key", "target_gw")
        .agg(aggs)
        .with_columns(pl.col("target_gw").replace_strict(step_of).alias("step"))
        .select(keep)
    )


def simulate_decisions(
    candidates: pl.DataFrame,
    predictions: pl.DataFrame,
    actuals: pl.DataFrame,
    state: SquadState,
    *,
    model_id: str,
    season: str,
    gameweeks: list[int],
    horizon: int,
    chip_arm: ChipArm = "off",
    chip_rules_season: str | None = None,
    chip_windows: ChipUseWindows | None = None,
    fixtures: pl.DataFrame | None = None,
    fixture_cutoffs: Mapping[int, datetime] | None = None,
    force_play: bool = True,
    lineup_reopt: bool = True,
    chip_windows_log: dict[int, ChipUseWindows] | None = None,
    price_forecast_method: PriceForecastMethod | None = None,
    store: DataStore | None = None,
    highs_options: HighsSolveOptions | None = None,
    step_weights: Sequence[float] | None = None,
    scenario_for_gw: Callable[[int], ScenarioBundle] | None = None,
    shrinkage: float = 0.0,
    objective: PlannerObjectiveName = "mean",
    risk_lambda: float = 0.0,
    chip_hold_gate: ChipHoldGate | None = None,
    pin_wildcard: Sequence[int] | None = None,
    draft_seed: int | None = None,
    draft_noise: float | None = None,
    squad_states_log: dict[int, SquadState] | None = None,
    wildcard_hold: WildcardHold | None = None,
) -> pl.DataFrame:
    """Play ``gameweeks`` from ``state``, acting only on each plan's first step.

    Args:
        candidates: ``gw``, ``player_key``, ``position``, ``team_key``, ``price``.
        predictions: ``as_of_gw``, ``target_gw``, ``player_key``, ``xpts``;
            optional ``xpts_sd`` for toolkit §3 objective levers.
        actuals: ``gw``, ``player_key``, ``actual_pts``, and optional
            ``actual_minutes``. A sold player scores nothing.
        state: Starting bank, free transfers, and owned players.
        model_id: Written onto every row.
        season: Season label.
        gameweeks: Deadlines to play, in order.
        horizon: How many weeks each plan looks ahead, capped at gameweek 38.
        chip_arm: ``off`` (chips disabled), ``rule_based`` (forced landmark
            chips), ``optimised`` (MILP chooses under chip rules), or
            ``gated`` (optimised with the points hold gate; needs
            ``chip_hold_gate``), ``valued`` (optimised with the gate's
            hold values as MILP chip terminal values, ``chip_terminal_values``;
            needs ``chip_hold_gate``), or ``forecast`` (optimised with BB / FH
            weeks scored from the deadline's forecasts).
        chip_rules_season: Season whose ``configs/chips`` file to load when
            chips are on. Defaults to ``season``.
        chip_windows: Optional precomputed windows; when omitted, both chip
            arms rebuild their windows at each deadline from that deadline's
            fixtures, forecasts (``as_of_gw == gw``) and chip inventory:
            rule-based via ``rule_based_chip_windows``, optimised via
            ``schedule_chip_windows``.
        fixtures: Staged fixtures for rule-based / scheduled windows.
        fixture_cutoffs: Optional deadline per gameweek (``PITView.cutoff``).
            When set, each deadline's chip windows see only fixture rows with
            ``available_at`` at or before that deadline, so later
            rearrangements do not leak backwards. ``None`` uses every row.
        force_play: When true (default), the optimised arm force-packs
            remaining half-window chips. Ignored for ``off`` / ``rule_based``.
        lineup_reopt: When true (default), re-choose XI / captain / vice after
            the transfer MILP via EV (or SAA when scenarios are passed into
            ``plan_squad``). Pass false for a raw-MILP lineup ablation.
        chip_windows_log: Optional mutable map filled with each deadline's
            ``ChipUseWindows`` (for ``ledger/chip_windows`` / explain dumps).
        price_forecast_method: Within-horizon list-price forecast. ``None``
            or ``flat`` keeps as-of prices for every step (default).
            ``mean_gw_delta`` needs ``store`` for PIT deadline history.
        store: Staged tables for PIT price forecasts when
            ``price_forecast_method`` is ``mean_gw_delta``.
        highs_options: HiGHS knobs forwarded to ``plan_squad``. Chip boards
            pass ``HighsSolveOptions.board_deterministic()`` (FDB-228).
        step_weights: Optional per-step objective weights for ``plan_squad``
            (skill shrink). ``None`` keeps geometric ``state.decay ** step``.
        scenario_for_gw: Optional ``gw -> ScenarioBundle`` for step-0 lineup
            SAA (FDB-241). When set, ``plan_squad`` receives joint samples
            instead of EV-only reopt on the actionable week.
        shrinkage: EB prior strength κ from ``PlannerSpec.shrinkage``.
        objective: ``mean`` or ``mean_minus_sd`` from ``PlannerSpec.objective``.
        risk_lambda: λ for mean − λ·sd from ``PlannerSpec.risk_lambda``.
        chip_hold_gate: Points hold gate (``load_chip_hold_gate``) for the
            ``gated`` arm's weekly scheduler or the ``valued`` arm's terminal
            values; required for those two arms and refused for every other.
        pin_wildcard: Optional Wildcard gameweeks (backtest boards only).
            Every chip-playing arm plays its Wildcard exactly there
            (``apply_wildcard_pin``: forced once inside the horizon, the pin
            wins collisions) and a window with no pinned week plays none.
            ``off`` ignores it. ``None`` (default) leaves every arm as is.
        draft_seed: Optional seed (backtests only) for a noisy GW1 draft
            (``fplt.optimise.draft_noise``): the draft squad is solved
            chips-off on forecasts times a per-(seed, season, player) factor,
            so every arm drafts the same squad; its XI / captain and every
            later week use the real forecasts. ``None`` (default) keeps the
            planner's own draft.
        draft_noise: Optional noise scale override (default: config).
        squad_states_log: Optional mutable map filled with the squad entering
            each deadline (bank, selling prices at that deadline's prices),
            e.g. for the ``feasible`` Free Hit gain in chip calibration.
        wildcard_hold: Optional Wildcard hold value (``TERMINAL_VALUE_ARMS``
            only): adds ``wildcard_terminal_values`` to the MILP's chip
            terminal values each deadline. ``None`` leaves the Wildcard
            without one, as before.

    Returns:
        A frame matching ``DecisionSchema``.

    Raises:
        ValueError: A week has no candidates, the squad rules cannot be met,
            ``mean_gw_delta`` is set without ``store``, or ``chip_arm`` is
            a ``HOLD_GATE_ARMS`` arm without ``chip_hold_gate`` (or with
            precomputed ``chip_windows``) or another arm with it,
            ``forecast`` with precomputed ``chip_windows``, or
            ``pin_wildcard`` fails ``validate_wildcard_pin``, or
            ``wildcard_hold`` is set for an arm outside ``TERMINAL_VALUE_ARMS``.
        WildcardHoldError: ``wildcard_hold`` was calibrated for a shorter
            horizon than ``horizon``.
        DraftNoiseError: ``draft_seed`` with bad noise or on a run that does
            not draft at GW1 from an empty squad.
        ChipTerminalValueError: ``valued`` / ``forecast_valued`` and a
            horizon week has no forecasts made at its deadline.
        OutputSanityError: ``actuals`` or a played GW total breaks a hard
            bound in ``fplt.optimise.sanity`` (checked before returning).
        MissingForecastsError: A non-blank deadline has no forecasts
            (``require_forecasts``; blanks need ``fixtures`` to be exempt),
            checked before the first solve.
    """
    if chip_arm not in _CHIP_ARMS:
        raise ValueError(f"unknown chip_arm {chip_arm!r}")
    needs_gate = chip_arm in HOLD_GATE_ARMS
    if needs_gate != (chip_hold_gate is not None) or (
        needs_gate and chip_windows is not None
    ):
        raise ValueError(
            f"chip_arm={chip_arm!r} needs chip_hold_gate and no precomputed "
            "chip_windows when it is 'gated', 'valued' or 'forecast_valued'; "
            "chip_hold_gate needs chip_arm='gated', 'valued' or "
            f"'forecast_valued' (got chip_arm={chip_arm!r})"
        )
    if chip_arm == "forecast" and chip_windows is not None:
        raise ValueError(
            "chip_arm='forecast' schedules its windows each deadline; got "
            "precomputed chip_windows"
        )
    _require_wildcard_hold_arm(wildcard_hold, chip_arm)
    method = _normalize_price_forecast_method(price_forecast_method)
    if method == "mean_gw_delta" and store is None:
        raise ValueError("mean_gw_delta price forecasts require a DataStore")
    rules_season = chip_rules_season if chip_rules_season is not None else season
    rules = ChipRules.for_season(rules_season) if chip_arm != "off" else None
    pin = (
        None
        if pin_wildcard is None
        else validate_wildcard_pin(
            pin_wildcard,
            ChipRules.for_season(rules_season),
            gameweeks=gameweeks,
            draft_gw=gameweeks[0] if gameweeks and not state.owned else None,
        )
    )
    draft = resolve_draft_noise(draft_seed, draft_noise)
    if draft is not None:
        require_seeded_draft_start(gameweeks, owned=len(state.owned))
    static_windows = _static_windows_for_arm(chip_arm, chip_windows=chip_windows)
    # Rule-based and optimised windows are rebuilt at every deadline from
    # what that deadline can see; precomputed ``chip_windows`` stay fixed.
    schedule_each_week = chip_arm != "off" and chip_windows is None
    current = _ensure_chip_inventory(state, rules) if rules is not None else state
    require_forecasts(
        predictions,
        model_id=model_id,
        season=season,
        gameweeks=gameweeks,
        fixtures=fixtures,
        fixture_cutoffs=fixture_cutoffs,
    )
    scored = _actuals(actuals)
    check_player_gw_actuals(scored, season)
    rows: list[dict[str, object]] = []
    prior_plan: GameweekPlan | None = None
    for gameweek in gameweeks:
        window = horizon_gameweeks(gameweek, horizon)
        pool = candidates.filter(pl.col("gw") == gameweek).drop("gw")
        if pool.is_empty():
            raise ValueError(f"no candidates for gw {gameweek}")
        # As-of sell-on refresh; optional within-horizon list forecasts below.
        current = apply_market_prices(current, market_prices_from_candidates(pool))
        if squad_states_log is not None:
            squad_states_log[gameweek] = current
        # A seeded draft picks its squad chips-off, so every arm drafts alike.
        seeded = draft is not None and gameweek == gameweeks[0]
        chips_on = chip_arm != "off" and not seeded
        active_windows = None if seeded else static_windows
        terminal: dict[ChipGrant, float] | None = None
        if schedule_each_week and not seeded:
            rules = require_not_none(rules, what="rules")
            visible = _visible_fixtures(fixtures, fixture_cutoffs, gameweek)
            with timed_phase("plan/chips"):
                if chip_arm == "rule_based":
                    active_windows = _rule_based_windows(
                        fixtures=visible,
                        season=season,
                        rules=rules,
                        as_of_gw=gameweek,
                        predictions=predictions,
                        state=current,
                        gameweeks=gameweeks,
                    )
                else:
                    active_windows = _scheduled_windows(
                        fixtures=visible,
                        season=season,
                        rules=rules,
                        as_of_gw=gameweek,
                        short_horizon=len(window),
                        predictions=predictions,
                        pool=pool,
                        state=current,
                        gameweeks=gameweeks,
                        force_play=force_play,
                        hold_gate=chip_hold_gate if chip_arm == "gated" else None,
                        forecast_scores=chip_arm in FORECAST_SCORE_ARMS,
                    )
                if chip_arm in TERMINAL_VALUE_ARMS:
                    terminal = _valued_terminal_values(
                        fixtures=visible,
                        season=season,
                        rules=rules,
                        horizon=window,
                        predictions=predictions,
                        pool=pool,
                        state=current,
                        hold_gate=chip_hold_gate,
                    )
                    terminal = _with_wildcard_hold(
                        terminal,
                        wildcard_hold,
                        rules=rules,
                        inventory=current.chips,
                        horizon=window,
                    )
        if pin is not None and active_windows is not None:
            active_windows = apply_wildcard_pin(
                active_windows,
                pin,
                rules=require_not_none(rules, what="rules"),
                as_of_gw=gameweek,
                inventory=current.chips,
            )
        if active_windows is not None:
            logger.info(
                "chip windows gw=%s %s",
                gameweek,
                format_chip_use_windows(active_windows),
            )
            if chip_windows_log is not None:
                chip_windows_log[gameweek] = active_windows
        forecast = _price_forecast_for_deadline(
            method=method,
            store=store,
            season=season,
            gameweek=gameweek,
            pool=pool,
            horizon=len(window),
        )
        started = time.perf_counter()
        scenarios = scenario_for_gw(gameweek) if scenario_for_gw is not None else None
        points = _window_points(predictions, gameweek, window)
        solved = plan_squad(
            pool,
            perturb_draft_points(points, draft, season=season)
            if seeded and draft is not None
            else points,
            current,
            initial=not current.owned,
            horizon=len(window),
            season=season if chips_on else None,
            gameweeks=window if chips_on else None,
            chip_windows=active_windows if chips_on else None,
            chip_rules_season=rules_season if chips_on else None,
            chip_terminal_values=terminal,
            warm_start=prior_plan,
            lineup_reopt=lineup_reopt and not seeded,
            scenarios=scenarios,
            price_forecast=forecast,
            highs_options=highs_options,
            step_weights=None if step_weights is None else step_weights[: len(window)],
            shrinkage=shrinkage,
            objective=objective,
            risk_lambda=risk_lambda,
        )
        if seeded:
            solved = restore_draft_forecasts(
                solved, points, lineup_reopt=lineup_reopt, scenarios=scenarios
            )
        logger.info(
            "simulate gw=%s arm=%s horizon=%s pool=%s elapsed=%.2fs points=%.1f",
            gameweek,
            chip_arm,
            len(window),
            pool.height,
            time.perf_counter() - started,
            solved.points,
        )
        rows.extend(_decision_rows(solved, scored, model_id, season, gameweek))
        current = _advance(current, solved, pool, gameweek=gameweek, rules=rules)
        prior_plan = solved
    if not rows:
        return _empty_decisions()
    # Explicit schema: early null chips must not freeze the column as Null
    # before a later GW writes e.g. "bboost" (polars infer_schema_length).
    frame = _decisions(pl.DataFrame(rows, schema=_empty_decisions().schema))
    check_squad_gw_points(frame, scored)
    return frame


def read_decisions(root: Path) -> pl.DataFrame:
    """Load ``ledger/decisions/part.parquet``, or an empty decision frame."""
    path = root / "ledger" / "decisions" / "part.parquet"
    if not path.exists():
        return _empty_decisions()
    return _decisions(pl.read_parquet(path))


def read_chip_windows(root: Path) -> pl.DataFrame:
    """Load ``ledger/chip_windows/part.parquet``, or an empty typed frame."""
    path = root / "ledger" / "chip_windows" / "part.parquet"
    if not path.exists():
        return _empty_chip_windows()
    return _chip_windows(pl.read_parquet(path))


def write_chip_windows(
    root: Path,
    *,
    model_id: str,
    season: str,
    windows_by_gw: dict[int, ChipUseWindows],
) -> Path:
    """Append per-deadline chip-window rows, replacing matching keys.

    Args:
        root: Data directory that contains ``ledger/``.
        model_id: Decision-ledger model id (may include ``::chip_*``).
        season: Season label.
        windows_by_gw: Deadlines → ``ChipUseWindows`` to persist.

    Returns:
        ``ledger/chip_windows/part.parquet``.
    """
    path = root / "ledger" / "chip_windows" / "part.parquet"
    if not windows_by_gw:
        return path
    rows = [
        {
            "model_id": model_id,
            "season": season,
            "gw": gameweek,
            **_chip_windows_row(windows),
        }
        for gameweek, windows in sorted(windows_by_gw.items())
    ]
    frame = _chip_windows(pl.DataFrame(rows, schema=_empty_chip_windows().schema))

    def merge(existing: pl.DataFrame | None) -> pl.DataFrame:
        if existing is None:
            return frame
        keys = frame.select("model_id", "season", "gw")
        kept = existing.join(
            keys, on=["model_id", "season", "gw"], how="anti", validate="m:m"
        )
        return pl.concat([kept, frame], how="diagonal_relaxed")

    update_parquet(path, merge)
    return path


def write_decisions(root: Path, frame: pl.DataFrame) -> Path:
    """Append decisions, keeping the latest row for each player-gameweek.

    Args:
        root: Data directory that contains ``ledger/``.
        frame: Rows matching ``DecisionSchema``.

    Returns:
        ``ledger/decisions/part.parquet``.
    """
    path = root / "ledger" / "decisions" / "part.parquet"
    if frame.is_empty():
        return path
    checked = _decisions(frame)

    def merge(existing: pl.DataFrame | None) -> pl.DataFrame:
        if existing is None:
            return checked
        combined = pl.concat([existing, checked], how="vertical_relaxed").unique(
            subset=["model_id", "season", "gw", "player_key"],
            keep="last",
        )
        return _decisions(combined)

    # Locked + atomic: concurrent runs sharing a data dir keep every row.
    update_parquet(path, merge)
    return path


def resolve_squad_state(
    view: PITView,
    *,
    entry_json: Path | None = None,
    event: int | None = None,
    as_of_gw: int | None = None,
    settings: Settings | None = None,
    load_team: TeamLoader | None = None,
    load_public: PublicSquadLoader | None = None,
) -> ResolvedSquad:
    """Build squad state from YAML, optional entry JSON, or the live FPL team.

    Preference order:

    1. ``entry_json`` when provided (CLI ``--entry-json``).
    2. When ``FPLT_ENTRY_ID`` is set:
       a. Token present and ``my-team`` succeeds → use it
          (authoritative). Also derive ``public_squad_state`` and log a
          WARNING on bank / FT / selling-price mismatch.
       b. No token, or ``my-team`` raises 401/403/expired →
          ``public_squad_state`` (selling prices, FTs, chips from public
          endpoints + PIT). Logs INFO with ``source=public``.
    3. Otherwise the YAML draft (empty ``owned`` is an initial squad).

    Free transfers from ``my-team`` or the public derivation replace the YAML
    value when they fit ``ft_bank_cap``. Public derivation also replaces chip
    inventory from ``history.chips``. ``fplt apply`` still needs a valid
    Bearer token.

    When ``as_of_gw`` is set on the live / public path, the public derivation
    is loaded first and a ``PastGameweekSquadError`` is raised if
    ``as_of_gw <= last_finished`` so a past deadline cannot silently reuse
    the current squad (#381).

    Args:
        view: Point-in-time view used to map FPL element ids to ``player_key``
            and to price never-transferred-in players.
        entry_json: Optional picks JSON path. Wins over the live entry.
        event: Finished gameweek hint for ``load_current_team``; ignored by
            ``public_squad_state`` (uses last finished from history). Defaults
            to ``as_of_gw`` when omitted.
        as_of_gw: Deadline being planned. When set with a live entry, must be
            strictly after the entry's ``last_finished``.
        settings: Process settings; defaults to ``get_settings()``.
        load_team: Injectable ``load_current_team`` (for tests).
        load_public: Injectable ``public_squad_state`` (for tests).

    Returns:
        ``ResolvedSquad`` ready for ``plan_squad`` / ``run_plan``, including
        ``source`` (``yaml`` / ``entry_json`` / ``my_team`` / ``public``).

    Raises:
        FPLAPIError: Live / public load fails when ``entry_id`` is set.
        KeyError: A pick's element has no ``player_key`` in ``view``.
        PastGameweekSquadError: ``as_of_gw`` is a finished GW on the live squad.
        ValueError: An entry payload is malformed or lacks selling prices.
    """
    state = load_squad_state()
    keys = _element_keys(view)
    if entry_json is not None:
        logger.info("resolving squad from entry_json=%s", entry_json)
        payload = json.loads(entry_json.read_text(encoding="utf-8"))
        resolved = apply_entry_picks(state, payload, keys)
        logger.info(
            "squad from JSON: owned=%s bank=%s",
            len(resolved.owned),
            resolved.bank,
        )
        return ResolvedSquad(state=resolved, source="entry_json")

    cfg = settings if settings is not None else get_settings()
    if cfg.entry_id is None:
        logger.info(
            "no FPLT_ENTRY_ID; using YAML squad (owned=%s bank=%s)",
            len(state.owned),
            state.bank,
        )
        return ResolvedSquad(state=state, source="yaml")

    event_hint = event if event is not None else as_of_gw
    logger.info(
        "resolving squad via FPL API entry_id=%s event=%s as_of_gw=%s",
        cfg.entry_id,
        event_hint,
        as_of_gw,
    )
    public_loader = public_squad_state if load_public is None else load_public
    # Always derive public first when as_of_gw is set so we can refuse a past
    # GW before my-team / public application (#381).
    public: PublicSquadState | None = None
    if as_of_gw is not None:
        public = public_loader(cfg.entry_id, view, cfg)
        if as_of_gw <= public.last_finished:
            raise PastGameweekSquadError(as_of_gw, public.last_finished)

    token_set = bool(secret_value(cfg.fpl_api_token))
    if token_set:
        loader = load_current_team if load_team is None else load_team
        try:
            team = loader(event=event_hint, settings=cfg)
        except FPLAPIError as exc:
            if not is_auth_failure(exc):
                raise
            logger.info(
                "my-team unauthorized (entry_id=%s); using public_squad_state",
                cfg.entry_id,
            )
            return _from_public(
                state,
                view,
                cfg,
                keys,
                public_loader=public_loader,
                public=public,
            )
        if team.source == "my_team":
            return _from_my_team(
                state,
                team,
                view,
                cfg,
                keys,
                public_loader=public_loader,
                public=public,
            )
        # Token present but current_team fell back to raw entry_picks (no
        # selling prices) — rebuild via the public derivation.
        logger.info(
            "token present but squad source=%s; using public_squad_state",
            team.source,
        )
        return _from_public(
            state,
            view,
            cfg,
            keys,
            public_loader=public_loader,
            public=public,
        )

    logger.info(
        "no FPL token; using public_squad_state entry_id=%s",
        cfg.entry_id,
    )
    return _from_public(
        state,
        view,
        cfg,
        keys,
        public_loader=public_loader,
        public=public,
    )


@binds_timing_artifacts()
def run_plan(
    data_dir: Path,
    model_name: str,
    season: str,
    gameweek: int,
    horizon: int,
    entry_json: Path | None = None,
    squad: SquadState | None = None,
    *,
    squad_source: str | None = None,
    chip_arm: ChipArm = DEFAULT_LIVE_CHIP_ARM,
    chip_rules_season: str | None = None,
    chip_hold_gate_path: Path | None = None,
    force_play: bool = True,
    price_forecast_method: PriceForecastMethod | None = (
        DEFAULT_LIVE_PRICE_FORECAST_METHOD
    ),
    step_weights: Sequence[float] | None = None,
    joint_scenarios: bool = False,
    n_scenario_sims: int | None = None,
    shrinkage: float = 0.0,
    objective: PlannerObjectiveName = "mean",
    risk_lambda: float = 0.0,
    wildcard_value: bool = False,
    wildcard_hold_path: Path | None = None,
    run_kind: str = "adhoc",
    checkpoint: str | None = None,
    line: str | None = None,
    squad_mode: str | None = None,
    parent_run_id: str | None = None,
    build_id: str | None = None,
    fp: str | None = None,
    prod_tag: str | None = None,
    purpose: str | None = None,
) -> tuple[GameweekPlan, Path, str, str]:
    """Build a plan from the ledger and write a plan run (``runs/`` only).

    When ``squad`` is omitted, squad state comes from ``resolve_squad_state``:
    ``entry_json`` if provided, else the live / public team when
    ``FPLT_ENTRY_ID`` is set, else the YAML draft. The resolved
    ``squad_source`` is written to the plan run manifest tags.

    Chip policy defaults to ``DEFAULT_LIVE_CHIP_ARM`` (``valued``): the
    season chip scheduler rebuilds ``ChipUseWindows`` for this deadline, then
    the short-horizon MILP chooses under ``ChipRules`` with the hold gate's
    values as chip terminal values (``chip_terminal_values``), read from
    ``DEFAULT_LIVE_CHIP_HOLD_GATE`` unless ``chip_hold_gate_path`` is given.
    Pass ``chip_arm="optimised"`` for the same scheduler without terminal
    values (live before 2026-12-13), ``chip_arm="off"`` for the pre-C6
    chips-off path, ``chip_arm="gated"`` (opt-in) for the scheduler with the
    points hold gate on BB / TC / FH, ``chip_arm="forecast"`` (opt-in) for
    BB / FH weeks scored from the deadline's forecasts, or
    ``chip_arm="forecast_valued"`` (opt-in) for ``forecast``'s scheduler with
    ``valued``'s terminal values.

    Re-planning the same key creates a new plan run; readers use the newest.

    Args:
        data_dir: Root that contains ``staged/`` and receives ``runs/``.
        model_name: YAML spec name.
        season: Season to plan.
        gameweek: Deadline to plan from.
        horizon: Weeks to look ahead, capped at gameweek 38.
        entry_json: Optional ``entry/{id}/event/{gw}/picks`` payload. It
            replaces the owned squad and the bank when ``squad`` is omitted.
        squad: Pre-resolved squad state (e.g. from ``resolve_squad_state``).
            When set, ``entry_json`` and ``FPLT_ENTRY_ID`` are ignored.
        squad_source: Provenance tag when ``squad`` is pre-resolved
            (``my_team`` / ``public`` / ``yaml`` / ``entry_json``). Recorded
            on the plan run manifest; ignored when ``squad`` is omitted
            (taken from ``resolve_squad_state`` instead).
        chip_arm: Chip policy (default ``optimised`` for live / automation).
            ``HOLD_GATE_ARMS`` (``gated`` / ``valued`` / ``forecast_valued``)
            load the hold gate before any planning work.
        chip_rules_season: Chip-rules year when chips are on. Defaults to
            ``season``.
        chip_hold_gate_path: Hold-gate calibration for ``chip_arm="gated"``
            or ``"forecast_valued"`` (default
            ``configs/optimise/chip_hold_gate.yaml``) or
            ``"valued"`` (default ``DEFAULT_LIVE_CHIP_HOLD_GATE``, see
            ``live_chip_hold_gate_path``);
            only valid with those arms.
        force_play: When true (default), the optimised scheduler force-packs
            remaining half-window chips. Pass false for ablations
            (``fplt plan --no-force-play``). Does not change the live default.
        price_forecast_method: Within-horizon list-price forecast. Defaults to
            ``DEFAULT_LIVE_PRICE_FORECAST_METHOD`` (``mean_gw_delta`` after
            the FDB-218 keep). Pass ``None`` / ``flat`` for as-of-only prices.
        step_weights: Optional per-step objective weights (skill shrink
            ablation). ``None`` keeps geometric ``SquadState.decay``.
        joint_scenarios: When true, fit the model and pass joint MC samples
            into step-0 lineup SAA (FDB-241; opt-in until a keep flip).
        n_scenario_sims: Draw count for joint SAA.
        shrinkage: EB prior strength κ (``PlannerSpec.shrinkage``).
        objective: ``mean`` or ``mean_minus_sd`` (``PlannerSpec.objective``).
        risk_lambda: λ for mean − λ·sd (``PlannerSpec.risk_lambda``).
        wildcard_value: Opt-in (default off; automation never sets it).
            After the plan is solved, measure the Wildcard's forecast gain
            with ``measure_wildcard_value`` (two more solves over up to
            ``DEFAULT_WILDCARD_VALUE_HORIZON`` weeks) and show it in the
            chip outlook's Wildcard row for this deadline. The plan itself
            is unchanged. Needs chips on and a Wildcard playable now.
        run_kind: Dual-write run kind (``adhoc`` or ``official``).
        checkpoint: Ops checkpoint label for official runs.
        line: Official line name when ``run_kind="official"``.
        squad_mode: ``real`` / ``virtual`` for official plan runs.
        parent_run_id: Predict run id this plan reads.
        build_id: Curated build id recorded on the plan run (#346).
        fp: Run fingerprint for skip-if-done (#346).
        prod_tag: Moving ops tag label when known.
        purpose: Optional free-text purpose (e.g. ``fingerprint`` for #374).

    Returns:
        The plan, the plan-run ``report.md`` path, the markdown report, and
        the plan ``run_id``.

    Raises:
        KeyError: The spec name or the gameweek is unknown.
        FPLAPIError: Live load fails when ``FPLT_ENTRY_ID`` is set and no
            ``entry_json`` / ``squad`` was provided.
        FileNotFoundError: A ``HOLD_GATE_ARMS`` arm and the calibration
            file is missing.
        ChipGateConfigError: A ``HOLD_GATE_ARMS`` arm and a chip-rules
            window has no quantiles.
        ChipTerminalValueError: ``valued`` / ``forecast_valued`` and a
            horizon week has no forecasts made at this deadline.
        ValueError: This deadline has no predictions, a horizon week is
            missing or all zero, a week covers fewer than half the
            candidates, ``chip_arm`` is unknown, ``chip_hold_gate_path`` is
            set without a ``HOLD_GATE_ARMS`` arm, or chips lack staged fixtures,
            or ``wildcard_value`` is set with ``chip_arm="off"``.
        WildcardUnavailableError: ``wildcard_value`` and no Wildcard can be
            played this deadline (raised before solving).
        WildcardHorizonError: ``wildcard_value`` and the forecasts or
            ``step_weights`` do not cover the measurement horizon.
        WildcardHoldError: ``wildcard_hold_path`` was calibrated for a
            shorter horizon than ``horizon``.
    """
    if chip_arm not in _CHIP_ARMS:
        raise ValueError(
            f"unknown chip_arm {chip_arm!r} for run_plan: supports {list(_CHIP_ARMS)}"
        )
    wildcard_hold = (
        None if wildcard_hold_path is None else load_wildcard_hold(wildcard_hold_path)
    )
    _require_wildcard_hold_arm(wildcard_hold, chip_arm)
    if wildcard_value and chip_arm == "off":
        raise ValueError("wildcard_value needs chips on (chip_arm != 'off')")
    if chip_hold_gate_path is not None and chip_arm not in HOLD_GATE_ARMS:
        raise ValueError(
            "chip_hold_gate_path needs chip_arm='gated', 'valued' or "
            "'forecast_valued' "
            f"(got chip_arm={chip_arm!r})"
        )
    # Fail on a missing / uncovered calibration before any planning work.
    try:
        hold_gate = gated_arm_gate(
            [chip_arm],
            chip_rules_season if chip_rules_season is not None else season,
            live_chip_hold_gate_path(chip_arm, chip_hold_gate_path),
        )
    except ChipGateConfigError as exc:
        if chip_hold_gate_path is not None or chip_arm != DEFAULT_LIVE_CHIP_ARM:
            raise
        # The live default was not asked for by name: say how to plan a
        # season whose chip rules the live hold gate was not fitted for.
        raise ChipGateConfigError(
            f"{exc}; the default chip arm {chip_arm!r} needs them to plan "
            f"{season}: pass chip_arm='optimised' (--chip-arm optimised) to "
            "plan without chip values"
        ) from exc
    if hold_gate is not None:
        logger.info(
            "chip hold gate centre=%s margin=%s", hold_gate.centre, hold_gate.margin
        )
    logger.info(
        "run_plan model=%s season=%s gw=%s horizon=%s chip_arm=%s force_play=%s "
        "joint_scenarios=%s price_forecast=%s skill_shrink=%s",
        model_name,
        season,
        gameweek,
        horizon,
        chip_arm,
        force_play,
        joint_scenarios,
        price_forecast_method,
        step_weights is not None,
    )
    plan_timings = TimingSession()
    plan_run_id = ""
    with timing_session(plan_timings):
        with timed_phase("plan/setup"):
            spec = load_model_specs()[model_name]
            store = DataStore(data_dir)
            view = PITData(store).view(GWKey(season, gameweek))
            resolved_source = squad_source
            if squad is not None:
                state = squad
                logger.info("using pre-resolved squad (owned=%s)", len(state.owned))
            else:
                resolved = resolve_squad_state(
                    view,
                    entry_json=entry_json,
                    event=gameweek,
                    as_of_gw=gameweek,
                )
                state = resolved.state
                resolved_source = resolved.source
            window = horizon_gameweeks(gameweek, horizon)
            candidates = candidates_as_of(view)
            ledger = read_predictions(data_dir)
            points = points_from_ledger(ledger, spec.model_id, season, gameweek, window)
            logger.info(
                "optimiser inputs: candidates=%s prediction_rows=%s "
                "window=%s initial=%s",
                candidates.height,
                points.height,
                window,
                not state.owned,
            )
            _require_usable_points(
                points,
                candidates,
                window,
                model_name,
                blank=_blank_gameweeks(view, season, window),
            )
            state = apply_market_prices(
                state, market_prices_from_candidates(candidates)
            )
            rules_season = (
                chip_rules_season if chip_rules_season is not None else season
            )
            plan_season: str | None = None
            plan_gameweeks: list[int] | None = None
            plan_windows: ChipUseWindows | None = None
            plan_rules_season: str | None = None
            plan_terminal: dict[ChipGrant, float] | None = None
            # The ``gated`` scheduler uses the gate; ``TERMINAL_VALUE_ARMS``
            # use it only for the MILP's terminal values.
            scheduler_gate = hold_gate if chip_arm == "gated" else None
        if chip_arm != "off":
            with timed_phase("plan/chips"):
                rules = ChipRules.for_season(rules_season)
                state = _ensure_chip_inventory(state, rules)
                if wildcard_value:
                    # Fail before any solve when there is nothing to measure.
                    require_wildcard_playable(rules, state, gameweek)
                # Deadline-visible captures only: later rearrangements stay hidden.
                fixtures = (
                    view.table("fixtures").filter(pl.col("season") == season).collect()
                )
                predictions = _prediction_rows(ledger, spec.model_id, season)
                rest_of_season = list(range(gameweek, 39))
                if chip_arm in (
                    "optimised",
                    "gated",
                    "valued",
                    "forecast",
                    "forecast_valued",
                ):
                    plan_windows = _scheduled_windows(
                        fixtures=fixtures,
                        season=season,
                        rules=rules,
                        as_of_gw=gameweek,
                        short_horizon=len(window),
                        predictions=predictions,
                        pool=candidates,
                        state=state,
                        gameweeks=rest_of_season,
                        force_play=force_play,
                        hold_gate=scheduler_gate,
                        forecast_scores=chip_arm in FORECAST_SCORE_ARMS,
                    )
                else:
                    plan_windows = _rule_based_windows(
                        fixtures=fixtures,
                        season=season,
                        rules=rules,
                        as_of_gw=gameweek,
                        predictions=predictions,
                        state=state,
                        gameweeks=rest_of_season,
                    )
                if chip_arm in TERMINAL_VALUE_ARMS:
                    plan_terminal = _valued_terminal_values(
                        fixtures=fixtures,
                        season=season,
                        rules=rules,
                        horizon=window,
                        predictions=predictions,
                        pool=candidates,
                        state=state,
                        hold_gate=hold_gate,
                    )
                    plan_terminal = _with_wildcard_hold(
                        plan_terminal,
                        wildcard_hold,
                        rules=rules,
                        inventory=state.chips,
                        horizon=window,
                    )
                plan_season = season
                plan_gameweeks = window
                plan_rules_season = rules_season
        if plan_windows is not None:
            logger.info(
                "chip windows gw=%s %s",
                gameweek,
                format_chip_use_windows(plan_windows),
            )
            write_chip_windows(
                data_dir,
                model_id=chip_arm_model_id(spec.model_id, chip_arm)
                if chip_arm != "off"
                else spec.model_id,
                season=season,
                windows_by_gw={gameweek: plan_windows},
            )
        forecast = _price_forecast_for_deadline(
            method=_normalize_price_forecast_method(price_forecast_method),
            store=store,
            season=season,
            gameweek=gameweek,
            pool=candidates,
            horizon=len(window),
        )
        scenarios = None
        if joint_scenarios:
            from fplt.optimise.scenarios import (
                DEFAULT_SAA_SIMS,
                joint_scenarios_for_deadline,
            )

            scenarios = joint_scenarios_for_deadline(
                spec,
                data_dir,
                season,
                gameweek,
                n_sims=DEFAULT_SAA_SIMS if n_scenario_sims is None else n_scenario_sims,
            )
        solved = plan_squad(
            candidates,
            points,
            state,
            initial=not state.owned,
            horizon=len(window),
            season=plan_season,
            gameweeks=plan_gameweeks,
            chip_windows=plan_windows,
            chip_rules_season=plan_rules_season,
            chip_terminal_values=plan_terminal,
            scenarios=scenarios,
            price_forecast=forecast,
            step_weights=None if step_weights is None else step_weights[: len(window)],
            shrinkage=shrinkage,
            objective=objective,
            risk_lambda=risk_lambda,
        )
        measured = None
        if wildcard_value:
            with timed_phase("plan/wildcard_value"):
                measured = _measure_wildcard(
                    view=view,
                    store=store,
                    ledger=ledger,
                    model_id=spec.model_id,
                    candidates=candidates,
                    state=state,
                    chip_rules_season=rules_season,
                    price_forecast_method=price_forecast_method,
                    step_weights=step_weights,
                    shrinkage=shrinkage,
                    objective=objective,
                    risk_lambda=risk_lambda,
                )
        with timed_phase("plan/write"):
            table = plan_table(solved, spec.model_id, season, gameweek, window)
            names = _player_names(view)
            report = render_report(solved, season, window, names=names)
            if plan_windows is not None:
                windows_line = format_chip_use_windows(plan_windows)
                report = f"{report}\n\n## Chip windows\n\n{windows_line}\n"
                report += _chip_outlook_section(
                    view=view,
                    ledger=ledger,
                    model_id=spec.model_id,
                    rules=ChipRules.for_season(rules_season),
                    state=state,
                    candidates=candidates,
                    windows=plan_windows,
                    horizon=window,
                    plan_chips=list(solved.chips),
                    hold_gate=scheduler_gate,
                    wildcard=measured,
                    value_gate=hold_gate if chip_arm in TERMINAL_VALUE_ARMS else None,
                )
            report = _with_explain_sections(
                report,
                solved=solved,
                state=state,
                candidates=candidates,
                data_dir=data_dir,
                model_id=spec.model_id,
                season=season,
                gameweek=gameweek,
                names=names,
            )
            from fplt.schemas.manifests import RunKind, SquadMode

            plan_run = write_plan_run(
                data_dir,
                spec=spec,
                as_of=GWKey(season, gameweek),
                deadline_utc=store.deadline(GWKey(season, gameweek)),
                horizon=len(window),
                frame=table,
                kind=cast(RunKind, run_kind),
                checkpoint=checkpoint,
                line=line,
                squad_mode=cast(SquadMode | None, squad_mode),
                parent_run_id=parent_run_id,
                purpose=purpose or "",
                build_id=build_id,
                fp=fp,
                prod_tag=prod_tag,
                tags=(
                    {"squad_source": resolved_source}
                    if resolved_source is not None
                    else None
                ),
                report_md=report,
            )
            plan_run_id = plan_run.run_id
            path = run_dir(data_dir, plan_run_id) / "report.md"
            logger.info("wrote plan run_id=%s", plan_run_id)
    meta = {
        "model": model_name,
        "season": season,
        "gw": gameweek,
        "horizon": horizon,
        "chip_arm": chip_arm,
    }
    logger.info(format_kind_summary("plan", plan_timings, meta=meta))
    write_timing_record("plan", plan_timings, meta=meta)
    logger.info(
        "plan written run_id=%s path=%s hits=%s points=%.2f chips=%s",
        plan_run_id,
        path,
        solved.hits,
        solved.points,
        solved.chips,
    )
    return solved, path, report, plan_run_id


def _with_explain_sections(
    report: str,
    *,
    solved: GameweekPlan,
    state: SquadState,
    candidates: pl.DataFrame,
    data_dir: Path,
    model_id: str,
    season: str,
    gameweek: int,
    names: dict[int, str],
) -> str:
    """Append decision / forecast / depth explain blocks when possible.

    Decision baseline failures no longer drop the forecast board: soft-fail
    lives inside ``build_decision_explain`` / ``explain_plan_markdown``. A
    missing prediction ledger still skips the whole append.
    """
    from fplt.data.pit import PITData
    from fplt.data.store import DataStore
    from fplt.models.spec import load_model_specs
    from fplt.optimise.explain import (
        append_explain_sections,
        explain_plan_markdown,
        load_layered_explain_parts,
        load_plan_stored_depth,
    )
    from fplt.scoring.rules import Rules
    from fplt.types import GWKey

    ledger = read_predictions(data_dir)
    preds = ledger.filter(
        (pl.col("model_id") == model_id)
        & (pl.col("as_of_season") == season)
        & (pl.col("as_of_gw") == gameweek)
        & (pl.col("target_season") == season)
        & (pl.col("target_gw") == gameweek)
    )
    if preds.is_empty():
        logger.warning(
            "explain sections skipped: no predictions for model_id=%s %s GW%s",
            model_id,
            season,
            gameweek,
        )
        return report
    store = DataStore(data_dir)
    view = PITData(store).view(GWKey(season, gameweek))
    model_name: str | None = None
    for name, spec in load_model_specs().items():
        if spec.model_id == model_id:
            model_name = name
            break
    step0 = solved.picks.filter(pl.col("step") == 0)["player_key"].to_list()
    stored_depth = (
        load_plan_stored_depth(
            data_dir,
            model_name=model_name,
            season=season,
            gameweek=gameweek,
            player_keys=[int(key) for key in step0],
            predictions=preds,
        )
        if model_name is not None
        else None
    )
    parts = (
        load_layered_explain_parts(
            data_dir, model_name, season, gameweek, fit_if_missing=False
        )
        if model_name is not None and stored_depth is None
        else None
    )
    if stored_depth is None and parts is None:
        logger.warning(
            "plan depth unavailable for model_id=%s %s GW%s: no stored component "
            "tables and no loadable model artifact",
            model_id,
            season,
            gameweek,
        )
    try:
        explain = explain_plan_markdown(
            solved,
            state,
            candidates,
            preds,
            season=season,
            gameweek=gameweek,
            rules=Rules.for_season(season),
            names=names,
            view=view,
            parts=parts,
            stored_depth=stored_depth,
        )
    except (ValueError, KeyError) as exc:
        # Board build can still raise (e.g. missing columns); keep plan report.
        logger.warning("explain sections skipped: %s", exc)
        return report
    return append_explain_sections(report, decision=explain)


def _blank_gameweeks(view: PITView, season: str, gameweeks: list[int]) -> set[int]:
    """Horizon targets with no fixture at all as of ``view`` (league-wide blanks).

    Covers both shapes of a blank: no staged ``gameweeks`` row (vaastav, or an
    event FPL removed) and an event whose fixtures were all moved out. Uses
    the latest visible row per fixture, as the prediction universe does.
    """
    fixtures = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("season") == season)
        .select("gw")
        .unique()
        .collect()
    )
    scheduled = {int(gw) for gw in fixtures["gw"].to_list()}
    return {gw for gw in gameweeks if gw not in scheduled}


def _require_usable_points(
    points: pl.DataFrame,
    candidates: pl.DataFrame,
    gameweeks: list[int],
    model_name: str,
    *,
    blank: set[int] | frozenset[int] = frozenset(),
) -> None:
    """Reject a plan whose expected points are missing or all zero.

    Args:
        points: ``player_key``, ``step``, ``xpts`` from ``points_from_ledger``.
        candidates: Players who can be picked. Missing rows would score zero.
        gameweeks: Horizon targets in step order (``horizon_gameweeks``).
        model_name: Spec name used in the error.
        blank: Targets with no fixtures (``_blank_gameweeks``). Their step
            has no predictions by construction and stays in the plan as a
            zero-points week, so they are exempt from every check.

    Raises:
        ValueError: No rows, a non-blank week with no rows, a week of all
            zeros, or a week covering fewer than half the candidates.
    """
    if points.is_empty():
        raise ValueError(
            f"{model_name} has no predictions for this deadline; run fplt predict first"
        )
    present = {int(step) for step in points["step"].unique().to_list()}
    missing = [
        gameweek
        for step, gameweek in enumerate(gameweeks)
        if step not in present and gameweek not in blank
    ]
    if missing:
        label = ", ".join(str(gameweek) for gameweek in missing)
        raise ValueError(f"{model_name} has no predictions for gameweek {label}")
    if candidates.height == 0:
        return
    for step, gameweek in enumerate(gameweeks):
        if gameweek in blank:
            continue
        part = points.filter(pl.col("step") == step)
        peak = part.select(pl.col("xpts").abs().max()).item()
        if peak is None or float(peak) == 0.0:
            raise ValueError(
                f"{model_name} predictions for gameweek {gameweek} are all zero"
            )
        covered = (
            candidates.select("player_key")
            .join(
                part.select("player_key").unique(),
                on="player_key",
                how="inner",
                validate="1:1",
            )
            .height
        )
        if covered / candidates.height < _MIN_COVERAGE:
            missing_players = candidates.height - covered
            raise ValueError(
                f"{model_name} is missing predictions for {missing_players} of "
                f"{candidates.height} players in gameweek {gameweek}"
            )


@binds_timing_artifacts()
def run_decisions(
    data_dir: Path,
    model_name: str,
    season: str,
    from_gw: int,
    to_gw: int,
    horizon: int,
    *,
    chip_arm: ChipArm = "off",
    chip_rules_season: str | None = None,
    force_play: bool = True,
    lineup_reopt: bool = True,
    price_forecast_method: PriceForecastMethod | None = None,
    highs_options: HighsSolveOptions | None = None,
    step_weights: Sequence[float] | None = None,
    joint_scenarios: bool = False,
    n_scenario_sims: int | None = None,
    chip_hold_gate: ChipHoldGate | None = None,
    pin_wildcard: Sequence[int] | None = None,
    draft_seed: int | None = None,
    draft_noise: float | None = None,
) -> Path:
    """Simulate an optimal GW1 squad across a season and append the ledger.

    The yaml squad is ignored. The draft spends a 1000 budget and the first
    transfer window has one free transfer. Decay, the banking cap, and the
    hit cost still come from ``configs/squad_state.yaml``.

    Args:
        data_dir: Root that contains ``staged/`` and ``ledger/``.
        model_name: YAML spec name.
        season: Season to play.
        from_gw: First gameweek. Gameweek 1 is a draft when the state is empty.
        to_gw: Last gameweek, inclusive.
        horizon: Weeks each plan looks ahead.
        chip_arm: Chip policy for this run (default chips off).
        chip_rules_season: Chip-rules season when chips are on.
        force_play: Forwarded to the optimised chip scheduler (default true).
        lineup_reopt: Forwarded to ``plan_squad`` (default true; pass false
            for a raw-MILP lineup ablation).
        price_forecast_method: Within-horizon list-price forecast method
            (default off / as-of flat).
        highs_options: Forwarded to ``simulate_decisions`` / ``plan_squad``.
        step_weights: Optional per-step objective weights (skill shrink).
        joint_scenarios: When true, fit the model each deadline and pass
            joint MC samples into step-0 lineup SAA (FDB-241; opt-in).
        n_scenario_sims: Draw count for joint SAA (default
            ``DEFAULT_SAA_SIMS``).
        chip_hold_gate: Points hold gate; required for ``chip_arm='gated'``
            and ``'valued'``.
        pin_wildcard: Optional Wildcard pin (``simulate_decisions``). Rows,
            ``off`` included, go under ``pinned_wildcard_model_id``.
        draft_seed: Optional noisy GW1 draft seed (``simulate_decisions``).
            Rows, ``off`` included, go under ``replay_base_model_id``
            (``...::draft_seed_<seed>``, after any Wildcard pin).
        draft_noise: Optional draft noise scale override.

    Returns:
        The decision parquet path.

    Raises:
        KeyError: The spec name or a gameweek deadline is unknown.
        DraftNoiseError: ``draft_seed`` with bad noise or ``from_gw`` > 1.
        MissingForecastsError: The ledger has no forecasts for the spec's
            ``model_id`` at a non-blank deadline (checked before any solve).
        MissingRealisedPointsError: Staged stats show a forecast player
            played a replayed gameweek, but the ledger has no realised points
            for that appearance (``require_realised_points``, before any
            solve).
    """
    spec = load_model_specs()[model_name]
    seeded = resolve_draft_noise(draft_seed, draft_noise)
    squad_rules = load_squad_state()
    draft = squad_rules.model_copy(
        update={"owned": [], "bank": 1000, "free_transfers": 1}
    )
    rules_season = chip_rules_season if chip_rules_season is not None else season
    if chip_arm != "off":
        counts = empty_remaining()
        counts.update(ChipRules.for_season(rules_season).remaining_counts())
        draft = draft.model_copy(
            update={"chips": ChipInventory(remaining=counts, played=[])}
        )
    store = DataStore(data_dir)
    gameweeks = [key.gw for key in PITData(store).window(season, from_gw, to_gw)]
    if seeded is not None:
        require_seeded_draft_start(gameweeks, owned=0)
    pools = [
        candidates_as_of(PITData(store).view(GWKey(season, gw))).with_columns(
            pl.lit(gw).alias("gw")
        )
        for gw in gameweeks
    ]
    # Every arm passes fixtures + cutoffs: chips-off ignores them except to
    # exempt blank deadlines from ``require_forecasts``.
    cutoffs = fixture_cutoffs_for(store, season, gameweeks)
    ledger = read_predictions(data_dir)
    predictions = _prediction_rows(ledger, spec.model_id, season)
    actuals = _actual_rows(ledger, spec.model_id, season)
    fixtures = store.read("fixtures").filter(pl.col("season") == season)
    # Under the spec's own id (not the arm id) so the error can name an alias.
    require_forecasts(
        predictions,
        model_id=spec.model_id,
        season=season,
        gameweeks=gameweeks,
        fixtures=fixtures,
        fixture_cutoffs=cutoffs,
    )
    require_realised_points(
        ledger,
        store.read("player_fixture_stats"),
        model_id=spec.model_id,
        season=season,
        gameweeks=gameweeks,
    )
    # Chips-off keeps the historical model_id so existing boards stay stable.
    base_id = replay_base_model_id(
        spec.model_id, pin_wildcard=pin_wildcard, draft=seeded
    )
    ledger_id = base_id if chip_arm == "off" else chip_arm_model_id(base_id, chip_arm)
    windows_log: dict[int, ChipUseWindows] = {}
    scenario_for_gw = None
    if joint_scenarios:
        from fplt.optimise.scenarios import (
            DEFAULT_SAA_SIMS,
            make_joint_scenario_provider,
        )

        scenario_for_gw = make_joint_scenario_provider(
            spec,
            store,
            season,
            n_sims=DEFAULT_SAA_SIMS if n_scenario_sims is None else n_scenario_sims,
        )
    decision_timings = TimingSession()
    with timing_session(decision_timings):
        frame = simulate_decisions(
            pl.concat(pools),
            predictions,
            actuals,
            draft,
            model_id=ledger_id,
            season=season,
            gameweeks=gameweeks,
            horizon=horizon,
            chip_arm=chip_arm,
            chip_rules_season=chip_rules_season,
            fixtures=fixtures,
            fixture_cutoffs=cutoffs,
            force_play=force_play,
            lineup_reopt=lineup_reopt,
            chip_windows_log=windows_log,
            price_forecast_method=price_forecast_method,
            store=store,
            highs_options=highs_options,
            step_weights=step_weights,
            scenario_for_gw=scenario_for_gw,
            chip_hold_gate=chip_hold_gate,
            pin_wildcard=pin_wildcard,
            draft_seed=draft_seed,
            draft_noise=draft_noise,
        )
        path = write_decisions(data_dir, frame)
        if windows_log:
            write_chip_windows(
                data_dir,
                model_id=ledger_id,
                season=season,
                windows_by_gw=windows_log,
            )
    meta = {
        "model": model_name,
        "season": season,
        "n_gw": len(gameweeks),
        "horizon": horizon,
        "chip_arm": chip_arm,
        "draft_seed": draft_seed,
    }
    logger.info(format_kind_summary("decisions", decision_timings, meta=meta))
    write_timing_record("decisions", decision_timings, meta=meta)
    return path


def gated_arm_gate(
    arms: Sequence[ChipArm], chip_rules_season: str, path: Path | None
) -> ChipHoldGate | None:
    """Load the hold gate when ``arms`` include a ``HOLD_GATE_ARMS`` arm.

    Args:
        arms: Requested chip arms.
        chip_rules_season: Chip rules the gate-using arms will run under.
        path: Calibration YAML (``None``: the default config file).

    Returns:
        The validated gate, or ``None`` without a ``HOLD_GATE_ARMS`` arm.

    Raises:
        FileNotFoundError: A ``HOLD_GATE_ARMS`` arm is requested and the
            file is missing.
        ChipGateConfigError: A chip-rules window has no quantiles.
    """
    if not set(arms) & set(HOLD_GATE_ARMS):
        return None
    gate = load_chip_hold_gate(path)
    gate.require_windows(ChipRules.for_season(chip_rules_season))
    return gate


def live_chip_hold_gate_path(chip_arm: str, path: Path | None) -> Path | None:
    """Return the hold-gate file ``run_plan`` reads for ``chip_arm``.

    Args:
        chip_arm: The plan's chip arm.
        path: An explicit hold-gate file, or ``None``.

    Returns:
        ``path`` when given. Otherwise ``DEFAULT_LIVE_CHIP_HOLD_GATE`` under
        ``configs/optimise/`` for the live arm (``DEFAULT_LIVE_CHIP_ARM``),
        so a plan run with no chip arguments matches the unattended run,
        and ``None`` (the loader's default file) for every other arm.
    """
    if path is None and chip_arm == DEFAULT_LIVE_CHIP_ARM:
        return chip_hold_gate_config_path(DEFAULT_LIVE_CHIP_HOLD_GATE)
    return path


def run_chip_decision_board(
    data_dir: Path,
    models: list[str],
    season: str,
    from_gw: int,
    to_gw: int,
    horizon: int,
    *,
    arms: Sequence[ChipArm] = DEFAULT_CHIP_ARMS,
    chip_rules_season: str | None = None,
    simulate: bool = True,
    max_mean_ppg: float | None = None,
    force_play: bool = True,
    lineup_reopt: bool = True,
    price_forecast_method: PriceForecastMethod | None = None,
    highs_options: HighsSolveOptions | None = None,
    step_weights: Sequence[float] | None = None,
    joint_scenarios: bool = False,
    n_scenario_sims: int | None = None,
    chip_hold_gate_path: Path | None = None,
    pin_wildcard: Sequence[int] | None = None,
    draft_seed: int | None = None,
    draft_noise: float | None = None,
) -> pl.DataFrame:
    """Run the chip decision board and return a season scoreboard.

    Default arms are chips-off, rule-based landmarks, and optimised MILP
    chips; ``gated`` (optimised with the points hold gate), ``valued``
    (optimised with the gate's hold values as MILP chip terminal values) and
    ``forecast`` (optimised with BB / FH scored from forecasts) are opt-in.
    Season
    points use current chip scoring (TC ×3, BB bench). When
    ``chip_rules_season`` differs from ``season``, rows are labelled as a
    counterfactual (e.g. 2024-25 under 2025/26 rules).

    Args:
        data_dir: Root with ``staged/`` and ``ledger/``.
        models: YAML spec names.
        season: Fixture / prediction season.
        from_gw: First gameweek.
        to_gw: Last gameweek, inclusive.
        horizon: Planner horizon.
        arms: Chip arms to include (default off / rule_based / optimised).
        chip_rules_season: Chip-rules year (default ``season``).
        simulate: When true, simulate each model × arm first.
        max_mean_ppg: Optional mean pts/GW sanity gate.
        force_play: When true (default), optimised arms force-pack remaining
            half-window chips. Pass false for a no-force-play ablation.
        lineup_reopt: When true (default), post-MILP EV/SAA lineup re-opt.
            Pass false for a raw-MILP XI/captain ablation.
        price_forecast_method: Within-horizon list-price forecast method
            (default off / as-of flat).
        highs_options: HiGHS knobs for board solves. Defaults to
            ``HighsSolveOptions.board_deterministic()`` (no time limit,
            ``threads=1``, fixed seed) so identical tip + data → identical
            totals.
        step_weights: Optional per-step objective weights (skill shrink).
        joint_scenarios: Opt-in joint MC samples for step-0 SAA (FDB-241).
        n_scenario_sims: Draw count when ``joint_scenarios`` is on.
        chip_hold_gate_path: Hold-gate calibration for the ``gated`` and
            ``valued`` arms (default ``configs/optimise/chip_hold_gate.yaml``).
        pin_wildcard: Optional Wildcard gameweeks played by every chip arm
            (``simulate_decisions``), validated before any simulation. Every
            arm, ``off`` included, is written and read under
            ``pinned_wildcard_model_id``, so the scoreboard's
            ``base_model_id`` shows the pin and unpinned rows are untouched.
        draft_seed: Optional noisy GW1 draft seed shared by every arm
            (``simulate_decisions``); every arm is written and read under
            ``replay_base_model_id``, so ``base_model_id`` shows the seed.
        draft_noise: Optional draft noise scale override.

    Returns:
        Scoreboard from ``summarise_chip_decisions``.

    Raises:
        ValueError: ``models`` or ``arms`` is empty, or ``pin_wildcard`` fails
            ``validate_wildcard_pin`` (checked up front when ``simulate``;
            the draft is the first staged deadline).
        DraftNoiseError: ``draft_seed`` with bad noise, or (when
            ``simulate``) a first staged deadline other than GW1.
        FileNotFoundError: ``gated`` / ``valued`` is requested and the
            calibration file is missing.
        ChipGateConfigError: The calibration lacks quantiles for a window
            of the chip rules.
        MissingForecastsError: With ``simulate``, a model has no forecasts
            at a non-blank deadline (``run_decisions``, before any solve).
    """
    if not models:
        raise ValueError("models must be non-empty")
    if not arms:
        raise ValueError("arms must be non-empty")
    rules_season = chip_rules_season if chip_rules_season is not None else season
    board_highs = (
        HighsSolveOptions.board_deterministic()
        if highs_options is None
        else highs_options
    )
    gate = gated_arm_gate(arms, rules_season, chip_hold_gate_path)
    seeded = resolve_draft_noise(draft_seed, draft_noise)
    if (pin_wildcard is not None or seeded is not None) and simulate:
        # Fail before the first arm's fit / predict work; staged deadlines,
        # so a pin on a blank gameweek (no deadline) is refused.
        played = [
            key.gw
            for key in PITData(DataStore(data_dir)).window(season, from_gw, to_gw)
        ]
        if seeded is not None:
            require_seeded_draft_start(played, owned=0)
        if pin_wildcard is not None:
            validate_wildcard_pin(
                pin_wildcard,
                ChipRules.for_season(rules_season),
                gameweeks=played,
                draft_gw=played[0] if played else None,
            )
    if simulate:
        for name in models:
            for arm in arms:
                logger.info(
                    "chip board simulate model=%s arm=%s season=%s rules=%s "
                    "pin_wildcard=%s draft_seed=%s force_play=%s lineup_reopt=%s "
                    "joint_scenarios=%s price_forecast=%s skill_shrink=%s "
                    "highs_seed=%s highs_threads=%s",
                    name,
                    arm,
                    season,
                    rules_season,
                    pin_wildcard,
                    draft_seed,
                    force_play,
                    lineup_reopt,
                    joint_scenarios,
                    price_forecast_method,
                    step_weights is not None,
                    board_highs.random_seed,
                    board_highs.threads,
                )
                run_decisions(
                    data_dir,
                    name,
                    season,
                    from_gw,
                    to_gw,
                    horizon,
                    chip_arm=arm,
                    chip_rules_season=rules_season,
                    force_play=force_play,
                    lineup_reopt=lineup_reopt,
                    price_forecast_method=price_forecast_method,
                    highs_options=board_highs,
                    step_weights=step_weights,
                    joint_scenarios=joint_scenarios,
                    n_scenario_sims=n_scenario_sims,
                    chip_hold_gate=gate if arm in HOLD_GATE_ARMS else None,
                    pin_wildcard=pin_wildcard,
                    draft_seed=draft_seed,
                    draft_noise=draft_noise,
                )
    specs = load_model_specs()
    id_to_name = {
        replay_base_model_id(
            specs[name].model_id, pin_wildcard=pin_wildcard, draft=seeded
        ): name
        for name in models
    }
    wanted: set[str] = set()
    for base in id_to_name:
        for arm in arms:
            wanted.add(base if arm == "off" else chip_arm_model_id(base, arm))
    frame = read_decisions(data_dir).filter(
        (pl.col("season") == season) & pl.col("model_id").is_in(list(wanted))
    )
    if from_gw > 1 or to_gw < 38:
        frame = frame.filter((pl.col("gw") >= from_gw) & (pl.col("gw") <= to_gw))
    summary = summarise_chip_decisions(
        frame, season=season, chip_rules_season=rules_season
    )
    if not summary.is_empty():
        summary = summary.with_columns(
            pl.col("base_model_id")
            .replace_strict(id_to_name, default=None)
            .alias("model_name")
        )
    if max_mean_ppg is not None:
        assert_sane_mean_ppg(
            summary.select(
                "model_id",
                "season",
                "total_points",
                "gameweeks",
                "per_gw",
            ),
            max_mean=max_mean_ppg,
        )
    return summary


def summarise_chip_decisions(
    frame: pl.DataFrame,
    *,
    season: str,
    chip_rules_season: str,
) -> pl.DataFrame:
    """Aggregate chip-arm decision rows with rules / counterfactual labels.

    Args:
        frame: Decision-ledger rows (possibly several ``::chip_*`` model ids).
        season: Fixture season.
        chip_rules_season: Chip-rules season used for the board.

    Returns:
        ``model_id``, ``base_model_id``, ``chip_arm``, ``season``,
        ``rules_label``, ``counterfactual``, ``total_points``, ``gameweeks``,
        ``per_gw``.
    """
    base = summarise_decisions(frame)
    if base.is_empty():
        return pl.DataFrame(
            schema={
                "model_id": pl.Utf8(),
                "base_model_id": pl.Utf8(),
                "chip_arm": pl.Utf8(),
                "season": pl.Utf8(),
                "rules_label": pl.Utf8(),
                "counterfactual": pl.Boolean(),
                "total_points": pl.Int64(),
                "gameweeks": pl.Int64(),
                "per_gw": pl.List(pl.Int64()),
            }
        )
    label = rules_label(season, chip_rules_season)
    counterfactual = is_counterfactual_rules(season, chip_rules_season)
    rows: list[dict[str, object]] = []
    for row in base.iter_rows(named=True):
        model_id = str(row["model_id"])
        base_id, arm = parse_chip_arm_model_id(model_id)
        rows.append(
            {
                "model_id": model_id,
                "base_model_id": base_id,
                "chip_arm": arm if arm is not None else "off",
                "season": str(row["season"]),
                "rules_label": label,
                "counterfactual": counterfactual,
                "total_points": int(row["total_points"]),
                "gameweeks": int(row["gameweeks"]),
                "per_gw": row["per_gw"],
            }
        )
    return pl.DataFrame(rows).sort("total_points", descending=True)


def format_chip_decision_scoreboard(summary: pl.DataFrame) -> str:
    """Render the three-arm chip board as a markdown table.

    When ``model_name`` is present, the Model column shows
    ``name (base_model_id)`` so boards survive in-place ModelSpec edits.
    """
    if summary.is_empty():
        return "_No chip-decision rows to score._"
    lines = [
        "| Rank | Model | Arm | Rules | Points | GWs | Mean/GW |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for index, row in enumerate(summary.iter_rows(named=True), start=1):
        gameweeks = int(row["gameweeks"])
        mean = float(row["total_points"]) / gameweeks if gameweeks else 0.0
        rules = str(row["rules_label"])
        if bool(row["counterfactual"]):
            rules = f"{rules} (counterfactual)"
        name = row.get("model_name")
        label = model_board_label(
            str(row["base_model_id"]),
            model_name=str(name) if name is not None else None,
        )
        lines.append(
            "| "
            + " | ".join(
                [
                    str(index),
                    label,
                    str(row["chip_arm"]),
                    rules,
                    str(row["total_points"]),
                    str(gameweeks),
                    f"{mean:.1f}",
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def run_decision_bakeoff(
    data_dir: Path,
    models: list[str],
    season: str,
    from_gw: int,
    to_gw: int,
    horizon: int,
    *,
    simulate: bool = True,
    max_mean_ppg: float | None = None,
    draft_seed: int | None = None,
    draft_noise: float | None = None,
) -> pl.DataFrame:
    """Simulate decisions for each model (optional) and return a season scoreboard.

    Args:
        data_dir: Root with ``staged/`` and ``ledger/``.
        models: YAML spec names to compare.
        season: Season label.
        from_gw: First gameweek.
        to_gw: Last gameweek, inclusive.
        horizon: Planner horizon (must match the backtest ``--steps`` used).
        simulate: When true, call ``run_decisions`` for each model first.
        max_mean_ppg: When set, fail if any model's mean pts/GW exceeds this.
        draft_seed: Optional noisy GW1 draft seed (``run_decisions``); rows
            are written and read under ``...::draft_seed_<seed>`` ids.
        draft_noise: Optional draft noise scale override.

    Returns:
        Summary from ``summarise_decisions`` for ``season`` and ``models``.

    Raises:
        KeyError: An unknown model name.
        ValueError: ``models`` is empty, or mean pts/GW exceeds ``max_mean_ppg``.
        DraftNoiseError: ``draft_seed`` with bad noise or ``from_gw`` > 1.
    """
    if not models:
        raise ValueError("models must be non-empty")
    seeded = resolve_draft_noise(draft_seed, draft_noise)
    if simulate:
        for name in models:
            logger.info(
                "decision bakeoff simulate model=%s season=%s gw=%s-%s horizon=%s "
                "draft_seed=%s",
                name,
                season,
                from_gw,
                to_gw,
                horizon,
                draft_seed,
            )
            run_decisions(
                data_dir,
                name,
                season,
                from_gw,
                to_gw,
                horizon,
                draft_seed=draft_seed,
                draft_noise=draft_noise,
            )
    specs = load_model_specs()
    id_to_name = {
        replay_base_model_id(specs[name].model_id, draft=seeded): name
        for name in models
    }
    frame = read_decisions(data_dir).filter(
        (pl.col("season") == season) & pl.col("model_id").is_in(list(id_to_name))
    )
    if from_gw > 1 or to_gw < 38:
        frame = frame.filter((pl.col("gw") >= from_gw) & (pl.col("gw") <= to_gw))
    summary = summarise_decisions(frame)
    if not summary.is_empty():
        summary = summary.with_columns(
            pl.col("model_id")
            .replace_strict(id_to_name, default=None)
            .alias("model_name")
        )
    if max_mean_ppg is not None:
        assert_sane_mean_ppg(summary, max_mean=max_mean_ppg)
    return summary


def explain_decision_gameweek(
    data_dir: Path,
    model_name: str,
    season: str,
    gameweek: int,
) -> str:
    """Explain one model × gameweek net from ``ledger/decisions``.

    Args:
        data_dir: Root that contains ``ledger/decisions``.
        model_name: YAML spec name.
        season: Season label.
        gameweek: Gameweek to dump.

    Returns:
        Text from ``explain_gameweek`` for that squad.

    Raises:
        KeyError: Unknown model name.
        ValueError: No decision rows for that model × gameweek.
    """
    spec = load_model_specs()[model_name]
    part = read_decisions(data_dir).filter(
        (pl.col("model_id") == spec.model_id)
        & (pl.col("season") == season)
        & (pl.col("gw") == gameweek)
    )
    if part.is_empty():
        raise ValueError(
            f"no decision rows for {model_name} ({spec.model_id}) {season} GW{gameweek}"
        )
    hit = float(part["hit"][0])
    store = DataStore(data_dir)
    names = _player_names(PITData(store).view(GWKey(season, gameweek)))
    header = (
        f"# {model_name} ({spec.model_id}) {season} GW{gameweek}\n"
        f"hit={hit:.0f} free_transfers={int(part['free_transfers'][0])}\n"
    )
    body = header + explain_gameweek(part, hit=hit, names=names)
    windows_note = _explain_chip_windows_note(
        data_dir, model_id=spec.model_id, season=season, gameweek=gameweek
    )
    if windows_note is None:
        return body
    return f"{body}\n\n{windows_note}"


def prediction_rows_from_ledger(
    ledger: pl.DataFrame, model_id: str, season: str
) -> pl.DataFrame:
    """Collapse prediction-ledger xPts to planner grain for one model/season.

    Deduplicates per fixture before summing so walk-forward re-appends and
    double gameweeks do not inflate ``xpts``.

    Args:
        ledger: Prediction ledger frame (or empty).
        model_id: Content-addressed model id.
        season: ``as_of_season`` / ``target_season`` to keep.

    Returns:
        ``as_of_gw``, ``target_gw``, ``player_key``, ``xpts``.
    """
    return _prediction_rows(ledger, model_id, season)


def actual_rows_from_ledger(
    ledger: pl.DataFrame, model_id: str, season: str
) -> pl.DataFrame:
    """Collapse prediction-ledger actuals to one row per player-gameweek.

    Deduplicates per fixture before summing so walk-forward ledgers do not
    double-count realised points.

    Args:
        ledger: Prediction ledger frame (or empty).
        model_id: Content-addressed model id.
        season: ``target_season`` to keep.

    Returns:
        ``gw``, ``player_key``, ``actual_pts``, ``actual_minutes``.

    Raises:
        PartialGameweekActualsError: A player-gameweek has realised points
            for only some of its fixtures.
    """
    return _actual_rows(ledger, model_id, season)


def _prediction_rows(ledger: pl.DataFrame, model_id: str, season: str) -> pl.DataFrame:
    empty_schema: dict[str, pl.DataType] = {
        "as_of_gw": pl.Int64(),
        "target_gw": pl.Int64(),
        "player_key": pl.Int64(),
        "xpts": pl.Float64(),
    }
    if ledger.is_empty():
        return pl.DataFrame(schema=empty_schema)
    chosen = ledger.filter(
        (pl.col("model_id") == model_id)
        & (pl.col("as_of_season") == season)
        & (pl.col("target_season") == season)
    )
    if chosen.is_empty():
        return pl.DataFrame(schema=empty_schema)
    # Same fixture may appear under every backtest append; keep one row per
    # fixture before summing so DGWs add and re-runs do not double xpts.
    if "fixture_id" in chosen.columns:
        chosen = chosen.unique(
            subset=["as_of_gw", "target_gw", "player_key", "fixture_id"],
            keep="last",
        )
    aggs: list[pl.Expr] = [pl.col("xpts").sum()]
    if "xpts_sd" in chosen.columns:
        aggs.append(
            pl.col("xpts_sd").fill_null(0.0).pow(2).sum().sqrt().alias("xpts_sd")
        )
    return chosen.group_by("as_of_gw", "target_gw", "player_key").agg(aggs)


def _actual_rows(ledger: pl.DataFrame, model_id: str, season: str) -> pl.DataFrame:
    """Collapse ledger actuals to one row per player-gameweek.

    Walk-forward ledgers store the same fixture under every ``as_of`` that
    predicted it (``steps=2`` → two rows). Summing those raw rows doubles
    realised points. Deduplicate per fixture first, then sum across fixtures
    so double gameweeks still accumulate correctly.

    Raises:
        PartialGameweekActualsError: A player-gameweek has realised points
            for only some of its fixtures, so the sum would not be its total
            (``require_whole_gameweek_actuals``).
    """
    empty = pl.DataFrame(
        schema={
            "gw": pl.Int64(),
            "player_key": pl.Int64(),
            "actual_pts": pl.Int64(),
            "actual_minutes": pl.Int64(),
        }
    )
    if ledger.is_empty():
        return empty
    chosen = ledger.filter(
        (pl.col("model_id") == model_id) & (pl.col("target_season") == season)
    )
    if chosen.is_empty():
        return empty
    scored = chosen.filter(pl.col("actual_pts").is_not_null())
    if scored.is_empty():
        return empty
    # Same fixture appears once per predicting deadline; keep one copy.
    if "fixture_id" in scored.columns:
        require_whole_gameweek_actuals(chosen, model_id=model_id, season=season)
        scored = scored.sort("as_of_gw", "horizon").unique(
            subset=["target_gw", "player_key", "fixture_id"],
            keep="last",
        )
    elif "horizon" in scored.columns:
        scored = scored.filter(pl.col("horizon") == 1)
    if "actual_minutes" in scored.columns:
        return (
            scored.group_by("target_gw", "player_key")
            .agg(pl.col("actual_pts").sum(), pl.col("actual_minutes").sum())
            .rename({"target_gw": "gw"})
        )
    return (
        scored.group_by("target_gw", "player_key")
        .agg(pl.col("actual_pts").sum())
        .rename({"target_gw": "gw"})
        .with_columns(pl.lit(None).cast(pl.Int64).alias("actual_minutes"))
    )


def _window_points(
    predictions: pl.DataFrame, as_of: int, window: list[int]
) -> pl.DataFrame:
    empty_schema: dict[str, pl.DataType] = {
        "player_key": pl.Int64(),
        "step": pl.Int64(),
        "xpts": pl.Float64(),
    }
    if predictions.is_empty():
        return pl.DataFrame(schema=empty_schema)
    chosen = predictions.filter(
        (pl.col("as_of_gw") == as_of) & pl.col("target_gw").is_in(window)
    )
    if chosen.is_empty():
        return pl.DataFrame(schema=empty_schema)
    step_of = {gameweek: step for step, gameweek in enumerate(window)}
    keep = ["player_key", "step", "xpts"]
    if "xpts_sd" in chosen.columns:
        keep.append("xpts_sd")
    return chosen.with_columns(
        pl.col("target_gw").replace_strict(step_of).alias("step")
    ).select(keep)


def _decision_rows(
    plan: GameweekPlan,
    actuals: pl.DataFrame,
    model_id: str,
    season: str,
    gameweek: int,
) -> list[dict[str, object]]:
    played = plan.picks.filter(pl.col("step") == 0)
    scored = actuals.filter(pl.col("gw") == gameweek)
    points_by = {
        int(key): pts
        for key, pts in scored.select("player_key", "actual_pts").iter_rows()
    }
    minutes_by: dict[int, int | None] = {}
    if "actual_minutes" in scored.columns:
        minutes_by = {
            int(key): (None if mins is None else int(mins))
            for key, mins in scored.select("player_key", "actual_minutes").iter_rows()
        }
    chip = plan.chips[0] if plan.chips else None
    rows: list[dict[str, object]] = []
    for row in played.iter_rows(named=True):
        key = int(row["player_key"])
        points = None if row["sold"] else points_by.get(key)
        minutes = None if row["sold"] else minutes_by.get(key)
        rows.append(
            {
                "model_id": model_id,
                "season": season,
                "gw": gameweek,
                "player_key": key,
                "position": str(row["position"]),
                "in_xi": bool(row["in_xi"]),
                "captain": bool(row["captain"]),
                "vice": bool(row["vice"]),
                "bought": bool(row["bought"]),
                "sold": bool(row["sold"]),
                "xpts": float(row["xpts"]),
                "actual_pts": points,
                "actual_minutes": minutes,
                "hit": float(plan.hits[0]),
                "free_transfers": int(plan.free_transfers[0]),
                "chip": chip,
            }
        )
    return rows


def _normalize_price_forecast_method(
    method: PriceForecastMethod | None,
) -> PriceForecastMethod | None:
    """Treat ``flat`` as off (same cash constraints as ``None``)."""
    if method is None or method == "flat":
        return None
    if method == "mean_gw_delta":
        return method
    raise ValueError(f"unknown price forecast method: {method!r}")


def _price_forecast_for_deadline(
    *,
    method: PriceForecastMethod | None,
    store: DataStore | None,
    season: str,
    gameweek: int,
    pool: pl.DataFrame,
    horizon: int,
) -> pl.DataFrame | None:
    """Build a PIT list-price forecast for one planning deadline."""
    if method is None:
        return None
    store = require_not_none(store, what="store")
    view = PITData(store).view(GWKey(season, gameweek))
    as_of = market_prices_from_candidates(pool)
    return forecast_list_prices_from_view(view, as_of, horizon, method=method)


def advance_squad_from_plan(
    state: SquadState,
    plan: GameweekPlan,
    pool: pl.DataFrame,
    *,
    gameweek: int,
    rules: ChipRules | None = None,
) -> SquadState:
    """Apply week-1 plan actions to ``state`` (transfers, bank, FTs, chips).

    Shared by ``simulate_decisions`` and the ensemble-sensitivity board so
    ownership advances identically when comparing forecast members on a
    shared path.

    Args:
        state: Pre-deadline squad.
        plan: Solved ``GameweekPlan`` (step 0 is acted on).
        pool: Candidate pool for the deadline (unused; prices come from picks).
        gameweek: Deadline gameweek for chip history.
        rules: Chip rules when chips are on; ``None`` for chips-off.

    Returns:
        Post-deadline ``SquadState``.

    Raises:
        ValueError: The plan plays a Wildcard or Free Hit but ``rules`` is
            ``None``.
    """
    return _advance(state, plan, pool, gameweek=gameweek, rules=rules)


def _advance(
    state: SquadState,
    plan: GameweekPlan,
    pool: pl.DataFrame,
    *,
    gameweek: int,
    rules: ChipRules | None = None,
) -> SquadState:
    del pool  # prices come from the plan pick rows
    chip = plan.chips[0] if plan.chips else None
    step = plan.picks.filter(pl.col("step") == 0)
    if chip == "freehit":
        # Temporary squad for scoring only; permanent ownership and bank stay.
        free = _next_free_after_chip(state, chip=chip, moves=0, rules=rules)
        return state.model_copy(
            update={
                "free_transfers": free,
                "chips": _consume_chip(state.chips, chip, gameweek),
            }
        )

    previous = {player.player_key: player for player in state.owned}
    kept: list[OwnedPlayer] = []
    bank = state.bank
    for row in step.iter_rows(named=True):
        key = int(row["player_key"])
        price = int(row["price"])
        if row["sold"]:
            prior = previous[key]
            bank += fpl_selling_price(prior.purchase_price, price)
            continue
        if row["bought"] or key not in previous:
            purchase = price
        else:
            purchase = previous[key].purchase_price
        selling = fpl_selling_price(purchase, price)
        kept.append(
            OwnedPlayer(
                player_key=key,
                purchase_price=purchase,
                selling_price=selling,
            )
        )
        if row["bought"]:
            bank -= price
    moves = step.filter(pl.col("bought")).height
    if state.owned:
        free = _next_free_after_chip(state, chip=chip, moves=moves, rules=rules)
    else:
        free = state.free_transfers
    chips = (
        _consume_chip(state.chips, chip, gameweek) if chip is not None else state.chips
    )
    return state.model_copy(
        update={
            "owned": kept,
            "bank": bank,
            "free_transfers": free,
            "chips": chips,
        }
    )


def _next_free_after_chip(
    state: SquadState,
    *,
    chip: str | None,
    moves: int,
    rules: ChipRules | None,
) -> int:
    if rules is not None:
        return rules.next_free_transfers(
            state.free_transfers, chip=chip, moves=moves, cap=state.ft_bank_cap
        )
    if chip in {"wildcard", "freehit"}:
        raise ValueError(f"chip {chip!r} played without season ChipRules")
    return next_free_transfers(state.free_transfers, moves, state.ft_bank_cap)


def _consume_chip(inventory: ChipInventory, chip: str, gameweek: int) -> ChipInventory:
    name: ChipName
    if chip not in {"wildcard", "freehit", "bboost", "3xc"}:
        raise ValueError(f"unknown chip {chip!r}")
    name = chip  # type: ignore[assignment]
    remaining = dict(inventory.remaining)
    if remaining.get(name, 0) <= 0:
        raise ValueError(f"no remaining uses for chip {name!r}")
    remaining[name] = remaining[name] - 1
    played = list(inventory.played) + [ChipPlay(name=name, gw=gameweek)]
    return ChipInventory(remaining=remaining, played=played)


def _ensure_chip_inventory(state: SquadState, rules: ChipRules) -> SquadState:
    """Fill chip remaining from ``rules`` when the squad still has an empty bag.

    Preserves an explicit mid-season inventory (non-zero remaining or played
    history) so tests and live state can start part-way through the season.
    """
    remaining = state.chips.remaining
    if state.chips.played or any(count > 0 for count in remaining.values()):
        return state
    counts = empty_remaining()
    counts.update(rules.remaining_counts())
    return state.model_copy(
        update={"chips": ChipInventory(remaining=counts, played=[])}
    )


def fixture_cutoffs_for(
    store: DataStore, season: str, gameweeks: Sequence[int]
) -> dict[int, datetime]:
    """Return each gameweek's PIT deadline for ``simulate_decisions``.

    Args:
        store: Staged tables that know the deadlines.
        season: Season of ``gameweeks``.
        gameweeks: Deadlines the decision sim plays.

    Returns:
        Gameweek → ``PITView.cutoff`` (the FPL deadline, UTC).
    """
    pit = PITData(store)
    return {gw: pit.view(GWKey(season, gw)).cutoff for gw in gameweeks}


def _visible_fixtures(
    fixtures: pl.DataFrame | None,
    cutoffs: Mapping[int, datetime] | None,
    gameweek: int,
) -> pl.DataFrame | None:
    """Keep fixture rows published by ``gameweek``'s deadline (all if no cutoff)."""
    if fixtures is None or cutoffs is None:
        return fixtures
    return fixtures.filter(pl.col("available_at") <= cutoffs[gameweek])


def _static_windows_for_arm(
    arm: ChipArm, *, chip_windows: ChipUseWindows | None
) -> ChipUseWindows | None:
    """Return precomputed windows, or ``None`` when the arm rebuilds weekly."""
    if arm == "off":
        return None
    return chip_windows


def _rule_based_windows(
    *,
    fixtures: pl.DataFrame | None,
    season: str,
    rules: ChipRules,
    as_of_gw: int,
    predictions: pl.DataFrame,
    state: SquadState,
    gameweeks: Sequence[int],
) -> ChipUseWindows:
    """Build the rule-based baseline's windows for one deadline.

    Uses only what the deadline can see, so the baseline is a fair control
    for the optimised arm: ``fixtures`` already cut to the deadline, the
    forecasts made at ``as_of_gw`` (``predictions`` is the season's ledger
    slice, every ``as_of_gw``), the weeks from ``as_of_gw`` on, and the
    chips still unplayed in each half.

    Raises:
        ValueError: No fixtures, or ``predictions`` lacks ``as_of_gw``.
    """
    if fixtures is None or fixtures.is_empty():
        raise ValueError("rule_based chip arm requires fixtures")
    if "as_of_gw" not in predictions.columns:
        raise ValueError(
            "rule_based chip arm needs as_of_gw on predictions to keep only "
            f"forecasts made at the GW{as_of_gw} deadline"
        )
    pred = predictions.filter(pl.col("as_of_gw") == as_of_gw)
    if "gw" not in pred.columns and "target_gw" in pred.columns:
        pred = pred.rename({"target_gw": "gw"})
    return rule_based_chip_windows(
        fixtures,
        season=season,
        rules=rules,
        predictions=pred,
        gameweeks=[gw for gw in gameweeks if gw >= as_of_gw],
        inventory=state.chips,
    )


def _scheduled_windows(
    *,
    fixtures: pl.DataFrame | None,
    season: str,
    rules: ChipRules,
    as_of_gw: int,
    short_horizon: int,
    predictions: pl.DataFrame,
    pool: pl.DataFrame,
    state: SquadState,
    gameweeks: list[int],
    force_play: bool = True,
    hold_gate: ChipHoldGate | None = None,
    forecast_scores: bool = False,
) -> ChipUseWindows:
    """Build season-level windows for one deadline of the optimised arm.

    ``hold_gate`` / ``forecast_scores`` select the ``gated`` / ``forecast``
    variants (``schedule_chip_windows``).

    ``predictions`` is the season's ledger slice (every ``as_of_gw``). Only
    forecasts made at ``as_of_gw`` are scheduled: later ones leak
    post-deadline information into backtests, earlier ones are stale live.

    Raises:
        ValueError: No fixtures, or ``predictions`` lacks ``as_of_gw``.
    """
    if fixtures is None or fixtures.is_empty():
        raise ValueError("optimised chip arm requires fixtures for the scheduler")
    if "as_of_gw" not in predictions.columns:
        raise ValueError(
            "optimised chip scheduler needs as_of_gw on predictions to keep "
            f"only forecasts made at the GW{as_of_gw} deadline"
        )
    pred = predictions.filter(pl.col("as_of_gw") == as_of_gw)
    if "gw" not in pred.columns and "target_gw" in pred.columns:
        pred = pred.rename({"target_gw": "gw"})
    # ``position`` (always on candidates) feeds the optional hold gate.
    player_teams = pool.select(
        [c for c in ("player_key", "team_key", "position") if c in pool.columns]
    )
    return schedule_chip_windows(
        fixtures,
        season=season,
        rules=rules,
        as_of_gw=as_of_gw,
        short_horizon=short_horizon,
        predictions=pred,
        player_teams=player_teams,
        owned_player_keys=[player.player_key for player in state.owned],
        inventory=state.chips,
        gameweeks=gameweeks,
        force_play=force_play,
        hold_gate=hold_gate,
        forecast_scores=forecast_scores,
        free_hit_market=_free_hit_market_for(hold_gate, pool, state),
    )


def _free_hit_market_for(
    gate: ChipHoldGate | None, pool: pl.DataFrame, state: SquadState
) -> FreeHitMarket | None:
    """Return the deadline's Free Hit market when ``gate`` uses ``feasible`` gains.

    Prices and clubs from the deadline's candidates, selling prices and bank
    from the squad entering it; ``None`` for no gate or ``unconstrained``.
    """
    if gate is None or gate.free_hit_gain != "feasible":
        return None
    selling = {player.player_key: player.selling_price for player in state.owned}
    return free_hit_market(pool, selling=selling, bank=state.bank)


def _require_wildcard_hold_arm(hold: WildcardHold | None, chip_arm: str) -> None:
    """Refuse a Wildcard hold value on an arm that has no terminal values."""
    if hold is not None and chip_arm not in TERMINAL_VALUE_ARMS:
        raise ValueError(
            f"wildcard_hold needs chip_arm in {list(TERMINAL_VALUE_ARMS)} "
            f"(got chip_arm={chip_arm!r})"
        )


def _with_wildcard_hold(
    terminal: dict[ChipGrant, float],
    hold: WildcardHold | None,
    *,
    rules: ChipRules,
    inventory: ChipInventory,
    horizon: list[int],
) -> dict[ChipGrant, float]:
    """Add the Wildcard's terminal values to the gate's BB / TC / FH ones."""
    if hold is None:
        return terminal
    values = wildcard_terminal_values(
        hold, rules=rules, inventory=inventory, horizon=horizon
    )
    if values:
        logger.info(
            "wildcard hold gw=%s %s",
            horizon[0],
            " ".join(f"{g.window}={v:.2f}" for g, v in values.items()),
        )
    return {**terminal, **values}


def _valued_terminal_values(
    *,
    fixtures: pl.DataFrame | None,
    season: str,
    rules: ChipRules,
    horizon: list[int],
    predictions: pl.DataFrame,
    pool: pl.DataFrame,
    state: SquadState,
    hold_gate: ChipHoldGate | None,
) -> dict[ChipGrant, float]:
    """Return the ``valued`` arm's chip terminal values for one deadline.

    Reads the same deadline-visible ``fixtures`` and ``as_of_gw ==
    horizon[0]`` forecasts as ``_scheduled_windows`` (which already refused
    missing fixtures or ``as_of_gw``); see ``chip_terminal_values``.
    """
    gameweek = horizon[0]
    pred = predictions.filter(pl.col("as_of_gw") == gameweek)
    if "gw" not in pred.columns:
        pred = pred.rename({"target_gw": "gw"})
    return chip_terminal_values(
        hold_gate,
        season=season,
        rules=rules,
        inventory=state.chips,
        horizon=horizon,
        fixtures=require_not_none(fixtures, what="fixtures"),
        forecasts=pred.select("player_key", "gw", "xpts"),
        candidates=pool,
        owned_player_keys=[player.player_key for player in state.owned],
        free_hit_market=_free_hit_market_for(hold_gate, pool, state),
    )


def _chip_outlook_section(
    *,
    view: PITView,
    ledger: pl.DataFrame,
    model_id: str,
    rules: ChipRules,
    state: SquadState,
    candidates: pl.DataFrame,
    windows: ChipUseWindows,
    horizon: list[int],
    plan_chips: list[str | None],
    hold_gate: ChipHoldGate | None,
    wildcard: WildcardValue | None = None,
    value_gate: ChipHoldGate | None = None,
) -> str:
    """Build and log the deadline's chip outlook; return its report section.

    Reads the same deadline-visible fixtures and ``as_of_gw == gw`` forecasts
    as the scheduler (``_scheduled_windows``), so gains match what it saw.
    ``value_gate`` is a terminal-value arm's gate: not shown as thresholds,
    but its Free Hit measure is the one the outlook's gains use.
    """
    measure_gate = hold_gate if hold_gate is not None else value_gate
    season, gameweek = view.as_of.season, view.as_of.gw
    fixtures = view.table("fixtures").filter(pl.col("season") == season).collect()
    forecasts = (
        _prediction_rows(ledger, model_id, season)
        .filter(pl.col("as_of_gw") == gameweek)
        .select("player_key", pl.col("target_gw").alias("gw"), "xpts")
    )
    outlook = build_chip_outlook(
        season=season,
        as_of_gw=gameweek,
        rules=rules,
        inventory=state.chips,
        forecasts=forecasts,
        candidates=candidates,
        owned_player_keys=[player.player_key for player in state.owned],
        fixtures=fixtures,
        windows=windows,
        horizon=horizon,
        plan_chips=plan_chips,
        hold_gate=hold_gate,
        wildcard=wildcard,
        free_hit_gain=None if measure_gate is None else measure_gate.free_hit_gain,
        free_hit_market=_free_hit_market_for(measure_gate, candidates, state),
    )
    log_chip_outlook(outlook)
    return f"\n## Chip outlook\n\n{format_chip_outlook(outlook)}\n"


def _measure_wildcard(
    *,
    view: PITView,
    store: DataStore,
    ledger: pl.DataFrame,
    model_id: str,
    candidates: pl.DataFrame,
    state: SquadState,
    chip_rules_season: str,
    price_forecast_method: PriceForecastMethod | None,
    step_weights: Sequence[float] | None,
    shrinkage: float,
    objective: PlannerObjectiveName,
    risk_lambda: float,
) -> WildcardValue:
    """Measure the Wildcard at ``view``'s deadline from the plan's inputs.

    Same forecasts (``as_of_gw == gw``), squad, price-forecast method and
    planner settings as the plan, over up to
    ``DEFAULT_WILDCARD_VALUE_HORIZON`` weeks capped at the season's end.
    """
    season, gameweek = view.as_of.season, view.as_of.gw
    window = horizon_gameweeks(gameweek, DEFAULT_WILDCARD_VALUE_HORIZON)
    forecast = _price_forecast_for_deadline(
        method=_normalize_price_forecast_method(price_forecast_method),
        store=store,
        season=season,
        gameweek=gameweek,
        pool=candidates,
        horizon=len(window),
    )
    return measure_wildcard_value(
        candidates,
        points_from_ledger(ledger, model_id, season, gameweek, window),
        state,
        season=season,
        gameweeks=window,
        blank=frozenset(_blank_gameweeks(view, season, window)),
        chip_rules_season=chip_rules_season,
        price_forecast=forecast,
        step_weights=step_weights,
        shrinkage=shrinkage,
        objective=objective,
        risk_lambda=risk_lambda,
    )


def _actuals(frame: pl.DataFrame) -> pl.DataFrame:
    empty = pl.DataFrame(
        schema={
            "gw": pl.Int64(),
            "player_key": pl.Int64(),
            "actual_pts": pl.Int64(),
            "actual_minutes": pl.Int64(),
        }
    )
    if frame.is_empty():
        return empty
    if "actual_minutes" in frame.columns:
        return frame.group_by("gw", "player_key").agg(
            pl.col("actual_pts").sum(), pl.col("actual_minutes").sum()
        )
    return (
        frame.group_by("gw", "player_key")
        .agg(pl.col("actual_pts").sum())
        .with_columns(pl.lit(None).cast(pl.Int64).alias("actual_minutes"))
    )


def _player_names(view: PITView) -> dict[int, str]:
    """Map ``player_key`` to the latest visible ``web_name`` for this season."""
    frame = (
        view.latest("players", ["season", "player_key"])
        .filter(pl.col("season") == view.as_of.season)
        .select("player_key", "web_name")
        .collect()
    )
    return {int(key): str(name) for key, name in frame.iter_rows()}


def _element_keys(view: PITView) -> dict[int, int]:
    frame = (
        view.latest("players", ["season", "player_key"])
        .filter(pl.col("season") == view.as_of.season)
        .select("element_id", "player_key")
        .collect()
    )
    return {int(element): int(key) for element, key in frame.iter_rows()}


def _with_live_free_transfers(state: SquadState, team: CurrentTeam) -> SquadState:
    """Apply ``my-team`` / public free transfers when they fit the banking cap."""
    free = team.free_transfers
    if free is None or free < 1 or free > state.ft_bank_cap:
        return state
    return state.model_copy(update={"free_transfers": free})


def _from_my_team(
    state: SquadState,
    team: CurrentTeam,
    view: PITView,
    cfg: Settings,
    keys: dict[int, int],
    *,
    public_loader: PublicSquadLoader,
    public: PublicSquadState | None = None,
) -> ResolvedSquad:
    """Apply authenticated my-team and cross-check against the public derivation."""
    resolved = apply_entry_picks(state, team.picks_payload(), keys)
    resolved = _with_live_free_transfers(resolved, team)
    try:
        cross = (
            public if public is not None else public_loader(cfg.entry_id, view, cfg)  # type: ignore[arg-type]
        )
    except (FPLAPIError, KeyError, ValueError, OSError, RuntimeError) as exc:
        # Cross-check is best-effort (network blocked in unit tests, stale
        # public payloads, etc.); my-team values remain authoritative.
        logger.warning(
            "public_squad_state cross-check skipped entry_id=%s: %s",
            cfg.entry_id,
            exc,
        )
    else:
        mismatches = compare_public_to_my_team(cross, team)
        if mismatches:
            logger.warning(
                "public_squad_state mismatch vs my-team entry_id=%s: %s "
                "(using my-team values)",
                cfg.entry_id,
                "; ".join(mismatches),
            )
        else:
            logger.info(
                "public_squad_state agrees with my-team entry_id=%s",
                cfg.entry_id,
            )
    logger.info(
        "squad ready: owned=%s bank=%s free_transfers=%s source=my_team",
        len(resolved.owned),
        resolved.bank,
        resolved.free_transfers,
    )
    return ResolvedSquad(state=resolved, source="my_team")


def _from_public(
    state: SquadState,
    view: PITView,
    cfg: Settings,
    keys: dict[int, int],
    *,
    public_loader: PublicSquadLoader,
    public: PublicSquadState | None = None,
) -> ResolvedSquad:
    """Apply ``public_squad_state`` (no token / expired token path)."""
    if cfg.entry_id is None:
        raise FPLAPIError("set FPLT_ENTRY_ID or pass entry_id")
    derived = public if public is not None else public_loader(cfg.entry_id, view, cfg)
    resolved = apply_entry_picks(state, derived.team.picks_payload(), keys)
    resolved = _with_live_free_transfers(resolved, derived.team)
    resolved = resolved.model_copy(update={"chips": derived.chips})
    logger.info(
        "squad ready: owned=%s bank=%s free_transfers=%s source=public",
        len(resolved.owned),
        resolved.bank,
        resolved.free_transfers,
    )
    return ResolvedSquad(state=resolved, source="public")


def _empty_decisions() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "model_id": pl.Utf8(),
            "season": pl.Utf8(),
            "gw": pl.Int64(),
            "player_key": pl.Int64(),
            "position": pl.Utf8(),
            "in_xi": pl.Boolean(),
            "captain": pl.Boolean(),
            "vice": pl.Boolean(),
            "bought": pl.Boolean(),
            "sold": pl.Boolean(),
            "xpts": pl.Float64(),
            "actual_pts": pl.Int64(),
            "actual_minutes": pl.Int64(),
            "hit": pl.Float64(),
            "free_transfers": pl.Int64(),
            "chip": pl.Utf8(),
        }
    )


def _empty_chip_windows() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "model_id": pl.Utf8(),
            "season": pl.Utf8(),
            "gw": pl.Int64(),
            "allowed": pl.Utf8(),
            "forced": pl.Utf8(),
            "no_chip": pl.Utf8(),
        }
    )


def _chip_windows(frame: pl.DataFrame) -> pl.DataFrame:
    checked = ChipWindowsSchema.validate(frame)
    checked = require_dataframe(checked)
    return checked


def _chip_windows_row(windows: ChipUseWindows) -> dict[str, str]:
    payload = chip_use_windows_payload(windows)
    return {
        "allowed": json.dumps(payload["allowed"], sort_keys=True),
        "forced": json.dumps(payload["forced"], sort_keys=True),
        "no_chip": json.dumps(payload["no_chip"]),
    }


def _explain_chip_windows_note(
    data_dir: Path,
    *,
    model_id: str,
    season: str,
    gameweek: int,
) -> str | None:
    """Return an explain section for logged chip windows, if present."""
    frame = read_chip_windows(data_dir)
    if frame.is_empty():
        return None
    part = frame.filter(
        (pl.col("season") == season)
        & (pl.col("gw") == gameweek)
        & (
            (pl.col("model_id") == model_id)
            | pl.col("model_id").str.starts_with(f"{model_id}::chip_")
        )
    )
    if part.is_empty():
        return None
    # Prefer optimised arm rows when several chip-arm ids match.
    preferred = part.filter(pl.col("model_id").str.ends_with("::chip_optimised"))
    row = (preferred if not preferred.is_empty() else part).row(0, named=True)
    allowed = json.loads(str(row["allowed"]))
    forced = json.loads(str(row["forced"]))
    no_chip = json.loads(str(row["no_chip"]))
    windows = ChipUseWindows(
        allowed={chip: frozenset(weeks) for chip, weeks in allowed.items()},
        forced={chip: frozenset(weeks) for chip, weeks in forced.items()},
        no_chip=frozenset(no_chip),
    )
    return f"chip_windows ({row['model_id']}): {format_chip_use_windows(windows)}"


def _decisions(frame: pl.DataFrame) -> pl.DataFrame:
    if "chip" not in frame.columns:
        frame = frame.with_columns(pl.lit(None).cast(pl.Utf8).alias("chip"))
    checked = DecisionSchema.validate(frame)
    checked = require_dataframe(checked)
    return checked
