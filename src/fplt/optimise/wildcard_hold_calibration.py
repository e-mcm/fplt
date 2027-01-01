"""Fit the Wildcard hold value end to end (``fplt calibrate-wildcard-hold``).

Kept apart from ``fplt.optimise.wildcard_hold`` because it replays squad
paths through ``fplt.optimise.decisions``, which will read the hold value.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fplt.backtest.ledger import read_predictions
from fplt.data.pit import PITData, horizon_gameweeks
from fplt.data.store import DataStore
from fplt.optimise.decisions import (
    actual_rows_from_ledger,
    candidates_as_of,
    prediction_rows_from_ledger,
    simulate_decisions,
)
from fplt.optimise.engine import horizon_points
from fplt.optimise.state import SquadState, load_squad_state
from fplt.optimise.wildcard_hold import (
    WildcardHold,
    WildcardHoldError,
    fit_wildcard_hold,
    wildcard_gain_series,
    write_wildcard_hold,
)
from fplt.scoring.chips import ChipRules
from fplt.types import GWKey

__all__ = ["WildcardHoldCalibration", "run_wildcard_hold_calibration"]


@dataclass(frozen=True)
class WildcardHoldCalibration:
    """Result of ``run_wildcard_hold_calibration``."""

    hold: WildcardHold
    gains: pl.DataFrame
    path: Path


def run_wildcard_hold_calibration(
    data_dir: Path,
    model_id: str,
    seasons: Sequence[str],
    out: Path,
    *,
    chip_rules_season: str,
    horizon: int,
    margin: float = 1.0,
) -> WildcardHoldCalibration:
    """Replay chips-off seasons, measure Wildcard gains, fit and write the YAML.

    Per season: the stored forecasts of ``model_id`` (``read_predictions``),
    a fresh chips-off ``simulate_decisions`` at ``horizon`` from a GW1 draft
    (the live planner's horizon, so the squads look like live ones), then
    ``wildcard_gain_series`` at every deadline.

    Args:
        data_dir: Root with ``staged/`` and ``runs/`` (or ``ledger/``).
        model_id: Stored model id of the forecasts (aliases not resolved).
        seasons: Calibration seasons.
        out: YAML to write.
        chip_rules_season: ``configs/chips`` season of the windows.
        horizon: Plan horizon to replay and measure over.
        margin: Hold-value multiplier written to the calibration.

    Returns:
        The calibration, its gain series and the written path.

    Raises:
        WildcardHoldError: No seasons, no forecasts for a season, or the fit
            fails (``fit_wildcard_hold``).
    """
    if not seasons:
        raise WildcardHoldError("pass at least one calibration season")
    rules = ChipRules.for_season(chip_rules_season)
    store = DataStore(data_dir)
    ledger = read_predictions(data_dir)
    series: list[pl.DataFrame] = []
    for season in seasons:
        predictions = prediction_rows_from_ledger(ledger, model_id, season)
        if predictions.is_empty():
            raise WildcardHoldError(
                f"no {model_id} predictions for {season} in {data_dir}"
            )
        pit = PITData(store)
        gameweeks = [key.gw for key in pit.window(season, 1, 38)]
        candidates = pl.concat(
            [
                candidates_as_of(pit.view(GWKey(season, gw))).with_columns(
                    pl.lit(gw).alias("gw")
                )
                for gw in gameweeks
            ]
        )
        # No ``require_realised_points``: the gains read forecasts and the
        # squad path only; realised points never enter them.
        draft = load_squad_state().model_copy(
            update={"owned": [], "bank": 1000, "free_transfers": 1}
        )
        states: dict[int, SquadState] = {}
        simulate_decisions(
            candidates,
            predictions,
            actual_rows_from_ledger(ledger, model_id, season),
            draft,
            model_id=model_id,
            season=season,
            gameweeks=gameweeks,
            horizon=horizon,
            squad_states_log=states,
        )
        points_for: dict[int, tuple[pl.DataFrame, list[int]]] = {}
        for gw in gameweeks:
            # Steps past the replayed season (GW38, or a test world's end)
            # are dropped, so late deadlines measure over fewer steps.
            window = [g for g in horizon_gameweeks(gw, horizon) if g in gameweeks]
            made = predictions.filter(pl.col("as_of_gw") == gw).select(
                "player_key", pl.col("target_gw").alias("gw"), "xpts"
            )
            points_for[gw] = (horizon_points(made, window), window)
        series.append(
            wildcard_gain_series(
                states,
                candidates,
                points_for,
                model_id=model_id,
                season=season,
                rules=rules,
                chip_rules_season=chip_rules_season,
                horizon=horizon,
            )
        )
    gains = pl.concat(series)
    hold = fit_wildcard_hold(
        gains,
        rules=rules,
        chip_rules_season=chip_rules_season,
        horizon=horizon,
        margin=margin,
    )
    return WildcardHoldCalibration(
        hold=hold, gains=gains, path=write_wildcard_hold(hold, out)
    )
