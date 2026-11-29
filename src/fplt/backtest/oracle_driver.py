"""Oracle-gain driver: error attribution from stored official component tables.

Rebuilds each fixture's simulator inputs from the stored
``predictions/components/{minutes,scoreline,involvement}`` summaries, then
re-simulates the control and one arm per oracle component through
``fplt.models.simulation.simulate_match`` (never by chaining point estimates)
and feeds the paired scores to ``attribute_errors`` (toolkit §1.1, #487).

The stored tables are summaries, not full distributions, so the control is a
reconstruction rather than the original run: scorelines are independent
Poissons on ``team_eg`` / ``opp_eg`` (no Dixon–Coles low-score correlation),
minutes are a three-point draw (0, 30, long) matching ``p_played``, ``p_60``
and ``xmins``, and the other-points grid is zero because no ``other`` component
table is stored yet (so the ``other`` oracle is unsupported). The
``involvement`` oracle swaps the stored goal/assist weights for the realised
team-relative shares (``realised_involvement_weights``); players without a
realised outcome row get zero weight. Control and oracle arms share every
draw and the allocation stream (``seed_for``), so gains are paired and
unbiased by the reconstruction noise.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fplt.backtest.error_attribution import (
    attribute_errors,
    oracle_fixture_pmf,
    oracle_gains,
    points_pmf_from_simulation,
    realised_involvement_weights,
)
from fplt.backtest.intervals import DEFAULT_BOOTSTRAP_REPS, DEFAULT_BOOTSTRAP_SEED
from fplt.backtest.points_scores import score_points_pmf
from fplt.models.simulation import simulate_match
from fplt.schemas.error_attribution import ERROR_ATTRIBUTION_COLUMNS
from fplt.schemas.oracle_driver import OracleFixtureResultsSchema, OracleOutcomesSchema
from fplt.schemas.run_components import (
    ComponentInvolvementSchema,
    ComponentMinutesSchema,
    ComponentScorelineSchema,
)
from fplt.scoring.rules import Rules
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.rng import seed_for

IntArray = NDArray[np.integer]
SUPPORTED_COMPONENTS: tuple[str, ...] = ("minutes", "scoreline", "involvement")
DEFAULT_N_SIMS = 2000
_SHORT_MINUTES = 30


def minutes_samples(
    xmins: NDArray[np.floating],
    p_played: NDArray[np.floating],
    p_60: NDArray[np.floating],
    n: int,
    rng: np.random.Generator,
) -> IntArray:
    """Draw ``(players, n)`` minutes from the stored summary.

    Three outcomes: 0 with ``1 − p_played``, 30 with ``p_played − p_60``, else
    a long stint whose length makes the mean match ``xmins`` (clipped 60–90).
    """
    p60 = np.clip(np.asarray(p_60, dtype=np.float64), 0.0, 1.0)
    short = np.clip(np.asarray(p_played, dtype=np.float64) - p60, 0.0, 1.0)
    safe = np.where(p60 > 0, p60, 1.0)
    long_mean = np.where(
        p60 > 0,
        np.clip((np.asarray(xmins) - _SHORT_MINUTES * short) / safe, 60.0, 90.0),
        90.0,
    )
    u = rng.random((p60.shape[0], n))
    draws = np.where(
        u < p60[:, None],
        np.rint(long_mean)[:, None],
        np.where(u < (p60 + short)[:, None], _SHORT_MINUTES, 0),
    )
    return draws.astype(np.int64)


def scoreline_samples(
    home_eg: float, away_eg: float, n: int, rng: np.random.Generator
) -> IntArray:
    """Draw ``(n, 2)`` home/away goals as independent Poissons."""
    return np.column_stack(
        [rng.poisson(float(home_eg), n), rng.poisson(float(away_eg), n)]
    ).astype(np.int64)


def _fixture_arms(
    *,
    model_id: str,
    as_of: GWKey,
    fixture_id: int,
    components: tuple[str, ...],
    players: pl.DataFrame,
    home_eg: float,
    away_eg: float,
    realised_score: tuple[int, int],
    realised_weights: pl.DataFrame,
    rules: Rules,
    n_sims: int,
) -> dict[str, pl.DataFrame]:
    draw = seed_for(f"{model_id}|draw", as_of, fixture_id)
    scores = scoreline_samples(home_eg, away_eg, n_sims, draw)
    mins = minutes_samples(
        players["xmins"].to_numpy(),
        players["p_played"].to_numpy(),
        players["p_60"].to_numpy(),
        n_sims,
        draw,
    )
    sim_players = players.select(
        "player_key", "side", "position", "goal_weight", "assist_weight"
    )
    other = np.zeros((players.height, 3), dtype=np.float64)
    out: dict[str, pl.DataFrame] = {}
    sim = simulate_match(
        scores, sim_players, mins, other, rules, seed_for(model_id, as_of, fixture_id)
    )
    out["control"] = points_pmf_from_simulation(
        sim.points, sim.player_key, fixture_id=fixture_id
    )
    for component in components:
        out[component] = oracle_fixture_pmf(
            component=component,
            minutes=mins,
            scorelines=scores,
            sim_players=sim_players,
            other_grid=other,
            rules=rules,
            rng=seed_for(model_id, as_of, fixture_id),
            fixture_id=fixture_id,
            realised_minutes=players["real_minutes"].to_numpy(),
            realised_scoreline=realised_score,
            realised_weights=realised_weights,
        )
    return out


def oracle_attribution(
    *,
    model_id: str,
    minutes: pl.DataFrame,
    scoreline: pl.DataFrame,
    involvement: pl.DataFrame,
    outcomes: pl.DataFrame,
    results: pl.DataFrame,
    components: tuple[str, ...] = SUPPORTED_COMPONENTS,
    horizon: int = 1,
    n_sims: int = DEFAULT_N_SIMS,
    per_gw: bool = False,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pl.DataFrame:
    """Attribute points-PMF error to components from stored official tables.

    Args:
        model_id: Model the component tables came from; seeds ``seed_for``.
        minutes: ``ComponentMinutesSchema`` rows (stored official run tables).
        scoreline: ``ComponentScorelineSchema`` rows.
        involvement: ``ComponentInvolvementSchema`` rows.
        outcomes: ``OracleOutcomesSchema`` realised player–fixture outcomes.
        results: ``OracleFixtureResultsSchema`` final scorelines.
        components: Oracle components to attribute (``SUPPORTED_COMPONENTS``).
        horizon: Keep component rows with this ``horizon`` (1 = next GW).
        n_sims: Simulations per fixture and arm.
        per_gw: Also emit per-gameweek rows.
        bootstrap_reps: Block-bootstrap-by-GW replicates for the CIs.
        bootstrap_seed: Bootstrap seed.

    Returns:
        ``ErrorAttributionSchema`` frame; empty (valid) when no fixture has
        stored components and a final result.

    Raises:
        ValueError: ``components`` has an unsupported entry.
    """
    bad = [c for c in components if c not in SUPPORTED_COMPONENTS]
    if bad:
        raise ValueError(f"unsupported oracle components: {bad}")
    mins = require_dataframe(ComponentMinutesSchema.validate(minutes))
    score = require_dataframe(ComponentScorelineSchema.validate(scoreline))
    inv = require_dataframe(ComponentInvolvementSchema.validate(involvement))
    real = require_dataframe(OracleOutcomesSchema.validate(outcomes))
    res = require_dataframe(OracleFixtureResultsSchema.validate(results))

    control: list[pl.DataFrame] = []
    oracle: dict[str, list[pl.DataFrame]] = {c: [] for c in components}
    keys = (
        mins.filter(pl.col("horizon") == horizon)
        .select("as_of_season", "as_of_gw", "target_season", "fixture_id")
        .unique()
        .sort("as_of_season", "as_of_gw", "fixture_id")
    )
    for key in keys.iter_rows(named=True):
        fixture_id = int(key["fixture_id"])
        season = str(key["target_season"])
        result = res.filter(
            (pl.col("season") == season) & (pl.col("fixture_id") == fixture_id)
        )
        sides = score.filter(
            (pl.col("fixture_id") == fixture_id)
            & (pl.col("as_of_gw") == key["as_of_gw"])
        )
        if result.is_empty() or sides.height != 2:
            continue
        home_key = int(result["team_h_key"][0])
        fixture_real = real.filter(
            (pl.col("season") == season) & (pl.col("fixture_id") == fixture_id)
        ).select(
            "player_key",
            "position",
            pl.col("minutes").alias("real_minutes"),
        )
        players = (
            mins.filter(
                (pl.col("fixture_id") == fixture_id)
                & (pl.col("as_of_gw") == key["as_of_gw"])
                & (pl.col("horizon") == horizon)
            )
            .join(
                inv.select("player_key", "fixture_id", "goal_weight", "assist_weight"),
                on=["player_key", "fixture_id"],
            )
            .join(fixture_real, on="player_key")
            .with_columns(
                pl.when(pl.col("team_key") == home_key)
                .then(pl.lit("home"))
                .otherwise(pl.lit("away"))
                .alias("side")
            )
            .sort("player_key")
        )
        if players.is_empty():
            continue
        scored_out = real.filter(
            (pl.col("season") == season) & (pl.col("fixture_id") == fixture_id)
        )
        eg = {bool(r["is_home"]): float(r["team_eg"]) for r in sides.to_dicts()}
        arms = _fixture_arms(
            model_id=model_id,
            as_of=GWKey(str(key["as_of_season"]), int(key["as_of_gw"])),
            fixture_id=fixture_id,
            components=components,
            players=players,
            home_eg=eg[True],
            away_eg=eg[False],
            realised_score=(
                int(result["team_h_score"][0]),
                int(result["team_a_score"][0]),
            ),
            realised_weights=realised_involvement_weights(scored_out),
            rules=Rules.for_season(season),
            n_sims=n_sims,
        )
        control.append(score_points_pmf(arms["control"], scored_out))
        for component in components:
            oracle[component].append(score_points_pmf(arms[component], scored_out))

    if not control or not any(oracle.values()):
        empty = pl.DataFrame(
            schema={
                **ERROR_ATTRIBUTION_COLUMNS,
                **{
                    k: pl.Float64()
                    for k in ("gain_rps", "gain_log_score", "gain_mse_mean")
                },
            }
        )
        return attribute_errors(empty, model_id=model_id)
    control_scores = pl.concat(control)
    gains = pl.concat(
        [
            oracle_gains(control_scores, pl.concat(frames), component=component)
            for component, frames in oracle.items()
        ]
    )
    return attribute_errors(
        gains,
        model_id=model_id,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        per_gw=per_gw,
    )
