"""Oracle-gain driver: error attribution from stored official component tables.

Rebuilds each fixture's simulator inputs from the stored
``predictions/components/{minutes,scoreline,involvement}`` summaries, then
re-simulates the control and one arm per oracle component through
``fplt.models.simulation.simulate_match`` (never by chaining point estimates)
and feeds the paired scores to ``attribute_errors`` (toolkit §1.1, #487).

When the run also stored the full outputs (``scoreline_pmf`` /
``minutes_pmf``, #523) the control draws scorelines and minutes from those
exact distributions (``ScorelineDist`` / ``MinutesDist``), so Dixon–Coles
correlation and the real minutes shape are kept. Fixtures without them (older
runs) fall back to the summary reconstruction: scorelines are independent
Poissons on ``team_eg`` / ``opp_eg`` (no Dixon–Coles low-score correlation),
minutes are a three-point draw (0, 30, long) matching ``p_played``, ``p_60``
and ``xmins``, and the other-points grid is zero unless the run stored
``other.parquet``.
The ``other`` oracle (bonus, cards, defensive contribution, saves) needs that
stored grid for a faithful control, so it is computed only for fixtures that
have one; realised other points are ``pts`` minus the points the simulator
derives from minutes, goals, assists, clean sheet and goals conceded. The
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
from fplt.models.distributions import (
    MAX_GOALS,
    MinutesDist,
    ScorelineDist,
)
from fplt.models.simulation import simulate_match
from fplt.schemas.error_attribution import ERROR_ATTRIBUTION_COLUMNS
from fplt.schemas.oracle_driver import OracleFixtureResultsSchema, OracleOutcomesSchema
from fplt.schemas.run_components import (
    ComponentInvolvementSchema,
    ComponentMinutesSchema,
    ComponentScorelineSchema,
)
from fplt.scoring.rules import MatchStats, Rules
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.rng import seed_for

IntArray = NDArray[np.integer]
SUPPORTED_COMPONENTS: tuple[str, ...] = (
    "minutes",
    "scoreline",
    "involvement",
    "other",
)
_BUCKETS = ("0", "1-59", "60+")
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


def stored_draws(
    *,
    scoreline_pmf: pl.DataFrame | None,
    minutes_pmf: pl.DataFrame | None,
    as_of: GWKey,
    fixture_id: int,
    player_keys: NDArray[np.integer],
    n: int,
    rng: np.random.Generator,
) -> tuple[IntArray, IntArray] | None:
    """Draw ``(scorelines (n, 2), minutes (players, n))`` from stored PMFs.

    Args:
        scoreline_pmf: ``ComponentScorelinePmfSchema`` rows (any run) or ``None``.
        minutes_pmf: ``ComponentMinutesPmfSchema`` rows or ``None``.
        as_of: Deadline of the run the fixture came from.
        fixture_id: Fixture to draw.
        player_keys: Players (in output row order) needing minutes draws.
        n: Number of draws.
        rng: Generator consumed in the model's order (scoreline, then minutes).

    Returns:
        The draws, or ``None`` when either PMF is missing for this fixture or
        does not cover every player (caller falls back to the reconstruction).
    """
    if scoreline_pmf is None or minutes_pmf is None:
        return None
    where = (
        (pl.col("as_of_season") == as_of.season)
        & (pl.col("as_of_gw") == as_of.gw)
        & (pl.col("fixture_id") == fixture_id)
    )
    cells = scoreline_pmf.filter(where)
    rows = minutes_pmf.filter(where)
    if cells.is_empty() or rows.is_empty():
        return None
    wide = rows.pivot(on="minutes_bin", index="player_key", values="probability")
    keys = pl.DataFrame({"player_key": player_keys.astype(np.int64)})
    wide = keys.join(wide, on="player_key", how="left", validate="m:1")
    bins = sorted(int(c) for c in wide.columns if c != "player_key")
    grid = np.nan_to_num(wide.select([str(b) for b in bins]).to_numpy(), nan=0.0)
    if not (grid.sum(axis=1) > 0).all():
        return None
    size = MAX_GOALS + 1
    pmf = np.zeros((1, size + 1, size + 1))
    pmf[0, cells["home_goals"].to_numpy(), cells["away_goals"].to_numpy()] = cells[
        "probability"
    ].to_numpy()
    scores = ScorelineDist(np.array([fixture_id]), pmf).sample(rng, n)[0]
    minutes = MinutesDist(
        keys.with_columns(pl.lit(fixture_id).alias("fixture_id")),
        np.asarray(bins, dtype=np.int64),
        grid,
    ).sample(rng, n)
    return scores.astype(np.int64), minutes


def stored_other_grid(
    other: pl.DataFrame | None,
    *,
    as_of: GWKey,
    fixture_id: int,
    player_keys: NDArray[np.integer],
) -> NDArray[np.floating] | None:
    """Return the stored ``(players, 3)`` other-points totals, or ``None``.

    ``None`` when the run stored no ``other`` rows for this fixture or any
    player lacks a full bucket row (the ``other`` oracle is then skipped).
    """
    if other is None:
        return None
    rows = other.filter(
        (pl.col("as_of_season") == as_of.season)
        & (pl.col("as_of_gw") == as_of.gw)
        & (pl.col("fixture_id") == fixture_id)
    )
    if rows.is_empty():
        return None
    wide = rows.pivot(on="minutes_bucket", index="player_key", values="total")
    keys = pl.DataFrame({"player_key": player_keys.astype(np.int64)})
    grid = keys.join(wide, on="player_key", how="left", validate="m:1")
    if any(b not in grid.columns for b in _BUCKETS):
        return None
    values = grid.select(list(_BUCKETS)).to_numpy().astype(np.float64)
    return None if np.isnan(values).any() else values


def realised_other_points(
    players: pl.DataFrame, rules: Rules, *, conceded_home: int, conceded_away: int
) -> NDArray[np.floating]:
    """Realised other points per player: ``pts`` minus the match-derived part.

    The match-derived part is what the simulator itself computes (appearance,
    goals, assists, clean sheet, goals conceded). The remainder is bonus,
    cards, saves, defensive contribution and other events.

    Args:
        players: Rows with ``position``, ``side``, ``real_minutes``,
            ``real_goals``, ``real_assists`` and ``real_pts``.
        rules: Scoring rules for the season.
        conceded_home: Goals the home side conceded.
        conceded_away: Goals the away side conceded.
    """
    out: list[float] = []
    for row in players.iter_rows(named=True):
        conceded = conceded_home if row["side"] == "home" else conceded_away
        minutes = int(row["real_minutes"])
        stats = MatchStats(
            position=row["position"],
            minutes=minutes,
            goals_scored=int(row["real_goals"]),
            assists=int(row["real_assists"]),
            clean_sheets=int(conceded == 0 and minutes >= 60),
            goals_conceded=conceded,
        )
        out.append(float(row["real_pts"]) - float(rules.score(stats)))
    return np.asarray(out, dtype=np.float64)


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
    scoreline_pmf: pl.DataFrame | None = None,
    minutes_pmf: pl.DataFrame | None = None,
    other_grid: NDArray[np.floating] | None = None,
    realised_other: NDArray[np.floating] | None = None,
) -> dict[str, pl.DataFrame]:
    draw = seed_for(f"{model_id}|draw", as_of, fixture_id)
    stored = stored_draws(
        scoreline_pmf=scoreline_pmf,
        minutes_pmf=minutes_pmf,
        as_of=as_of,
        fixture_id=fixture_id,
        player_keys=players["player_key"].to_numpy(),
        n=n_sims,
        rng=draw,
    )
    if stored is not None:
        scores, mins = stored
    else:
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
    other = (
        other_grid
        if other_grid is not None
        else np.zeros((players.height, 3), dtype=np.float64)
    )
    out: dict[str, pl.DataFrame] = {}
    sim = simulate_match(
        scores, sim_players, mins, other, rules, seed_for(model_id, as_of, fixture_id)
    )
    out["control"] = points_pmf_from_simulation(
        sim.points, sim.player_key, fixture_id=fixture_id
    )
    for component in components:
        if component == "other" and other_grid is None:
            continue  # no stored grid: a zero-grid control would be unfaithful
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
            realised_other_total=realised_other,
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
    scoreline_pmf: pl.DataFrame | None = None,
    minutes_pmf: pl.DataFrame | None = None,
    other: pl.DataFrame | None = None,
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
        scoreline_pmf: Optional ``ComponentScorelinePmfSchema`` rows (#523);
            with ``minutes_pmf`` they replace the reconstruction per fixture.
        minutes_pmf: Optional ``ComponentMinutesPmfSchema`` rows.
        other: Optional ``ComponentOtherSchema`` rows (#523). Only fixtures
            with a stored grid get an ``other`` oracle arm.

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
            pl.col("goals").alias("real_goals"),
            pl.col("assists").alias("real_assists"),
            pl.col("pts").alias("real_pts"),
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
                validate="m:1",
            )
            .join(fixture_real, on="player_key", validate="m:1")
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
        as_of = GWKey(str(key["as_of_season"]), int(key["as_of_gw"]))
        rules = Rules.for_season(season)
        other_grid = stored_other_grid(
            other,
            as_of=as_of,
            fixture_id=fixture_id,
            player_keys=players["player_key"].to_numpy(),
        )
        realised_other = (
            None
            if other_grid is None
            else realised_other_points(
                players,
                rules,
                conceded_home=int(result["team_a_score"][0]),
                conceded_away=int(result["team_h_score"][0]),
            )
        )
        eg = {bool(r["is_home"]): float(r["team_eg"]) for r in sides.to_dicts()}
        arms = _fixture_arms(
            model_id=model_id,
            as_of=as_of,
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
            rules=rules,
            n_sims=n_sims,
            scoreline_pmf=scoreline_pmf,
            minutes_pmf=minutes_pmf,
            other_grid=other_grid,
            realised_other=realised_other,
        )
        control.append(score_points_pmf(arms["control"], scored_out))
        for component in components:
            if component in arms:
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
            if frames
        ]
    )
    return attribute_errors(
        gains,
        model_id=model_id,
        bootstrap_reps=bootstrap_reps,
        bootstrap_seed=bootstrap_seed,
        per_gw=per_gw,
    )
