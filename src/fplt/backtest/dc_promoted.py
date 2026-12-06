"""Diagnostic: does ``dixon_coles`` mis-rate promoted teams? (#593)

Walks gameweeks 1..``first_n`` of each season, refits the score spec at every
deadline from the PIT view, and reports (a) predicted λ versus realised goals
for promoted and other teams, (b) score-slot metrics on fixtures involving a
promoted team, and (c) unweighted versus ξ-weighted match counts per team and
deadline. Diagnostic only: it reads the fitted model, it never changes it.

TODO(#589): add scoreline log-loss to ``_fixture_metrics`` once the new
score-slot metrics land on main.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandera.polars as pa
import polars as pl

import fplt.models.components.score  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.component_eval import scoreline_fixture_metrics
from fplt.backtest.walk_forward import allowed_seasons
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.component_params import DixonColesParams, parse_component_params
from fplt.models.spec import ModelSpec, get_component, load_model_specs
from fplt.schemas.dc_promoted import (
    EFFECTIVE_COUNT_COLUMNS,
    PROMOTED_METRIC_COLUMNS,
    PROMOTED_SIDE_COLUMNS,
    EffectiveCountSchema,
    PromotedBiasSchema,
    PromotedMetricSchema,
    PromotedSideRowSchema,
)
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe, require_not_none

logger = logging.getLogger(__name__)

DEFAULT_SPEC = "dixon_coles_v2"
_ALL = "all"


@dataclass(frozen=True)
class PromotedDiagnostic:
    """Validated diagnostic frames.

    Attributes:
        sides: ``PromotedSideRowSchema`` rows, one per team-side.
        bias: ``PromotedBiasSchema`` rows (λ vs goals, first ``first_n`` matches).
        metrics: ``PromotedMetricSchema`` rows for promoted-involved vs other.
        counts: ``EffectiveCountSchema`` rows per team and deadline.
    """

    sides: pl.DataFrame
    bias: pl.DataFrame
    metrics: pl.DataFrame
    counts: pl.DataFrame


def run_promoted_diagnostic(
    store: DataStore,
    seasons: list[str],
    *,
    spec: ModelSpec | None = None,
    first_n: int = 10,
) -> PromotedDiagnostic:
    """Measure promoted-team rating bias over ``seasons``.

    Each season is walked over gameweeks ``1..first_n`` with a refit at every
    deadline (the spec's ``refit`` policy is ignored). Promoted means no
    fixture in any earlier season visible in the spec's train window.

    Args:
        store: Staged data; predictions use PIT views, outcomes come from it.
        seasons: Seasons to diagnose, e.g. ``["2023-24"]``.
        spec: A ``dixon_coles`` score spec (default ``dixon_coles_v2``).
        first_n: Last gameweek walked and the cap on a team's match number.

    Returns:
        Frames validated by the ``fplt.schemas.dc_promoted`` schemas.

    Raises:
        ValueError: ``first_n`` < 1 or the spec is not a ``dixon_coles`` spec.
        KeyError: A walked gameweek is missing from the store.
    """
    if first_n < 1:
        raise ValueError(f"first_n must be positive, got {first_n}")
    spec = spec or load_model_specs()[DEFAULT_SPEC]
    if spec.kind != "dixon_coles":
        raise ValueError(f"spec kind must be 'dixon_coles', got {spec.kind!r}")
    params = parse_component_params(DixonColesParams, spec.params)
    pit = PITData(store)
    results = _final_results(store)
    sides: list[pl.DataFrame] = []
    fixture_scores: list[pl.DataFrame] = []
    counts: list[pl.DataFrame] = []
    for season in seasons:
        for as_of in pit.window(season, 1, first_n):
            view = pit.view(as_of).within_seasons(
                allowed_seasons(as_of, spec.train_window.seasons_back)
            )
            model = get_component(spec.kind)(spec)
            model.fit(view)
            targets = _target_fixtures(view, as_of)
            promoted = _promoted_keys(view, as_of.season)
            counts.append(_effective_counts(view, targets, as_of, promoted, params))
            side = _side_rows(model, view, targets, results, promoted, as_of)
            if side.is_empty():
                continue
            sides.append(side)
            scored = require_not_none(
                scoreline_fixture_metrics(model, view, as_of, store),
                what="scoreline metrics for a gameweek with finished fixtures",
            )
            involved = side.filter(pl.col("promoted"))["fixture_id"].unique()
            fixture_scores.append(
                scored.with_columns(
                    pl.lit(season).alias("season"),
                    pl.col("fixture_id").is_in(involved.implode()).alias("involved"),
                )
            )
    side_frame = _validated(
        _concat(sides, PROMOTED_SIDE_COLUMNS), PromotedSideRowSchema
    )
    side_frame = side_frame.filter(pl.col("match_no") <= first_n)
    return PromotedDiagnostic(
        sides=side_frame,
        bias=_validated(_bias(side_frame), PromotedBiasSchema),
        metrics=_validated(_fixture_metrics(fixture_scores), PromotedMetricSchema),
        counts=_validated(
            _concat(counts, EFFECTIVE_COUNT_COLUMNS), EffectiveCountSchema
        ),
    )


def write_promoted_diagnostic(result: PromotedDiagnostic, output_dir: Path) -> None:
    """Write each frame as ``<name>.parquet`` under ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("sides", "bias", "metrics", "counts"):
        getattr(result, name).write_parquet(output_dir / f"{name}.parquet")


def format_promoted_diagnostic(result: PromotedDiagnostic) -> str:
    """Pretty-print bias, metrics and the mean effective count for the CLI."""
    if result.sides.is_empty():
        return "(no finished fixtures in the window)"
    counts = (
        result.counts.group_by("promoted")
        .agg(
            pl.col("n_matches").mean(),
            pl.col("n_effective").mean(),
            pl.col("shrink_raw").mean(),
            pl.col("shrink_eff").mean(),
        )
        .sort("promoted")
    )
    return "\n\n".join(
        [str(result.bias.sort(["season", "cohort"])), str(result.metrics), str(counts)]
    )


def _concat(
    frames: list[pl.DataFrame], columns: dict[str, pl.DataType]
) -> pl.DataFrame:
    if not frames:
        return pl.DataFrame(schema=columns)
    return pl.concat(frames, how="vertical")


def _validated(frame: pl.DataFrame, schema: type[pa.DataFrameModel]) -> pl.DataFrame:
    return require_dataframe(schema.validate(frame))


def _final_results(store: DataStore) -> pl.DataFrame:
    """Latest finished score per fixture (evaluation only; post-deadline)."""
    return (
        store.read("fixtures")
        .filter(pl.col("finished") & pl.col("team_h_score").is_not_null())
        .sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
        .select("season", "fixture_id", "team_h_score", "team_a_score")
    )


def _target_fixtures(view: PITView, as_of: GWKey) -> pl.DataFrame:
    """Fixtures of ``as_of`` with each team's match number by kickoff."""
    season = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("season") == as_of.season)
        .collect()
    )
    legs = pl.concat(
        [
            season.select(
                "fixture_id", "kickoff_time", pl.col("team_h_key").alias("t")
            ),
            season.select(
                "fixture_id", "kickoff_time", pl.col("team_a_key").alias("t")
            ),
        ]
    ).with_columns(
        pl.col("kickoff_time")
        .rank("ordinal")
        .over("t")
        .cast(pl.Int64)
        .alias("match_no")
    )
    numbers = legs.select("fixture_id", "t", "match_no")
    return (
        season.filter(pl.col("gw") == as_of.gw)
        .select("season", "gw", "fixture_id", "team_h_key", "team_a_key")
        .join(
            numbers.rename({"t": "team_h_key", "match_no": "match_no_h"}),
            on=["fixture_id", "team_h_key"],
            validate="m:1",
        )
        .join(
            numbers.rename({"t": "team_a_key", "match_no": "match_no_a"}),
            on=["fixture_id", "team_a_key"],
            validate="m:1",
        )
    )


def _promoted_keys(view: PITView, season: str) -> set[int]:
    """Teams of ``season`` with no fixture in an earlier visible season.

    Empty when no earlier season is visible, so a first season in the data
    flags nobody rather than everybody.
    """
    fixtures = view.latest("fixtures", by=["season", "fixture_id"]).collect()
    earlier = fixtures.filter(pl.col("season") != season)
    if earlier.is_empty():
        return set()
    seen = set(earlier["team_h_key"].to_list()) | set(earlier["team_a_key"].to_list())
    current = fixtures.filter(pl.col("season") == season)
    teams = set(current["team_h_key"].to_list()) | set(current["team_a_key"].to_list())
    return {int(team) for team in teams - seen}


def _side_rows(
    model: Any,
    view: PITView,
    targets: pl.DataFrame,
    results: pl.DataFrame,
    promoted: set[int],
    as_of: GWKey,
) -> pl.DataFrame:
    """Team-side rows for finished fixtures of ``as_of`` (predict at the deadline)."""
    finished = targets.join(results, on=["season", "fixture_id"], validate="m:1")
    if finished.is_empty():
        return pl.DataFrame(schema=PROMOTED_SIDE_COLUMNS)
    dist = model.predict(view, finished)
    eg = dist.expected_goals()
    joined = finished.join(eg, on="fixture_id", validate="1:1")
    flags = {"promoted": pl.col("team_key").is_in(sorted(promoted))}
    home = joined.select(
        "season",
        "gw",
        "fixture_id",
        pl.col("team_h_key").alias("team_key"),
        pl.lit(True).alias("is_home"),
        pl.col("match_no_h").alias("match_no"),
        pl.col("home_eg").alias("lambda_for"),
        pl.col("away_eg").alias("lambda_against"),
        pl.col("team_h_score").cast(pl.Float64).alias("goals_for"),
        pl.col("team_a_score").cast(pl.Float64).alias("goals_against"),
    )
    away = joined.select(
        "season",
        "gw",
        "fixture_id",
        pl.col("team_a_key").alias("team_key"),
        pl.lit(False).alias("is_home"),
        pl.col("match_no_a").alias("match_no"),
        pl.col("away_eg").alias("lambda_for"),
        pl.col("home_eg").alias("lambda_against"),
        pl.col("team_a_score").cast(pl.Float64).alias("goals_for"),
        pl.col("team_h_score").cast(pl.Float64).alias("goals_against"),
    )
    both = pl.concat([home, away]).with_columns(**flags)
    return both.select(list(PROMOTED_SIDE_COLUMNS))


def _bias(sides: pl.DataFrame) -> pl.DataFrame:
    """λ versus realised goals per cohort, per season and pooled."""
    frame = sides.with_columns(
        pl.when(pl.col("promoted"))
        .then(pl.lit("promoted"))
        .otherwise(pl.lit("non_promoted"))
        .alias("cohort")
    )
    pooled = frame.with_columns(pl.lit(_ALL).alias("season"))
    stacked = pl.concat([frame, pooled]) if not frame.is_empty() else frame
    return (
        stacked.group_by("season", "cohort")
        .agg(
            pl.len().cast(pl.Int64).alias("n"),
            pl.col("lambda_for").mean().alias("mean_lambda_for"),
            pl.col("goals_for").mean().alias("mean_goals_for"),
            pl.col("lambda_against").mean().alias("mean_lambda_against"),
            pl.col("goals_against").mean().alias("mean_goals_against"),
        )
        .with_columns(
            (pl.col("mean_lambda_for") - pl.col("mean_goals_for")).alias("bias_for"),
            _ratio("mean_lambda_for", "mean_goals_for").alias("ratio_for"),
            (pl.col("mean_lambda_against") - pl.col("mean_goals_against")).alias(
                "bias_against"
            ),
            _ratio("mean_lambda_against", "mean_goals_against").alias("ratio_against"),
        )
        .select(
            "season",
            "cohort",
            "n",
            "mean_lambda_for",
            "mean_goals_for",
            "bias_for",
            "ratio_for",
            "mean_lambda_against",
            "mean_goals_against",
            "bias_against",
            "ratio_against",
        )
        .sort("season", "cohort")
    )


def _ratio(num: str, den: str) -> pl.Expr:
    return pl.when(pl.col(den) > 0).then(pl.col(num) / pl.col(den)).otherwise(None)


def _fixture_metrics(scored: list[pl.DataFrame]) -> pl.DataFrame:
    """Mean RPS, 1X2 log-loss and CS Brier by cohort, per season and pooled."""
    if not scored:
        return pl.DataFrame(schema=PROMOTED_METRIC_COLUMNS)
    frame = pl.concat(scored).with_columns(
        pl.when(pl.col("involved"))
        .then(pl.lit("promoted_involved"))
        .otherwise(pl.lit("other"))
        .alias("cohort"),
        ((pl.col("brier_cs_home") + pl.col("brier_cs_away")) / 2).alias("brier_cs"),
    )
    stacked = pl.concat([frame, frame.with_columns(pl.lit(_ALL).alias("season"))])
    long = stacked.unpivot(
        ["rps", "logloss", "brier_cs"],
        index=["season", "cohort"],
        variable_name="metric",
        value_name="value",
    )
    return (
        long.group_by("season", "cohort", "metric")
        .agg(pl.col("value").mean(), pl.len().cast(pl.Int64).alias("n"))
        .select(list(PROMOTED_METRIC_COLUMNS))
        .sort("season", "cohort", "metric")
    )


def _effective_counts(
    view: PITView,
    targets: pl.DataFrame,
    as_of: GWKey,
    promoted: set[int],
    params: DixonColesParams,
) -> pl.DataFrame:
    """Raw vs ξ-weighted finished-match counts for each team playing ``as_of``."""
    teams = sorted(
        {int(t) for t in targets["team_h_key"].to_list()}
        | {int(t) for t in targets["team_a_key"].to_list()}
    )
    played = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("finished") & pl.col("team_h_score").is_not_null())
        .collect()
    )
    totals: dict[int, tuple[float, float]] = {}
    if not played.is_empty():
        kick = played["kickoff_time"].to_numpy()
        days = (kick.max() - kick) / np.timedelta64(1, "D")
        weight = np.exp(-params.xi * days.astype(np.float64))
        for column in ("team_h_key", "team_a_key"):
            for team, w in zip(played[column].to_list(), weight.tolist(), strict=True):
                raw, eff = totals.get(int(team), (0.0, 0.0))
                totals[int(team)] = (raw + 1.0, eff + w)
    rows: list[dict[str, object]] = []
    for team in teams:
        raw, eff = totals.get(team, (0.0, 0.0))
        is_promoted = team in promoted
        prior = max(params.new_team_prior_strength, 0.0)
        if is_promoted:
            prior = max(prior, params.promoted_prior_strength)
        rows.append(
            {
                "season": as_of.season,
                "gw": as_of.gw,
                "team_key": team,
                "promoted": is_promoted,
                "n_matches": raw,
                "n_effective": eff,
                "shrink_raw": prior / (raw + prior) if raw + prior > 0 else None,
                "shrink_eff": prior / (eff + prior) if eff + prior > 0 else None,
            }
        )
    return pl.DataFrame(rows, schema=EFFECTIVE_COUNT_COLUMNS)
