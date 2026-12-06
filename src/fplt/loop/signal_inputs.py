"""PIT-safe covariates and the screen driver for the signal screen (#486).

Every table is read through a ``PITView`` at the row's own gameweek deadline,
so a covariate can never use data published after the cut-off (toolkit §1.2).
"""

from __future__ import annotations

import math

import polars as pl

from fplt.backtest.signal_screen import DEFAULT_FDR_ALPHA, screen_signals
from fplt.data.appearances import unique_appearances
from fplt.data.pit import PITData, PITView
from fplt.schemas.signal_inputs import SIGNAL_COVARIATE_COLUMNS, SignalCovariatesSchema
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

COVARIATE_COLUMNS: tuple[str, ...] = (
    "rest_days",
    "minutes_last_3",
    "lineup_confidence",
    "odds_implied_goals",
    "set_piece_duty",
    "rotation_index",
)
_KEYS = ("season", "gw", "player_key", "fixture_id")
_ROTATION_WINDOW = 5
_ROTATION_MIN_FIXTURES = 3


def _poisson_total_from_over(p_over: float) -> float:
    """Poisson mean whose P(total >= 3) equals ``p_over`` (bisection)."""
    lo, hi = 1e-3, 12.0
    for _ in range(60):
        mid = (lo + hi) / 2
        tail = 1.0 - math.exp(-mid) * (1.0 + mid + mid * mid / 2.0)
        lo, hi = (mid, hi) if tail < p_over else (lo, mid)
    return (lo + hi) / 2


def _implied_goals(row: dict[str, float | None]) -> dict[str, float | None]:
    """Home/away expected goals from one de-vigged odds row (null w/o O/U)."""
    over, under = row["over_25_odds"], row["under_25_odds"]
    if over is None or under is None:
        return {"home_goals": None, "away_goals": None}
    p_over = (1 / over) / (1 / over + 1 / under)
    total = _poisson_total_from_over(p_over)
    inv = [1 / float(row[k] or 1) for k in ("home_odds", "draw_odds", "away_odds")]
    book = sum(inv)
    p_h, p_d, p_a = (x / book for x in inv)
    return {
        "home_goals": total * (p_h + p_d / 2),
        "away_goals": total * (p_a + p_d / 2),
    }


def _odds_goals(view: PITView, season: str) -> pl.DataFrame:
    """Per-fixture implied goals from deadline-legal prematch odds only."""
    odds = (
        view.table("match_odds")
        .filter(
            (pl.col("season") == season)
            & (pl.col("odds_kind") == "prematch_scheduled")
            & pl.col("fixture_id").is_not_null()
        )
        .sort("available_at")
        .unique(subset=["fixture_id"], keep="last")
        .collect()
    )
    rows = [
        {"fixture_id": r["fixture_id"], **_implied_goals(r)}
        for r in odds.iter_rows(named=True)
    ]
    schema = {
        "fixture_id": pl.Int64,
        "home_goals": pl.Float64,
        "away_goals": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema)


def _group_covariates(view: PITView, rows: pl.DataFrame) -> pl.DataFrame:
    """Covariates for panel ``rows`` of one (season, gw), read via ``view``."""
    season = view.as_of.season
    fixtures = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("season") == season)
        .collect()
    )
    team_kick = pl.concat(
        [
            fixtures.select("kickoff_time", team_key="team_h_key"),
            fixtures.select("kickoff_time", team_key="team_a_key"),
        ]
    ).filter(pl.col("kickoff_time") <= view.cutoff)
    players = (
        view.latest("players", by=["season", "player_key"])
        .filter(pl.col("season") == season)
        .select("player_key", "team_key")
        .collect()
    )
    target = fixtures.select("fixture_id", target_kick="kickoff_time")
    base = rows.join(players, on="player_key", how="left", validate="m:1").join(
        target, on="fixture_id", how="left", validate="m:1"
    )
    prev = (
        base.select("team_key", "target_kick")
        .unique()
        # m:m on purpose: a team can have several target kickoffs (double GW)
        # and every one pairs with all of that team's earlier kickoffs.
        .join(team_kick, on="team_key", how="inner", validate="m:m")
        .filter(pl.col("kickoff_time") < pl.col("target_kick"))
        .group_by("team_key", "target_kick")
        .agg(pl.col("kickoff_time").max().alias("prev_kick"))
    )
    rest = (
        base.join(prev, on=["team_key", "target_kick"], how="left", validate="m:1")
        .with_columns(
            (
                (pl.col("target_kick") - pl.col("prev_kick")).dt.total_seconds()
                / 86400.0
            ).alias("rest_days")
        )
        .select(*_KEYS, "rest_days")
    )
    visible = (
        view.table("player_fixture_stats")
        .filter((pl.col("season") == season) & (pl.col("gw") < view.as_of.gw))
        .collect()
    )
    # One row per appearance: live captures restage each played fixture.
    per_fixture = (
        unique_appearances(visible)
        .select("player_key", "fixture_id", "gw", "minutes")
        .sort("gw", "fixture_id", descending=True)
    )
    minutes = (
        per_fixture.group_by("player_key", maintain_order=True)
        .head(3)
        .group_by("player_key")
        .agg(pl.col("minutes").sum().cast(pl.Float64).alias("minutes_last_3"))
    )
    rotation = (
        per_fixture.group_by("player_key", maintain_order=True)
        .head(_ROTATION_WINDOW)
        .group_by("player_key")
        .agg(
            pl.col("minutes").cast(pl.Float64).std(ddof=0).alias("_std"),
            pl.len().alias("_n"),
        )
        .select(
            "player_key",
            pl.when(pl.col("_n") >= _ROTATION_MIN_FIXTURES)
            .then(pl.col("_std"))
            .alias("rotation_index"),
        )
    )
    lineups = (
        view.table("predicted_lineups")
        .filter(
            (pl.col("season") == season)
            & pl.col("fixture_id").is_not_null()
            & pl.col("player_key").is_not_null()
        )
        .sort("available_at")
        .unique(subset=["fixture_id", "player_key"], keep="last")
        .select(
            "fixture_id",
            "player_key",
            pl.when(pl.col("role") == "start")
            .then(pl.col("confidence"))
            .otherwise(pl.when(pl.col("confidence").is_not_null()).then(0.0))
            .alias("lineup_confidence"),
        )
        .collect()
    )
    duty = (
        view.latest("player_status", by=["season", "player_key"])
        .filter(pl.col("season") == season)
        .select(
            "player_key",
            pl.when(pl.col("source") != "vaastav")
            .then(
                sum(
                    (pl.col(c) == 1).fill_null(False).cast(pl.Float64)
                    for c in (
                        "penalties_order",
                        "corners_and_indirect_freekicks_order",
                        "direct_freekicks_order",
                    )
                )
            )
            .alias("set_piece_duty"),
        )
        .collect()
    )
    goals = (
        base.select(*_KEYS, "team_key")
        .join(
            fixtures.select("fixture_id", "team_h_key", "team_a_key"),
            on="fixture_id",
            how="left",
            validate="m:1",
        )
        .join(_odds_goals(view, season), on="fixture_id", how="left", validate="m:1")
        .select(
            *_KEYS,
            pl.when(pl.col("team_key") == pl.col("team_h_key"))
            .then(pl.col("home_goals"))
            .when(pl.col("team_key") == pl.col("team_a_key"))
            .then(pl.col("away_goals"))
            .alias("odds_implied_goals"),
        )
    )
    return (
        rest.join(minutes, on="player_key", how="left", validate="m:1")
        .join(rotation, on="player_key", how="left", validate="m:1")
        .join(lineups, on=["fixture_id", "player_key"], how="left", validate="m:1")
        .join(duty, on="player_key", how="left", validate="m:1")
        .join(goals, on=list(_KEYS), how="left", validate="1:1")
    )


def build_pit_covariates(panel: pl.DataFrame, data: PITData) -> pl.DataFrame:
    """Build derived covariates for each residual-panel row, PIT-safe.

    Each (season, gw) group is read through ``data.view(GWKey(season, gw))``,
    so only rows with ``available_at`` at or before that deadline contribute.
    A covariate is null when no history is visible.

    Args:
        panel: Residual panel with ``season``, ``gw``, ``player_key`` and
            ``fixture_id`` (unique rows).
        data: Point-in-time accessor over the store or a curated build.

    Returns:
        ``SignalCovariatesSchema`` frame in ``panel`` row order.

    Raises:
        ValueError: ``panel`` lacks a key column.
    """
    missing = [c for c in _KEYS if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing columns: {missing}")
    keyed = panel.select(_KEYS).with_row_index("_i")
    parts: list[pl.DataFrame] = []
    for (season, gw), rows in keyed.group_by(["season", "gw"], maintain_order=True):
        view = data.view(GWKey(str(season), int(str(gw))))
        part = _group_covariates(view, rows.drop("_i"))
        parts.append(rows.join(part, on=list(_KEYS), how="left", validate="1:1"))
    if not parts:
        empty = pl.DataFrame(schema=SIGNAL_COVARIATE_COLUMNS)
        return require_dataframe(SignalCovariatesSchema.validate(empty))
    out = pl.concat(parts).sort("_i").drop("_i")
    return require_dataframe(SignalCovariatesSchema.validate(out))


def screen_pit_signals(
    panel: pl.DataFrame,
    data: PITData,
    *,
    component: str = "points",
    fdr_alpha: float = DEFAULT_FDR_ALPHA,
) -> pl.DataFrame:
    """Screen residuals against PIT-safe derived covariates.

    Args:
        panel: Residual panel (see ``screen_signals``) with ``season``,
            ``player_key`` and ``fixture_id``.
        data: Point-in-time accessor.
        component: Residual family label.
        fdr_alpha: Benjamini-Hochberg level.

    Returns:
        ``SignalScreenSchema`` table; one row per covariate (null stats when
        history is too thin).
    """
    covariates = build_pit_covariates(panel, data)
    return screen_signals(
        panel,
        {c: covariates[c] for c in COVARIATE_COLUMNS},
        component=component,
        sources={c: "derived" for c in COVARIATE_COLUMNS},
        fdr_alpha=fdr_alpha,
    )
