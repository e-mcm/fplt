"""PIT-safe covariates and the screen driver for the signal screen (#486).

Every table is read through a ``PITView`` at the row's own gameweek deadline,
so a covariate can never use data published after the cut-off (toolkit §1.2).
"""

from __future__ import annotations

import polars as pl

from fplt.backtest.signal_screen import DEFAULT_FDR_ALPHA, screen_signals
from fplt.data.pit import PITData, PITView
from fplt.schemas.signal_inputs import SIGNAL_COVARIATE_COLUMNS, SignalCovariatesSchema
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

COVARIATE_COLUMNS: tuple[str, ...] = ("rest_days", "minutes_last_3")
_KEYS = ("season", "gw", "player_key", "fixture_id")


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
    base = rows.join(players, on="player_key", how="left").join(
        target, on="fixture_id", how="left"
    )
    prev = (
        base.select("team_key", "target_kick")
        .unique()
        .join(team_kick, on="team_key", how="inner")
        .filter(pl.col("kickoff_time") < pl.col("target_kick"))
        .group_by("team_key", "target_kick")
        .agg(pl.col("kickoff_time").max().alias("prev_kick"))
    )
    rest = (
        base.join(prev, on=["team_key", "target_kick"], how="left")
        .with_columns(
            (
                (pl.col("target_kick") - pl.col("prev_kick")).dt.total_seconds()
                / 86400.0
            ).alias("rest_days")
        )
        .select(*_KEYS, "rest_days")
    )
    minutes = (
        view.table("player_fixture_stats")
        .filter((pl.col("season") == season) & (pl.col("gw") < view.as_of.gw))
        .group_by("player_key", "fixture_id", "gw")
        .agg(pl.col("minutes").sum())
        .collect()
        .sort("gw", "fixture_id", descending=True)
        .group_by("player_key", maintain_order=True)
        .head(3)
        .group_by("player_key")
        .agg(pl.col("minutes").sum().cast(pl.Float64).alias("minutes_last_3"))
    )
    return rest.join(minutes, on="player_key", how="left")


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
        parts.append(rows.join(part, on=list(_KEYS), how="left"))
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
