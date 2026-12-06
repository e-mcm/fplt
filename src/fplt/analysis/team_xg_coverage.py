"""Per-season coverage diagnostic for Opta team xG (and Understat, if staged)."""

from __future__ import annotations

import polars as pl

from fplt.data.pit import PITView
from fplt.data.team_xg import team_fixture_xg
from fplt.schemas.team_xg import TeamXgCoverageSchema


def team_xg_coverage(view: PITView) -> pl.DataFrame:
    """Report per-season share of fixtures with complete team xG.

    Understat is reported only as row coverage (``understat_team_matches`` rows
    over two per fixture): ``absent`` when the table has no rows for the
    season. Agreement between sources is a follow-up.

    Args:
        view: Point-in-time view; use a late cutoff to cover whole seasons.

    Returns:
        One row per season, validated against ``TeamXgCoverageSchema``.
    """
    xg = team_fixture_xg(view)
    understat = (
        view.table("understat_team_matches")
        .group_by("season")
        .agg(understat_rows=pl.len())
        .collect()
    )
    out = (
        xg.group_by("season")
        .agg(
            n_fixtures=pl.col("fixture_id").n_unique(),
            n_unmapped=pl.col("fixture_id").filter(pl.col("unmapped")).n_unique(),
            n_complete=pl.col("fixture_id").filter(pl.col("complete")).n_unique(),
            mean_xg=pl.col("xg_for").filter(pl.col("complete")).mean(),
            mean_goals=pl.col("goals_for").filter(pl.col("complete")).mean(),
        )
        .join(understat, on="season", how="left", validate="1:1")
        .with_columns(pl.col("understat_rows").fill_null(0))
        .with_columns(
            share_complete=pl.col("n_complete") / pl.col("n_fixtures"),
            understat_status=pl.when(pl.col("understat_rows") > 0)
            .then(pl.lit("present"))
            .otherwise(pl.lit("absent")),
            understat_share=(
                pl.col("understat_rows") / (2 * pl.col("n_fixtures"))
            ).clip(upper_bound=1.0),
        )
        .select(
            "season",
            "n_fixtures",
            "n_complete",
            "share_complete",
            "mean_xg",
            "mean_goals",
            "n_unmapped",
            "understat_status",
            "understat_share",
        )
        .sort("season")
    )
    return TeamXgCoverageSchema.validate(out)
