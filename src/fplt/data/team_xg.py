"""Opta team xG per fixture, derived from ``player_fixture_stats`` via a PITView."""

from __future__ import annotations

import polars as pl

from fplt.data.pit import PITView
from fplt.schemas.team_xg import TeamFixtureXgSchema

_FIXTURE = ["season", "fixture_id"]


def team_fixture_xg(view: PITView) -> pl.DataFrame:
    """Derive team-fixture xG for/against from visible player xG.

    A side's xG is the sum of its players' ``expected_goals`` and is null
    unless every player with minutes > 0 has non-null xG (the caller falls
    back to goals). A player's team is the latest ``players`` row visible at
    the stat row's ``available_at``; if any player with minutes > 0
    maps to neither side (null or other team) both sides of that fixture are
    marked ``unmapped`` and incomplete, since their xG would be undercounted.
    Own goals are not xG, so they never contribute. Reads only through ``view``.

    Args:
        view: Point-in-time view; fixtures and stats after its cutoff are
            invisible.

    Returns:
        One row per team per finished visible fixture, validated against
        ``TeamFixtureXgSchema``.
    """
    fixtures = view.latest("fixtures", _FIXTURE).filter(pl.col("finished")).collect()
    stats = (
        view.latest("player_fixture_stats", [*_FIXTURE, "player_key"])
        .select(*_FIXTURE, "player_key", "minutes", "expected_goals", "available_at")
        .sort("available_at")
        .collect()
    )
    players = (
        view.table("players")
        .select("season", "player_key", "team_key", pl.col("available_at").alias("pat"))
        .sort("pat")
        .collect()
    )
    joined = stats.join_asof(
        players,
        left_on="available_at",
        right_on="pat",
        by=["season", "player_key"],
        strategy="backward",
        check_sortedness=False,  # sorted above; polars cannot check with `by`
    ).join(
        fixtures.select(*_FIXTURE, "team_h_key", "team_a_key"),
        on=_FIXTURE,
        validate="m:1",
    )
    mapped = (
        (pl.col("team_key") == pl.col("team_h_key"))
        | (pl.col("team_key") == pl.col("team_a_key"))
    ).fill_null(False)
    # A player who played but maps to neither side (e.g. vaastav's single
    # season-level ``players`` row holds his final club) makes the fixture
    # untrustworthy for both sides.
    bad = (
        joined.filter((pl.col("minutes") > 0) & ~mapped)
        .select(*_FIXTURE)
        .unique()
        .with_columns(unmapped=pl.lit(True))
    )
    side = (
        joined.filter(mapped)
        .group_by(*_FIXTURE, "team_key")
        .agg(
            xg=pl.col("expected_goals").sum(),
            at=pl.col("available_at").max(),
            played=(pl.col("minutes") > 0).sum(),
            missing=(
                (pl.col("minutes") > 0) & pl.col("expected_goals").is_null()
            ).sum(),
        )
        .with_columns(ok=(pl.col("played") > 0) & (pl.col("missing") == 0))
        .select(*_FIXTURE, "team_key", "xg", "at", "ok")
    )
    rows = pl.concat(
        [
            fixtures.select(
                *_FIXTURE,
                "gw",
                team_key=f"team_{mine}_key",
                opponent_key=f"team_{theirs}_key",
                is_home=pl.lit(mine == "h"),
                goals_for=f"team_{mine}_score",
                goals_against=f"team_{theirs}_score",
                fixture_at="available_at",
            )
            for mine, theirs in (("h", "a"), ("a", "h"))
        ]
    )
    own = side.rename({"xg": "own_xg", "at": "own_at", "ok": "own_ok"})
    opp = side.rename(
        {"team_key": "opponent_key", "xg": "opp_xg", "at": "opp_at", "ok": "opp_ok"}
    )
    out = (
        rows.join(own, on=[*_FIXTURE, "team_key"], how="left", validate="1:1")
        .join(opp, on=[*_FIXTURE, "opponent_key"], how="left", validate="1:1")
        .join(bad, on=_FIXTURE, how="left", validate="m:1")
        .with_columns(
            pl.col("unmapped").fill_null(False),
            pl.col("own_ok", "opp_ok").fill_null(False),
        )
        .with_columns(pl.col("own_ok", "opp_ok") & ~pl.col("unmapped"))
        .select(
            *_FIXTURE,
            "gw",
            "team_key",
            "opponent_key",
            "is_home",
            xg_for=pl.when("own_ok").then("own_xg"),
            xg_against=pl.when("opp_ok").then("opp_xg"),
            goals_for="goals_for",
            goals_against="goals_against",
            unmapped="unmapped",
            complete=pl.col("own_ok") & pl.col("opp_ok"),
            available_at=pl.max_horizontal("fixture_at", "own_at", "opp_at"),
        )
        .sort(*_FIXTURE, "team_key")
    )
    # Pandera's ``datetime`` coercion drops the zone; restore UTC (values are UTC).
    return TeamFixtureXgSchema.validate(out).with_columns(
        pl.col("available_at").dt.replace_time_zone("UTC")
    )
