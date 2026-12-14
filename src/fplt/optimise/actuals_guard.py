"""Refuse a decision replay whose realised points miss appearances that happened.

Decision replays score each owned player with realised points from the
prediction ledger, joined on the fixture the forecast was made for. When a
forecast is made against the wrong fixture (2025-26: mid-season movers staged
with their end-of-season club), the join finds nothing and the player scores
as missing although staged ``player_fixture_stats`` shows him playing. Season
totals were understated by up to ~75 points per replay and nothing failed
(bug kind ``meaning``). This module checks the whole replay window once,
before any solve, so the failure does not depend on which squad a policy
happens to pick.
"""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from fplt.data.appearances import unique_appearances

__all__ = ["MissingRealisedPointsError", "require_realised_points"]

_SHOWN_PLAYERS = 5


class MissingRealisedPointsError(ValueError):
    """Staged match data shows a player played, but the ledger has no points.

    Raised for the first affected gameweek of the replay window; the message
    also counts the player-gameweeks affected over the whole window.
    """

    def __init__(
        self,
        *,
        model_id: str,
        season: str,
        gameweek: int,
        players: Sequence[tuple[int, int]],
        total: int,
        n_gameweeks: int,
    ) -> None:
        """Name the season, gameweek, players and the likely cause.

        Args:
            model_id: Ledger model id the realised points were read under.
            season: Season replayed.
            gameweek: First gameweek with an affected player.
            players: ``(player_key, fixture_id)`` of each affected appearance
                in ``gameweek``, sorted; the first few are named.
            total: Affected player-gameweeks over the whole replay window.
            n_gameweeks: Gameweeks of the window with at least one.
        """
        keys = sorted({key for key, _ in players})
        shown = ", ".join(
            f"{key} (played fixture "
            + "/".join(str(f) for k, f in players if k == key)
            + ")"
            for key in keys[:_SHOWN_PLAYERS]
        )
        more = (
            f" and {len(keys) - _SHOWN_PLAYERS} more"
            if len(keys) > _SHOWN_PLAYERS
            else ""
        )
        super().__init__(
            f"season {season} GW{gameweek}: {len(keys)} player-gameweeks show "
            "minutes > 0 in staged player_fixture_stats but have no realised "
            f"points in the prediction ledger for model_id={model_id!r}: "
            f"player_key {shown}{more}. Over the replay window {total} "
            f"player-gameweeks in {n_gameweeks} gameweeks are affected; the "
            "replay would score them as missing points. Likely cause: the "
            "forecast fixture does not match the fixture played (e.g. a "
            "mid-season transfer forecast against the wrong club); fix the "
            "staged data and regenerate the forecasts"
        )
        self.model_id = model_id
        self.season = season
        self.gameweek = gameweek
        self.player_keys = keys
        self.total = total


def require_realised_points(
    ledger: pl.DataFrame,
    stats: pl.DataFrame,
    *,
    model_id: str,
    season: str,
    gameweeks: Sequence[int],
) -> None:
    """Refuse a replay when an appearance that happened has no ledger points.

    The checked players are every player the model forecast in ``season``
    (any ledger row under ``model_id``), not only one policy's squad. For
    each of them and each replayed gameweek, every staged appearance with
    ``minutes > 0`` must have a ledger row for the same gameweek and fixture
    with non-null ``actual_pts``. A double gameweek therefore fails when
    either fixture lacks points. A true blank (no staged row, or 0 minutes)
    passes. Players the model never forecast are not checked: a model may
    cover a subset of players by design, and the replay cannot own them.

    Args:
        ledger: ``LedgerSchema`` rows (prediction ledger with outcomes).
        stats: ``PlayerFixtureStatsSchema`` rows (snapshot copies allowed).
        model_id: Ledger model id the replay reads realised points under.
        season: Season replayed (``target_season`` / staged ``season``).
        gameweeks: Gameweeks the replay scores.

    Raises:
        MissingRealisedPointsError: At least one such appearance has no
            realised points.
    """
    if ledger.is_empty() or stats.is_empty() or not gameweeks:
        return
    rows = ledger.filter(
        (pl.col("model_id") == model_id) & (pl.col("target_season") == season)
    )
    if rows.is_empty():
        return
    played = unique_appearances(
        stats.filter((pl.col("season") == season) & pl.col("gw").is_in(gameweeks))
    ).filter(pl.col("minutes") > 0)
    scored = (
        rows.filter(pl.col("actual_pts").is_not_null())
        .select(pl.col("target_gw").alias("gw"), "player_key", "fixture_id")
        .unique()
    )
    # Anti join: keeps or drops left rows, never fans out; polars only
    # accepts ``m:m`` validation on it.
    missing = (
        played.filter(pl.col("player_key").is_in(rows["player_key"].unique().to_list()))
        .select("gw", "player_key", "fixture_id")
        .join(
            scored,
            on=["gw", "player_key", "fixture_id"],
            how="anti",
            validate="m:m",
        )
        .sort("gw", "player_key", "fixture_id")
    )
    if missing.is_empty():
        return
    first = int(missing["gw"][0])
    in_first = missing.filter(pl.col("gw") == first)
    raise MissingRealisedPointsError(
        model_id=model_id,
        season=season,
        gameweek=first,
        players=[
            (int(k), int(f))
            for k, f in in_first.select("player_key", "fixture_id").iter_rows()
        ],
        total=missing.select("gw", "player_key").unique().height,
        n_gameweeks=missing["gw"].n_unique(),
    )
