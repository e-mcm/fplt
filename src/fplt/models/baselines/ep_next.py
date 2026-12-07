"""FPL ``ep_next`` copied from the latest live snapshot."""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import polars as pl

from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITView
from fplt.models.predictions import prediction_frame
from fplt.models.spec import ModelSpec, register_model, write_identity
from fplt.models.universe import player_fixtures
from fplt.types import GWKey


@register_model("ep_next")
class EpNextPredictor:
    """Use the API's ``ep_next`` as expected points.

    Only ``fpl_api`` snapshots carry ``ep_next``; vaastav seasons do not. So
    ``predict`` raises ``MissingDataError`` unless every player in the horizon
    has a non-null ``ep_next`` in this season's latest ``fpl_api`` status at
    the cutoff. Nothing is read at ``fit``.

    FPL's ``ep_next`` is one number per player for the whole next gameweek,
    so it is split evenly over the player's fixtures in a target gameweek: a
    double gameweek gets half on each row, and the player-GW sum is
    ``ep_next``. Every gameweek of a multi-GW horizon gets that same total.
    """

    can_read: ClassVar[frozenset[str]] = frozenset(
        {"player_status", "players", "fixtures"}
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def fit(self, view: PITView) -> None:
        """Do nothing: ``ep_next`` is read at ``predict``, at its cutoff."""

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Predict every fixture in ``horizon``. Returns ``PredictionSchema``.

        Raises:
            MissingDataError: A player in the horizon has no ``fpl_api``
                ``ep_next`` at the cutoff (``player_status``, the as-of
                season and GW).
        """
        ep = (
            view.latest("player_status", by=["season", "player_key"])
            .filter(
                (pl.col("source") == "fpl_api")
                & (pl.col("season") == view.as_of.season)
            )
            .select("player_key", "ep_next")
            .collect()
        )
        rows = player_fixtures(view, horizon).join(
            ep, on="player_key", how="left", validate="m:1"
        )
        players = rows["player_key"].n_unique()
        covered = rows.filter(pl.col("ep_next").is_not_null())["player_key"].n_unique()
        if covered < players:
            raise MissingDataError(
                "player_status",
                "ep_next",
                view.as_of.season,
                view.as_of.gw,
                covered / players,
                1.0,
            )
        per_gw = pl.len().over("season", "gw", "player_key")
        return prediction_frame(
            self.spec,
            view.as_of,
            rows,
            pl.col("ep_next") / per_gw,
            pl.lit(None),
            pl.lit(None),
            pl.lit(None),
        )

    def save(self, path: Path) -> None:
        """Record the spec. Refuses to overwrite an existing artifact."""
        write_identity(path, self.spec)

    @classmethod
    def load(cls, path: Path, spec: ModelSpec) -> EpNextPredictor:
        """Load a spec written by ``save``. There is no fitted state."""
        return cls(spec)
