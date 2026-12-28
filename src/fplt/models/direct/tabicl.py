"""Direct TabICL points model (``tabicl_direct``).

``lgbm_direct``'s training rows and feature matrix, with the LightGBM
regressor replaced by TabICL, a pre-trained tabular foundation model
(``fplt.models.external.tabicl``). TabICL learns in context: ``fit`` keeps
the latest ``max_context_rows`` appearances and their ``total_points``, and
``predict`` regresses every horizon row against that context in one call.

TabICL's regressor returns a predictive distribution, so ``xpts`` is its mean
and ``xpts_sd`` its standard deviation. Event probabilities stay null. A
training window with fewer than two rows leaves no context, and ``predict``
returns zeros (the same cold start as ``lgbm_direct``).
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.features.form import FEATURE_COLUMNS, training_frame
from fplt.features.registry import build_feature_matrix
from fplt.models.component_params import TabICLParams, parse_component_params
from fplt.models.direct.lgbm import (
    _club_as_of_match,  # pyright: ignore[reportPrivateUsage]
    _unique_appearances,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.external.tabicl import context_rows, regress, runner_seed
from fplt.models.predictions import prediction_frame
from fplt.models.spec import ModelSpec, register_model, write_identity
from fplt.models.universe import player_fixtures
from fplt.types import GWKey

_CONTEXT_FILE = "context.npz"
# lgbm_direct's clip on the regression mean, inside PredictionSchema's bounds.
_XPTS_RANGE = (-10.0, 40.0)


@register_model("tabicl_direct")
class TabICLDirectPredictor:
    """TabICL regression on PIT features for total points per player-fixture.

    Params are ``TabICLParams``; the features are the spec's ``features``.
    TabICL takes no sample weights, so ``train_window.time_decay`` is refused.
    """

    can_read: ClassVar[frozenset[str]] = frozenset(
        {"players", "fixtures", "player_status", "player_fixture_stats"}
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self._params = parse_component_params(TabICLParams, spec.params)
        if not spec.features:
            raise ValueError("tabicl_direct needs features")
        if spec.train_window.time_decay is not None:
            raise ValueError(
                "tabicl_direct takes no sample weights; unset train_window.time_decay"
            )
        self._features = list(spec.features)
        self._context: tuple[np.ndarray, np.ndarray] | None = None

    def fit(self, view: PITView) -> None:
        """Keep the latest visible appearances and their points as context."""
        train = training_frame(
            view,
            unique=_unique_appearances(self._features),
            club_as_of_match=_club_as_of_match(self._features),
        )
        if train.height < 2:
            self._context = None
            return
        keep = context_rows(
            train["kickoff_time"].to_numpy(), self._params.max_context_rows
        )
        matrix = train.select(FEATURE_COLUMNS).to_numpy().astype(np.float64)
        label = train["total_points"].to_numpy().astype(np.float64)
        self._context = (matrix[keep], label[keep])

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Score every player-fixture in ``horizon``. Returns ``PredictionSchema``.

        Raises:
            ValueError: A horizon row has no feature row.
        """
        rows = player_fixtures(view, horizon)
        null = pl.lit(None, dtype=pl.Float64)
        if rows.is_empty():
            return prediction_frame(
                self.spec, view.as_of, rows, pl.lit(0.0), null, null, null
            )
        matrix = build_feature_matrix(view, self._features, horizon)
        values = (
            matrix.select(FEATURE_COLUMNS)
            .with_columns(pl.col(column).fill_null(0.0) for column in FEATURE_COLUMNS)
            .to_numpy()
            .astype(np.float64)
        )
        if self._context is None:
            mean = np.zeros(matrix.height, dtype=np.float64)
            sd = np.full(matrix.height, np.nan)
        else:
            moments = regress(
                self._params,
                *self._context,
                values,
                runner_seed(self.spec, view.as_of),
            )
            mean, sd = np.clip(moments[:, 0], *_XPTS_RANGE), moments[:, 1]
        scored = matrix.select("player_key", "fixture_id").with_columns(
            pl.Series("xpts", mean),
            pl.Series("xpts_sd", sd).fill_nan(None),
        )
        joined = rows.join(
            scored, on=["player_key", "fixture_id"], how="left", validate="1:1"
        )
        missing = joined.filter(pl.col("xpts").is_null())
        if not missing.is_empty():
            first = missing.row(0, named=True)
            raise ValueError(
                f"tabicl_direct: no feature row for player {first['player_key']} "
                f"fixture {first['fixture_id']} ({missing.height} rows)"
            )
        return prediction_frame(
            self.spec,
            view.as_of,
            joined,
            pl.col("xpts"),
            pl.col("xpts_sd"),
            null,
            null,
        )

    def save(self, path: Path) -> None:
        """Write the spec and the context rows. Refuses to overwrite."""
        write_identity(path, self.spec)
        if self._context is not None:
            matrix, label = self._context
            np.savez(path / _CONTEXT_FILE, matrix=matrix, label=label)

    @classmethod
    def load(cls, path: Path, spec: ModelSpec) -> TabICLDirectPredictor:
        """Load an artifact written by ``save`` (no context file = unfitted)."""
        if not (path / "spec.json").is_file():
            raise FileNotFoundError(path)
        model = cls(spec)
        context = path / _CONTEXT_FILE
        if context.is_file():
            with np.load(context) as saved:
                model._context = (saved["matrix"], saved["label"])
        return model
