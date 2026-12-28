"""LightGBM P(played) / P(≥60) minutes component (``lgbm_minutes``).

Walk-forward on 2024-25 and 2025-26, ``lgbm_probs_v2``'s binary heads beat the
production minutes component by about 0.08 log-loss on played and 0.05 on 60+,
and are calibrated where production under-predicts appearance. This component
puts those two probabilities into the layered simulator's minutes slot:

1. ``fit`` trains two LightGBM binary heads, played (minutes > 0) and 60+
   (minutes ≥ 60), on the same PIT ``training_frame`` and booster code as
   ``lgbm_direct`` (``emit_probs``). Heads are independent, as measured; the
   60+ probability is capped at P(played) when the PMF is built.
2. ``predict`` scores the spec's ``features`` (``build_feature_matrix``) for
   the requested fixtures' gameweeks, then rescales the wrapped
   ``components.base`` minutes PMF so its ``0`` / ``1–59`` / ``60+`` bin
   groups carry ``1 − p_played`` / ``p_played − p_60`` / ``p_60``, keeping the
   base's within-group shape (``rescale_minutes``). So the cameo and full-game
   minutes that involvement, defcon and ``other`` see keep production's shape.

Listing ``crowd_transfers@1`` in ``features`` adds crowd ownership and net
transfers (``fplt.features.crowd``) to both heads, in training too (each
training row gets its own gameweek's shares). The heads see no availability
flags. Rows the base gates to exactly 0 minutes
(injured / suspended) stay at 0, and the base's own probabilities are kept
for players with fewer than ``min_history`` visible appearances (debutants,
whose zero-filled form reads as an unused squad player), for rows without a
feature row, and when there was nothing to train on. With
``apply_availability_gate`` both head probabilities are multiplied by the
base's FPL availability gate (calibrated status / chance, injury overlay,
recovery). The gate is 1.0 for every player in seasons without flags, so
history scores are unchanged; live, a doubtful flag still counts.
"""

from __future__ import annotations

from collections.abc import Hashable
from typing import Any, ClassVar

import lightgbm as lgb
import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.features.crowd import CROWD_COLUMNS, attach_crowd, crowd_shares
from fplt.features.form import FEATURE_COLUMNS, training_frame
from fplt.features.registry import build_feature_matrix
from fplt.models.component_params import LGBMMinutesParams, parse_component_params
from fplt.models.components.minutes.isotonic import played_and_long, rescale_minutes

# Shared with lgbm_direct's emit_probs heads so the booster settings, prior
# fallback and training rows stay identical to the measured lgbm_probs_v2.
from fplt.models.direct.lgbm import (
    _club_as_of_match,  # pyright: ignore[reportPrivateUsage]
    _fit_binary_head,  # pyright: ignore[reportPrivateUsage]
    _predict_binary,  # pyright: ignore[reportPrivateUsage]
    _unique_appearances,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.distributions import MinutesDist
from fplt.models.spec import ModelSpec, get_component, register_component
from fplt.models.time_decay import calendar_sample_weights
from fplt.types import GWKey

_BASE_SLOT = "base"
_PROBS = ("p_played", "p_60")
_CROWD_FEATURE = "crowd_transfers@1"
_SCORED_SCHEMA: dict[str, pl.DataType] = {
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "p_played": pl.Float64(),
    "p_60": pl.Float64(),
}


class LGBMMinutes:
    """Minutes PMF with LightGBM P(played) / P(≥60) on a base component's shape.

    The wrapped component lives at ``components.base``; the feature set is the
    spec's ``features`` (``lgbm_probs_v2``: ``context@1``, ``rolling_form@2``,
    ``opponent_strength@1``). Booster settings come from ``params``
    (``LGBMMinutesParams``) and the seed from ``spec.seed``. See the module
    docstring for the mapping onto minutes buckets.
    """

    # Heads train on training_frame; spec features add their inputs and the
    # base minutes component its own tables.
    can_read: ClassVar[frozenset[str]] = frozenset(
        {"players", "fixtures", "player_status", "player_fixture_stats"}
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self._min_history, self._apply_gate = self._parse_params(spec)
        if _BASE_SLOT not in spec.components:
            raise ValueError("lgbm_minutes needs components.base")
        if not spec.features:
            raise ValueError("lgbm_minutes needs features")
        self._features = list(spec.features)
        # Extra head inputs beyond the rolling-form columns, opted into by
        # listing the feature (nulls stay NaN: LightGBM routes them itself).
        self._crowd = _CROWD_FEATURE in self._features
        self._columns = [*FEATURE_COLUMNS, *(CROWD_COLUMNS if self._crowd else [])]
        self._base: Any = get_component(spec.components[_BASE_SLOT].kind)(
            spec.components[_BASE_SLOT]
        )
        self._heads: dict[str, tuple[lgb.Booster | None, float]] = {}
        self._fitted = False
        self._memo_key: Hashable = None
        self._memo: dict[GWKey, pl.DataFrame] = {}

    def fit(self, view: PITView) -> None:
        """Fit the base component and both heads on rows visible in ``view``.

        With fewer than two training rows the heads are left empty and
        ``predict`` returns the base distribution unchanged.
        """
        self._base.fit(view)
        self._heads = {}
        self._memo_key, self._memo = None, {}
        train = training_frame(
            view,
            unique=_unique_appearances(self._features),
            with_keys=self._crowd,
            club_as_of_match=_club_as_of_match(self._features),
        )
        if self._crowd and not train.is_empty():
            train = attach_crowd(train, crowd_shares(view))
        if train.height >= 2:
            self._fit_heads(view, train)
        self._fitted = True

    def _parse_params(self, spec: ModelSpec) -> tuple[int, bool]:
        """Validate ``spec.params``; return ``(min_history, apply_gate)``."""
        params = parse_component_params(LGBMMinutesParams, spec.params)
        return params.min_history, params.apply_availability_gate

    def _fit_heads(self, view: PITView, train: pl.DataFrame) -> None:
        """Fit the played and 60+ heads on ``train`` (``training_frame`` rows)."""
        matrix = train.select(self._columns).to_numpy().astype(np.float64)
        minutes = train["minutes"].to_numpy().astype(np.float64)
        weights = calendar_sample_weights(
            train["kickoff_time"].to_numpy(),
            view.cutoff,
            self.spec.train_window.time_decay,
        )
        labels = {"p_played": minutes > 0.0, "p_60": minutes >= 60.0}
        for name, label in labels.items():
            self._heads[name] = _fit_binary_head(
                matrix, label.astype(np.float64), weights, self.spec, self._columns
            )

    def _has_heads(self) -> bool:
        """Whether ``fit`` trained heads (else ``predict`` returns the base)."""
        return bool(self._heads)

    def _head_scores(self, view: PITView, values: np.ndarray) -> dict[str, np.ndarray]:
        """Score P(played) and P(≥60) for each row of one gameweek's matrix."""
        del view
        return {
            name: _predict_binary(*self._heads[name], values, values.shape[0])
            for name in _PROBS
        }

    def predict(self, view: PITView, player_fixtures: pl.DataFrame) -> MinutesDist:
        """Base minutes PMF rescaled to the heads' P(played) and P(≥60).

        Args:
            view: Deadline view (features and the base component read it).
            player_fixtures: Columns ``player_key`` and ``fixture_id``.

        Returns:
            A ``MinutesDist`` aligned with ``player_fixtures``.

        Raises:
            RuntimeError: ``fit`` has not been called.
        """
        if not self._fitted:
            raise RuntimeError("fit the minutes model before predicting")
        dist: MinutesDist = self._base.predict(view, player_fixtures)
        if not self._has_heads() or dist.pmf.shape[0] == 0:
            return dist
        base_played, base_long = played_and_long(dist)
        scored = self._probabilities(view, dist.keys).with_columns(
            pl.col(name).cast(dist.keys[name].dtype)
            for name in ("player_key", "fixture_id")
        )
        probs = dist.keys.join(
            scored,
            on=["player_key", "fixture_id"],
            how="left",
            maintain_order="left",
            validate="m:1",
        )
        played = probs["p_played"].to_numpy()
        long = probs["p_60"].to_numpy()
        if self._apply_gate:
            # The base already gates its own probabilities (the NaN fallback
            # rows); the heads' need the same live flag multiplier.
            gate = self._gates(view, dist.keys)
            played, long = played * gate, long * gate
        return rescale_minutes(
            dist,
            np.where(np.isnan(played), base_played, played),
            np.where(np.isnan(long), base_long, long),
        )

    def _gates(self, view: PITView, keys: pl.DataFrame) -> np.ndarray:
        """The base component's availability gate per row (see params)."""
        gates = getattr(self._base, "availability_gates", None)
        if gates is None:
            raise TypeError(
                f"apply_availability_gate needs a base with availability_gates; "
                f"{type(self._base).__name__} has none"
            )
        return np.asarray(gates(view, keys), dtype=np.float64)

    def _probabilities(self, view: PITView, keys: pl.DataFrame) -> pl.DataFrame:
        """Head probabilities for every player-fixture in the keys' gameweeks.

        The simulator asks one fixture at a time, so each gameweek's feature
        matrix is built once per view and reused.
        """
        view_key = (view.cache_identity, view.cutoff, view.as_of)
        if view_key != self._memo_key:
            self._memo_key, self._memo = view_key, {}
        fixtures = (
            view.latest("fixtures", by=["season", "fixture_id"])
            .filter(pl.col("season") == view.as_of.season)
            .select("fixture_id", "gw")
            .collect()
            .join(keys.select("fixture_id").unique(), on="fixture_id", validate="1:1")
            .drop_nulls("gw")
        )
        gameweeks = sorted({int(gw) for gw in fixtures["gw"].to_list()})
        parts: list[pl.DataFrame] = []
        for gw in gameweeks:
            key = GWKey(view.as_of.season, gw)
            if key not in self._memo:
                self._memo[key] = self._score(view, key)
            parts.append(self._memo[key])
        return pl.concat(parts) if parts else pl.DataFrame(schema=_SCORED_SCHEMA)

    def _score(self, view: PITView, gameweek: GWKey) -> pl.DataFrame:
        """Score both heads on one gameweek's feature matrix."""
        matrix = build_feature_matrix(view, self._features, [gameweek])
        if matrix.is_empty():
            return pl.DataFrame(schema=_SCORED_SCHEMA)
        values = (
            matrix.select(self._columns)
            .with_columns(pl.col(column).fill_null(0.0) for column in FEATURE_COLUMNS)
            .to_numpy()
            .astype(np.float64)
        )
        heads = self._head_scores(view, values)
        scored = matrix.select(
            pl.col("player_key").cast(pl.Int64),
            pl.col("fixture_id").cast(pl.Int64),
            *(pl.Series(name, heads[name]) for name in _PROBS),
        )
        if self._min_history == 0:
            return scored
        # Zero-filled rolling form cannot tell "no history" (a debut) from "a
        # history of zero minutes", so the heads read debutants as unused
        # squad players. Those rows keep the base's probabilities.
        seen = (
            view.table("player_fixture_stats")
            .select("season", "fixture_id", pl.col("player_key").cast(pl.Int64))
            .unique()
            .group_by("player_key")
            .agg(pl.len().alias("_seen"))
            .collect()
        )
        enough = pl.col("_seen").fill_null(0) >= self._min_history
        return (
            scored.join(seen, on="player_key", how="left", validate="m:1")
            .with_columns(
                pl.when(enough).then(pl.col(name)).alias(name) for name in _PROBS
            )
            .drop("_seen")
        )

    def __getstate__(self) -> dict[str, Any]:
        """Pickle without the per-view feature memo (it holds the source)."""
        state = dict(self.__dict__)
        state["_memo_key"], state["_memo"] = None, {}
        return state


register_component("lgbm_minutes")(LGBMMinutes)
