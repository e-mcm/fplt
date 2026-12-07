"""Stacked residual model: LightGBM on layered outputs plus direct features.

Model-review A1b. The layered stack (``dc_layered``) and the direct GBM err in
the same direction (error correlation 0.97) but the GBM is better calibrated
for regular starters. ``stacked_gbm`` learns actual points from the layered
outputs (``xpts``, ``p_60``, ``p_cs``, team λ, …) and the ``lgbm_direct``
feature matrix.

**Nested PIT fitting.** A stacking model trained on in-sample layered outputs
would learn to trust them too much. Every training row is therefore an
out-of-sample layered forecast: for each of the last ``stack_gws`` finished
gameweeks ``g`` before ``as_of``, the layered member is fitted on
``view.rewind(g)`` (only what was visible at ``g``'s deadline) and predicts
``g``; the label is the actual ``total_points`` visible at ``as_of``. Layered
forecasts are cached per deadline on the instance, so a walk-forward refits
the layered member once per gameweek (the forecast issued at ``as_of`` becomes
a training row the following week) instead of ``stack_gws`` times.

Training rows are one-step-ahead forecasts; at prediction time a horizon of
more than one gameweek feeds longer-range layered forecasts into the same
booster. ``xpts`` comes from the booster; the simulation's event
probabilities (``p_played``, ``p_60``, ``p_goal``, ``p_assist``, ``p_cs``) are
passed through, while ``xpts_sd`` and ``p_haul`` stay null because the layered
spread no longer belongs to the stacked mean.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar, cast

import lightgbm as lgb
import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.features.form import FEATURE_COLUMNS
from fplt.features.registry import build_feature_matrix
from fplt.models.composite import CompositePredictor
from fplt.models.predictions import prediction_frame
from fplt.models.spec import ModelSpec, get_model, register_model, write_identity
from fplt.models.universe import player_fixtures
from fplt.types import GWKey
from fplt.utils.timing import timed_phase

logger = logging.getLogger(__name__)

_DEFAULT_FEATURES = ["context@1", "rolling_form@2", "opponent_strength@1"]
LAYERED_COLUMNS = (
    "xpts",
    "xpts_sd",
    "p_played",
    "p_60",
    "p_goal",
    "p_assist",
    "p_cs",
    "p_haul",
    "team_lambda",
    "opp_lambda",
)
_PASS_THROUGH = ("p_played", "p_60", "p_goal", "p_assist", "p_cs")
_HYPER_KEYS = (
    "num_boost_round",
    "learning_rate",
    "num_leaves",
    "min_child_samples",
    "feature_fraction",
    "bagging_fraction",
    "bagging_freq",
)
_KEYS = ["season", "player_key", "fixture_id"]


@register_model("stacked_gbm")
class StackedGBMPredictor:
    """LightGBM on out-of-sample layered outputs and ``lgbm_direct`` features.

    ``params.members`` names exactly one layered ModelSpec (expanded into
    ``components`` by the loader). ``params.stack_gws`` is the number of past
    gameweeks of out-of-sample layered forecasts used for training;
    ``params.min_train_rows`` is the fewest labelled rows needed to fit (below
    it ``xpts`` falls back to the layered ``xpts``); ``params.layered_columns``
    picks inputs from :data:`LAYERED_COLUMNS`. LightGBM hyperparameters
    (``num_boost_round``, ``learning_rate``, ``num_leaves``,
    ``min_child_samples``, ``feature_fraction``, ``bagging_fraction``,
    ``bagging_freq``) are required params. ``features`` are ``name@version``
    feature ids that together supply ``FEATURE_COLUMNS``.
    """

    # Labels (total_points) and team λ; the layered member and features add
    # their own inputs through the component / feature walk.
    can_read: ClassVar[frozenset[str]] = frozenset(
        {"players", "fixtures", "player_fixture_stats"}
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        if len(spec.components) != 1:
            raise ValueError(
                "stacked_gbm needs exactly one layered member in params.members, "
                f"got {sorted(spec.components)}"
            )
        self._member_name, self._member_spec = next(iter(spec.components.items()))
        probe = get_model(self._member_spec.kind)(self._member_spec)
        if not isinstance(probe, CompositePredictor):
            raise ValueError(
                f"stacked_gbm member {self._member_name!r} must be a layered "
                f"(dc_layered) model, got kind {self._member_spec.kind!r}"
            )
        self._stack_gws = _positive_int(spec.params, "stack_gws")
        self._min_rows = _positive_int(spec.params, "min_train_rows")
        self._columns = _layered_columns(spec.params.get("layered_columns"))
        self._hyper = _hyperparams(spec)
        self._features = list(spec.features) or list(_DEFAULT_FEATURES)
        self._inputs = [*self._columns, *FEATURE_COLUMNS]
        self._booster: lgb.Booster | None = None
        self._layered: Any = None
        self._oos: dict[tuple[str, int, datetime], pl.DataFrame] = {}
        self.train_rows = 0

    def fit(self, view: PITView) -> None:
        """Fit the layered member at ``view`` and the booster on OOS forecasts.

        Training rows come only from rewound views of ``view`` and labels
        visible in ``view``, so nothing after ``view.cutoff`` is read.
        """
        labels = _labels(view)
        frames: list[pl.DataFrame] = []
        for past in _past_gameweeks(view, labels, self._stack_gws):
            frames.append(self._oos_rows(view.rewind(past)))
        with timed_phase("fit/layered"):
            self._layered = self._new_member()
            self._layered.fit(view)
        train = (
            pl.concat(frames, how="vertical").join(
                labels, on=_KEYS, how="inner", validate="m:1"
            )
            if frames
            else pl.DataFrame()
        )
        self.train_rows = train.height
        if train.height < self._min_rows:
            logger.info(
                "%s: %d training rows < min_train_rows %d; xpts = layered xpts",
                self.spec.name,
                train.height,
                self._min_rows,
            )
            self._booster = None
            return
        dataset = lgb.Dataset(
            _matrix(train, self._inputs),
            label=train["total_points"].to_numpy().astype(np.float64),
            feature_name=list(self._inputs),
        )
        with timed_phase("fit/stack"):
            self._booster = lgb.train(  # pyright: ignore[reportUnknownMemberType]
                self._lgb_params(),
                dataset,
                num_boost_round=int(self._hyper["num_boost_round"]),
            )

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Score every player-fixture in ``horizon``. Returns ``PredictionSchema``.

        Raises:
            RuntimeError: ``fit`` has not been called.
        """
        if self._layered is None:
            raise RuntimeError("fit the stacked model before predicting")
        rows = player_fixtures(view, horizon)
        if rows.is_empty():
            zero = pl.lit(0.0)
            return prediction_frame(self.spec, view.as_of, rows, zero, zero, zero, zero)
        inputs = _stack_inputs(self._layered, view, horizon, self._features)
        current = inputs.filter(
            (pl.col("season") == view.as_of.season) & (pl.col("gw") == view.as_of.gw)
        )
        if not current.is_empty():
            # The forecast issued at this deadline is next week's training row.
            self._oos.setdefault(_cache_key(view), current)
        if self._booster is None:
            stacked = inputs["xpts"].to_numpy().astype(np.float64)
        else:
            raw = np.asarray(
                self._booster.predict(  # pyright: ignore[reportUnknownMemberType]
                    _matrix(inputs, self._inputs)
                ),
                dtype=np.float64,
            )
            stacked = np.clip(raw, -10.0, 40.0)
        scored = inputs.select(*_KEYS, *_PASS_THROUGH).with_columns(
            pl.Series("stacked_xpts", stacked)
        )
        joined = rows.join(scored, on=_KEYS, how="left", validate="1:1")
        return prediction_frame(
            self.spec,
            view.as_of,
            joined,
            pl.col("stacked_xpts").fill_null(0.0),
            pl.lit(None),
            pl.lit(None),
            pl.col("p_60"),
            p_played=pl.col("p_played"),
            p_goal=pl.col("p_goal"),
            p_assist=pl.col("p_assist"),
            p_cs=pl.col("p_cs"),
        )

    def save(self, path: Path) -> None:
        """Write the booster, metadata and the layered member. Refuses overwrite."""
        write_identity(path, self.spec)
        meta = {
            "features": self._features,
            "inputs": self._inputs,
            "fitted": self._layered is not None,
            "train_rows": self.train_rows,
        }
        (path / "stacked_meta.json").write_text(
            json.dumps(meta, sort_keys=True, indent=2) + "\n", encoding="utf-8"
        )
        if self._booster is None:
            (path / "unfitted").write_text("1\n", encoding="utf-8")
        else:
            self._booster.save_model(str(path / "stack.txt"))
        if self._layered is not None:
            self._layered.save(path / "layered")

    @classmethod
    def load(cls, path: Path, spec: ModelSpec) -> StackedGBMPredictor:
        """Load an artifact written by ``save``."""
        model = cls(spec)
        meta = json.loads((path / "stacked_meta.json").read_text(encoding="utf-8"))
        model._features = [str(item) for item in meta["features"]]
        model.train_rows = int(meta["train_rows"])
        if (path / "unfitted").exists():
            model._booster = None
        else:
            model._booster = lgb.Booster(model_file=str(path / "stack.txt"))
        if bool(meta["fitted"]):
            member_cls = get_model(model._member_spec.kind)
            model._layered = member_cls.load(path / "layered", model._member_spec)
        return model

    def _new_member(self) -> Any:
        return get_model(self._member_spec.kind)(self._member_spec)

    def _oos_rows(self, inner: PITView) -> pl.DataFrame:
        """Layered + feature inputs forecast at ``inner.as_of`` for that GW."""
        key = _cache_key(inner)
        cached = self._oos.get(key)
        if cached is not None:
            return cached
        with timed_phase("fit/oos_layered"):
            member = self._new_member()
            member.fit(inner)
            rows = _stack_inputs(member, inner, [inner.as_of], self._features)
        self._oos[key] = rows
        return rows

    def _lgb_params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            key: self._hyper[key] for key in _HYPER_KEYS if key != "num_boost_round"
        }
        params.update(
            {
                "objective": "regression",
                "metric": "rmse",
                "verbosity": -1,
                "seed": self.spec.seed,
                "deterministic": True,
                "num_threads": 1,
                "force_col_wise": True,
            }
        )
        return params


def _cache_key(view: PITView) -> tuple[str, int, datetime]:
    return (view.as_of.season, view.as_of.gw, view.cutoff)


def _labels(view: PITView) -> pl.DataFrame:
    """Latest visible ``total_points`` per appearance (``season, player_key, …``)."""
    return (
        view.latest("player_fixture_stats", by=_KEYS)
        .select(
            *_KEYS,
            "gw",
            pl.col("total_points").cast(pl.Float64),
        )
        .collect()
    )


def _past_gameweeks(view: PITView, labels: pl.DataFrame, count: int) -> list[GWKey]:
    """Last ``count`` gameweeks before ``view.as_of`` with visible outcomes."""
    if labels.is_empty():
        return []
    keys = (
        labels.select("season", "gw")
        .unique()
        .filter(
            (pl.col("season") < view.as_of.season)
            | ((pl.col("season") == view.as_of.season) & (pl.col("gw") < view.as_of.gw))
        )
        .sort("season", "gw")
        .tail(count)
    )
    return [GWKey(str(season), int(gw)) for season, gw in keys.iter_rows()]


def _stack_inputs(
    member: Any, view: PITView, horizon: list[GWKey], features: list[str]
) -> pl.DataFrame:
    """Layered predictions, team λ and the feature matrix for ``horizon``.

    Returns:
        ``season, gw, player_key, fixture_id`` plus every column of
        :data:`LAYERED_COLUMNS` and ``FEATURE_COLUMNS``.
    """
    predicted = member.predict(view, horizon).select(
        pl.col("target_season").alias("season"),
        pl.col("target_gw").alias("gw"),
        "player_key",
        "fixture_id",
        *[
            name
            for name in LAYERED_COLUMNS
            if name not in ("team_lambda", "opp_lambda")
        ],
    )
    lambdas = _team_lambdas(member, view, predicted)
    matrix = build_feature_matrix(view, features, horizon).select(
        *_KEYS, *FEATURE_COLUMNS
    )
    return predicted.join(lambdas, on=_KEYS, how="left", validate="1:1").join(
        matrix, on=_KEYS, how="left", validate="1:1"
    )


def _team_lambdas(member: Any, view: PITView, rows: pl.DataFrame) -> pl.DataFrame:
    """Expected goals for and against each row's team from the score model."""
    empty = pl.DataFrame(
        schema={
            "season": pl.Utf8(),
            "player_key": pl.Int64(),
            "fixture_id": pl.Int64(),
            "team_lambda": pl.Float64(),
            "opp_lambda": pl.Float64(),
        }
    )
    if rows.is_empty():
        return empty
    fixtures = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .collect()
        .join(
            rows.select("season", "fixture_id").unique(),
            on=["season", "fixture_id"],
            validate="1:1",
        )
        .sort("season", "fixture_id")
    )
    dist = member.score_model.predict(view, fixtures)
    goals = np.arange(dist.marginal("home").shape[1], dtype=np.float64)
    by_fixture = fixtures.select("season", "fixture_id", "team_h_key").with_columns(
        pl.Series("lambda_home", dist.marginal("home") @ goals),
        pl.Series("lambda_away", dist.marginal("away") @ goals),
    )
    teams = view.latest("players", by=["season", "player_key"]).select(
        "season", "player_key", "team_key"
    )
    home = pl.col("team_key") == pl.col("team_h_key")
    return (
        rows.select(*_KEYS)
        .join(teams.collect(), on=["season", "player_key"], how="left", validate="m:1")
        .join(by_fixture, on=["season", "fixture_id"], how="left", validate="m:1")
        .select(
            *_KEYS,
            pl.when(home)
            .then(pl.col("lambda_home"))
            .otherwise(pl.col("lambda_away"))
            .alias("team_lambda"),
            pl.when(home)
            .then(pl.col("lambda_away"))
            .otherwise(pl.col("lambda_home"))
            .alias("opp_lambda"),
        )
    )


def _matrix(frame: pl.DataFrame, columns: list[str]) -> np.ndarray:
    return (
        frame.select([pl.col(name).cast(pl.Float64).fill_null(0.0) for name in columns])
        .to_numpy()
        .astype(np.float64)
    )


def _positive_int(params: dict[str, Any], key: str) -> int:
    raw = params.get(key)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"{key} must be a positive int, got {raw!r}")
    return raw


def _layered_columns(raw: object) -> list[str]:
    """Validate ``params.layered_columns`` against :data:`LAYERED_COLUMNS`."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("layered_columns must be a non-empty list")
    columns = [str(item) for item in cast(list[object], raw)]
    unknown = sorted(set(columns) - set(LAYERED_COLUMNS))
    if unknown:
        raise ValueError(f"unknown layered_columns {unknown}; use {LAYERED_COLUMNS}")
    if len(set(columns)) != len(columns):
        raise ValueError("layered_columns must not repeat")
    return columns


def _hyperparams(spec: ModelSpec) -> dict[str, Any]:
    missing = [key for key in _HYPER_KEYS if key not in spec.params]
    if missing:
        raise ValueError(f"stacked_gbm params missing LightGBM keys {missing}")
    return {key: spec.params[key] for key in _HYPER_KEYS}
