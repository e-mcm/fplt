"""Isotonic recalibration of a minutes component's P(played) and P(≥60) (A2b).

The 2025-26 backtest under-predicts P(played) for every outfield position
(worst in the middle xPts deciles) and slightly over-predicts P(≥60) at the
top. ``isotonic_minutes`` wraps any registered minutes component (the
``base`` sub-component) and monotonically remaps its two decision-hinge
probabilities with maps fitted on **prior complete seasons**:

1. For each of the last ``calibration_seasons`` seasons before ``as_of``,
   rewind the view to every ``calibration_every``-th GW deadline
   (``PITView.rewind``), fit a fresh base component there and predict that
   GW's player-fixtures. Only rows visible at the rewound deadline feed the
   fit, so each calibration prediction is genuinely out of sample.
2. Pair those predictions with realised minutes (prior-season outcomes are
   visible at the current cutoff) and fit pool-adjacent-violators isotonic
   maps ``p → P(played)`` and ``p → P(≥60)``.
3. At predict time the fitted base PMF is rescaled bin-group by bin-group:
   ``0`` takes ``1 − P'(played)``, the 1–59 cameo bins take
   ``P'(played) − P'(≥60)`` and the 60+ bins take ``P'(≥60)``, each keeping
   the base model's within-group shape.

Exact zeros stay zero: a hard availability gate (injured / suspended,
chance 0) is information the calibration pool cannot see per player.
Calibration predictions are cached per process (bounded) because they depend
only on the base spec, the calibration deadlines and prior-season data, not
on the target GW; walk-forward refits inside one season reuse them.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar

import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.models.component_params import IsotonicMinutesParams, parse_component_params
from fplt.models.components.minutes.common import START_FALLBACK, SUB_FALLBACK
from fplt.models.distributions import MinutesDist
from fplt.models.spec import ModelSpec, get_component, register_component
from fplt.models.spec_identity import spec_hash
from fplt.types import GWKey

_BASE_SLOT = "base"
_LONG_MINUTES = 60
_CACHE_SIZE = 8
_CACHE: OrderedDict[Hashable, pl.DataFrame] = OrderedDict()


@dataclass(frozen=True)
class IsotonicMap:
    """Piecewise-linear monotone map fitted by pool-adjacent-violators."""

    x: np.ndarray
    y: np.ndarray

    def __call__(self, p: np.ndarray) -> np.ndarray:
        """Map probabilities ``p`` (clipped to the fitted range at the ends)."""
        return np.clip(np.interp(p, self.x, self.y), 0.0, 1.0)


def fit_isotonic(
    p: np.ndarray, y: np.ndarray, weight: np.ndarray | None = None
) -> IsotonicMap:
    """Fit a non-decreasing map ``p → E[y]`` with pool-adjacent-violators.

    Args:
        p: Predicted probabilities, shape ``(n,)``.
        y: Binary (or fractional) outcomes, shape ``(n,)``.
        weight: Optional non-negative row weights (default 1).

    Returns:
        An ``IsotonicMap`` through each pooled block's weighted mean
        prediction and outcome.

    Raises:
        ValueError: Empty input, mismatched shapes, or non-positive total
            weight.
    """
    xs = np.asarray(p, dtype=np.float64)
    ys = np.asarray(y, dtype=np.float64)
    ws = np.ones_like(xs) if weight is None else np.asarray(weight, dtype=np.float64)
    if xs.ndim != 1 or xs.shape != ys.shape or xs.shape != ws.shape:
        raise ValueError("p, y and weight must be 1-D arrays of one length")
    if xs.size == 0 or float(ws.sum()) <= 0.0:
        raise ValueError("isotonic fit needs rows with positive weight")
    # Pool tied predictions first so the fitted knots have distinct x.
    knots, inverse = np.unique(xs, return_inverse=True)
    tied_w = np.bincount(inverse, weights=ws)
    tied_y = np.bincount(inverse, weights=ws * ys)
    # Blocks: weighted sums of x, y and weight; merge while means decrease.
    sum_w: list[float] = []
    sum_x: list[float] = []
    sum_y: list[float] = []
    for xi, yi, wi in zip(knots, tied_y, tied_w, strict=True):
        sum_w.append(float(wi))
        sum_x.append(float(wi * xi))
        sum_y.append(float(yi))
        while len(sum_w) > 1 and _mean(sum_y, sum_w, -2) >= _mean(sum_y, sum_w, -1):
            w_last, x_last, y_last = sum_w.pop(), sum_x.pop(), sum_y.pop()
            sum_w[-1] += w_last
            sum_x[-1] += x_last
            sum_y[-1] += y_last
    weights = np.asarray(sum_w)
    keep = weights > 0
    x_mean = np.asarray(sum_x)[keep] / weights[keep]
    y_mean = np.asarray(sum_y)[keep] / weights[keep]
    return IsotonicMap(x=x_mean, y=np.clip(y_mean, 0.0, 1.0))


def _mean(sums: list[float], weights: list[float], index: int) -> float:
    weight = weights[index]
    return sums[index] / weight if weight > 0 else 0.0


@dataclass(frozen=True)
class MinutesCalibration:
    """Fitted P(played) / P(≥60) maps (``None`` keeps that probability)."""

    played: IsotonicMap | None
    long: IsotonicMap | None
    n_rows: int

    @staticmethod
    def identity() -> MinutesCalibration:
        """No remapping (too few calibration rows, or nothing to fit)."""
        return MinutesCalibration(played=None, long=None, n_rows=0)


class IsotonicMinutes:
    """Wrap a minutes component and isotonic-recalibrate P(played) / P(≥60).

    The wrapped component lives at ``components.base`` of this spec. See the
    module docstring for the calibration protocol. With fewer than
    ``min_count`` calibration rows (e.g. the first staged season) the wrapper
    is the identity, so predictions equal the base component's.
    """

    # Wrapper (A2b): its base minutes component adds its own tables.
    can_read: ClassVar[frozenset[str]] = frozenset(
        {"gameweeks", "player_fixture_stats"}
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        params = parse_component_params(IsotonicMinutesParams, spec.params)
        if _BASE_SLOT not in spec.components:
            raise ValueError("isotonic_minutes needs components.base")
        self._base_spec = spec.components[_BASE_SLOT]
        self._seasons = params.calibration_seasons
        self._every = params.calibration_every
        self._min_count = params.min_count
        self._calibrate_played = params.calibrate_played
        self._calibrate_long = params.calibrate_60
        self._base: Any = get_component(self._base_spec.kind)(self._base_spec)
        self.calibration = MinutesCalibration.identity()
        self._fitted = False

    def fit(self, view: PITView) -> None:
        """Fit the base component on ``view`` and the maps on prior seasons."""
        self._base.fit(view)
        pairs = self._calibration_pairs(view)
        self.calibration = _fit_maps(
            pairs,
            min_count=self._min_count,
            played=self._calibrate_played,
            long=self._calibrate_long,
        )
        self._fitted = True

    def predict(self, view: PITView, player_fixtures: pl.DataFrame) -> MinutesDist:
        """Base minutes distribution with recalibrated played / 60+ mass.

        Args:
            view: Deadline view (passed through to the base component).
            player_fixtures: Columns ``player_key`` and ``fixture_id``.

        Returns:
            A ``MinutesDist`` aligned with ``player_fixtures``.

        Raises:
            RuntimeError: ``fit`` has not been called.
        """
        if not self._fitted:
            raise RuntimeError("fit the minutes model before predicting")
        dist: MinutesDist = self._base.predict(view, player_fixtures)
        return recalibrate_minutes(dist, self.calibration)

    def _calibration_pairs(self, view: PITView) -> pl.DataFrame:
        """Out-of-sample base predictions vs realised minutes on prior seasons."""
        deadlines = calibration_deadlines(view, self._seasons, self._every)
        if not deadlines:
            return _empty_pairs()
        labels = _labels(view, {key.season for key, _ in deadlines})
        if labels.is_empty():
            return _empty_pairs()
        cache_key = (
            spec_hash(self._base_spec),
            tuple(deadlines),
            view.cache_identity,
            labels.height,
            labels["available_at"].max(),
        )
        cached = _CACHE.get(cache_key)
        if cached is not None:
            _CACHE.move_to_end(cache_key)
            return cached
        parts: list[pl.DataFrame] = []
        for as_of, cutoff in deadlines:
            asked = labels.filter(
                (pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw)
            )
            if asked.is_empty():
                continue
            past = view.rewind(as_of, cutoff)
            model: Any = get_component(self._base_spec.kind)(self._base_spec)
            model.fit(past)
            dist: MinutesDist = model.predict(
                past, asked.select("player_key", "fixture_id")
            )
            p_played, p_long = played_and_long(dist)
            parts.append(
                asked.select(pl.col("minutes").cast(pl.Int64)).with_columns(
                    pl.Series("p_played", p_played, dtype=pl.Float64),
                    pl.Series("p_60", p_long, dtype=pl.Float64),
                )
            )
        pairs = pl.concat(parts) if parts else _empty_pairs()
        _CACHE[cache_key] = pairs
        while len(_CACHE) > _CACHE_SIZE:
            _CACHE.popitem(last=False)
        return pairs


def calibration_deadlines(
    view: PITView, seasons: int, every: int
) -> list[tuple[GWKey, datetime]]:
    """Prior-season GW deadlines to refit the base component at.

    Takes the ``seasons`` most recent seasons strictly before
    ``view.as_of.season`` that have visible GW deadlines, and every
    ``every``-th GW of each (``every``, ``2·every``, …).

    Args:
        view: Current deadline view.
        seasons: How many prior seasons to use.
        every: GW stride inside each season.

    Returns:
        ``(GWKey, deadline)`` pairs, oldest first, all before ``view.cutoff``.
    """
    gameweeks = (
        view.latest("gameweeks", ["season", "gw"])
        .select("season", "gw", "deadline_time")
        .filter(pl.col("season") < view.as_of.season)
        .collect()
    )
    if gameweeks.is_empty():
        return []
    chosen = sorted({str(season) for season in gameweeks["season"].to_list()})
    rows = gameweeks.filter(
        pl.col("season").is_in(chosen[-seasons:])
        & (pl.col("gw") % every == 0)
        & (pl.col("deadline_time") <= view.cutoff)
    ).sort(["season", "gw"])
    return [
        (GWKey(str(row["season"]), int(row["gw"])), row["deadline_time"])
        for row in rows.iter_rows(named=True)
    ]


def played_and_long(dist: MinutesDist) -> tuple[np.ndarray, np.ndarray]:
    """Return P(minutes > 0) and P(minutes ≥ 60) per row of ``dist``."""
    bins = np.asarray(dist.bins)
    played = dist.pmf[:, bins > 0].sum(axis=1)
    long = dist.pmf[:, bins >= _LONG_MINUTES].sum(axis=1)
    return played, long


def recalibrate_minutes(
    dist: MinutesDist, calibration: MinutesCalibration
) -> MinutesDist:
    """Rescale ``dist`` so P(played) / P(≥60) follow ``calibration``.

    Bin groups ``0``, ``1–59`` and ``60+`` are rescaled to the new masses with
    their within-group shape kept. A group that must gain mass but has none
    borrows the default shape (15 for cameos, 90 for 60+). Rows with
    P(played) exactly 0 stay at 0 minutes.

    Args:
        dist: Base minutes distribution.
        calibration: Fitted maps; ``None`` maps leave that probability alone.

    Returns:
        A new ``MinutesDist`` (``dist`` itself when the calibration is empty).
    """
    if calibration.played is None and calibration.long is None:
        return dist
    if dist.pmf.shape[0] == 0:
        return dist
    p_played, p_long = played_and_long(dist)
    new_played = (
        calibration.played(p_played) if calibration.played is not None else p_played
    )
    new_long = calibration.long(p_long) if calibration.long is not None else p_long
    return rescale_minutes(dist, new_played, new_long)


def rescale_minutes(
    dist: MinutesDist, played: np.ndarray, long: np.ndarray
) -> MinutesDist:
    """Move ``dist``'s mass so P(played) / P(≥60) equal ``played`` / ``long``.

    Bin groups ``0``, ``1–59`` and ``60+`` are rescaled to the new masses with
    their within-group shape kept. A group that must gain mass but has none
    borrows the default shape (15 for cameos, 90 for 60+). Targets are clipped
    to ``[0, 1]``, ``long`` is capped at ``played``, and rows with P(played)
    exactly 0 in ``dist`` (hard availability gate) stay at 0 minutes.

    Args:
        dist: Minutes distribution that supplies the within-group shapes.
        played: Target P(minutes > 0) per row, shape ``(P,)``.
        long: Target P(minutes ≥ 60) per row, shape ``(P,)``.

    Returns:
        A new ``MinutesDist`` (``dist`` itself when it has no rows).
    """
    if dist.pmf.shape[0] == 0:
        return dist
    bins = np.asarray(dist.bins)
    cameo = (bins > 0) & (bins < _LONG_MINUTES)
    long_bins = bins >= _LONG_MINUTES
    hard_zero = played_and_long(dist)[0] <= 0.0
    new_played = np.where(hard_zero, 0.0, np.clip(played, 0.0, 1.0))
    new_long = np.minimum(np.where(hard_zero, 0.0, np.clip(long, 0.0, 1.0)), new_played)
    pmf = np.zeros_like(dist.pmf)
    pmf[:, int(np.flatnonzero(bins == 0)[0])] = 1.0 - new_played
    pmf[:, cameo] = _rescale(
        dist.pmf[:, cameo], new_played - new_long, SUB_FALLBACK[cameo]
    )
    pmf[:, long_bins] = _rescale(
        dist.pmf[:, long_bins], new_long, START_FALLBACK[long_bins]
    )
    return MinutesDist(dist.keys, dist.bins, np.clip(pmf, 0.0, None))


def clear_calibration_cache() -> None:
    """Drop cached calibration predictions (tests and long-lived processes)."""
    _CACHE.clear()


def _rescale(block: np.ndarray, mass: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Scale each row of ``block`` to ``mass`` (fallback shape when empty)."""
    total = block.sum(axis=1)
    safe = np.where(total > 0, total, 1.0)
    shape = np.where(total[:, None] > 0, block / safe[:, None], fallback[None, :])
    return shape * mass[:, None]


def _fit_maps(
    pairs: pl.DataFrame, *, min_count: int, played: bool, long: bool
) -> MinutesCalibration:
    if pairs.height < min_count or not (played or long):
        return MinutesCalibration.identity()
    minutes = pairs["minutes"].to_numpy()
    played_map = (
        fit_isotonic(pairs["p_played"].to_numpy(), (minutes > 0).astype(np.float64))
        if played
        else None
    )
    long_map = (
        fit_isotonic(
            pairs["p_60"].to_numpy(), (minutes >= _LONG_MINUTES).astype(np.float64)
        )
        if long
        else None
    )
    return MinutesCalibration(played=played_map, long=long_map, n_rows=pairs.height)


def _labels(view: PITView, seasons: set[str]) -> pl.DataFrame:
    """Realised minutes per prior-season player-fixture visible at ``view``."""
    return (
        view.latest("player_fixture_stats", ["season", "player_key", "fixture_id"])
        .filter(pl.col("season").is_in(sorted(seasons)))
        .select("season", "gw", "player_key", "fixture_id", "minutes", "available_at")
        .collect()
        .sort(["season", "gw", "fixture_id", "player_key"])
    )


def _empty_pairs() -> pl.DataFrame:
    return pl.DataFrame(
        schema={"minutes": pl.Int64(), "p_played": pl.Float64(), "p_60": pl.Float64()}
    )


register_component("isotonic_minutes")(IsotonicMinutes)
