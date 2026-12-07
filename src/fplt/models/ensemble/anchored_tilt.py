"""Shape-preserving mean anchoring: reweight the simulated scenarios.

``dc_layered_anchored`` (model-review A1a) moved each player-fixture's mean
to the anchor by multiplying appearance-sim points by one factor. That fixed
points accuracy but broke the distribution (mean log score 1.49 → 2.95 on
2024-25): ``2 × 1.3 = 2.6`` is not an FPL score, so the points PMF (binned by
truncating each draw to an integer) lost its mass on the real outcomes 1, 2,
3, 6 ... and put it on bins the simulation never produced.

``dc_layered_anchored_tilt`` keeps every simulated value and changes how
likely each scenario is instead (exponential tilting). For one player-fixture
with draws ``x_i`` in minutes stratum ``s(i)`` (0, 1–59, 60+ minutes), the new
probability of sim ``i`` is::

    w_i = q_s · exp(θ x_i) / Σ_{j in s} exp(θ x_j),   q_s = n_s / n

with one ``θ`` per player-fixture solved so that ``Σ w_i x_i`` equals the
target mean. Why this transform:

- **Valid integer PMF by construction.** The weights are non-negative and sum
  to 1, and the support is exactly the simulated values, so integer draws stay
  integer and no new bin appears. A shift or a scale cannot do this.
- **Smallest change that hits the mean.** Among all reweightings of the
  simulated scenarios with the target mean, the exponential tilt is the one
  closest to the simulation in Kullback–Leibler divergence (the I-projection).
  Log score is a KL-type loss, so this is the move that costs the least
  density for the mean it buys. Mixing with a point mass, the other option
  considered, adds a spike at one value and moves P(that value) a lot for a
  small mean change.
- **Minutes probabilities unchanged.** The tilt runs inside each minutes
  stratum and keeps the stratum masses ``q_s``, so ``p_played`` and ``p_60``
  are exactly the simulation's. The anchor's mean only redistributes points
  among scenarios with the same minutes.
- **One measure for everything.** ``xpts``, ``xpts_sd``, ``p_haul``,
  ``p_goal``, ``p_assist`` and ``p_cs`` are expectations under the same
  weights, so EV, event probabilities and the PMF agree. Event probabilities
  still come from simulated joint draws, reweighted, never from the anchor's
  point estimate (AGENTS.md: do not chain point estimates). Unlike A1a they
  move with the mean: a player the anchor rates higher gets more weight on
  the sims in which he scored.

``θ`` is bounded by ``anchor_max_tilt`` (per point), so a target far outside
the simulated range cannot collapse a row onto its single largest draw; such
rows match the anchor only partly. The target uses A1a's settings
(``anchor_strength``, ratio clips on the total mean, the
``anchor_min_layered_xpts`` floor below which a row is left alone).

``sample`` must return equal-weight draws. Within each row and stratum it
ranks the sims by points (ties by sim index) and gives the ``r``-th ranked sim
the value at the ``(r + ½)/n_s`` quantile of the stratum's tilted
distribution. Every draw keeps its minutes, takes a value some sim in its
stratum produced, and keeps its rank, so team-mate and opponent dependence
(through the shared scoreline per sim) is preserved as far as a monotone map
allows. Untilted rows are returned unchanged. The empirical mean of the draws
is within ``3 × range / n`` of the weighted mean that ``predict`` reports.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.models.composite import (
    _fixtures,  # pyright: ignore[reportPrivateUsage]
    _simulate_fixture,  # pyright: ignore[reportPrivateUsage]
    _squad,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.ensemble.anchored import (
    _SAMPLE_SCHEMA,  # pyright: ignore[reportPrivateUsage]
    AnchorCalibration,
    AnchoredLayeredPredictor,
    _anchor_means,  # pyright: ignore[reportPrivateUsage]
    _sample_frame,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.predictions import prediction_frame
from fplt.models.spec import ModelSpec, register_model
from fplt.models.universe import player_fixtures
from fplt.types import GWKey
from fplt.utils.timing import timed_phase

logger = logging.getLogger(__name__)

# Same event definitions as ``CompositePredictor`` (``p_60``, ``p_haul``).
_LONG_MINUTES = 60
_HAUL_POINTS = 10.0
_N_STRATA = 3
# Root-finding numerics (not model hyperparameters).
_MEAN_TOL = 1e-10
_MAX_STEPS = 100


@dataclass(frozen=True)
class TiltCalibration:
    """Target settings (A1a's) plus the bound on the tilt.

    Attributes:
        anchor: Strength, ratio clips and floor shared with
            ``dc_layered_anchored``.
        max_tilt: Largest ``|θ|`` (per point); bounds how far the weights can
            move from the simulation.
    """

    anchor: AnchorCalibration
    max_tilt: float

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> TiltCalibration:
        """Read and validate the ``anchor_*`` params of a ModelSpec.

        Args:
            params: ``ModelSpec.params``.

        Returns:
            The validated settings.

        Raises:
            ValueError: A value is missing, non-numeric or out of range.
        """
        anchor = AnchorCalibration.from_params(params)
        raw = params.get("anchor_max_tilt")
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            raise ValueError(f"anchor_max_tilt must be a number, got {raw!r}")
        if not 0.0 < float(raw) < np.inf:
            raise ValueError(f"anchor_max_tilt must be positive, got {raw}")
        return cls(anchor=anchor, max_tilt=float(raw))


def minutes_strata(minutes: np.ndarray) -> np.ndarray:
    """Minutes stratum per sim: 0 (no appearance), 1 (1–59), 2 (60+).

    Args:
        minutes: ``(P, n)`` simulated minutes.

    Returns:
        ``(P, n)`` int array.
    """
    return np.where(minutes <= 0, 0, np.where(minutes < _LONG_MINUTES, 1, 2)).astype(
        np.int64
    )


def tilt_targets(
    points: np.ndarray,
    minutes: np.ndarray,
    anchor_xpts: np.ndarray,
    calibration: AnchorCalibration,
) -> np.ndarray:
    """Per-row target mean for the tilt; NaN where the row stays untilted.

    The target is ``layered + strength × (anchor − layered)`` clipped to
    ``[min_ratio, max_ratio] × layered``. A row is left alone when the anchor
    is missing, the layered mean is not positive, or the appearance-sim mean
    is below ``min_layered_xpts`` (a rotation risk would otherwise be pushed
    onto his rare cameo draws).

    Args:
        points: ``(P, n)`` simulated points.
        minutes: ``(P, n)`` simulated minutes.
        anchor_xpts: ``(P,)`` anchor means; NaN means no anchor.
        calibration: Strength, clips and floor.

    Returns:
        ``(P,)`` targets (NaN = untilted).
    """
    rows = points.shape[0]
    if rows == 0 or points.shape[1] == 0:
        return np.full(rows, np.nan)
    layered = points.mean(axis=1)
    played_mean = np.where(minutes > 0, points, 0.0).mean(axis=1)
    usable = (
        np.isfinite(anchor_xpts)
        & (layered > 0.0)
        & (played_mean >= calibration.min_layered_xpts)
    )
    anchor = np.where(np.isfinite(anchor_xpts), anchor_xpts, layered)
    target = layered + calibration.strength * (anchor - layered)
    clipped = np.clip(
        target, calibration.min_ratio * layered, calibration.max_ratio * layered
    )
    return np.where(usable, clipped, np.nan)


def _stratum_weights(
    points: np.ndarray, strata: np.ndarray, theta: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Tilted per-sim weights and ``d mean / d θ`` for each row.

    Returns:
        ``(weights (P, n), slope (P,))``. Each row of ``weights`` sums to 1 and
        keeps every stratum's mass ``n_s / n``. ``slope`` is
        ``Σ_s q_s Var_s(θ)`` ≥ 0, so the tilted mean is non-decreasing in θ.
    """
    n = points.shape[1]
    z = theta[:, None] * points
    weights = np.zeros_like(points, dtype=np.float64)
    slope = np.zeros(points.shape[0], dtype=np.float64)
    for stratum in range(_N_STRATA):
        mask = strata == stratum
        count = mask.sum(axis=1)
        present = count > 0
        masked = np.where(mask, z, -np.inf)
        top = np.where(present, masked.max(axis=1), 0.0)
        raw = np.where(mask, np.exp(masked - top[:, None]), 0.0)
        total = raw.sum(axis=1)
        mass = count / n
        scale = np.where(present, mass / np.where(present, total, 1.0), 0.0)
        part = raw * scale[:, None]
        weights += part
        first = (part * points).sum(axis=1)
        second = (part * points * points).sum(axis=1)
        safe_mass = np.where(present, mass, 1.0)
        slope += np.where(present, second - first * first / safe_mass, 0.0)
    return weights, np.maximum(slope, 0.0)


def stratified_tilt_weights(
    points: np.ndarray,
    strata: np.ndarray,
    targets: np.ndarray,
    max_tilt: float,
) -> np.ndarray:
    """Per-sim probabilities that tilt each row's mean to its target.

    Solves ``mean(θ) = target`` per row for ``θ`` in ``[-max_tilt, max_tilt]``
    with bracketed Newton steps (bisection when a step leaves the bracket).
    ``mean(θ)`` is non-decreasing, so a target outside
    ``[mean(-max_tilt), mean(max_tilt)]`` takes the nearest bound.

    Args:
        points: ``(P, n)`` simulated points.
        strata: ``(P, n)`` minutes strata (``minutes_strata``).
        targets: ``(P,)`` target means; NaN keeps the row uniform.
        max_tilt: Bound on ``|θ|`` (> 0).

    Returns:
        ``(P, n)`` non-negative weights; every row sums to 1 and keeps each
        stratum's mass. NaN-target rows are uniform (``1 / n``).
    """
    rows, n = points.shape
    if rows == 0 or n == 0:
        return np.zeros((rows, n), dtype=np.float64)
    active = np.isfinite(targets)
    goal = np.where(active, targets, 0.0)
    lo = np.full(rows, -max_tilt)
    hi = np.full(rows, max_tilt)
    low_w, _ = _stratum_weights(points, strata, lo)
    high_w, _ = _stratum_weights(points, strata, hi)
    low_mean = (low_w * points).sum(axis=1)
    high_mean = (high_w * points).sum(axis=1)
    theta = np.zeros(rows)
    theta = np.where(active & (goal >= high_mean), hi, theta)
    theta = np.where(active & (goal <= low_mean), lo, theta)
    open_rows = active & (goal > low_mean) & (goal < high_mean)
    for _ in range(_MAX_STEPS):
        weights, slope = _stratum_weights(points, strata, theta)
        gap = (weights * points).sum(axis=1) - goal
        open_rows &= np.abs(gap) > _MEAN_TOL
        if not open_rows.any():
            break
        hi = np.where(open_rows & (gap > 0), theta, hi)
        lo = np.where(open_rows & (gap < 0), theta, lo)
        step = theta - gap / np.where(slope > 0, slope, 1.0)
        inside = (slope > 0) & (step > lo) & (step < hi)
        proposal = np.where(inside, step, 0.5 * (lo + hi))
        theta = np.where(open_rows, proposal, theta)
    weights, _ = _stratum_weights(points, strata, theta)
    return weights


def remap_to_weights(
    points: np.ndarray, strata: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Equal-weight draws whose distribution follows ``weights``.

    Within each row and stratum the sims are ranked by points (ties by sim
    index); the ``r``-th ranked sim takes the value at the ``(r + ½) / n_s``
    quantile of the stratum's weighted distribution. Values come from the
    stratum's own draws and ranks never cross, so uniform weights return the
    input unchanged.

    Args:
        points: ``(P, n)`` simulated points.
        strata: ``(P, n)`` minutes strata.
        weights: ``(P, n)`` from ``stratified_tilt_weights``.

    Returns:
        A new ``(P, n)`` float array.
    """
    out = np.array(points, dtype=np.float64, copy=True)
    for row in range(points.shape[0]):
        for stratum in range(_N_STRATA):
            idx = np.flatnonzero(strata[row] == stratum)
            if idx.size == 0:
                continue
            order = idx[np.argsort(points[row, idx], kind="stable")]
            mass = weights[row, order]
            cdf = np.cumsum(mass) / mass.sum()
            quantiles = (np.arange(idx.size) + 0.5) / idx.size
            pick = np.minimum(np.searchsorted(cdf, quantiles), idx.size - 1)
            out[row, order] = points[row, order[pick]]
    return out


@register_model("dc_layered_anchored_tilt")
class TiltedAnchoredPredictor(AnchoredLayeredPredictor):
    """``dc_layered_anchored`` that reweights scenarios instead of scaling points.

    Same components (four layered slots plus ``anchor``) and params as
    ``dc_layered_anchored`` plus ``anchor_max_tilt``. See the module docstring
    for the transform and why it keeps a valid integer points PMF.
    """

    can_read: ClassVar[frozenset[str]] = AnchoredLayeredPredictor.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        # ``@register_model`` types the decorated base as ``Any``.
        super().__init__(spec)  # pyright: ignore[reportUnknownMemberType]
        self._tilt = TiltCalibration.from_params(spec.params)

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Simulate, tilt each row to the anchor mean, and summarise.

        ``p_played`` and ``p_60`` are the simulation's (the tilt keeps the
        minutes strata masses); every other column is a weighted expectation.

        Returns:
            A frame matching ``PredictionSchema``.

        Raises:
            RuntimeError: ``fit`` has not been called.
        """
        if not self._fitted:
            raise RuntimeError("fit the layered model before predicting")
        rows = player_fixtures(view, horizon)
        if rows.is_empty():
            zero = pl.lit(0.0)
            return prediction_frame(self.spec, view.as_of, rows, zero, zero, zero, zero)
        pieces: list[pl.DataFrame] = []
        for players, minutes, points, weights, result in self._tilted(
            view, horizon, rows, self._n_sims
        ):
            xpts = (weights * points).sum(axis=1)
            second = (weights * points * points).sum(axis=1)
            pieces.append(
                players.with_columns(
                    pl.Series("xpts", xpts),
                    pl.Series("xpts_sd", np.sqrt(np.maximum(second - xpts**2, 0.0))),
                    pl.Series("p_played", (minutes > 0).mean(axis=1)),
                    pl.Series("p_60", (minutes >= _LONG_MINUTES).mean(axis=1)),
                    pl.Series("p_goal", (weights * (result.goals >= 1)).sum(axis=1)),
                    pl.Series(
                        "p_assist", (weights * (result.assists >= 1)).sum(axis=1)
                    ),
                    pl.Series("p_cs", (weights * result.clean_sheets).sum(axis=1)),
                    pl.Series(
                        "p_haul", (weights * (points >= _HAUL_POINTS)).sum(axis=1)
                    ),
                )
            )
        combined = pl.concat(pieces, how="vertical")
        return prediction_frame(
            self.spec,
            view.as_of,
            combined,
            pl.col("xpts"),
            pl.col("xpts_sd"),
            pl.col("p_haul"),
            pl.col("p_60"),
            p_played=pl.col("p_played"),
            p_goal=pl.col("p_goal"),
            p_assist=pl.col("p_assist"),
            p_cs=pl.col("p_cs"),
        )

    def sample(self, view: PITView, horizon: list[GWKey], n: int) -> pl.DataFrame:
        """Equal-weight draws of the tilted distribution (rank-preserving remap).

        Returns:
            A frame matching ``PredictionSampleSchema``.

        Raises:
            RuntimeError: ``fit`` has not been called.
            ValueError: ``n`` is not a positive int.
        """
        if not self._fitted:
            raise RuntimeError("fit the layered model before sampling")
        if n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        rows = player_fixtures(view, horizon)
        if rows.is_empty():
            return pl.DataFrame(schema=_SAMPLE_SCHEMA)
        pieces: list[pl.DataFrame] = []
        for players, minutes, points, weights, _ in self._tilted(
            view, horizon, rows, n
        ):
            remapped = remap_to_weights(points, minutes_strata(minutes), weights)
            pieces.append(_sample_frame(players, minutes, remapped))
        return pl.concat(pieces, how="vertical")

    def _tilted(
        self,
        view: PITView,
        horizon: list[GWKey],
        rows: pl.DataFrame,
        n_sims: int,
    ) -> Iterator[tuple[pl.DataFrame, np.ndarray, np.ndarray, np.ndarray, Any]]:
        """Yield ``(players, minutes, points, weights, simulation)`` per fixture."""
        with timed_phase("predict/anchor"):
            anchor = _anchor_means(self._anchor.predict(view, horizon))
        skip = anchor.is_empty() or bool(
            anchor.select((pl.col("anchor_xpts") == 0.0).all()).item()
        )
        if skip:
            logger.warning(
                "%s: anchor predicted 0 for every row; calibration skipped",
                self.spec.name,
            )
        squad = _squad(view, rows)
        fixtures = list(_fixtures(view, squad).iter_rows(named=True))
        logger.info("%s: simulating %d fixtures", self.spec.name, len(fixtures))
        for row in fixtures:
            players, minutes, result = _simulate_fixture(self, view, squad, row, n_sims)
            points = np.asarray(result.points, dtype=np.float64)
            if skip:
                means = np.full(points.shape[0], np.nan)
            else:
                means = (
                    players.select("season", "player_key", "fixture_id")
                    .join(
                        anchor,
                        on=["season", "player_key", "fixture_id"],
                        how="left",
                        validate="m:1",
                        maintain_order="left",
                    )["anchor_xpts"]
                    .fill_null(float("nan"))
                    .to_numpy()
                    .astype(np.float64)
                )
            targets = tilt_targets(points, minutes, means, self._tilt.anchor)
            weights = stratified_tilt_weights(
                points, minutes_strata(minutes), targets, self._tilt.max_tilt
            )
            yield players, minutes, points, weights, result
