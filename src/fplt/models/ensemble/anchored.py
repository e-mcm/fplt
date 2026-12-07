"""Mean-anchored layered model: simulate with ``dc_layered``, calibrate to a GBM.

The layered stack (Dixon–Coles + minutes + involvement + other, combined by
Monte Carlo) supplies the *distribution*: event probabilities, scenarios and
captaincy tails. A direct model fitted on the same ``PITView`` (the
``anchor`` component, e.g. ``lgbm_direct_v2``) supplies the *mean*. After the
simulation, each player-fixture's points draws in sims where the player
appeared are multiplied by one factor so their mean matches the anchor's
``xpts`` (model-review A1a).

Why a multiplicative factor on appearance sims (and not an additive shift):

- Sims with 0 minutes stay at their simulated value (0 under FPL rules), so a
  benched player never scores in a scenario, and ``p_played`` / ``p_60`` still
  describe the same draws as the points.
- No event draw changes. ``p_goal``, ``p_assist``, ``p_cs``, ``p_played`` and
  ``p_60`` stay exactly the simulation's, so no probability is derived from a
  point estimate (AGENTS.md: do not chain point estimates; design §5.6).
- ``xpts_sd`` and ``p_haul`` are recomputed from the rescaled draws, so they
  stay consistent with ``xpts`` and with ``sample()``.
- Scaling keeps the shape of the appearance-conditional distribution (its
  coefficient of variation). An additive shift would turn 1-point cameos
  negative when shifting down and inflate hauls for low-mean players.

The factor is clipped to ``[anchor_min_ratio, anchor_max_ratio]`` and is 1
when the simulated appearance mean is below ``anchor_min_layered_xpts``: a
rotation risk with 0.05 simulated points and a 1.0 anchor would otherwise be
multiplied by 20. Clipped rows match the anchor only partially.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, cast

import numpy as np
import polars as pl

from fplt.data.pit import PITView
from fplt.models.composite import (
    CompositePredictor,
    _fixtures,  # pyright: ignore[reportPrivateUsage]
    _simulate_fixture,  # pyright: ignore[reportPrivateUsage]
    _squad,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.predictions import prediction_frame
from fplt.models.spec import ModelSpec, get_model, register_model
from fplt.models.universe import player_fixtures
from fplt.schemas.scenarios import PredictionSampleSchema
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.timing import timed_phase

logger = logging.getLogger(__name__)

_ANCHOR_SLOT = "anchor"
_LAYERED_KINDS = frozenset(
    {"dc_layered", "dc_layered_anchored", "dc_layered_anchored_tilt"}
)
_HAUL_POINTS = 10.0
_SAMPLE_SCHEMA: dict[str, pl.DataType] = {
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "target_season": pl.Utf8(),
    "target_gw": pl.Int64(),
    "sim": pl.Int64(),
    "points": pl.Float64(),
    "minutes": pl.Int64(),
}


@dataclass(frozen=True)
class AnchorCalibration:
    """How far simulated means move toward the anchor's ``xpts``.

    Attributes:
        strength: Share of the gap closed; 1 matches the anchor, 0 is the
            plain layered model.
        min_ratio: Lowest allowed multiplier (> 0).
        max_ratio: Highest allowed multiplier (>= 1).
        min_layered_xpts: Appearance-sim mean below which the factor is 1.
    """

    strength: float
    min_ratio: float
    max_ratio: float
    min_layered_xpts: float

    @classmethod
    def from_params(cls, params: Mapping[str, Any]) -> AnchorCalibration:
        """Read and validate the ``anchor_*`` params of a ModelSpec.

        Args:
            params: ``ModelSpec.params``.

        Returns:
            The validated calibration settings.

        Raises:
            ValueError: A value is missing, non-numeric or out of range.
        """
        values: dict[str, float] = {}
        for key in (
            "anchor_strength",
            "anchor_min_ratio",
            "anchor_max_ratio",
            "anchor_min_layered_xpts",
        ):
            raw = params.get(key)
            if isinstance(raw, bool) or not isinstance(raw, int | float):
                raise ValueError(f"{key} must be a number, got {raw!r}")
            values[key] = float(raw)
        strength = values["anchor_strength"]
        low = values["anchor_min_ratio"]
        high = values["anchor_max_ratio"]
        floor = values["anchor_min_layered_xpts"]
        if not 0.0 <= strength <= 1.0:
            raise ValueError(f"anchor_strength must be in [0, 1], got {strength}")
        if not 0.0 < low <= 1.0:
            raise ValueError(f"anchor_min_ratio must be in (0, 1], got {low}")
        if high < 1.0:
            raise ValueError(f"anchor_max_ratio must be >= 1, got {high}")
        if floor <= 0.0:
            raise ValueError(f"anchor_min_layered_xpts must be > 0, got {floor}")
        return cls(
            strength=strength, min_ratio=low, max_ratio=high, min_layered_xpts=floor
        )


def anchor_ratios(
    points: np.ndarray,
    minutes: np.ndarray,
    anchor_xpts: np.ndarray,
    calibration: AnchorCalibration,
) -> np.ndarray:
    """Per-player multipliers for points in sims where the player appeared.

    Args:
        points: ``(P, n)`` simulated points.
        minutes: ``(P, n)`` simulated minutes, aligned with ``points``.
        anchor_xpts: ``(P,)`` anchor means; NaN means no anchor (factor 1).
        calibration: Strength and clip settings.

    Returns:
        ``(P,)`` factors in ``[min_ratio, max_ratio]`` (exactly 1 where the
        anchor is missing or the appearance mean is below the floor). Unclipped
        factors make the rescaled mean equal
        ``layered + strength × (anchor − layered)``.
    """
    rows = points.shape[0]
    if rows == 0 or points.shape[1] == 0:
        return np.ones(rows, dtype=np.float64)
    played = minutes > 0
    played_mean = np.where(played, points, 0.0).mean(axis=1)
    rest_mean = np.where(played, 0.0, points).mean(axis=1)
    layered = played_mean + rest_mean
    target = layered + calibration.strength * (anchor_xpts - layered)
    usable = (played_mean >= calibration.min_layered_xpts) & np.isfinite(anchor_xpts)
    safe = np.where(usable, played_mean, 1.0)
    raw = np.where(usable, (target - rest_mean) / safe, 1.0)
    clipped = np.clip(raw, calibration.min_ratio, calibration.max_ratio)
    return np.where(usable, clipped, 1.0)


def rescale_points(
    points: np.ndarray, minutes: np.ndarray, ratios: np.ndarray
) -> np.ndarray:
    """Multiply appearance-sim points by ``ratios``; 0-minute sims unchanged.

    Args:
        points: ``(P, n)`` simulated points.
        minutes: ``(P, n)`` simulated minutes.
        ratios: ``(P,)`` factors from :func:`anchor_ratios`.

    Returns:
        A new ``(P, n)`` float array.
    """
    scaled = points * ratios[:, None]
    return np.where(minutes > 0, scaled, points).astype(np.float64)


@register_model("dc_layered_anchored")
class AnchoredLayeredPredictor(CompositePredictor):
    """``dc_layered`` whose per-fixture points are mean-calibrated to an anchor.

    ``components`` holds the four layered slots plus ``anchor`` (any non-layered
    ``PointsPredictor`` spec, typically ``lgbm_direct``). ``params`` holds the
    ``dc_layered`` params plus ``anchor_strength``, ``anchor_min_ratio``,
    ``anchor_max_ratio`` and ``anchor_min_layered_xpts``. Works with both MC
    backends: native runs return sample planes and the rescale runs in Python.
    """

    # Reads what dc_layered reads; the anchor's feature inputs come in through
    # the recursive component walk.
    can_read: ClassVar[frozenset[str]] = CompositePredictor.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        # ``@register_model`` types the decorated base as ``Any``.
        super().__init__(spec)  # pyright: ignore[reportUnknownMemberType]
        if _ANCHOR_SLOT not in spec.components:
            raise ValueError("dc_layered_anchored needs an 'anchor' component")
        anchor_spec = spec.components[_ANCHOR_SLOT]
        if anchor_spec.kind in _LAYERED_KINDS:
            raise ValueError(
                f"anchor must be a direct predictor, not {anchor_spec.kind!r}"
            )
        self._calibration = AnchorCalibration.from_params(spec.params)
        self._anchor: Any = get_model(anchor_spec.kind)(anchor_spec)

    @property
    def anchor_model(self) -> Any:
        """The fitted anchor predictor."""
        return self._anchor

    def fit(
        self,
        view: PITView,
        *,
        precomputed: Mapping[str, Any] | None = None,
    ) -> None:
        """Fit the layered slots (see ``CompositePredictor.fit``), then the anchor.

        The anchor sees the same ``view`` as the layered components, so both
        means come from one PIT window.
        """
        super().fit(view, precomputed=precomputed)  # pyright: ignore[reportUnknownMemberType]
        with timed_phase("fit/anchor"):
            self._anchor.fit(view)

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Simulate, rescale to the anchor mean, and summarise.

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
        for players, minutes, points, result in self._calibrated(
            view, horizon, rows, self._n_sims
        ):
            pieces.append(
                players.with_columns(
                    pl.Series("xpts", points.mean(axis=1)),
                    pl.Series("xpts_sd", points.std(axis=1)),
                    pl.Series("p_played", (minutes > 0).mean(axis=1)),
                    pl.Series("p_60", (minutes >= 60).mean(axis=1)),
                    pl.Series("p_goal", (result.goals >= 1).mean(axis=1)),
                    pl.Series("p_assist", (result.assists >= 1).mean(axis=1)),
                    pl.Series("p_cs", result.clean_sheets.mean(axis=1)),
                    pl.Series("p_haul", (points >= _HAUL_POINTS).mean(axis=1)),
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
        """Joint draws with the same anchor rescale as ``predict``.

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
        for players, minutes, points, _ in self._calibrated(view, horizon, rows, n):
            pieces.append(_sample_frame(players, minutes, points))
        return pl.concat(pieces, how="vertical")

    def save(self, path: Path) -> None:
        """Write the layered state and the anchor artifact under ``anchor/``."""
        super().save(path)  # pyright: ignore[reportUnknownMemberType]
        self._anchor.save(path / _ANCHOR_SLOT)

    @classmethod
    def load(cls, path: Path, spec: ModelSpec) -> AnchoredLayeredPredictor:
        """Load an artifact written by ``save``."""
        # ``CompositePredictor.load`` builds ``cls(spec)``, i.e. this class.
        model = cast(
            AnchoredLayeredPredictor,
            super().load(path, spec),  # pyright: ignore[reportUnknownMemberType]
        )
        anchor_spec = spec.components[_ANCHOR_SLOT]
        model._anchor = get_model(anchor_spec.kind).load(
            path / _ANCHOR_SLOT, anchor_spec
        )
        return model

    def _calibrated(
        self,
        view: PITView,
        horizon: list[GWKey],
        rows: pl.DataFrame,
        n_sims: int,
    ) -> Iterator[tuple[pl.DataFrame, np.ndarray, np.ndarray, Any]]:
        """Yield ``(players, minutes, rescaled points, simulation)`` per fixture."""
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
                yield players, minutes, points, result
                continue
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
            ratios = anchor_ratios(points, minutes, means, self._calibration)
            yield players, minutes, rescale_points(points, minutes, ratios), result


def _anchor_means(predicted: pl.DataFrame) -> pl.DataFrame:
    """``season, player_key, fixture_id, anchor_xpts`` from a prediction frame."""
    return predicted.select(
        pl.col("target_season").alias("season"),
        "player_key",
        "fixture_id",
        pl.col("xpts").cast(pl.Float64).alias("anchor_xpts"),
    )


def _sample_frame(
    players: pl.DataFrame, minutes: np.ndarray, points: np.ndarray
) -> pl.DataFrame:
    """Long player × sim frame for one fixture (``PredictionSampleSchema``)."""
    keys = np.asarray(players["player_key"].to_list(), dtype=np.int64)
    n_players, n_sims = points.shape
    total = n_players * n_sims
    frame = pl.DataFrame(
        {
            "player_key": np.repeat(keys, n_sims),
            "fixture_id": np.repeat(
                np.asarray(players["fixture_id"].to_list(), dtype=np.int64), n_sims
            ),
            "target_season": [str(players["season"][0])] * total,
            "target_gw": np.full(total, int(players["gw"][0])),
            "sim": np.tile(np.arange(n_sims, dtype=np.int64), n_players),
            "points": points.reshape(-1),
            "minutes": minutes.reshape(-1).astype(np.int64),
        },
        schema=_SAMPLE_SCHEMA,
    )
    return require_dataframe(PredictionSampleSchema.validate(frame))
