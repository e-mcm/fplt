"""Involvement weights with Gamma rate uncertainty (A3b).

The layered simulator treats each player's goal / assist weight as known, so
his goals in a fixture are a binomial thinning of the team's goals. That
understates the spread of individual outcomes: the per-90 rate itself is an
estimate from a short window. ``involvement_xg_gamma`` keeps the
``involvement_xg`` weights and adds a per-player Gamma shape the simulator
uses to draw a mean-1 multiplier per simulation (``simulate_match``
``rate_shapes``).
"""

from __future__ import annotations

from typing import ClassVar

import polars as pl

from fplt.data.pit import PITView
from fplt.models.component_params import (
    InvolvementXgGammaParams,
    InvolvementXgParams,
    parse_component_params,
)
from fplt.models.components.involvement.rates import appearance_history, latest_rows
from fplt.models.components.involvement.xg import InvolvementXg
from fplt.models.spec import ModelSpec, register_component
from fplt.schemas.components import InvolvementRateShapeSchema
from fplt.utils.frames import require_dataframe


def gamma_shape(
    rate: float, nineties: float, shrinkage: float, scale: float, min_shape: float
) -> float:
    """Gamma posterior shape for one player's per-90 rate.

    ``shrunk_rate`` is the Gamma–Poisson posterior mean
    ``(events + shrinkage·prior) / (nineties + shrinkage)``, whose posterior
    shape is ``events + shrinkage·prior = rate · (nineties + shrinkage)``. So
    the shape grows with effective minutes and with the rate itself: a
    regular starter with a long record gets a tight multiplier, a bench
    player or a defender a wide one. ``scale`` rescales that evidence (xG is
    less noisy than goals, so values above 1 are defensible); ``min_shape``
    floors the shape so draws stay finite-variance and well behaved.

    Args:
        rate: Fitted per-90 rate (``goal`` or ``assist``).
        nineties: Visible minutes / 90 in the rate window.
        shrinkage: The rate model's shrinkage pseudo-90s.
        scale: Evidence multiplier (``rate_shape_scale``).
        min_shape: Floor (``rate_min_shape``).

    Returns:
        A positive Gamma shape; the multiplier has mean 1 and variance
        ``1 / shape``.
    """
    evidence = max(rate, 0.0) * max(nineties + shrinkage, 0.0) * scale
    return max(min_shape, evidence)


class InvolvementXgGamma(InvolvementXg):
    """``InvolvementXg`` plus Gamma rate uncertainty for the simulator (A3b).

    Weights are unchanged. After ``fit`` the component also exposes
    ``rate_shapes``: a per-player Gamma shape for the goal and assist rate
    (``gamma_shape``). The layered simulator then draws one multiplier per
    player per simulation, ``Gamma(shape, 1 / shape)`` (mean 1), and scales
    ``goal_weight`` / ``assist_weight`` by it before allocating that sim's
    goals. Team goals still come from the scoreline, so goals are conserved;
    the effect is overdispersed per-player goal counts (more braces and
    hauls) at a near-unchanged mean. Python Monte Carlo only: native MC
    raises until the kernel accepts per-sim weights.
    """

    can_read: ClassVar[frozenset[str]] = InvolvementXg.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    _params_model: ClassVar[type[InvolvementXgParams]] = InvolvementXgGammaParams

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__(spec)
        params = parse_component_params(InvolvementXgGammaParams, spec.params)
        self._shape_scale = params.rate_shape_scale
        self._min_shape = params.rate_min_shape
        self._goal_shape: dict[int, float] = {}
        self._assist_shape: dict[int, float] = {}

    def fit(self, view: PITView) -> None:
        """Fit rates as ``InvolvementXg``, then a Gamma shape per player."""
        super().fit(view)
        nineties = window_nineties(appearance_history(view), self._window)
        self._goal_shape = {
            player: gamma_shape(
                rate,
                nineties.get(player, 0.0),
                self._shrinkage,
                self._shape_scale,
                self._min_shape,
            )
            for player, rate in self._goal.items()
        }
        self._assist_shape = {
            player: gamma_shape(
                rate,
                nineties.get(player, 0.0),
                self._shrinkage,
                self._shape_scale,
                self._min_shape,
            )
            for player, rate in self._assist.items()
        }

    def rate_shapes(self, player_fixtures: pl.DataFrame) -> pl.DataFrame:
        """Gamma shapes for each player-fixture.

        Args:
            player_fixtures: Columns ``player_key`` and ``fixture_id``.

        Returns:
            A frame matching ``InvolvementRateShapeSchema``. Players without
            a fitted rate get ``rate_min_shape``: their weight is 0, or
            under ``new_player_prior: position`` a position rate with no
            evidence behind it, which takes the widest multiplier.

        Raises:
            RuntimeError: ``fit`` has not been called.
            ValueError: ``player_fixtures`` lacks a required column.
        """
        if not self._fitted:
            raise RuntimeError("fit the involvement model before predicting")
        missing = {"player_key", "fixture_id"} - set(player_fixtures.columns)
        if missing:
            raise ValueError(f"player_fixtures is missing {sorted(missing)}")
        asked = player_fixtures.select("player_key", "fixture_id").unique(
            maintain_order=True
        )
        keys = asked["player_key"]
        frame = asked.with_columns(
            keys.replace_strict(
                self._goal_shape, default=self._min_shape, return_dtype=pl.Float64
            ).alias("goal_shape"),
            keys.replace_strict(
                self._assist_shape, default=self._min_shape, return_dtype=pl.Float64
            ).alias("assist_shape"),
        )
        checked = InvolvementRateShapeSchema.validate(frame)
        return require_dataframe(checked)


def window_nineties(history: pl.DataFrame, window: int) -> dict[int, float]:
    """Minutes / 90 over each player's last ``window`` visible appearances."""
    if history.is_empty():
        return {}
    grouped = (
        latest_rows(history, window)
        .group_by("player_key")
        .agg((pl.col("minutes").sum() / 90.0).alias("nineties"))
    )
    return {
        int(row["player_key"]): float(row["nineties"])
        for row in grouped.iter_rows(named=True)
    }


register_component("involvement_xg_gamma")(InvolvementXgGamma)
