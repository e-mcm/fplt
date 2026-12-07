"""Two-timescale Dixon-Coles: long memory for scalars, short for teams.

Home advantage and ρ are league-wide scalars that need many matches to pin
down, while attack / defence drift within a season. One ``xi`` forces a single
trade-off, so this opt-in kind fits in two stages:

A. everything jointly, weights ``exp(-xi_global × age)`` → home advantage, ρ
   and long-history ratings ``(a_long, d_long)``;
B. home advantage and ρ held at the stage-A values, attack / defence refit with
   weights ``exp(-xi_team × age)`` and a Gaussian penalty toward
   ``(a_long, d_long)`` (``long_prior_strength``, reusing the penalty form of
   ``_nll_and_grad``).

The existing new-team / promoted shrink, attack-mean rescale and the whole
predict path (market CS borrow etc.) are inherited unchanged. The shrink still
uses *unweighted* match counts (known limitation, as in the single-scale
kind), so a short ``xi_team`` does not strengthen it. Every team in the fit
has a stage-A rating (same fixtures, different weights).
"""

# scipy does not ship type stubs. This module is a sibling of dixon_coles.py
# and deliberately reuses its fit internals, hence the private-usage opt-out.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportPrivateUsage=false

from __future__ import annotations

from typing import ClassVar

import numpy as np
from scipy.optimize import minimize

from fplt.data.pit import PITView
from fplt.models.component_params import (
    DixonColesTwoScaleParams,
    parse_component_params,
)
from fplt.models.components.score.covariates import form_rating_multipliers
from fplt.models.components.score.dixon_coles import (
    _HOME_BOUNDS,
    _RHO_BOUNDS,
    MatchScoreModel,
    _finished,
    _match_counts,
    _nll_and_grad,
    _promoted_teams,
    _shrink_ratings,
)
from fplt.models.spec import ModelSpec, register_component

_TWOSCALE_KEYS = frozenset({"xi_team", "xi_global", "long_prior_strength"})
_RATING_BOUND = (0.2, 3.0)


@register_component("dixon_coles_twoscale")
class TwoScaleMatchScoreModel(MatchScoreModel):
    """Dixon-Coles with separate decay for global scalars and team ratings.

    Spec params are the ``dixon_coles`` params (``xi`` must stay 0) plus
    ``xi_global``, ``xi_team`` and ``long_prior_strength``; see the module
    docstring. ``xi_team == xi_global`` with ``long_prior_strength: 0``
    reproduces the single-scale fit at ``xi``.
    """

    can_read: ClassVar[frozenset[str]] = MatchScoreModel.can_read
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        params = parse_component_params(DixonColesTwoScaleParams, spec.params)
        base = {k: v for k, v in spec.params.items() if k not in _TWOSCALE_KEYS}
        super().__init__(spec.model_copy(update={"params": base}))
        self.spec = spec
        self._xi_team = params.xi_team
        self._xi_global = params.xi_global
        self._long_prior = params.long_prior_strength

    def fit(self, view: PITView) -> None:
        """Estimate scalars (stage A) then team ratings (stage B) at ``view``."""
        played = _finished(view)
        self._teams = []
        self._attack = {}
        self._defence = {}
        self._attack_form = {}
        self._defence_form = {}
        self._form_season = view.as_of.season
        if played.is_empty():
            return
        teams = sorted(
            set(played["team_h_key"].to_list()) | set(played["team_a_key"].to_list())
        )
        order = {team: index for index, team in enumerate(teams)}
        home_idx = np.array([order[t] for t in played["team_h_key"].to_list()])
        away_idx = np.array([order[t] for t in played["team_a_key"].to_list()])
        kick = played["kickoff_time"].to_numpy()
        days = ((kick.max() - kick) / np.timedelta64(1, "D")).astype(np.float64)
        n_teams = len(teams)
        goals = (
            played["team_h_score"].to_numpy().astype(np.float64),
            played["team_a_score"].to_numpy().astype(np.float64),
        )
        # Stage A: scalars and long ratings under the global decay.
        start = np.ones(2 * n_teams)
        bounds: list[tuple[float, float]] = [_RATING_BOUND] * (2 * n_teams)
        if self._fit_home:
            start = np.append(start, self._home)
            bounds.append(_HOME_BOUNDS)
        if self._fit_rho:
            start = np.append(start, self._rho)
            bounds.append(_RHO_BOUNDS)
        long_fit = _minimise(
            start,
            bounds,
            goals,
            (home_idx, away_idx),
            np.exp(-self._xi_global * days),
            n_teams,
            (self._home, self._rho),
            (self._fit_home, self._fit_rho),
        )
        offset = 2 * n_teams
        if self._fit_home:
            self._home = float(long_fit[offset])
            offset += 1
        if self._fit_rho:
            self._rho = float(long_fit[offset])
        attack_long = long_fit[:n_teams]
        defence_long = long_fit[n_teams : 2 * n_teams]
        # Stage B: team ratings only, short memory, pulled toward long ones.
        team_fit = _minimise(
            np.concatenate([attack_long, defence_long]),
            [_RATING_BOUND] * (2 * n_teams),
            goals,
            (home_idx, away_idx),
            np.exp(-self._xi_team * days),
            n_teams,
            (self._home, self._rho),
            (False, False),
            prior=(attack_long, defence_long, self._long_prior),
        )
        attack = team_fit[:n_teams]
        defence = team_fit[n_teams : 2 * n_teams]
        # Ratings are bounded below by 0.2, so the mean is positive.
        scale = float(attack.mean())
        attack = attack / scale
        defence = defence * scale
        attack, defence = _shrink_ratings(
            attack,
            defence,
            _match_counts(played, teams),
            teams,
            _promoted_teams(view, teams),
            self._new_prior,
            self._promoted_prior,
        )
        self._teams = teams
        self._attack = dict(zip(teams, attack.tolist(), strict=True))
        self._defence = dict(zip(teams, defence.tolist(), strict=True))
        if self._form_strength > 0 and self._form_window > 0:
            self._attack_form, self._defence_form = form_rating_multipliers(
                played,
                teams,
                self._attack,
                self._defence,
                home_advantage=self._home,
                form_window=self._form_window,
                form_strength=self._form_strength,
                season=self._form_season,
            )


def _minimise(
    start: np.ndarray,
    bounds: list[tuple[float, float]],
    goals: tuple[np.ndarray, np.ndarray],
    idx: tuple[np.ndarray, np.ndarray],
    weights: np.ndarray,
    n_teams: int,
    scalars: tuple[float, float],
    fit_flags: tuple[bool, bool],
    prior: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray:
    """L-BFGS-B over ``_nll_and_grad`` (analytic jac), single-scale settings."""
    attack_prior, defence_prior, strength = prior if prior else (None, None, 0.0)
    result = minimize(
        _nll_and_grad,
        start,
        args=(
            goals[0],
            goals[1],
            idx[0],
            idx[1],
            weights,
            n_teams,
            scalars[0],
            scalars[1],
            fit_flags[0],
            fit_flags[1],
            attack_prior,
            defence_prior,
            strength,
        ),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 300, "ftol": 1e-8},
    )
    return np.asarray(result.x, dtype=np.float64)
