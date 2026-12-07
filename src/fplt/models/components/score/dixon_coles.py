"""Dixon-Coles scorelines fitted from fixtures visible at a deadline.

v1 holds ξ, home advantage, and ρ fixed in the model spec and identifies only
attack and defence. v2 can jointly estimate ρ and/or home advantage, and
shrinks sparse or promoted-team ratings toward the league mean so fixed-mode
and early-season forecasts degrade less than a hard neutral prior.

When ``market_prior_strength`` > 0 and ``market_prior_source`` is absent,
``predict`` shrinks per-match λ toward odds-implied rates from PIT
``match_odds``. Missing odds leave pure DC.

When ``market_prior_source: history``, ``fit`` instead reads past closes
already visible at the deadline, maps them with ``odds_to_lambda``, fits
market ratings ``(a0, d0)`` under the same ξ weights, and adds a Gaussian
penalty on attack and defence only. Home advantage and ρ stay unpenalised.
``strength → 0`` recovers vanilla; predict-time λ blending is off in this mode.

When ``market_1x2_strength`` > 0, ``predict`` instead (or afterwards) rescales
the joint's home/draw/away regions toward de-vigged bookmaker 1X2, preserving
DC's conditional scoreline shape. Prefer this over the λ prior when the goal
is match-outcome calibration.

When ``market_cs_strength`` > 0, ``predict`` borrows only the market's
zero-goal (clean-sheet) margin from ``odds_to_lambda``, then restores the
joint's current 1X2. Use strengths below 1; leave full-strength λ / 1X2
blends off. Prefer deadline-legal ``prematch_scheduled`` odds under strict
PIT (``use_closing_proxy: false``).

When ``rest_coef`` / ``congestion_coef`` / ``form_strength`` are > 0,
``predict`` applies mid-season covariates on top of the fitted ratings:
rest and congestion rescale each side's scoring rate from the all-comp
schedule helpers; form multiplies attack/defence by an exp-residual of
recent goals for/against versus those ratings. Zero strengths recover
vanilla DC (batch MLE unchanged).
"""

# scipy does not ship type stubs.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from typing import ClassVar

import numpy as np
import polars as pl
from scipy.optimize import minimize
from scipy.stats import poisson

from fplt.data.pit import PITView
from fplt.models.component_params import DixonColesParams, parse_component_params
from fplt.models.components.score.covariates import (
    form_rating_multipliers,
    schedule_rate_multipliers,
)
from fplt.models.components.score.odds_lambda import (
    blend_lambda,
    cs_probs_from_lambda,
    de_vig,
    odds_to_lambda,
    outcome_probs_from_joint,
    rescale_joint_cs_margins,
    rescale_joint_to_1x2,
)
from fplt.models.distributions import MAX_GOALS, ScorelineDist
from fplt.models.spec import ModelSpec, register_component

# 0..MAX_GOALS is kept. The extra bins are the tail ScorelineDist measures,
# so a rate near the attack/defence bound is not silently cut off.
_GRID = MAX_GOALS + 9
_NEUTRAL = 1.0
_RHO_BOUNDS = (-0.5, 0.5)
_HOME_BOUNDS = (0.8, 2.0)


def _dc_correction(
    home_goals: int, away_goals: int, lambda_h: float, lambda_a: float, rho: float
) -> float:
    """Low-score factor τ for one scoreline."""
    if home_goals == 0 and away_goals == 0:
        return 1 - lambda_h * lambda_a * rho
    if home_goals == 0 and away_goals == 1:
        return 1 + lambda_h * rho
    if home_goals == 1 and away_goals == 0:
        return 1 + lambda_a * rho
    if home_goals == 1 and away_goals == 1:
        return 1 - rho
    return 1.0


def _nll_and_grad(
    params: np.ndarray,
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    home_advantage: float,
    rho: float,
    fit_home: bool,
    fit_rho: bool,
    attack_prior: np.ndarray | None = None,
    defence_prior: np.ndarray | None = None,
    prior_strength: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Weighted negative log-likelihood and its analytic gradient.

    ρ / HA may sit in ``params``. When ``prior_strength`` > 0 and market
    ratings are supplied, adds ``0.5 · strength · (Σ(a − a0)² + Σ(d − d0)²)``.
    Home advantage and ρ are never penalised.

    Used with ``minimize(..., jac=True)`` so L-BFGS-B does not
    finite-difference ``2·n_teams`` (+HA, ρ) coordinates per step. Where a
    clip is active (λ below 1e-6, τ below 1e-10) the clipped term is constant,
    so its gradient is zero; inside the rating / HA bounds λ ≥ 0.032 and the
    λ clip never binds.
    """
    attack = params[:n_teams]
    defence = params[n_teams : 2 * n_teams]
    offset = 2 * n_teams
    if fit_home:
        home_advantage = float(params[offset])
        offset += 1
    if fit_rho:
        rho = float(params[offset])
    raw_h = attack[home_idx] * defence[away_idx] * home_advantage
    raw_a = attack[away_idx] * defence[home_idx]
    lambda_h = np.clip(raw_h, 1e-6, None)
    lambda_a = np.clip(raw_a, 1e-6, None)
    home_lp = poisson.logpmf(home_goals, lambda_h)
    away_lp = poisson.logpmf(away_goals, lambda_a)
    log_p = home_lp + away_lp
    tau = np.ones(len(home_goals))
    both_zero = (home_goals == 0) & (away_goals == 0)
    away_one = (home_goals == 0) & (away_goals == 1)
    home_one = (home_goals == 1) & (away_goals == 0)
    both_one = (home_goals == 1) & (away_goals == 1)
    tau[both_zero] = 1 - lambda_h[both_zero] * lambda_a[both_zero] * rho
    tau[away_one] = 1 + lambda_h[away_one] * rho
    tau[home_one] = 1 + lambda_a[home_one] * rho
    tau[both_one] = 1 - rho
    nll = -float(np.sum(weights * (log_p + np.log(np.clip(tau, 1e-10, None)))))
    # d log τ / d(λ_h, λ_a, ρ) per match; zero off the four cells or when clipped.
    inv_tau = np.where(tau >= 1e-10, 1.0 / np.maximum(tau, 1e-10), 0.0)
    dtau_h = np.zeros(len(home_goals))
    dtau_a = np.zeros(len(home_goals))
    dtau_rho = np.zeros(len(home_goals))
    dtau_h[both_zero] = -lambda_a[both_zero] * rho
    dtau_a[both_zero] = -lambda_h[both_zero] * rho
    dtau_rho[both_zero] = -lambda_h[both_zero] * lambda_a[both_zero]
    dtau_h[away_one] = rho
    dtau_rho[away_one] = lambda_h[away_one]
    dtau_a[home_one] = rho
    dtau_rho[home_one] = lambda_a[home_one]
    dtau_rho[both_one] = -1.0
    # dNLL/dλ per match: Poisson (y/λ − 1) plus the τ term; 0 where λ clipped.
    g_h = -weights * (home_goals / lambda_h - 1 + dtau_h * inv_tau) * (raw_h >= 1e-6)
    g_a = -weights * (away_goals / lambda_a - 1 + dtau_a * inv_tau) * (raw_a >= 1e-6)
    grad_attack, grad_defence = _rating_grad(
        g_h, g_a, attack, defence, home_idx, away_idx, home_advantage, n_teams
    )
    grad = [grad_attack, grad_defence]
    if fit_home:
        grad.append(np.array([np.sum(g_h * attack[home_idx] * defence[away_idx])]))
    if fit_rho:
        grad.append(np.array([-np.sum(weights * dtau_rho * inv_tau)]))
    if prior_strength > 0 and attack_prior is not None and defence_prior is not None:
        nll += (
            0.5
            * prior_strength
            * (
                float(np.sum((attack - attack_prior) ** 2))
                + float(np.sum((defence - defence_prior) ** 2))
            )
        )
        grad[0] = grad[0] + prior_strength * (attack - attack_prior)
        grad[1] = grad[1] + prior_strength * (defence - defence_prior)
    return nll, np.concatenate(grad)


def _rating_grad(
    g_h: np.ndarray,
    g_a: np.ndarray,
    attack: np.ndarray,
    defence: np.ndarray,
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    home_advantage: float,
    n_teams: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Chain per-match ``dL/dλ_h``, ``dL/dλ_a`` back to attack and defence.

    ``λ_h = a[home] · d[away] · HA`` and ``λ_a = a[away] · d[home]``.
    """
    grad_attack = np.bincount(
        home_idx, g_h * defence[away_idx] * home_advantage, minlength=n_teams
    ) + np.bincount(away_idx, g_a * defence[home_idx], minlength=n_teams)
    grad_defence = np.bincount(
        away_idx, g_h * attack[home_idx] * home_advantage, minlength=n_teams
    ) + np.bincount(home_idx, g_a * attack[away_idx], minlength=n_teams)
    return grad_attack, grad_defence


class MatchScoreModel:
    """Fit attack and defence, then return a ``ScorelineDist``.

    Spec params:

    - ``xi``, ``home_advantage``, ``rho`` — match NLL time decay
      ``exp(-xi × days_before_latest_kickoff)`` and (optional) starts for home
      advantage and the Dixon-Coles low-score factor. ``TrainWindow.time_decay``
      is ignored here; keep DC on ``xi`` only (do not double-decay).
    - ``fit_rho`` / ``fit_home_advantage`` — when true, estimate that scalar
      jointly with attack and defence (v2).
    - ``new_team_prior_strength`` — pseudo-matches pulling every team toward
      the league mean; effective strength is larger for promoted sides.
    - ``promoted_prior_strength`` — extra pseudo-matches for teams absent from
      earlier seasons visible at the deadline.
    - ``market_prior_strength`` — with absent ``market_prior_source``,
      pseudo-count shrink of per-match λ toward PIT ``match_odds`` at
      predict time (0 = off / vanilla; missing odds → pure DC). With
      ``market_prior_source: history``, Gaussian strength on attack /
      defence toward market ratings fitted from past closes (0 = vanilla).
    - ``market_prior_source`` — absent keeps the predict-time λ blend.
      ``history`` fits ``(a0, d0)`` from past PIT-visible closes and
      penalises attack/defence only (HA and ρ unpenalised).
    - ``market_1x2_strength`` — pseudo-count shrink of the joint's 1X2
      margins toward de-vigged bookmaker prices (0 = off). Prefer over the
      λ prior for match-outcome calibration. ``use_closing_proxy`` (default
      true when this strength is set) admits kickoff-stamped closing lines.
    - ``market_cs_strength`` — pseudo-count shrink of clean-sheet
      (zero-goal) margins toward market λ, then restore current 1X2
      (0 = off). Prefer strengths below 1; keep λ / 1X2 strengths at 0.
      ``use_closing_proxy`` defaults false when only this strength is set
      so prematch / strict-PIT odds are used.
    - ``rest_coef`` / ``congestion_coef`` — predict-time schedule
      multipliers on each side's scoring rate (0 = off). Coefs are ≥ 0;
      congestion is applied as a penalty. Uses all-comp rest when
      ``competition_fixtures`` is staged.
    - ``form_window`` / ``form_strength`` — predict-time attack/defence
      multipliers from the last ``form_window`` current-season residuals
      versus fitted rates (``form_strength`` 0 or ``form_window`` ≤ 0 = off).
    """

    can_read: ClassVar[frozenset[str]] = frozenset(
        {
            "fixtures",
            "players",
            "match_odds",
            "player_fixture_stats",
            "teams",
            # Schedule covariates (rest / congestion) use all-comp kickoffs.
            "competition_fixtures",
        }
    )
    must_read: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        params = parse_component_params(DixonColesParams, spec.params)
        self._xi = params.xi
        self._home = params.home_advantage
        self._rho = params.rho
        self._fit_rho = params.fit_rho
        self._fit_home = params.fit_home_advantage
        self._new_prior = params.new_team_prior_strength
        self._promoted_prior = params.promoted_prior_strength
        self._market_prior = params.market_prior_strength
        self._market_1x2 = params.market_1x2_strength
        self._market_cs = params.market_cs_strength
        self._rest_coef = params.rest_coef
        self._congestion_coef = params.congestion_coef
        self._form_window = params.form_window
        self._form_strength = params.form_strength
        self._market_source = params.market_prior_source
        # 1X2 blend defaults to closing-proxy; CS-only prefers strict PIT.
        if params.use_closing_proxy is None:
            self._use_closing_proxy = self._market_1x2 > 0
        else:
            self._use_closing_proxy = params.use_closing_proxy
        self._history_prior = self._market_source == "history"
        self._teams: list[int] = []
        self._attack: dict[int, float] = {}
        self._defence: dict[int, float] = {}
        self._attack_form: dict[int, float] = {}
        self._defence_form: dict[int, float] = {}
        self._form_season: str | None = None

    def fit(self, view: PITView) -> None:
        """Estimate ratings from finished fixtures visible at ``view.as_of``.

        With ``market_prior_source: history`` and ``market_prior_strength`` > 0,
        also fits market ratings from past PIT-visible closes and adds a
        Gaussian penalty on attack and defence toward those ratings.
        """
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
        lookup = pl.DataFrame({"team_key": teams, "idx": list(range(len(teams)))})
        indexed = played.join(
            lookup,
            left_on="team_h_key",
            right_on="team_key",
            how="left",
            validate="m:1",
        ).join(
            lookup,
            left_on="team_a_key",
            right_on="team_key",
            how="left",
            validate="m:1",
        )
        kick = indexed["kickoff_time"].to_numpy()
        days = (kick.max() - kick) / np.timedelta64(1, "D")
        weights = np.exp(-self._xi * days.astype(np.float64))
        n_teams = len(teams)
        home_idx = indexed["idx"].to_numpy()
        away_idx = indexed["idx_right"].to_numpy()
        attack_prior: np.ndarray | None = None
        defence_prior: np.ndarray | None = None
        prior_strength = 0.0
        if self._history_prior and self._market_prior > 0:
            attack_prior, defence_prior = _fit_history_market_ratings(
                view,
                indexed,
                home_idx,
                away_idx,
                weights,
                n_teams,
                self._home,
            )
            if attack_prior is not None:
                prior_strength = self._market_prior
        start = np.ones(2 * n_teams)
        bounds: list[tuple[float, float]] = [(0.2, 3.0)] * (2 * n_teams)
        if self._fit_home:
            start = np.append(start, self._home)
            bounds.append(_HOME_BOUNDS)
        if self._fit_rho:
            start = np.append(start, self._rho)
            bounds.append(_RHO_BOUNDS)
        result = minimize(
            _nll_and_grad,
            start,
            args=(
                indexed["team_h_score"].to_numpy().astype(np.float64),
                indexed["team_a_score"].to_numpy().astype(np.float64),
                home_idx,
                away_idx,
                weights,
                n_teams,
                self._home,
                self._rho,
                self._fit_home,
                self._fit_rho,
                attack_prior,
                defence_prior,
                prior_strength,
            ),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 300, "ftol": 1e-8},
        )
        fitted = np.asarray(result.x, dtype=np.float64)
        attack = fitted[:n_teams]
        defence = fitted[n_teams : 2 * n_teams]
        offset = 2 * n_teams
        if self._fit_home:
            self._home = float(fitted[offset])
            offset += 1
        if self._fit_rho:
            self._rho = float(fitted[offset])
        scale = float(attack.mean())
        if scale <= 0:
            scale = 1.0
        attack = attack / scale
        defence = defence * scale
        counts = _match_counts(played, teams)
        promoted = _promoted_teams(view, teams)
        attack, defence = _shrink_ratings(
            attack,
            defence,
            counts,
            teams,
            promoted,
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

    def predict(self, view: PITView, fixtures: pl.DataFrame) -> ScorelineDist:
        """Joint scorelines for ``fixtures``.

        Args:
            view: Deadline the ratings belong to. Ratings come from ``fit``.
                When ``market_prior_strength`` > 0 and ``market_prior_source``
                is absent, also supplies PIT ``match_odds`` for the per-match
                λ blend. History mode applies the prior at fit time only.
                When ``market_1x2_strength`` > 0, rescales 1X2 margins toward
                de-vigged bookmaker prices after the joint is built.
                When ``market_cs_strength`` > 0, blends clean-sheet margins
                toward market λ then restores the joint's 1X2.
            fixtures: Columns ``fixture_id``, ``team_h_key``, and ``team_a_key``.
                ``season`` helps the odds join when ``fixture_id`` is missing.

        Returns:
            A truncated ``ScorelineDist``.
        """
        if fixtures.is_empty():
            empty = np.zeros((0, MAX_GOALS + 1, MAX_GOALS + 1))
            return ScorelineDist(np.array([], dtype=np.int64), empty)
        ids = fixtures["fixture_id"].to_numpy()
        lambda_h, lambda_a = self._rates(
            fixtures["team_h_key"].to_list(), fixtures["team_a_key"].to_list()
        )
        if self._rest_coef > 0 or self._congestion_coef > 0:
            home_mult, away_mult = schedule_rate_multipliers(
                view,
                fixtures,
                rest_coef=self._rest_coef,
                congestion_coef=self._congestion_coef,
            )
            lambda_h = lambda_h * home_mult
            lambda_a = lambda_a * away_mult
        # Predict-time λ blend is the absent-source path only; history mode
        # already folded the book into the fit via the Gaussian rating prior.
        if self._market_prior > 0 and not self._history_prior:
            market_h, market_a = _market_rates(view, fixtures)
            blended_h = np.empty_like(lambda_h)
            blended_a = np.empty_like(lambda_a)
            for index, (dc_h, dc_a, mkt_h, mkt_a) in enumerate(
                zip(lambda_h, lambda_a, market_h, market_a, strict=True)
            ):
                market_home = None if np.isnan(mkt_h) else float(mkt_h)
                market_away = None if np.isnan(mkt_a) else float(mkt_a)
                # Blend only when both sides have market λ; else keep pure DC.
                if market_home is None or market_away is None:
                    blended_h[index] = dc_h
                    blended_a[index] = dc_a
                else:
                    blended_h[index] = blend_lambda(
                        float(dc_h), market_home, self._market_prior
                    )
                    blended_a[index] = blend_lambda(
                        float(dc_a), market_away, self._market_prior
                    )
            lambda_h, lambda_a = blended_h, blended_a
            from fplt.models.components.score.odds_poisson import warn_odds_fallback

            warn_odds_fallback(
                "dixon_coles market_prior",
                int(np.count_nonzero(np.isnan(market_h) | np.isnan(market_a))),
                len(market_h),
                view.cutoff,
            )
        joint = _joint(lambda_h, lambda_a, self._rho)
        if self._market_1x2 > 0:
            joint = _blend_joint_1x2(
                view,
                fixtures,
                joint,
                strength=self._market_1x2,
                use_closing_proxy=self._use_closing_proxy,
            )
        if self._market_cs > 0:
            joint = _blend_joint_cs(
                view,
                fixtures,
                joint,
                strength=self._market_cs,
                use_closing_proxy=self._use_closing_proxy,
            )
        return ScorelineDist(ids, joint)

    def _rates(self, home: list[int], away: list[int]) -> tuple[np.ndarray, np.ndarray]:
        attack_h = np.array(
            [
                self._attack.get(team, _NEUTRAL) * self._attack_form.get(team, 1.0)
                for team in home
            ]
        )
        attack_a = np.array(
            [
                self._attack.get(team, _NEUTRAL) * self._attack_form.get(team, 1.0)
                for team in away
            ]
        )
        defence_h = np.array(
            [
                self._defence.get(team, _NEUTRAL) * self._defence_form.get(team, 1.0)
                for team in home
            ]
        )
        defence_a = np.array(
            [
                self._defence.get(team, _NEUTRAL) * self._defence_form.get(team, 1.0)
                for team in away
            ]
        )
        return attack_h * defence_a * self._home, attack_a * defence_h


def _finished(view: PITView) -> pl.DataFrame:
    return (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("finished") & pl.col("team_h_score").is_not_null())
        .collect()
    )


def _match_counts(played: pl.DataFrame, teams: list[int]) -> np.ndarray:
    """Finished appearances per team, aligned with ``teams``."""
    order = {team: index for index, team in enumerate(teams)}
    counts = np.zeros(len(teams), dtype=np.float64)
    for team in played["team_h_key"].to_list():
        counts[order[int(team)]] += 1.0
    for team in played["team_a_key"].to_list():
        counts[order[int(team)]] += 1.0
    return counts


def _promoted_teams(view: PITView, teams: list[int]) -> set[int]:
    """Team keys present in the as-of season but not in any earlier season."""
    seasons = _visible_seasons(view)
    current = view.as_of.season
    earlier = [season for season in seasons if season != current]
    if not earlier:
        return set()
    prior = (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter(pl.col("season").is_in(earlier))
        .select("team_h_key", "team_a_key")
        .collect()
    )
    if prior.is_empty():
        return set(teams)
    seen = set(prior["team_h_key"].to_list()) | set(prior["team_a_key"].to_list())
    return {team for team in teams if team not in seen}


def _visible_seasons(view: PITView) -> list[str]:
    frame = (
        view.latest("fixtures", by=["season", "fixture_id"]).select("season").collect()
    )
    if frame.is_empty():
        return []
    return sorted(set(frame["season"].to_list()))


def _shrink_ratings(
    attack: np.ndarray,
    defence: np.ndarray,
    counts: np.ndarray,
    teams: list[int],
    promoted: set[int],
    new_prior: float,
    promoted_prior: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pull sparse / promoted ratings toward the league mean (1 after rescale)."""
    if new_prior <= 0 and promoted_prior <= 0:
        return attack, defence
    strengths = np.full(len(teams), max(new_prior, 0.0), dtype=np.float64)
    if promoted_prior > 0:
        for index, team in enumerate(teams):
            if team in promoted:
                strengths[index] = max(strengths[index], promoted_prior)
    denom = counts + strengths
    shrunk_attack = np.where(
        denom > 0, (counts * attack + strengths * _NEUTRAL) / denom, attack
    )
    shrunk_defence = np.where(
        denom > 0, (counts * defence + strengths * _NEUTRAL) / denom, defence
    )
    return shrunk_attack, shrunk_defence


def _joint(lambda_h: np.ndarray, lambda_a: np.ndarray, rho: float) -> np.ndarray:
    goals = np.arange(_GRID)
    home = poisson.pmf(goals[None, :], lambda_h[:, None])
    away = poisson.pmf(goals[None, :], lambda_a[:, None])
    joint = home[:, :, None] * away[:, None, :]
    pairs = ((0, 0), (0, 1), (1, 0), (1, 1))
    for home_goals, away_goals in pairs:
        factor = [
            _dc_correction(home_goals, away_goals, float(lh), float(la), rho)
            for lh, la in zip(lambda_h, lambda_a, strict=True)
        ]
        joint[:, home_goals, away_goals] *= np.asarray(factor)
    return np.clip(joint, 0, None)


def _rescale_attack_defence(
    attack: np.ndarray, defence: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Pin mean attack to 1 while preserving attack × defence products."""
    scale = float(attack.mean())
    if scale <= 0:
        return attack, defence
    return attack / scale, defence * scale


def _fit_history_market_ratings(
    view: PITView,
    played: pl.DataFrame,
    home_idx: np.ndarray,
    away_idx: np.ndarray,
    weights: np.ndarray,
    n_teams: int,
    home_advantage: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fit DC ``(a0, d0)`` to past closes visible at the deadline.

    Past football-data closes use ``available_at = kickoff``. Finished matches
    kick off before the next FPL deadline, so ``PITView.latest`` already returns
    those rows — no second cutoff and no ``use_closing_proxy``.

    Args:
        view: Deadline view used to read ``match_odds``.
        played: Finished fixtures indexed with ``idx`` / ``idx_right``.
        home_idx: Home team indices aligned with ``played``.
        away_idx: Away team indices aligned with ``played``.
        weights: Dixon–Coles ξ time-decay weights for ``played``.
        n_teams: Number of teams in the identification.
        home_advantage: Fixed HA used while fitting market ratings (unpenalised
            in the subsequent result fit).

    Returns:
        Rescaled ``(attack_prior, defence_prior)``, or ``(None, None)`` when no
        usable past closes join.
    """
    market_h, market_a = _market_rates(view, played)
    usable = np.isfinite(market_h) & np.isfinite(market_a)
    if not np.any(usable):
        return None, None
    start = np.ones(2 * n_teams, dtype=np.float64)
    bounds: list[tuple[float, float]] = [(0.2, 3.0)] * (2 * n_teams)

    # Unusable rows get zero weight and zero residual, so they drop out of
    # both the value and the gradient.
    fit_w = np.where(usable, weights, 0.0)
    target_h = np.where(usable, market_h, 0.0)
    target_a = np.where(usable, market_a, 0.0)

    def _market_sse(params: np.ndarray) -> tuple[float, np.ndarray]:
        attack = params[:n_teams]
        defence = params[n_teams:]
        pred_h = attack[home_idx] * defence[away_idx] * home_advantage
        pred_a = attack[away_idx] * defence[home_idx]
        res_h = np.where(usable, pred_h - target_h, 0.0)
        res_a = np.where(usable, pred_a - target_a, 0.0)
        value = 0.5 * float(np.sum(fit_w * (res_h**2 + res_a**2)))
        grad_attack, grad_defence = _rating_grad(
            fit_w * res_h,
            fit_w * res_a,
            attack,
            defence,
            home_idx,
            away_idx,
            home_advantage,
            n_teams,
        )
        return value, np.concatenate([grad_attack, grad_defence])

    result = minimize(
        _market_sse,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 300, "ftol": 1e-8},
    )
    fitted = np.asarray(result.x, dtype=np.float64)
    attack = fitted[:n_teams]
    defence = fitted[n_teams:]
    return _rescale_attack_defence(attack, defence)


def _market_rates(
    view: PITView, fixtures: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Odds-implied λ aligned with ``fixtures``; NaN where odds are missing."""
    n = fixtures.height
    missing = np.full(n, np.nan, dtype=np.float64)
    odds = view.latest(
        "match_odds",
        by=["season", "team_h_key", "team_a_key", "kickoff_time"],
    ).collect()
    if odds.is_empty():
        return missing.copy(), missing.copy()
    aligned = _align_odds(fixtures, odds)
    lambda_h = missing.copy()
    lambda_a = missing.copy()
    for index, row in enumerate(aligned.iter_rows(named=True)):
        home_odds = row.get("home_odds")
        draw_odds = row.get("draw_odds")
        away_odds = row.get("away_odds")
        if home_odds is None or draw_odds is None or away_odds is None:
            continue
        over = row.get("over_25_odds")
        under = row.get("under_25_odds")
        try:
            lambda_h[index], lambda_a[index] = odds_to_lambda(
                float(home_odds),
                float(draw_odds),
                float(away_odds),
                None if over is None else float(over),
                None if under is None else float(under),
            )
        except ValueError:
            continue
    return lambda_h, lambda_a


def _blend_joint_1x2(
    view: PITView,
    fixtures: pl.DataFrame,
    joint: np.ndarray,
    *,
    strength: float,
    use_closing_proxy: bool,
) -> np.ndarray:
    """Rescale each fixture's H/D/A mass toward de-vigged bookmaker 1X2."""
    # Imported lazily so odds_poisson can reuse Dixon–Coles helpers without cycles.
    from fplt.models.components.score.odds_poisson import (
        join_odds,
        odds_frame,
        warn_odds_fallback,
    )

    odds = odds_frame(view, allow_closing_proxy=use_closing_proxy)
    aligned = join_odds(fixtures, odds)
    dc_h, dc_d, dc_a = outcome_probs_from_joint(joint)
    out = joint.copy()
    fallback = 0
    for index, row in enumerate(aligned.iter_rows(named=True)):
        home_odds = row.get("home_odds")
        draw_odds = row.get("draw_odds")
        away_odds = row.get("away_odds")
        if home_odds is None or draw_odds is None or away_odds is None:
            fallback += 1
            continue
        try:
            market = de_vig(
                np.array([float(home_odds), float(draw_odds), float(away_odds)])
            )
        except ValueError:
            fallback += 1
            continue
        weight = float(strength)
        denom = 1.0 + weight
        target_h = (float(dc_h[index]) + weight * float(market[0])) / denom
        target_d = (float(dc_d[index]) + weight * float(market[1])) / denom
        target_a = (float(dc_a[index]) + weight * float(market[2])) / denom
        out[index] = rescale_joint_to_1x2(joint[index], target_h, target_d, target_a)
    warn_odds_fallback("dixon_coles 1X2 blend", fallback, aligned.height, view.cutoff)
    return out


def _blend_joint_cs(
    view: PITView,
    fixtures: pl.DataFrame,
    joint: np.ndarray,
    *,
    strength: float,
    use_closing_proxy: bool,
) -> np.ndarray:
    """Blend clean-sheet margins toward market λ; restore current 1X2."""
    from fplt.models.components.score.odds_poisson import (
        join_odds,
        odds_frame,
        warn_odds_fallback,
    )

    odds = odds_frame(view, allow_closing_proxy=use_closing_proxy)
    aligned = join_odds(fixtures, odds)
    keep_h, keep_d, keep_a = outcome_probs_from_joint(joint)
    # ScorelineDist / analytics read CS from the truncated grid; match that.
    dc_cs_home = joint[:, :, 0].sum(axis=1)
    dc_cs_away = joint[:, 0, :].sum(axis=1)
    out = joint.copy()
    weight = float(strength)
    denom = 1.0 + weight
    fallback = 0
    for index, row in enumerate(aligned.iter_rows(named=True)):
        home_odds = row.get("home_odds")
        draw_odds = row.get("draw_odds")
        away_odds = row.get("away_odds")
        if home_odds is None or draw_odds is None or away_odds is None:
            fallback += 1
            continue
        over = row.get("over_25_odds")
        under = row.get("under_25_odds")
        try:
            market_h, market_a = odds_to_lambda(
                float(home_odds),
                float(draw_odds),
                float(away_odds),
                None if over is None else float(over),
                None if under is None else float(under),
            )
        except ValueError:
            fallback += 1
            continue
        mkt_cs_home, mkt_cs_away = cs_probs_from_lambda(market_h, market_a)
        target_cs_h = (float(dc_cs_home[index]) + weight * mkt_cs_home) / denom
        target_cs_a = (float(dc_cs_away[index]) + weight * mkt_cs_away) / denom
        adjusted = rescale_joint_cs_margins(out[index], target_cs_h, target_cs_a)
        out[index] = rescale_joint_to_1x2(
            adjusted,
            float(keep_h[index]),
            float(keep_d[index]),
            float(keep_a[index]),
        )
    warn_odds_fallback("dixon_coles CS blend", fallback, aligned.height, view.cutoff)
    return out


def _align_odds(fixtures: pl.DataFrame, odds: pl.DataFrame) -> pl.DataFrame:
    """Left-join odds onto fixtures; prefer ``fixture_id``, else team keys.

    FPL ``fixture_id`` values restart each season, so the id join is always
    scoped by ``season`` when that column is present on both frames.
    """
    indexed = fixtures.with_row_index("_row")
    odds_cols = [
        "home_odds",
        "draw_odds",
        "away_odds",
        "over_25_odds",
        "under_25_odds",
    ]
    empty = indexed.select("_row").with_columns(
        [pl.lit(None).cast(pl.Float64).alias(name) for name in odds_cols]
    )
    via_id = empty
    if "fixture_id" in fixtures.columns:
        id_keys = ["fixture_id"]
        if "season" in fixtures.columns and "season" in odds.columns:
            id_keys = ["season", "fixture_id"]
        with_id = (
            odds.filter(pl.col("fixture_id").is_not_null())
            .sort("available_at")
            .unique(subset=id_keys, keep="last")
        )
        if not with_id.is_empty():
            via_id = (
                indexed.select(["_row", *id_keys])
                .join(
                    with_id.select([*id_keys, *odds_cols]),
                    on=id_keys,
                    how="left",
                    validate="m:1",
                )
                .select(["_row", *odds_cols])
            )
    keys = ["team_h_key", "team_a_key"]
    if "season" in fixtures.columns and "season" in odds.columns:
        keys = ["season", *keys]
    team_odds = odds.sort("available_at").unique(subset=keys, keep="last")
    via_teams = (
        indexed.select(["_row", *keys])
        .join(
            team_odds.select([*keys, *odds_cols]), on=keys, how="left", validate="m:1"
        )
        .select(["_row", *odds_cols])
    )
    merged = (
        empty.select("_row")
        .join(via_id, on="_row", how="left", validate="1:1")
        .join(via_teams, on="_row", how="left", validate="1:1", suffix="_team")
        .sort("_row")
    )
    return merged.select(
        [
            pl.coalesce([pl.col(name), pl.col(f"{name}_team")]).alias(name)
            for name in odds_cols
        ]
    )


register_component("dixon_coles")(MatchScoreModel)
register_component("poisson_score")(MatchScoreModel)
