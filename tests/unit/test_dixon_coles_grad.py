"""Analytic Dixon-Coles gradient (#590): gradient checks and fit equivalence.

The fits now pass ``jac=True`` to L-BFGS-B. These tests prove (a) the
analytic gradient equals central finite differences of the value, including
every τ cell and the λ / τ clips, and (b) fits with the analytic gradient land
on the same ratings, HA and ρ as the old finite-difference fits.
"""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import numpy as np
import polars as pl
import pytest
from scipy.optimize import minimize as scipy_minimize
from scipy.stats import poisson

import fplt.models.components.score  # noqa: F401 — registers the components
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.components.score import dixon_coles, dixon_coles_twoscale
from fplt.models.components.score.dixon_coles import (
    _HOME_BOUNDS,
    _RHO_BOUNDS,
    MatchScoreModel,
    _dc_correction,
    _fit_history_market_ratings,
    _nll_and_grad,
)
from fplt.models.components.score.dixon_coles_twoscale import TwoScaleMatchScoreModel
from fplt.models.spec import ModelSpec
from fplt.types import GWKey

# Analytic and FD fits both stop on L-BFGS-B's ftol (1e-8 relative), at
# slightly different iterates. Ratings are only identified up to
# attack·c / defence/c, so params are compared after the production
# attack-mean rescale. Established teams agree to <1e-3; a team with three
# matches (flat likelihood) to ~4e-3, and the objective to <1e-4 (ftol scale).
# Sweeps move ratings O(0.1), so 5e-3 is far below anything that matters.
_FIT_ATOL = 5e-3
_FUN_ATOL = 1e-4
_START = datetime(2023, 8, 1, tzinfo=UTC)


def _neg_log_likelihood(params: np.ndarray, *args: Any) -> float:
    """Value only, as the pre-#590 fits minimised it (scipy then FD-ed it)."""
    return _nll_and_grad(params, *args)[0]


def _fd_grad(f: Callable[[np.ndarray], float], x: np.ndarray) -> np.ndarray:
    step = 1e-6
    out = np.empty_like(x)
    for i in range(len(x)):
        up, down = x.copy(), x.copy()
        up[i] += step
        down[i] -= step
        out[i] = (f(up) - f(down)) / (2 * step)
    return out


def _problem(
    seed: int, n_teams: int = 6, n_matches: int = 120
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    home = rng.integers(0, n_teams, n_matches)
    away = (home + rng.integers(1, n_teams, n_matches)) % n_teams
    attack = rng.uniform(0.6, 1.6, n_teams)
    defence = rng.uniform(0.6, 1.4, n_teams)
    hg = rng.poisson(attack[home] * defence[away] * 1.3).astype(np.float64)
    ag = rng.poisson(attack[away] * defence[home]).astype(np.float64)
    # Pin every τ cell (0-0, 0-1, 1-0, 1-1) plus an ordinary score.
    hg[:5] = [0, 0, 1, 1, 3]
    ag[:5] = [0, 1, 0, 1, 2]
    weights = np.exp(-0.0065 * rng.uniform(0, 400, n_matches))
    return hg, ag, home, away, weights


@pytest.mark.parametrize(
    ("fit_home", "fit_rho"),
    [(True, True), (True, False), (False, True), (False, False)],
)
@pytest.mark.parametrize("with_prior", [False, True])
def test_gradient_matches_finite_differences(
    fit_home: bool, fit_rho: bool, with_prior: bool
) -> None:
    n = 6
    hg, ag, home, away, weights = _problem(1, n)
    rng = np.random.default_rng(2)
    a0, d0 = rng.uniform(0.7, 1.3, n), rng.uniform(0.7, 1.3, n)
    x = rng.uniform(0.5, 1.8, 2 * n)
    if fit_home:
        x = np.append(x, 1.25)
    if fit_rho:
        x = np.append(x, -0.12)
    args = (hg, ag, home, away, weights, n, 1.3, -0.08, fit_home, fit_rho)
    args += (a0, d0, 2.5) if with_prior else (None, None, 0.0)
    _, grad = _nll_and_grad(x, *args)
    assert grad.shape == x.shape
    expected = _fd_grad(lambda p: _neg_log_likelihood(p, *args), x)
    np.testing.assert_allclose(grad, expected, rtol=1e-5, atol=1e-6)


def test_value_matches_an_independent_per_match_likelihood() -> None:
    n = 5
    hg, ag, home, away, weights = _problem(6, n, 60)
    x = np.r_[np.linspace(0.6, 1.5, 2 * n), 1.2, -0.15]
    attack, defence, ha, rho = x[:n], x[n : 2 * n], x[-2], x[-1]
    lh = attack[home] * defence[away] * ha
    la = attack[away] * defence[home]
    tau = np.array(
        [
            _dc_correction(int(h), int(a), float(p), float(q), rho)
            for h, a, p, q in zip(hg, ag, lh, la, strict=True)
        ]
    )
    expected = -np.sum(
        weights * (poisson.logpmf(hg, lh) + poisson.logpmf(ag, la) + np.log(tau))
    )
    args = (hg, ag, home, away, weights, n, 1.0, 0.0, True, True, None, None, 0.0)
    assert _neg_log_likelihood(x, *args) == pytest.approx(expected, rel=1e-12)


def test_prior_adds_its_own_gradient() -> None:
    n = 4
    hg, ag, home, away, weights = _problem(3, n, 40)
    x = np.linspace(0.6, 1.4, 2 * n)
    a0, d0 = np.ones(n), np.full(n, 0.9)
    base = (hg, ag, home, away, weights, n, 1.2, -0.1, False, False)
    _, plain = _nll_and_grad(x, *base, None, None, 0.0)
    _, prior = _nll_and_grad(x, *base, a0, d0, 3.0)
    np.testing.assert_allclose(prior - plain, 3.0 * (x - np.r_[a0, d0]))


def test_clipped_lambda_contributes_no_gradient() -> None:
    # Ratings far below the box push λ under the 1e-6 clip for team 0's matches.
    hg = np.array([2.0, 0.0, 1.0])
    ag = np.array([1.0, 3.0, 1.0])
    home = np.array([0, 1, 1])
    away = np.array([1, 0, 2])
    weights = np.ones(3)
    x = np.array([1e-4, 1.1, 0.9, 1.0, 1e-4, 1.2])
    args = (hg, ag, home, away, weights, 3, 1.0, 0.0, False, False, None, None, 0.0)
    _, grad = _nll_and_grad(x, *args)
    expected = _fd_grad(lambda p: _neg_log_likelihood(p, *args), x)
    # λ near 1e-4 is tiny but unclipped here; the gradient still matches FD.
    np.testing.assert_allclose(grad, expected, rtol=1e-4, atol=1e-3)
    # Fully clipped match: both λ below 1e-6 → value is flat in those ratings.
    tiny = np.array([1e-4, 1e-4, 1e-4, 1e-4])
    one = (
        np.array([1.0]),
        np.array([2.0]),
        np.array([0]),
        np.array([1]),
        np.ones(1),
        2,
        1.0,
        0.0,
        False,
        False,
        None,
        None,
        0.0,
    )
    _, flat = _nll_and_grad(tiny, *one)
    np.testing.assert_array_equal(flat, np.zeros(4))


def test_clipped_tau_contributes_no_gradient() -> None:
    # 0-0 with λ_h·λ_a·ρ > 1 drives τ below the clip; τ's terms must vanish.
    hg, ag = np.array([0.0, 2.0]), np.array([0.0, 1.0])
    home, away = np.array([0, 1]), np.array([1, 0])
    x = np.array([2.0, 1.5, 1.5, 1.2, 0.45])
    args = (hg, ag, home, away, np.ones(2), 2, 1.0, 0.0, False, True, None, None, 0.0)
    _, grad = _nll_and_grad(x, *args)
    assert grad[-1] == 0.0
    expected = _fd_grad(lambda p: _neg_log_likelihood(p, *args), x)
    np.testing.assert_allclose(grad, expected, rtol=1e-6, atol=1e-6)


def _identified(x: np.ndarray, n: int) -> np.ndarray:
    """Rescale attack to mean 1 (as ``fit`` does) so fits are comparable."""
    scale = x[:n].mean()
    return np.r_[x[:n] / scale, x[n : 2 * n] * scale, x[2 * n :]]


def _fit_both(
    args: tuple[Any, ...], start: np.ndarray, bounds: list[tuple[float, float]]
) -> tuple[Any, Any]:
    opts = {"maxiter": 300, "ftol": 1e-8}
    fd = scipy_minimize(
        _neg_log_likelihood,
        start,
        args=args,
        method="L-BFGS-B",
        bounds=bounds,
        options=opts,
    )
    an = scipy_minimize(
        _nll_and_grad,
        start,
        args=args,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options=opts,
    )
    return fd, an


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_analytic_fit_matches_finite_difference_fit(seed: int) -> None:
    n = 12
    hg, ag, home, away, weights = _problem(seed, n, 400)
    # Team n-1 is "promoted / sparse": only its first three matches survive.
    mine = np.flatnonzero((home == n - 1) | (away == n - 1))
    keep = np.ones(len(hg), dtype=bool)
    keep[mine[3:]] = False
    hg, ag, home, away, weights = (a[keep] for a in (hg, ag, home, away, weights))
    args = (hg, ag, home, away, weights, n, 1.3, -0.1, True, True, None, None, 0.0)
    start = np.r_[np.ones(2 * n), 1.3, -0.1]
    bounds = [(0.2, 3.0)] * (2 * n) + [_HOME_BOUNDS, _RHO_BOUNDS]
    fd, an = _fit_both(args, start, bounds)
    np.testing.assert_allclose(
        _identified(an.x, n), _identified(fd.x, n), atol=_FIT_ATOL
    )
    assert an.fun == pytest.approx(fd.fun, abs=_FUN_ATOL)
    assert an.nfev < fd.nfev / 5


def test_analytic_fit_matches_with_active_bounds() -> None:
    n = 4
    hg, ag, home, away, weights = _problem(5, n, 160)
    hg[home == 0] += 8  # team 0 scores and concedes heavily
    ag[away == 0] += 8
    hg[away == 1] = 0  # team 1 never concedes
    ag[home == 1] = 0
    hg[:5] = [0, 0, 1, 1, 3]
    ag[:5] = [0, 1, 0, 1, 2]
    args = (hg, ag, home, away, weights, n, 1.3, -0.1, True, True, None, None, 0.0)
    start = np.r_[np.ones(2 * n), 1.3, -0.1]
    bounds = [(0.2, 3.0)] * (2 * n) + [_HOME_BOUNDS, _RHO_BOUNDS]
    fd, an = _fit_both(args, start, bounds)
    # Both box edges bind: team 0's defence at 3.0, team 1's at 0.2.
    assert an.x[n] == pytest.approx(3.0)
    assert an.x[n + 1] == pytest.approx(0.2)
    np.testing.assert_allclose(an.x, fd.x, atol=_FIT_ATOL)
    assert an.fun == pytest.approx(fd.fun, abs=_FUN_ATOL)


# --- Model-level equivalence through the real fit paths --------------------


def _fd_minimize(
    fun: Callable[..., tuple[float, np.ndarray]],
    x0: np.ndarray,
    args: tuple[Any, ...] = (),
    jac: object = None,
    **kwargs: Any,
) -> Any:
    """Old behaviour: drop the analytic jac so scipy finite-differences."""
    assert jac is True
    return scipy_minimize(lambda x, *a: fun(x, *a)[0], x0, args=args, **kwargs)


def _league(store: DataStore) -> DataStore:
    """Two seasons, 8 clubs; club 9 is promoted in place of club 8 (sparse)."""
    rng = np.random.default_rng(11)
    strength = {k: rng.uniform(0.7, 1.4) for k in range(1, 10)}
    rows: list[tuple[str, int, int, int, int, datetime, int | None, int | None]] = []
    fid = 0
    for season, clubs, n_gw, offset in (
        ("2023-24", list(range(1, 9)), 14, 0),
        ("2024-25", [*range(1, 8), 9], 5, 400),
    ):
        for gw in range(1, n_gw + 1):
            order = rng.permutation(clubs)
            for i in range(0, len(order), 2):
                fid += 1
                h, a = int(order[i]), int(order[i + 1])
                kick = _START + timedelta(days=offset + 7 * gw, hours=i)
                done = not (season == "2024-25" and gw == n_gw)
                sh = int(rng.poisson(strength[h] * 1.3 / strength[a])) if done else None
                sa = int(rng.poisson(strength[a] / strength[h])) if done else None
                rows.append((season, gw, fid, h, a, kick, sh, sa))
    keys = sorted({(r[0], r[1]) for r in rows})
    deadline = {
        k: min(r[5] for r in rows if r[:2] == k) - timedelta(hours=21) for k in keys
    }
    done_gw = {k: all(r[6] is not None for r in rows if r[:2] == k) for k in keys}
    utc = pl.Datetime("us", "UTC")
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [k[0] for k in keys],
                "gw": [k[1] for k in keys],
                "deadline_time": [deadline[k] for k in keys],
                "finished": [done_gw[k] for k in keys],
                "data_checked": [done_gw[k] for k in keys],
                "available_at": [_START - timedelta(days=30)] * len(keys),
                "source": ["fpl_api"] * len(keys),
            }
        ).with_columns(pl.col("deadline_time", "available_at").cast(utc)),
    )
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [r[0] for r in rows],
                "fixture_id": [r[2] for r in rows],
                "gw": [r[1] for r in rows],
                "team_h_key": [r[3] for r in rows],
                "team_a_key": [r[4] for r in rows],
                "kickoff_time": [r[5] for r in rows],
                "team_h_score": [r[6] for r in rows],
                "team_a_score": [r[7] for r in rows],
                "finished": [r[6] is not None for r in rows],
                "available_at": [
                    r[5] + timedelta(hours=3)
                    if r[6] is not None
                    else deadline[r[:2]] - timedelta(days=1)
                    for r in rows
                ],
                "source": ["fpl_api"] * len(rows),
            }
        ).with_columns(pl.col("kickoff_time", "available_at").cast(utc)),
    )
    return store


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    return _league(DataStore(tmp_path_factory.mktemp("dc_grad")))


_BASE: dict[str, Any] = {
    "xi": 0.0065,
    "home_advantage": 1.3,
    "rho": -0.1,
    "fit_rho": True,
    "fit_home_advantage": True,
    "new_team_prior_strength": 3.0,
    "promoted_prior_strength": 8.0,
}


def _state(model: MatchScoreModel) -> np.ndarray:
    teams = model._teams
    return np.array(
        [model._attack[t] for t in teams]
        + [model._defence[t] for t in teams]
        + [model._home, model._rho]
    )


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        ("dixon_coles", {}),
        ("dixon_coles", {"fit_rho": False, "fit_home_advantage": False}),
        (
            "dixon_coles_twoscale",
            {
                "xi": 0.0,
                "xi_global": 0.002,
                "xi_team": 0.02,
                "long_prior_strength": 4.0,
            },
        ),
    ],
)
def test_model_fit_matches_finite_difference_fit(
    league: DataStore,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    params: dict[str, Any],
) -> None:
    cls = TwoScaleMatchScoreModel if kind == "dixon_coles_twoscale" else MatchScoreModel
    spec = ModelSpec(name="t", kind=kind, params={**_BASE, **params})
    view = PITData(league).view(GWKey("2024-25", 5))
    analytic = cls(spec)
    analytic.fit(view)
    monkeypatch.setattr(dixon_coles, "minimize", _fd_minimize)
    monkeypatch.setattr(dixon_coles_twoscale, "minimize", _fd_minimize)
    finite = cls(spec)
    finite.fit(view)
    assert analytic._teams == finite._teams
    assert 9 in analytic._teams  # the promoted, sparse club is identified
    np.testing.assert_allclose(_state(analytic), _state(finite), atol=_FIT_ATOL)


def test_history_market_fit_gradient_and_equivalence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    n = 6
    _, _, home, away, weights = _problem(4, n, 90)
    rng = np.random.default_rng(9)
    market_h = rng.uniform(0.6, 2.4, len(home))
    market_a = rng.uniform(0.5, 1.9, len(home))
    market_h[:7] = np.nan  # rows without a usable close drop out
    monkeypatch.setattr(dixon_coles, "_market_rates", lambda *_: (market_h, market_a))
    captured: list[Callable[[np.ndarray], tuple[float, np.ndarray]]] = []

    def _capture(fun: Any, x0: np.ndarray, **kwargs: Any) -> Any:
        captured.append(fun)
        return scipy_minimize(fun, x0, **kwargs)

    view = cast(PITView, object())
    played = pl.DataFrame()
    monkeypatch.setattr(dixon_coles, "minimize", _capture)
    analytic = _fit_history_market_ratings(view, played, home, away, weights, n, 1.2)
    sse = captured[0]
    x = rng.uniform(0.5, 1.8, 2 * n)
    value, grad = sse(x)
    assert np.isfinite(value)
    np.testing.assert_allclose(
        grad, _fd_grad(lambda p: sse(p)[0], x), rtol=1e-5, atol=1e-6
    )
    monkeypatch.setattr(dixon_coles, "minimize", _fd_minimize)
    finite = _fit_history_market_ratings(view, played, home, away, weights, n, 1.2)
    for left, right in zip(analytic, finite, strict=True):
        assert left is not None
        assert right is not None
        np.testing.assert_allclose(left, right, atol=_FIT_ATOL)
