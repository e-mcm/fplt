"""Metamorphic tests for the scoreline components (fail-loud plan, C2).

Each test transforms the input and checks a relation the output must keep,
without knowing the right answer:

- **Home/away mirror.** With home advantage neutral (``home_advantage: 1``),
  swapping home and away in the training results and in the asked fixture
  must transpose the scoreline PMF exactly. The Dixon-Coles low-score factor
  is symmetric under the swap (``τ(0,1; λh, λa) = τ(1,0; λa, λh)``), so this
  holds for any ρ. With a non-neutral home advantage the swap must be
  consistent with the parameter: ``λ_home(X v Y) = HA · λ_away(Y v X)``.
- **Row order.** Permuting the training fixtures or the asked fixtures does
  not change any fixture's PMF.

Views are built over an in-memory ``TableSource`` so hypothesis can fit many
small leagues quickly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from itertools import permutations

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.data.pit import PITView
from fplt.models.components.score import (
    MatchScoreModel,
    Odds1X2Score,
    OddsPoissonScore,
    TwoScaleMatchScoreModel,
    outcome_probs_from_joint,
)
from fplt.models.components.score.dixon_coles import _joint
from fplt.models.components.score.odds_lambda import rescale_joint_cs_margins
from fplt.models.spec import ModelSpec
from fplt.schemas.staged import POLARS_SCHEMAS
from fplt.types import GWKey

_SEASON = "2024-25"
_DEADLINE = datetime(2024, 11, 1, 17, tzinfo=UTC)
_AS_OF = GWKey(_SEASON, 11)
_TEAMS = (1, 2, 3, 4)
_PAIRS = list(permutations(_TEAMS, 2))
_KICKOFF = _DEADLINE + timedelta(hours=21)
# (home, away, home odds, draw odds, away odds, over 2.5, under 2.5).
_ODDS = [
    (1, 2, 2.1, 3.4, 3.6, 1.9, 1.95),
    (3, 4, 1.4, 4.8, 8.0, None, None),
    (2, 3, 5.0, 4.0, 1.6, 2.2, 1.7),
]

_goals = st.integers(min_value=0, max_value=4)
_results = st.lists(
    st.tuples(_goals, _goals), min_size=len(_PAIRS), max_size=len(_PAIRS)
)
_rho = st.floats(min_value=-0.2, max_value=0.2, allow_nan=False)
# Each example fits Dixon-Coles twice (~0.5 s), so cap examples below the CI
# profile and keep these in the slow tier.
_FIT_EXAMPLES = 8


@dataclass
class _MemorySource:
    """In-memory ``TableSource``: unknown tables are empty and typed."""

    tables: dict[str, pl.DataFrame] = field(default_factory=dict)

    def table(self, name: str) -> pl.LazyFrame:
        if name in self.tables:
            return self.tables[name].lazy()
        return pl.DataFrame(schema=POLARS_SCHEMAS[name]).lazy()

    def deadline(self, gw: GWKey) -> datetime:
        del gw
        return _DEADLINE


def _history(results: list[tuple[int, int]], *, mirror: bool = False) -> pl.DataFrame:
    """Finished ``fixtures`` rows: one match per ordered pair of ``_TEAMS``."""
    rows: list[dict[str, object]] = []
    for index, ((home, away), (home_goals, away_goals)) in enumerate(
        zip(_PAIRS, results, strict=True)
    ):
        if mirror:
            home, away, home_goals, away_goals = away, home, away_goals, home_goals
        kickoff = datetime(2024, 8, 17, 14, tzinfo=UTC) + timedelta(days=5 * index)
        rows.append(
            {
                "season": _SEASON,
                "fixture_id": index + 1,
                "gw": index // 2 + 1,
                "team_h_key": home,
                "team_a_key": away,
                "kickoff_time": kickoff,
                "team_h_score": home_goals,
                "team_a_score": away_goals,
                "finished": True,
                "available_at": kickoff + timedelta(hours=3),
                "source": "fpl_api",
            }
        )
    schema = POLARS_SCHEMAS["fixtures"]
    return pl.DataFrame(rows).cast({name: schema[name] for name in rows[0]})


def _odds(*, mirror: bool = False) -> pl.DataFrame:
    """Deadline-legal prematch odds for the ``_ODDS`` fixtures."""
    rows: list[dict[str, object]] = []
    for home, away, home_odds, draw_odds, away_odds, over, under in _ODDS:
        if mirror:
            home, away, home_odds, away_odds = away, home, away_odds, home_odds
        rows.append(
            {
                "season": _SEASON,
                "fixture_id": None,
                "team_h_key": home,
                "team_a_key": away,
                "kickoff_time": _KICKOFF,
                "home_odds": home_odds,
                "draw_odds": draw_odds,
                "away_odds": away_odds,
                "over_25_odds": over,
                "under_25_odds": under,
                "odds_kind": "prematch_scheduled",
                "available_at": _DEADLINE - timedelta(days=1),
                "source": "football_data",
            }
        )
    return pl.DataFrame(rows, schema=POLARS_SCHEMAS["match_odds"])


def _view(fixtures: pl.DataFrame, odds: pl.DataFrame | None = None) -> PITView:
    tables = {"fixtures": fixtures}
    if odds is not None:
        tables["match_odds"] = odds
    return PITView(as_of=_AS_OF, cutoff=_DEADLINE, _source=_MemorySource(tables))


def _asked(pairs: list[tuple[int, int]], *, mirror: bool = False) -> pl.DataFrame:
    """Fixtures to predict, one row per ``(home, away)`` pair."""
    homes = [away if mirror else home for home, away in pairs]
    aways = [home if mirror else away for home, away in pairs]
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(pairs),
            "fixture_id": [900 + index for index in range(len(pairs))],
            "team_h_key": homes,
            "team_a_key": aways,
            "kickoff_time": [_KICKOFF] * len(pairs),
        }
    )


def _transposed(pmf: np.ndarray) -> np.ndarray:
    return pmf.transpose(0, 2, 1)


def _fitted_pmf(
    model: MatchScoreModel, fixtures: pl.DataFrame, asked: pl.DataFrame
) -> np.ndarray:
    view = _view(fixtures)
    model.fit(view)
    return model.predict(view, asked).pmf


def _rates_from_pmf(pmf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recover ``(λ_home, λ_away)`` per fixture from cells untouched by τ.

    ``P(3, 2) / P(2, 2) = λ_home / 3`` and ``P(2, 3) / P(2, 2) = λ_away / 3``
    for any ρ (the low-score factor only touches the four cells ≤ 1-1) and
    any truncation (renormalising cancels in the ratio).
    """
    return 3.0 * pmf[:, 3, 2] / pmf[:, 2, 2], 3.0 * pmf[:, 2, 3] / pmf[:, 2, 2]


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=_FIT_EXAMPLES)
@given(results=_results, rho=_rho, fit_rho=st.booleans())
def test_dixon_coles_mirror_transposes_the_scoreline_pmf(
    results: list[tuple[int, int]], rho: float, fit_rho: bool
) -> None:
    """Neutral HA: mirrored history + mirrored fixture = transposed PMF, any ρ."""
    spec = ModelSpec(
        name="dc_mirror",
        kind="dixon_coles",
        params={
            "xi": 0.002,
            "home_advantage": 1.0,
            "rho": rho,
            "fit_rho": fit_rho,
            "new_team_prior_strength": 2.0,
        },
    )
    pairs = [(1, 2), (3, 4), (4, 1)]
    original = _fitted_pmf(MatchScoreModel(spec), _history(results), _asked(pairs))
    mirrored_model = MatchScoreModel(spec)
    mirrored = _fitted_pmf(
        mirrored_model, _history(results, mirror=True), _asked(pairs, mirror=True)
    )
    np.testing.assert_allclose(original, _transposed(mirrored), rtol=0, atol=1e-12)
    # Same fitted model, swapped fixture only: still a transpose under HA = 1.
    swapped = mirrored_model.predict(
        _view(_history(results, mirror=True)), _asked(pairs)
    ).pmf
    np.testing.assert_allclose(mirrored, _transposed(swapped), rtol=0, atol=1e-12)


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=_FIT_EXAMPLES)
@given(results=_results, rho=_rho)
def test_twoscale_mirror_transposes_the_scoreline_pmf(
    results: list[tuple[int, int]], rho: float
) -> None:
    """The two-timescale fit keeps the mirror symmetry of single-scale DC."""
    spec = ModelSpec(
        name="dc_twoscale_mirror",
        kind="dixon_coles_twoscale",
        params={
            "home_advantage": 1.0,
            "rho": rho,
            "fit_rho": True,
            "xi_global": 0.001,
            "xi_team": 0.01,
            "long_prior_strength": 3.0,
        },
    )
    pairs = [(2, 1), (3, 4)]
    original = _fitted_pmf(
        TwoScaleMatchScoreModel(spec), _history(results), _asked(pairs)
    )
    mirrored = _fitted_pmf(
        TwoScaleMatchScoreModel(spec),
        _history(results, mirror=True),
        _asked(pairs, mirror=True),
    )
    np.testing.assert_allclose(original, _transposed(mirrored), rtol=0, atol=1e-12)


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=_FIT_EXAMPLES)
@given(
    results=_results,
    rho=_rho,
    home_advantage=st.floats(min_value=0.8, max_value=2.0, allow_nan=False),
)
def test_dixon_coles_swap_is_consistent_with_a_fixed_home_advantage(
    results: list[tuple[int, int]], rho: float, home_advantage: float
) -> None:
    """Swapping X v Y scales each side's rate by the fixed home advantage.

    ``λ_home(X v Y) = HA · λ_away(Y v X)`` and
    ``λ_away(X v Y) · HA = λ_home(Y v X)``.
    """
    spec = ModelSpec(
        name="dc_ha",
        kind="dixon_coles",
        params={"xi": 0.0, "home_advantage": home_advantage, "rho": rho},
    )
    model = MatchScoreModel(spec)
    view = _view(_history(results))
    model.fit(view)
    lam_h, lam_a = _rates_from_pmf(model.predict(view, _asked(_PAIRS)).pmf)
    swap_h, swap_a = _rates_from_pmf(
        model.predict(view, _asked(_PAIRS, mirror=True)).pmf
    )
    np.testing.assert_allclose(lam_h, home_advantage * swap_a, rtol=1e-9)
    np.testing.assert_allclose(lam_a * home_advantage, swap_h, rtol=1e-9)


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=_FIT_EXAMPLES)
@given(results=_results)
def test_dixon_coles_fitted_home_advantage_is_one_constant_ratio(
    results: list[tuple[int, int]],
) -> None:
    """With HA fitted, the swap ratio is the same for every pair of teams."""
    spec = ModelSpec(
        name="dc_fit_ha",
        kind="dixon_coles",
        params={
            "xi": 0.0,
            "home_advantage": 1.3,
            "rho": -0.1,
            "fit_rho": True,
            "fit_home_advantage": True,
        },
    )
    model = MatchScoreModel(spec)
    view = _view(_history(results))
    model.fit(view)
    lam_h, _ = _rates_from_pmf(model.predict(view, _asked(_PAIRS)).pmf)
    _, swap_a = _rates_from_pmf(model.predict(view, _asked(_PAIRS, mirror=True)).pmf)
    ratio = lam_h / swap_a
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)
    # The fitted value stays inside the optimiser's home-advantage bounds.
    assert 0.8 - 1e-9 <= ratio[0] <= 2.0 + 1e-9


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"market_1x2_strength": 1.0}, id="market_1x2"),
        pytest.param({"market_prior_strength": 1.0}, id="market_lambda_prior"),
    ],
)
def test_dixon_coles_market_blends_keep_the_mirror(params: dict[str, float]) -> None:
    """Mirroring the odds with the fixture keeps the transpose (optimiser tol)."""
    results = [(1, 0), (2, 2), (0, 1), (3, 1), (1, 1), (0, 0)] * 2
    spec = ModelSpec(
        name="dc_market",
        kind="dixon_coles",
        params={"xi": 0.0, "home_advantage": 1.0, "rho": -0.1, **params},
    )
    pairs = [(home, away) for home, away, *_ in _ODDS]
    view = _view(_history(results), _odds())
    model = MatchScoreModel(spec)
    model.fit(view)
    original = model.predict(view, _asked(pairs)).pmf
    mirror_view = _view(_history(results, mirror=True), _odds(mirror=True))
    mirror_model = MatchScoreModel(spec)
    mirror_model.fit(mirror_view)
    mirrored = mirror_model.predict(mirror_view, _asked(pairs, mirror=True)).pmf
    # ``odds_to_lambda`` starts L-BFGS-B from a home-tilted point, so the
    # market λ agree to ~1e-5, not bit for bit.
    np.testing.assert_allclose(original, _transposed(mirrored), rtol=0, atol=1e-4)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "C2 finding: rescale_joint_cs_margins is one pass of proportional "
        "fitting, so with rho != 0 it misses the home clean-sheet target and "
        "the market_cs_strength blend (production dc_layered_v4 score "
        "component) depends on which side is called home"
    ),
)
def test_dixon_coles_market_cs_blend_keeps_the_mirror() -> None:
    """Production CS-only market borrow: mirrored odds + fixture → transpose."""
    results = [(1, 0), (2, 2), (0, 1), (3, 1), (1, 1), (0, 0)] * 2
    spec = ModelSpec(
        name="dc_market_cs",
        kind="dixon_coles",
        params={
            "xi": 0.0,
            "home_advantage": 1.0,
            "rho": -0.1,
            "market_cs_strength": 0.5,
        },
    )
    pairs = [(home, away) for home, away, *_ in _ODDS]
    view = _view(_history(results), _odds())
    model = MatchScoreModel(spec)
    model.fit(view)
    original = model.predict(view, _asked(pairs)).pmf
    mirror_view = _view(_history(results, mirror=True), _odds(mirror=True))
    mirror_model = MatchScoreModel(spec)
    mirror_model.fit(mirror_view)
    mirrored = mirror_model.predict(mirror_view, _asked(pairs, mirror=True)).pmf
    np.testing.assert_allclose(original, _transposed(mirrored), rtol=0, atol=1e-4)


_lam = st.floats(min_value=0.3, max_value=3.0, allow_nan=False)
_cs = st.floats(min_value=0.05, max_value=0.6, allow_nan=False)


@given(lam_h=_lam, lam_a=_lam, cs_home=_cs, cs_away=_cs)
def test_cs_margin_rescale_is_orientation_free_on_product_joints(
    lam_h: float, lam_a: float, cs_home: float, cs_away: float
) -> None:
    """ρ = 0 (independent goals): both CS targets are hit and the swap commutes."""
    joint = _joint(np.array([lam_h]), np.array([lam_a]), 0.0)[0]
    joint = joint / joint.sum()
    out = rescale_joint_cs_margins(joint, cs_home, cs_away)
    swapped = rescale_joint_cs_margins(joint.T, cs_away, cs_home).T
    np.testing.assert_allclose(out, swapped, rtol=0, atol=1e-12)
    assert out[:, 0].sum() == pytest.approx(cs_home, abs=1e-12)
    assert out[0, :].sum() == pytest.approx(cs_away, abs=1e-12)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "C2 finding: one proportional-fitting pass; the away-CS step moves the "
        "home-CS margin whenever the joint is not a product (rho != 0)"
    ),
)
@given(
    lam_h=_lam,
    lam_a=_lam,
    rho=st.floats(min_value=-0.2, max_value=-0.05, allow_nan=False),
    cs_home=_cs,
    cs_away=_cs,
)
def test_cs_margin_rescale_hits_both_targets_with_rho(
    lam_h: float, lam_a: float, rho: float, cs_home: float, cs_away: float
) -> None:
    """The docstring contract: both clean-sheet margins match their targets."""
    joint = _joint(np.array([lam_h]), np.array([lam_a]), rho)[0]
    joint = joint / joint.sum()
    out = rescale_joint_cs_margins(joint, cs_home, cs_away)
    assert out[:, 0].sum() == pytest.approx(cs_home, abs=1e-9)
    assert out[0, :].sum() == pytest.approx(cs_away, abs=1e-9)


def test_odds_poisson_mirror_transposes_the_scoreline_pmf() -> None:
    """Swapping teams and their prices transposes the market Poisson joint."""
    model = OddsPoissonScore(ModelSpec(name="odds", kind="odds_poisson", params={}))
    pairs = [(home, away) for home, away, *_ in _ODDS]
    view = _view(_history([(0, 0)] * len(_PAIRS)), _odds())
    model.fit(view)
    original = model.predict(view, _asked(pairs)).pmf
    mirror_view = _view(_history([(0, 0)] * len(_PAIRS)), _odds(mirror=True))
    mirrored = model.predict(mirror_view, _asked(pairs, mirror=True)).pmf
    np.testing.assert_allclose(original, _transposed(mirrored), rtol=0, atol=1e-4)


def test_odds_1x2_mirror_swaps_home_and_away_win_probabilities() -> None:
    """The de-vigged 1X2 mirrors exactly; the within-outcome shape is home-biased.

    ``Odds1X2Score`` places the market 1X2 on a fixed independent-Poisson
    shape (λ 1.35 v 1.1), so only the outcome margins, not the full PMF, are
    expected to mirror.
    """
    model = Odds1X2Score(ModelSpec(name="odds_1x2", kind="odds_1x2", params={}))
    pairs = [(home, away) for home, away, *_ in _ODDS]
    view = _view(_history([(0, 0)] * len(_PAIRS)), _odds())
    model.fit(view)
    home, draw, away = outcome_probs_from_joint(model.predict(view, _asked(pairs)).pmf)
    mirror_view = _view(_history([(0, 0)] * len(_PAIRS)), _odds(mirror=True))
    m_home, m_draw, m_away = outcome_probs_from_joint(
        model.predict(mirror_view, _asked(pairs, mirror=True)).pmf
    )
    np.testing.assert_allclose(home, m_away, rtol=0, atol=1e-12)
    np.testing.assert_allclose(draw, m_draw, rtol=0, atol=1e-12)
    np.testing.assert_allclose(away, m_home, rtol=0, atol=1e-12)


@pytest.mark.slow
@pytest.mark.timeout(120)
@settings(max_examples=_FIT_EXAMPLES)
@given(results=_results, seed=st.integers(min_value=0, max_value=2**32 - 1))
def test_dixon_coles_ignores_training_row_order(
    results: list[tuple[int, int]], seed: int
) -> None:
    """A seeded shuffle of the visible fixtures leaves every PMF unchanged."""
    spec = ModelSpec(
        name="dc_order",
        kind="dixon_coles",
        params={
            "xi": 0.002,
            "home_advantage": 1.3,
            "rho": -0.1,
            "fit_rho": True,
            "fit_home_advantage": True,
        },
    )
    history = _history(results)
    shuffled = history[np.random.default_rng(seed).permutation(history.height)]
    original = _fitted_pmf(MatchScoreModel(spec), history, _asked(_PAIRS))
    reordered = _fitted_pmf(MatchScoreModel(spec), shuffled, _asked(_PAIRS))
    # Summation order changes the last bits, so L-BFGS-B can stop a hair apart.
    np.testing.assert_allclose(original, reordered, rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    ("kind", "params"),
    [
        pytest.param(
            "dixon_coles",
            {"xi": 0.0, "home_advantage": 1.3, "rho": -0.1, "market_cs_strength": 0.5},
            id="dixon_coles_cs",
        ),
        pytest.param("odds_poisson", {}, id="odds_poisson"),
        pytest.param("odds_1x2", {}, id="odds_1x2"),
    ],
)
def test_score_components_ignore_asked_fixture_order(
    kind: str, params: dict[str, float]
) -> None:
    """Reversing the asked fixtures reverses the PMF rows and nothing else."""
    classes = {
        "dixon_coles": MatchScoreModel,
        "odds_poisson": OddsPoissonScore,
        "odds_1x2": Odds1X2Score,
    }
    model = classes[kind](ModelSpec(name=kind, kind=kind, params=params))
    view = _view(_history([(1, 0), (2, 1), (0, 0)] * 4), _odds())
    model.fit(view)
    asked = _asked([(home, away) for home, away, *_ in _ODDS] + [(4, 2)])
    forward = model.predict(view, asked)
    backward = model.predict(view, asked.reverse())
    assert backward.fixture_ids.tolist() == forward.fixture_ids.tolist()[::-1]
    np.testing.assert_allclose(backward.pmf, forward.pmf[::-1], rtol=0, atol=1e-12)
