"""Scoreline grids stay probability distributions after truncation."""

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from fplt.models.distributions import (
    MAX_GOALS,
    MINUTE_BINS,
    MinutesDist,
    ScorelineDist,
    _inverse_cdf_index,
)

_GOALS = MAX_GOALS + 1


def _ids(count: int) -> np.ndarray:
    return np.arange(count, dtype=np.int64)


def _dist(pmf: np.ndarray) -> ScorelineDist:
    return ScorelineDist(_ids(pmf.shape[0]), pmf)


def test_clean_sheet_and_marginal_match_a_known_grid() -> None:
    pmf = np.zeros((2, _GOALS, _GOALS))
    pmf[0, 1, 0] = 1.0
    pmf[1, 0, 2] = 1.0
    dist = _dist(pmf)
    np.testing.assert_allclose(dist.p_clean_sheet("home"), [1.0, 0.0])
    np.testing.assert_allclose(dist.p_clean_sheet("away"), [0.0, 1.0])
    assert dist.marginal("home")[0, 1] == pytest.approx(1.0)
    assert dist.marginal("away")[1, 2] == pytest.approx(1.0)


def test_tiny_tail_is_renormalised_onto_the_kept_grid() -> None:
    wide = np.zeros((1, _GOALS + 4, _GOALS + 4))
    wide[0, 0, 0] = 1.0 - 1e-8
    wide[0, -1, -1] = 1e-8
    dist = _dist(wide)
    assert dist.pmf.shape == (1, _GOALS, _GOALS)
    np.testing.assert_allclose(dist.pmf.sum(), 1.0)
    assert dist.pmf[0, 0, 0] == pytest.approx(1.0)


def test_the_rating_bound_keeps_its_tail() -> None:
    from scipy.stats import poisson

    # 3 * 3 * 1.3, the largest rate the Dixon-Coles bounds can emit.
    goals = np.arange(MAX_GOALS + 8)
    home = poisson.pmf(goals, 11.7)
    away = poisson.pmf(goals, 11.7)
    joint = home[:, None] * away[None, :]
    dist = ScorelineDist(np.array([1]), joint[None, :, :])
    assert dist.pmf.shape == (1, MAX_GOALS + 1, MAX_GOALS + 1)
    np.testing.assert_allclose(dist.pmf.sum(), 1.0)


def test_a_heavy_tail_is_refused() -> None:
    wide = np.zeros((1, _GOALS + 2, _GOALS + 2))
    wide[0, 0, 0] = 1.0 - 1e-4
    wide[0, -1, -1] = 1e-4
    with pytest.raises(ValueError, match="truncation"):
        _dist(wide)


def test_invalid_grids_are_refused() -> None:
    with pytest.raises(ValueError, match="shape"):
        _dist(np.ones((1, 11, 12)))
    with pytest.raises(ValueError, match="cover"):
        _dist(np.ones((1, 5, 5)))
    with pytest.raises(ValueError, match="non-negative"):
        _dist(np.full((1, _GOALS, _GOALS), -0.1))
    with pytest.raises(ValueError, match="positive"):
        _dist(np.zeros((1, _GOALS, _GOALS)))
    with pytest.raises(ValueError, match="lengths"):
        ScorelineDist(np.array([1, 2]), np.ones((1, _GOALS, _GOALS)))
    with pytest.raises(ValueError, match="side"):
        _dist(np.ones((1, _GOALS, _GOALS))).p_clean_sheet("both")  # type: ignore[arg-type]


def test_sample_follows_a_point_mass_and_a_seed() -> None:
    pmf = np.zeros((2, _GOALS, _GOALS))
    pmf[0, 2, 3] = 1.0
    pmf[1, 0, 0] = 1.0
    dist = _dist(pmf)
    drawn = dist.sample(np.random.default_rng(7), 4)
    assert drawn.shape == (2, 4, 2)
    assert np.all(drawn[0] == np.array([2, 3]))
    assert np.all(drawn[1] == np.array([0, 0]))
    again = dist.sample(np.random.default_rng(7), 4)
    np.testing.assert_array_equal(drawn, again)
    assert dist.sample(np.random.default_rng(1), 0).shape == (2, 0, 2)
    with pytest.raises(ValueError, match="non-negative"):
        dist.sample(np.random.default_rng(1), -1)


@given(
    weights=arrays(
        np.float64,
        (2, _GOALS, _GOALS),
        elements=st.floats(0, 3, allow_nan=False, allow_infinity=False),
    )
)
def test_renormalised_grid_is_a_distribution(weights: np.ndarray) -> None:
    if np.any(weights.sum(axis=(1, 2)) <= 0):
        return
    dist = _dist(weights)
    totals = dist.pmf.sum(axis=(1, 2))
    np.testing.assert_allclose(totals, np.ones(2))
    for side in ("home", "away"):
        clean = dist.p_clean_sheet(side)
        assert np.all((clean >= -1e-12) & (clean <= 1 + 1e-12))
        marginal = dist.marginal(side)
        np.testing.assert_allclose(marginal.sum(axis=1), np.ones(2))


def _minutes(pmf: np.ndarray) -> MinutesDist:
    keys = pl.DataFrame(
        {
            "player_key": list(range(pmf.shape[0])),
            "fixture_id": [1] * pmf.shape[0],
        }
    )
    return MinutesDist(keys, MINUTE_BINS, pmf)


def test_expected_goals_from_marginals() -> None:
    pmf = np.zeros((2, _GOALS, _GOALS))
    pmf[0, 2, 1] = 1.0  # home 2, away 1
    pmf[1, 0, 3] = 1.0  # home 0, away 3
    frame = _dist(pmf).expected_goals()
    assert frame.height == 2
    home0 = float(frame.filter(pl.col("fixture_id") == 0)["home_eg"][0])
    away0 = float(frame.filter(pl.col("fixture_id") == 0)["away_eg"][0])
    home1 = float(frame.filter(pl.col("fixture_id") == 1)["home_eg"][0])
    away1 = float(frame.filter(pl.col("fixture_id") == 1)["away_eg"][0])
    assert home0 == pytest.approx(2.0)
    assert away0 == pytest.approx(1.0)
    assert home1 == pytest.approx(0.0)
    assert away1 == pytest.approx(3.0)


def test_expected_minutes_from_pmf() -> None:
    pmf = np.zeros((2, len(MINUTE_BINS)))
    pmf[0, list(MINUTE_BINS).index(90)] = 1.0
    pmf[1, list(MINUTE_BINS).index(60)] = 0.5
    pmf[1, list(MINUTE_BINS).index(30)] = 0.5
    frame = _minutes(pmf).expected_minutes()
    assert float(frame.filter(pl.col("player_key") == 0)["xmins"][0]) == pytest.approx(
        90.0
    )
    assert float(frame.filter(pl.col("player_key") == 1)["xmins"][0]) == pytest.approx(
        45.0
    )


def test_minutes_sample_stays_on_the_bins_and_is_independent() -> None:
    pmf = np.zeros((2, len(MINUTE_BINS)))
    pmf[0, 0] = 1.0
    pmf[1, -1] = 1.0
    dist = _minutes(pmf)
    drawn = dist.sample(np.random.default_rng(3), 5)
    assert drawn.shape == (2, 5)
    assert np.all(drawn[0] == 0)
    assert np.all(drawn[1] == 90)
    assert dist.sample(np.random.default_rng(1), 0).shape == (2, 0)
    empty = _minutes(np.zeros((0, len(MINUTE_BINS))))
    assert empty.sample(np.random.default_rng(1), 4).shape == (0, 4)


def test_invalid_minutes_are_refused() -> None:
    pmf = np.ones((1, len(MINUTE_BINS)))
    with pytest.raises(ValueError, match="player_key"):
        MinutesDist(pl.DataFrame({"fixture_id": [1]}), MINUTE_BINS, pmf)
    with pytest.raises(ValueError, match="shape"):
        _minutes(np.ones((1, 3)))
    bad = pmf.copy()
    bad[0, 0] = -1
    with pytest.raises(ValueError, match="non-negative"):
        _minutes(bad)
    with pytest.raises(ValueError, match="positive"):
        _minutes(np.zeros((1, len(MINUTE_BINS))))
    with pytest.raises(ValueError, match="lengths"):
        MinutesDist(
            pl.DataFrame({"player_key": [1, 2], "fixture_id": [1, 1]}),
            MINUTE_BINS,
            pmf,
        )
    with pytest.raises(ValueError, match="non-negative"):
        _minutes(pmf).sample(np.random.default_rng(1), -1)


@given(
    weights=arrays(
        np.float64,
        (2, len(MINUTE_BINS)),
        elements=st.floats(0.1, 3, allow_nan=False, allow_infinity=False),
    )
)
def test_minutes_rows_sum_to_one_and_samples_are_bins(weights: np.ndarray) -> None:
    dist = _minutes(weights)
    np.testing.assert_allclose(dist.pmf.sum(axis=1), np.ones(2))
    drawn = dist.sample(np.random.default_rng(0), 6)
    assert set(np.unique(drawn)).issubset(set(MINUTE_BINS.tolist()))


def test_inverse_cdf_index_at_cdf_knots() -> None:
    """``u`` landing on a CDF knot uses searchsorted right (same as sum<=u)."""
    cdf = np.array([[0.25, 0.5, 0.75, 1.0]], dtype=np.float64)
    uniforms = np.array([[0.0, 0.25, 0.5, 0.75, 0.999999, 1.0]], dtype=np.float64)
    np.testing.assert_array_equal(
        _inverse_cdf_index(cdf, uniforms),
        np.array([[0, 1, 2, 3, 3, 3]], dtype=np.int64),
    )


def test_scoreline_sample_is_deterministic_for_seed() -> None:
    rng_pmf = np.random.default_rng(11)
    raw = rng_pmf.random((2, _GOALS, _GOALS))
    raw /= raw.sum(axis=(1, 2), keepdims=True)
    dist = ScorelineDist(np.array([1, 2]), raw)
    a = dist.sample(np.random.default_rng(13), 50)
    b = dist.sample(np.random.default_rng(13), 50)
    np.testing.assert_array_equal(a, b)


def test_clean_sheet_round_off_is_clamped_to_one() -> None:
    """Regression: renormalised grid summed to 1.0000000000000002 (ops tick)."""
    pmf = np.zeros((1, _GOALS, _GOALS))
    pmf[0, :4, 0] = [0.13, 0.4, 0.2, 0.26]
    assert float(_dist(pmf).pmf[0, :, 0].sum()) > 1.0  # the raw sum overflows
    assert _dist(pmf).p_clean_sheet("home").tolist() == [1.0]


def test_start_weights_round_off_is_clamped_to_one() -> None:
    """Regression: P(≥60) on a renormalised row summed to 1 + 1 ULP."""
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [10]})
    pmf = np.array([[0.0, 0.0, 0.0, 0.0, 0.62, 0.78, 0.61]])
    dist = MinutesDist(keys, MINUTE_BINS, pmf)
    assert float(dist.pmf[0, 4:].sum()) > 1.0  # the raw sum overflows
    assert dist.start_weights().tolist() == [1.0]


@given(
    arrays(
        np.float64,
        (3, len(MINUTE_BINS)),
        elements=st.sampled_from([0.0, 0.01, 0.13, 0.33, 0.61, 0.73, 0.94, 1.0]),
    ).filter(lambda grid: bool(np.all(grid.sum(axis=1) > 0)))
)
def test_derived_probabilities_never_leave_unit_interval(grid: np.ndarray) -> None:
    keys = pl.DataFrame({"player_key": [1, 2, 3], "fixture_id": [10, 10, 10]})
    weights = MinutesDist(keys, MINUTE_BINS, grid).start_weights()
    assert np.all((weights >= 0.0) & (weights <= 1.0))
    scoreline = np.zeros((3, _GOALS, _GOALS))
    scoreline[:, : len(MINUTE_BINS), 0] = grid
    for side in ("home", "away"):
        p_cs = _dist(scoreline).p_clean_sheet(side)
        assert np.all((p_cs >= 0.0) & (p_cs <= 1.0))
