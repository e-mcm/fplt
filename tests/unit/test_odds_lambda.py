"""De-vig and odds→λ helpers used by the DC market prior."""

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.models.components.score.odds_lambda import (
    blend_lambda,
    cs_probs_from_lambda,
    de_vig,
    independent_poisson_markets,
    odds_to_lambda,
    outcome_probs_from_joint,
    rescale_joint_cs_margins,
    rescale_joint_to_1x2,
)


def test_de_vig_probs_sum_to_one() -> None:
    probs = de_vig(np.array([2.0, 3.5, 4.0]))
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs > 0)


_ODDS = st.floats(min_value=1.01, max_value=20.0, allow_nan=False, allow_infinity=False)


@given(home=_ODDS, draw=_ODDS, away=_ODDS)
@settings(max_examples=40, deadline=None)
def test_de_vig_property_sums_to_one(home: float, draw: float, away: float) -> None:
    probs = de_vig(np.array([home, draw, away]))
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)


def test_de_vig_rejects_invalid_odds() -> None:
    with pytest.raises(ValueError, match="> 1"):
        de_vig(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="non-empty"):
        de_vig(np.array([]))


def test_odds_to_lambda_favours_the_shorter_price() -> None:
    # Strong home favourite → higher home λ than a balanced book.
    home_fav, away_dog = odds_to_lambda(1.40, 4.50, 8.00)
    balanced_h, balanced_a = odds_to_lambda(2.40, 3.30, 2.90)
    assert home_fav > away_dog
    assert home_fav > balanced_h
    assert abs(balanced_h - balanced_a) < abs(home_fav - away_dog)


def test_odds_to_lambda_with_over_under_moves_total() -> None:
    low_total_h, low_total_a = odds_to_lambda(
        2.50, 3.20, 2.90, over_25_odds=2.40, under_25_odds=1.55
    )
    high_total_h, high_total_a = odds_to_lambda(
        2.50, 3.20, 2.90, over_25_odds=1.50, under_25_odds=2.50
    )
    assert high_total_h + high_total_a > low_total_h + low_total_a


def test_odds_to_lambda_recovers_1x2_roughly() -> None:
    lambda_h, lambda_a = odds_to_lambda(1.80, 3.60, 4.50)
    p_home, p_draw, p_away, _ = independent_poisson_markets(lambda_h, lambda_a)
    target = de_vig(np.array([1.80, 3.60, 4.50]))
    assert abs(p_home - target[0]) < 0.05
    assert abs(p_draw - target[1]) < 0.05
    assert abs(p_away - target[2]) < 0.05


def test_blend_lambda_strength_zero_is_identity() -> None:
    assert blend_lambda(1.4, 2.0, 0.0) == pytest.approx(1.4)
    assert blend_lambda(1.4, None, 5.0) == pytest.approx(1.4)


def test_blend_lambda_moves_toward_market() -> None:
    mid = blend_lambda(1.0, 3.0, 1.0)
    assert mid == pytest.approx(2.0)
    strong = blend_lambda(1.0, 3.0, 9.0)
    assert abs(strong - 3.0) < abs(mid - 3.0)


def test_cs_probs_from_lambda_match_poisson_zero() -> None:
    p_cs_home, p_cs_away = cs_probs_from_lambda(1.5, 0.8)
    assert p_cs_home == pytest.approx(float(np.exp(-0.8)))
    assert p_cs_away == pytest.approx(float(np.exp(-1.5)))
    # Stronger away attack → lower home CS.
    high_away = cs_probs_from_lambda(1.5, 2.0)[0]
    assert high_away < p_cs_home


def test_rescale_joint_cs_margins_hits_targets_then_1x2_restore() -> None:
    goals = np.arange(8)
    shape = np.outer(np.exp(-goals / 2.0), np.exp(-goals / 2.5))
    shape /= shape.sum()
    target_cs_h, target_cs_a = 0.35, 0.28
    adjusted = rescale_joint_cs_margins(shape, target_cs_h, target_cs_a)
    assert float(adjusted[:, 0].sum()) == pytest.approx(target_cs_h, abs=1e-12)
    assert float(adjusted[0, :].sum()) == pytest.approx(target_cs_a, abs=1e-12)
    p_h, p_d, p_a = outcome_probs_from_joint(shape)
    restored = rescale_joint_to_1x2(
        adjusted, float(p_h[0]), float(p_d[0]), float(p_a[0])
    )
    rh, rd, ra = outcome_probs_from_joint(restored)
    assert float(rh[0]) == pytest.approx(float(p_h[0]), abs=1e-9)
    assert float(rd[0]) == pytest.approx(float(p_d[0]), abs=1e-9)
    assert float(ra[0]) == pytest.approx(float(p_a[0]), abs=1e-9)
    assert float(restored.sum()) == pytest.approx(1.0)


# Not a product: the 0-0 cell is inflated as Dixon-Coles rho < 0 does.
_CORRELATED = np.array(
    [
        [0.14, 0.10, 0.04],
        [0.12, 0.20, 0.08],
        [0.05, 0.11, 0.16],
    ]
)


def test_rescale_joint_cs_margins_hits_both_targets_on_a_correlated_joint() -> None:
    """C2 regression: one proportional-fitting pass missed the home CS target.

    Scaling the home-goals=0 row for the away target also moves the 0-0 cell,
    which belongs to the home-CS column. Before IPF the home margin here
    ended up near 0.33, not 0.30.
    """
    out = rescale_joint_cs_margins(_CORRELATED, 0.30, 0.40)
    assert float(out[:, 0].sum()) == pytest.approx(0.30, abs=1e-12)
    assert float(out[0, :].sum()) == pytest.approx(0.40, abs=1e-12)
    assert float(out.sum()) == pytest.approx(1.0, abs=1e-12)
    swapped = rescale_joint_cs_margins(_CORRELATED.T, 0.40, 0.30).T
    np.testing.assert_allclose(out, swapped, rtol=0, atol=1e-12)


def test_rescale_joint_cs_margins_keeps_each_block_shape() -> None:
    """Every cell in a block shares one factor, so in-block ratios survive."""
    out = rescale_joint_cs_margins(_CORRELATED, 0.30, 0.40)
    ratio = out / _CORRELATED
    assert ratio[1, 1] == pytest.approx(ratio[2, 2])
    assert ratio[1, 1] == pytest.approx(ratio[1, 2])
    assert ratio[1, 0] == pytest.approx(ratio[2, 0])
    assert ratio[0, 1] == pytest.approx(ratio[0, 2])


def test_rescale_joint_cs_margins_fits_each_fixture_of_a_batch() -> None:
    batch = np.stack([_CORRELATED, _CORRELATED.T])
    out = rescale_joint_cs_margins(batch, np.array([0.3, 0.2]), np.array([0.4, 0.5]))
    assert out.shape == batch.shape
    np.testing.assert_allclose(out[:, :, 0].sum(axis=1), [0.3, 0.2], atol=1e-12)
    np.testing.assert_allclose(out[:, 0, :].sum(axis=1), [0.4, 0.5], atol=1e-12)
    np.testing.assert_allclose(out.sum(axis=(1, 2)), [1.0, 1.0], atol=1e-12)


@pytest.mark.parametrize("transpose", [False, True])
def test_rescale_joint_cs_margins_seeds_an_empty_zero_slice(transpose: bool) -> None:
    """A zero clean-sheet slice gets its target seeded at 0-0, then IPF fits."""
    joint = np.array([[0.0, 0.5], [0.0, 0.5]])
    want_h, want_a = 0.3, 0.4
    if transpose:
        joint, want_h, want_a = joint.T, want_a, want_h
    out = rescale_joint_cs_margins(joint, want_h, want_a)
    assert float(out[:, 0].sum()) == pytest.approx(want_h, abs=1e-12)
    assert float(out[0, :].sum()) == pytest.approx(want_a, abs=1e-12)
    assert float(out.sum()) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    ("joint", "want"),
    [
        # No 0-0 mass: home CS + away CS above 1 cannot be met (factors blow up).
        pytest.param([[0.0, 0.5], [0.5, 0.0]], 0.7, id="diverges"),
        # No both-score mass: the targets need 0-0 -> 0, reached only in the
        # limit, so the sweep cap is hit with finite factors.
        pytest.param([[0.5, 0.5], [0.5, 0.0]], 0.5, id="sweep_cap"),
    ],
)
def test_rescale_joint_cs_margins_raises_when_targets_are_unreachable(
    joint: list[list[float]], want: float
) -> None:
    """Unreachable clean-sheet targets fail loud instead of a one-pass fallback."""
    with pytest.raises(ValueError, match="did not converge"):
        rescale_joint_cs_margins(np.array(joint), want, want)


def test_rescale_joint_cs_margins_rejects_a_non_square_joint() -> None:
    with pytest.raises(ValueError, match="shape"):
        rescale_joint_cs_margins(np.ones((2, 3)), 0.3, 0.3)
