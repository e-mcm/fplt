"""``centre_offsets``: match offsets move the spread of points, not the mean.

Bug kind ``calc`` (double count): the fitted offsets average to zero over a
position, but a frequent scorer's baseline already holds his goal bonus, so the
raw offsets paid it twice and over-rated the best attackers. The fix is opt-in;
released specs keep the raw offsets.
"""

from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.models.component_params import resolve_component_params
from fplt.models.components.other.match_conditioned import OtherMatchConditioned
from fplt.models.simulation import centre_on_baseline, centres_offsets, simulate_match
from fplt.models.simulation_native import (
    FixtureSummary,
    native_kernel_available,
    simulate_match_native,
)
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import load_registry_lock, registry_hashes, spec_hash
from fplt.scoring.rules import Rules

_RULES = Rules.for_season("2025-26")
_STAR, _SQUAD = 0, 2
_N = 4000
_PLAYERS = pl.DataFrame(
    {
        "player_key": [1, 2, 3, 4, 5, 6],
        "side": ["home", "home", "home", "away", "away", "away"],
        "position": ["FWD", "MID", "FWD", "FWD", "DEF", "GK"],
        "goal_weight": [0.7, 0.2, 0.05, 0.3, 0.05, 0.0],
        "assist_weight": [0.2, 0.4, 0.1, 0.2, 0.1, 0.0],
    }
)
_OTHER = np.array(
    [
        [0.0, 0.4, 1.5],
        [0.0, 0.2, 0.8],
        [0.0, 0.1, 0.3],
        [0.0, 0.2, 0.6],
        [0.0, 0.3, 0.7],
        [0.0, 0.2, 0.9],
    ]
)
_NATIVE = pytest.mark.skipif(
    not native_kernel_available(), reason="fplt-mc wheel missing"
)


def _offsets(*, centre: bool) -> OtherMatchConditioned:
    """Offsets with set tables: a goal is worth about +1.7 other points."""
    model = OtherMatchConditioned(
        ModelSpec(
            name="other_match_conditioned",
            kind="other_match_conditioned",
            params={"centre_offsets": centre},
        )
    )
    model._fitted = True  # pyright: ignore[reportPrivateUsage]
    model._delta_goals[:] = [-0.3, 0.0, 0.3]  # pyright: ignore[reportPrivateUsage]
    model._delta_cs[:] = [-0.1, 0.4]  # pyright: ignore[reportPrivateUsage]
    model._delta_scored[:] = [-0.2, 1.4]  # pyright: ignore[reportPrivateUsage]
    return model


def _inputs() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(3)
    scores = np.stack([rng.poisson(2.0, _N), rng.poisson(1.0, _N)], axis=1)
    minutes = rng.choice([0.0, 30.0, 90.0], size=(6, _N), p=[0.1, 0.2, 0.7])
    return scores, minutes


def _python(offsets: OtherMatchConditioned | None, *, sample_other: bool) -> Any:
    scores, minutes = _inputs()
    return simulate_match(
        scores,
        _PLAYERS,
        minutes,
        _OTHER,
        _RULES,
        np.random.default_rng(11),
        cs_red_void_prob=0.02,
        conceded_mode="played",
        sample_other=sample_other,
        match_other=offsets,
    )


def _native(
    offsets: OtherMatchConditioned | None, *, sample_other: bool, samples: bool
) -> Any:
    scores, minutes = _inputs()
    return simulate_match_native(
        scores,
        _PLAYERS,
        minutes,
        _OTHER,
        _RULES,
        kernel_seed=11,
        cs_red_void_prob=0.02,
        conceded_mode="played",
        sample_other=sample_other,
        match_other=offsets,
        return_samples=samples,
    )


def test_raw_offsets_pay_the_star_scorer_twice() -> None:
    """The bug, pinned on the released behaviour (``centre_offsets`` false)."""
    plain = _python(None, sample_other=False).points.mean(axis=1)
    raw = _python(_offsets(centre=False), sample_other=False).points.mean(axis=1)
    gain = raw - plain
    assert gain[_STAR] > 0.4
    # Same position, same side: only how often he scores differs.
    assert gain[_STAR] > gain[_SQUAD] + 0.3


def test_centred_offsets_keep_every_mean_and_move_the_spread() -> None:
    """Kind guard: the mean equals the run with no offsets, to rounding."""
    plain = _python(None, sample_other=False)
    centred = _python(_offsets(centre=True), sample_other=False)
    np.testing.assert_allclose(
        centred.points.mean(axis=1), plain.points.mean(axis=1), rtol=0, atol=1e-9
    )
    np.testing.assert_array_equal(centred.goals, plain.goals)
    np.testing.assert_array_equal(centred.clean_sheets, plain.clean_sheets)
    # He still earns more other points in the sims where he scores.
    extra = centred.points[_STAR] - plain.points[_STAR]
    scored = plain.goals[_STAR] >= 1
    assert extra[scored].mean() > 0
    assert extra[~scored].mean() < 0
    assert extra[scored].mean() - extra[~scored].mean() > 1.4
    assert (centred.points[_STAR] >= 10).mean() > (plain.points[_STAR] >= 10).mean()


@_NATIVE
def test_native_centred_offsets_keep_every_mean() -> None:
    """The kernel path centres on the goals and clean sheets it then scores."""
    plain = _native(None, sample_other=False, samples=False)
    raw = _native(_offsets(centre=False), sample_other=False, samples=False)
    centred = _native(_offsets(centre=True), sample_other=False, samples=False)
    assert isinstance(centred, FixtureSummary)
    assert raw.xpts[_STAR] - plain.xpts[_STAR] > 0.4
    np.testing.assert_allclose(centred.xpts, plain.xpts, rtol=0, atol=1e-9)
    for name in ("p_played", "p_60", "p_goal", "p_assist", "p_cs"):
        np.testing.assert_array_equal(getattr(centred, name), getattr(plain, name))
    assert centred.xpts_sd[_STAR] > plain.xpts_sd[_STAR]


@_NATIVE
@pytest.mark.parametrize("sample_other", [False, True])
def test_native_samples_and_summary_agree_when_centred(sample_other: bool) -> None:
    summary = _native(_offsets(centre=True), sample_other=sample_other, samples=False)
    planes = _native(_offsets(centre=True), sample_other=sample_other, samples=True)
    np.testing.assert_allclose(planes.points.mean(axis=1), summary.xpts, atol=1e-9)
    np.testing.assert_allclose((planes.points >= 10).mean(axis=1), summary.p_haul)


@_NATIVE
def test_sampled_other_points_keep_the_mean_within_noise() -> None:
    """``sample_other`` draws around the centred means, so the mean still holds."""
    plain = _native(None, sample_other=True, samples=False)
    centred = _native(_offsets(centre=True), sample_other=True, samples=False)
    noise = 4 * np.hypot(plain.xpts_sd, centred.xpts_sd) / np.sqrt(_N)
    assert np.all(np.abs(centred.xpts - plain.xpts) < noise)


@given(seed=st.integers(0, 10_000), sims=st.integers(1, 40))
def test_centre_on_baseline_conserves_bucket_means(seed: int, sims: int) -> None:
    rng = np.random.default_rng(seed)
    minutes = rng.choice([0.0, 1.0, 59.0, 60.0, 90.0], size=(3, sims))
    delta = np.where(minutes > 0, rng.normal(0.3, 1.0, size=(3, sims)), 0.0)
    base = rng.normal(0.5, 0.5, size=(3, 3))
    before = base.copy()
    shifted = centre_on_baseline(base, delta, minutes)
    np.testing.assert_array_equal(base, before)
    bucket = np.where(minutes <= 0, 0, np.where(minutes < 60, 1, 2))
    for player in range(3):
        for column in range(3):
            inside = bucket[player] == column
            if not inside.any():
                assert shifted[player, column] == base[player, column]
                continue
            mean = (shifted[player, column] + delta[player][inside]).mean()
            np.testing.assert_allclose(mean, base[player, column], rtol=0, atol=1e-9)


def test_offsets_without_the_attribute_stay_raw() -> None:
    """An artifact pickled before the param existed keeps its behaviour."""
    old = _offsets(centre=False)
    del old.centre_offsets
    assert centres_offsets(old) is False
    assert centres_offsets(_offsets(centre=True)) is True


def test_released_specs_keep_their_hash() -> None:
    kind = "other_match_conditioned"
    assert resolve_component_params(kind, {})["centre_offsets"] is False
    specs = load_model_specs()
    lock, live = load_registry_lock(), registry_hashes()
    for name in ("other_match_conditioned_v1", "other_match_conditioned_v2"):
        assert "centre_offsets" not in specs[name].params
        assert live[name] == lock[name]
        opted = {**specs[name].params, "centre_offsets": True}
        changed = specs[name].model_copy(update={"params": opted})
        assert spec_hash(changed) != lock[name]
