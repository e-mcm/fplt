"""Gamma rate uncertainty on involvement weights (A3b)."""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.components.involvement  # noqa: F401 — registers the component
import fplt.models.composite  # noqa: F401 — registers the layered predictor
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.components.involvement.xg import InvolvementXg
from fplt.models.components.involvement.xg_gamma import (
    InvolvementXgGamma,
    gamma_shape,
    window_nineties,
)
from fplt.models.composite import CompositePredictor
from fplt.models.simulation import MatchSimulation, simulate_match
from fplt.models.spec import ModelSpec, get_component, load_model_specs
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league
from tests.unit.test_involvement_xg import _ASK, _SEASON, _row, _store, _ust


def _gamma_spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="involvement_xg_gamma",
        kind="involvement_xg_gamma",
        params={
            "window": 10,
            "shrinkage": 0,
            "penalty_bonus": 0.3,
            "xg_blend": 1.0,
            **params,
        },
    )


def _xg_store(tmp_path: Path) -> DataStore:
    return _store(
        tmp_path,
        fpl=[
            _row(1, "FWD", 1, gw=1),
            _row(1, "FWD", 1, gw=2),
            _row(2, "MID", 1, gw=1, minutes=30),
        ],
        understat=[
            _ust(1, 1, match_id=1, xg=0.6, xa=0.2),
            _ust(1, 1, match_id=2, xg=0.6, xa=0.2),
            _ust(2, 1, match_id=1, xg=0.1, xa=0.3, minutes=30),
        ],
    )


def test_specs_register_and_load() -> None:
    specs = load_model_specs()
    assert get_component("involvement_xg_gamma") is InvolvementXgGamma
    component = specs["involvement_xg_gamma_v1"]
    assert component.params["rate_shape_scale"] == 1.0
    assert component.params["rate_min_shape"] == 1.0
    stack = specs["dc_layered_rate_unc_v1"]
    assert stack.components["involvement"].kind == "involvement_xg_gamma"
    # Everything but the involvement slot is production's parent stack.
    parent = specs["dc_layered_v4"]
    assert stack.params == parent.params
    for slot in ("score", "minutes", "other"):
        assert stack.components[slot] == parent.components[slot]


def test_gamma_shape_grows_with_evidence_and_is_floored() -> None:
    # 0.5 goals / 90 over 8 visible 90s plus 2 pseudo-90s → shape 5.
    assert gamma_shape(0.5, 8.0, 2.0, 1.0, 1.0) == pytest.approx(5.0)
    assert gamma_shape(0.5, 8.0, 2.0, 2.0, 1.0) == pytest.approx(10.0)
    assert gamma_shape(0.5, 18.0, 2.0, 1.0, 1.0) > gamma_shape(0.5, 8.0, 2.0, 1.0, 1.0)
    # Little evidence (or a negative rate) falls back to the floor.
    assert gamma_shape(0.05, 1.0, 0.0, 1.0, 1.0) == pytest.approx(1.0)
    assert gamma_shape(-1.0, 10.0, 5.0, 1.0, 0.5) == pytest.approx(0.5)


def test_window_nineties_uses_the_latest_appearances() -> None:
    assert window_nineties(pl.DataFrame(), 3) == {}
    history = pl.DataFrame(
        {
            "season": [_SEASON] * 4,
            "gw": [1, 2, 3, 1],
            "fixture_id": [1, 2, 3, 1],
            "player_key": [1, 1, 1, 2],
            "minutes": [90, 45, 90, 30],
        }
    )
    nineties = window_nineties(history, 2)
    assert nineties[1] == pytest.approx(1.5)
    assert nineties[2] == pytest.approx(30 / 90)


def test_weights_match_involvement_xg_and_shapes_follow_minutes(
    tmp_path: Path,
) -> None:
    store = _xg_store(tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 3))
    plain = InvolvementXg(_gamma_spec())
    plain.fit(view)
    gamma = InvolvementXgGamma(_gamma_spec(rate_shape_scale=2.0, rate_min_shape=0.1))
    gamma.fit(view)
    # The weights (and the sim knobs) are exactly involvement_xg's.
    assert gamma.predict(view, _ASK).equals(plain.predict(view, _ASK))
    assert gamma.p_assist == plain.p_assist
    shapes = gamma.rate_shapes(_ASK)
    by_player = {row["player_key"]: row for row in shapes.iter_rows(named=True)}
    # Player 1: xG 0.6 / 90 over 2 visible 90s, shrinkage 0, scale 2.
    assert by_player[1]["goal_shape"] == pytest.approx(0.6 * 2.0 * 2.0)
    assert by_player[1]["assist_shape"] == pytest.approx(0.2 * 2.0 * 2.0)
    # Player 2 has a third of a 90: much wider (smaller shape) than player 1.
    assert by_player[2]["goal_shape"] < by_player[1]["goal_shape"]
    assert shapes.columns == ["player_key", "fixture_id", "goal_shape", "assist_shape"]


def test_unknown_players_get_the_floor_and_bad_calls_raise(tmp_path: Path) -> None:
    store = _xg_store(tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 3))
    model = InvolvementXgGamma(_gamma_spec(rate_min_shape=0.7))
    with pytest.raises(RuntimeError, match="fit"):
        model.rate_shapes(_ASK)
    model.fit(view)
    shapes = model.rate_shapes(pl.DataFrame({"player_key": [99], "fixture_id": [9]}))
    assert shapes["goal_shape"].to_list() == [0.7]
    assert shapes["assist_shape"].to_list() == [0.7]
    with pytest.raises(ValueError, match="fixture_id"):
        model.rate_shapes(pl.DataFrame({"player_key": [1]}))


def test_bad_params_are_rejected() -> None:
    with pytest.raises(ValueError, match="rate_shape_scale"):
        InvolvementXgGamma(_gamma_spec(rate_shape_scale=0.0))
    with pytest.raises(ValueError, match="rate_min_shape"):
        InvolvementXgGamma(_gamma_spec(rate_min_shape=-1.0))


def test_native_backend_refuses_rate_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fplt.models.composite.require_native_kernel", lambda: None)
    base = load_model_specs()["dc_layered_rate_unc_v1"]
    spec = base.model_copy(update={"params": {**base.params, "mc_backend": "native"}})
    with pytest.raises(NotImplementedError, match="rate uncertainty"):
        CompositePredictor(spec)


def test_layered_stack_draws_rate_shapes_reproducibly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[object] = []

    def spy(*args: Any, **kwargs: Any) -> MatchSimulation:
        seen.append(kwargs.get("rate_shapes"))
        return simulate_match(*args, **kwargs)

    base = load_model_specs()["dc_layered_rate_unc_v1"]
    spec = base.model_copy(update={"params": {**base.params, "n_sims": 400}})
    store = add_declared_sources(build_league(DataStore(tmp_path / "league")))
    view = PITData(store).view(GWKey("2024-25", 1))
    model = CompositePredictor(spec)
    model.fit(view)
    monkeypatch.setattr("fplt.models.composite.simulate_match", spy)
    first = model.predict(view, [GWKey("2024-25", 1)])
    monkeypatch.undo()
    # The simulator received positive per-player shapes for each fixture.
    assert seen
    for shapes in seen:
        assert isinstance(shapes, tuple)
        goal, assist = shapes
        assert np.all(goal > 0)
        assert np.all(assist > 0)
    again = CompositePredictor(spec)
    again.fit(view)
    # Same model_id / as_of / fixture → same seed_for stream → same output.
    assert first.equals(again.predict(view, [GWKey("2024-25", 1)]))
    assert first["xpts"].is_not_null().all()


@settings(max_examples=30)
@given(
    shape=st.floats(0.05, 40.0),
    weights=st.lists(st.floats(0.0, 2.0), min_size=2, max_size=6),
    seed=st.integers(0, 2**32 - 1),
)
def test_per_sim_goal_shares_sum_to_one(
    shape: float, weights: list[float], seed: int
) -> None:
    """Gamma-scaled weights still give a distribution over scorers per sim."""
    from fplt.models.simulation import _sim_weights

    goal = np.asarray(weights)
    rng = np.random.default_rng(seed)
    scaled, _ = _sim_weights(
        goal, goal, (np.full(goal.size, shape), np.full(goal.size, shape)), 50, rng
    )
    assert scaled.shape == (goal.size, 50)
    assert np.all(scaled >= 0)
    totals = scaled.sum(axis=0)
    shares = np.divide(scaled, totals, out=np.zeros_like(scaled), where=totals > 0)
    positive = totals > 0
    assert np.allclose(shares[:, positive].sum(axis=0), 1.0)
