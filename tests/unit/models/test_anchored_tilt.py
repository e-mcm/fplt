"""Shape-preserving anchored mean: exponential tilting of the scenarios."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

import fplt.models.composite  # noqa: F401 — registers dc_layered
import fplt.models.direct  # noqa: F401 — registers lgbm_direct
import fplt.models.ensemble  # noqa: F401 — registers the anchored kinds
from fplt.backtest.eval_spec import load_eval_spec, parse_screen_metric
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import gate_screen_metric
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.composite import CompositePredictor
from fplt.models.ensemble.anchored import AnchorCalibration, AnchoredLayeredPredictor
from fplt.models.ensemble.anchored_tilt import (
    TiltCalibration,
    TiltedAnchoredPredictor,
    minutes_strata,
    remap_to_weights,
    stratified_tilt_weights,
    tilt_targets,
)
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import ModelSpec, get_model, load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.schemas.predictions import PredictionSchema
from fplt.schemas.scenarios import PredictionSampleSchema
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from fplt.utils.rng import paired_eval_seed
from tests.builders import add_declared_sources, build_league
from tests.unit.models.test_anchored_layered import _StubAnchor

_AS_OF = GWKey("2024-25", 1)
_KEYS = ["player_key", "fixture_id"]
_WIDE = AnchorCalibration(
    strength=1.0, min_ratio=1e-6, max_ratio=1e6, min_layered_xpts=1e-9
)
_MINUTE_COLS = ["p_played", "p_60"]
_RELEASED = "dc_layered_anchored_tilt_v1"


def _spec(backend: str = "python", **params: float) -> ModelSpec:
    base = load_model_specs()[_RELEASED]
    merged = {**base.params, "n_sims": 400, "mc_backend": backend, **params}
    return base.model_copy(update={"params": merged})


def _wide_spec(backend: str = "python", **params: float) -> ModelSpec:
    """Clips and tilt bound wide enough that the stub targets are reachable."""
    return _spec(
        backend,
        anchor_min_ratio=0.01,
        anchor_max_ratio=50.0,
        anchor_max_tilt=20.0,
        **params,
    )


# Layered components of the plain production stack, fitted once per module.
_LAYERS: dict[str, Any] = {}


def _plain_spec() -> ModelSpec:
    """Production layered stack on the python backend, matching ``_spec``."""
    plain = load_model_specs()["dc_layered_defcon_minutes_v1"]
    return plain.model_copy(
        update={"params": {**plain.params, "n_sims": 400, "mc_backend": "python"}}
    )


def _fitted(
    store: DataStore, spec: ModelSpec, anchor: _StubAnchor | None = None
) -> tuple[TiltedAnchoredPredictor, PITView]:
    """Fit ``spec`` on ``store``, reusing the module's layered components.

    The stub anchor is installed before ``fit`` so the real direct model is
    not trained and then discarded. Save/load fits a fresh model itself.
    """
    view = PITData(store).view(_AS_OF)
    model = TiltedAnchoredPredictor(spec)
    if anchor is not None:
        model._anchor = anchor
    precomputed = _LAYERS.get("pre") if id(store) == _LAYERS.get("store_id") else None
    model.fit(view, precomputed=precomputed)
    return model, view


def _pmf(points: np.ndarray, weights: np.ndarray) -> dict[float, float]:
    """Collapse one row's weighted draws to ``value -> probability``."""
    values, inverse = np.unique(points, return_inverse=True)
    mass = np.bincount(inverse, weights=weights, minlength=values.size)
    return dict(zip(values.tolist(), mass.tolist(), strict=True))


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """One builder league. These tests only read it."""
    return add_declared_sources(
        build_league(DataStore(tmp_path_factory.mktemp("league")))
    )


@pytest.fixture(scope="module", autouse=True)
def _fit_plain_layers(league: DataStore) -> Any:
    """Fit the plain layered stack once and share its components."""
    plain_spec = _plain_spec()
    tilt = _spec()
    for slot in ("score", "minutes", "involvement", "other"):
        if spec_hash(plain_spec.components[slot]) != spec_hash(tilt.components[slot]):
            raise AssertionError(f"{slot} spec drifted from the tilt model")
    view = PITData(league).view(_AS_OF)
    plain = CompositePredictor(plain_spec)
    plain.fit(view)
    _LAYERS["store_id"] = id(league)
    _LAYERS["plain"] = plain
    _LAYERS["pre"] = {
        "score": plain.score_model,
        "minutes": plain.minutes_model,
        "involvement": plain.involvement_model,
        "other": plain.other_model,
    }
    yield
    _LAYERS.clear()


# --- settings ----------------------------------------------------------------


def test_from_params_reads_the_released_spec() -> None:
    cal = TiltCalibration.from_params(load_model_specs()[_RELEASED].params)
    assert cal == TiltCalibration(
        anchor=AnchorCalibration(1.0, 0.5, 2.0, 0.2), max_tilt=0.5
    )


@pytest.mark.parametrize(
    ("value", "match"),
    [
        (None, "must be a number"),
        (True, "must be a number"),
        (0.0, "positive"),
        (-1.0, "positive"),
        (float("inf"), "positive"),
    ],
)
def test_from_params_rejects_bad_tilt_bounds(value: object, match: str) -> None:
    params = {**load_model_specs()[_RELEASED].params, "anchor_max_tilt": value}
    with pytest.raises(ValueError, match=match):
        TiltCalibration.from_params(params)


def test_from_params_still_checks_the_anchor_settings() -> None:
    params = {**load_model_specs()[_RELEASED].params, "anchor_strength": 2.0}
    with pytest.raises(ValueError, match="anchor_strength"):
        TiltCalibration.from_params(params)


# --- maths -------------------------------------------------------------------


def test_minutes_strata() -> None:
    minutes = np.array([[0, 1, 59, 60, 90]])
    np.testing.assert_array_equal(minutes_strata(minutes), [[0, 1, 1, 2, 2]])


def test_targets_follow_strength_clips_and_skips() -> None:
    points = np.array(
        [[2.0, 4.0], [2.0, 4.0], [2.0, 4.0], [0.1, 0.0], [2.0, 2.0], [-1.0, -1.0]]
    )
    minutes = np.full((6, 2), 90)
    minutes[3] = [90, 0]
    anchor = np.array([4.0, 40.0, -3.0, 5.0, np.nan, 2.0])
    cal = AnchorCalibration(0.5, 0.5, 2.0, 0.2)
    got = tilt_targets(points, minutes, anchor, cal)
    # 3 + 0.5 × (4 − 3); clipped at 2 × 3; clipped at 0.5 × 3; below the
    # floor; missing anchor; non-positive layered mean.
    np.testing.assert_allclose(got[:3], [3.5, 6.0, 1.5])
    assert np.isnan(got[3:]).all()


def test_targets_on_empty_planes_are_nan() -> None:
    assert tilt_targets(np.zeros((0, 4)), np.zeros((0, 4)), np.zeros(0), _WIDE).shape
    got = tilt_targets(np.zeros((2, 0)), np.zeros((2, 0)), np.ones(2), _WIDE)
    assert np.isnan(got).all()


def test_weights_on_empty_planes() -> None:
    assert stratified_tilt_weights(
        np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64), np.zeros(0), 1.0
    ).shape == (0, 3)
    assert stratified_tilt_weights(
        np.zeros((2, 0)), np.zeros((2, 0), dtype=np.int64), np.ones(2), 1.0
    ).shape == (2, 0)


def test_nan_target_rows_stay_uniform() -> None:
    points = np.array([[0.0, 2.0, 6.0, 1.0]])
    strata = minutes_strata(np.array([[0, 90, 90, 30]]))
    weights = stratified_tilt_weights(points, strata, np.array([np.nan]), 1.0)
    np.testing.assert_allclose(weights, 0.25)


def test_tilt_hits_the_target_and_keeps_minutes_mass() -> None:
    points = np.array([[0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 6.0, 9.0]])
    minutes = np.array([[0, 0, 30, 90, 90, 90, 90, 90]])
    strata = minutes_strata(minutes)
    for target in (1.5, 3.0, 4.5):
        weights = stratified_tilt_weights(points, strata, np.array([target]), 5.0)
        assert float((weights * points).sum()) == pytest.approx(target, abs=1e-9)
        for stratum, mass in ((0, 2 / 8), (1, 1 / 8), (2, 5 / 8)):
            assert weights[strata == stratum].sum() == pytest.approx(mass)


def test_unreachable_targets_take_the_tilt_bound() -> None:
    points = np.array([[2.0, 3.0, 7.0], [2.0, 3.0, 7.0], [5.0, 5.0, 5.0]])
    strata = np.full((3, 3), 2)
    bound = 0.2
    weights = stratified_tilt_weights(
        points, strata, np.array([30.0, -4.0, 9.0]), bound
    )
    top = np.exp(bound * points[0]) / np.exp(bound * points[0]).sum()
    bottom = np.exp(-bound * points[0]) / np.exp(-bound * points[0]).sum()
    np.testing.assert_allclose(weights[0], top)
    np.testing.assert_allclose(weights[1], bottom)
    # A row with one value cannot move; its weights stay uniform.
    np.testing.assert_allclose(weights[2], 1 / 3)


def test_step_budget_leaves_valid_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    import fplt.models.ensemble.anchored_tilt as tilt

    monkeypatch.setattr(tilt, "_MAX_STEPS", 1)
    points = np.array([[2.0, 3.0, 7.0, 12.0]])
    strata = np.full((1, 4), 2)
    weights = stratified_tilt_weights(points, strata, np.array([9.0]), 2.0)
    assert weights.sum() == pytest.approx(1.0)
    assert np.all(weights >= 0.0)
    # One Newton step moves the mean up from the simulated 6.0 but stops short.
    mean = float((weights * points).sum())
    assert points.mean() < mean
    assert mean != pytest.approx(9.0, abs=1e-6)


def test_large_tilt_bound_does_not_overflow() -> None:
    points = np.array([[2.0, 3.0, 400.0]])
    strata = np.full((1, 3), 2)
    weights = stratified_tilt_weights(points, strata, np.array([300.0]), 1e3)
    assert np.isfinite(weights).all()
    assert float((weights * points).sum()) == pytest.approx(300.0, abs=1e-6)


def test_remap_with_uniform_weights_is_the_identity() -> None:
    points = np.array([[3.0, 0.0, 2.0, 2.0, 7.0]])
    strata = minutes_strata(np.array([[90, 0, 90, 45, 90]]))
    out = remap_to_weights(points, strata, np.full((1, 5), 0.2))
    np.testing.assert_array_equal(out, points)


def test_remap_keeps_ranks_and_stratum_values() -> None:
    points = np.array([[2.0, 9.0, 3.0, 2.0, 6.0, 0.0, 1.0]])
    minutes = np.array([[90, 90, 90, 90, 90, 0, 20]])
    strata = minutes_strata(minutes)
    weights = stratified_tilt_weights(points, strata, np.array([5.0]), 5.0)
    out = remap_to_weights(points, strata, weights)
    played = strata[0] == 2
    assert set(out[0, played]) <= set(points[0, played])
    np.testing.assert_array_equal(out[0, ~played], points[0, ~played])
    order = np.argsort(points[0, played], kind="stable")
    assert np.all(np.diff(out[0, played][order]) >= 0)
    assert out[0, played].mean() > points[0, played].mean()


_DRAWS = st.lists(
    st.tuples(st.sampled_from([0, 20, 45, 60, 90]), st.integers(-3, 24)),
    min_size=2,
    max_size=60,
)


@given(_DRAWS, st.floats(0.0, 1.0), st.floats(0.05, 3.0))
def test_tilted_pmf_is_a_valid_integer_pmf_with_the_anchor_mean(
    draws: list[tuple[int, int]], position: float, max_tilt: float
) -> None:
    minutes = np.array([[m for m, _ in draws]])
    # FPL scores 0 without minutes; keep that structure in the draws.
    points = np.array([[float(p) if m > 0 else 0.0 for m, p in draws]])
    strata = minutes_strata(minutes)
    # Pick a target inside the range the bounded tilt can reach.
    low_w = stratified_tilt_weights(points, strata, np.array([-1e9]), max_tilt)
    high_w = stratified_tilt_weights(points, strata, np.array([1e9]), max_tilt)
    low = float((low_w * points).sum())
    high = float((high_w * points).sum())
    target = low + position * (high - low)
    weights = stratified_tilt_weights(points, strata, np.array([target]), max_tilt)
    pmf = _pmf(points[0], weights[0])
    probs = np.array(list(pmf.values()))
    assert np.all(probs >= 0.0)
    assert probs.sum() == pytest.approx(1.0, abs=1e-12)
    # Support stays on the simulated integers.
    assert all(float(v).is_integer() for v in pmf)
    assert set(pmf) <= set(points[0].tolist())
    mean = sum(v * p for v, p in pmf.items())
    assert mean == pytest.approx(target, abs=1e-8)
    # p_played / p_60 unchanged: every minutes stratum keeps its share.
    for stratum in range(3):
        mask = strata[0] == stratum
        assert weights[0, mask].sum() == pytest.approx(mask.mean(), abs=1e-12)
    # Equal-weight draws: integers from the same stratum, mean near the target.
    out = remap_to_weights(points, strata, weights)
    assert np.all(out == np.round(out))
    for stratum in range(3):
        mask = strata[0] == stratum
        assert set(out[0, mask].tolist()) <= set(points[0, mask].tolist())
    spread = float(points.max() - points.min())
    assert abs(out.mean() - target) <= 3 * spread / points.shape[1] + 1e-9


@given(_DRAWS, st.floats(0.05, 15.0), st.floats(0.0, 1.0))
def test_strength_targets_are_hit_when_reachable(
    draws: list[tuple[int, int]], anchor: float, strength: float
) -> None:
    minutes = np.array([[m for m, _ in draws]])
    points = np.array([[float(abs(p)) if m > 0 else 0.0 for m, p in draws]])
    cal = AnchorCalibration(strength, 1e-6, 1e6, 1e-3)
    target = tilt_targets(points, minutes, np.array([anchor]), cal)
    strata = minutes_strata(minutes)
    weights = stratified_tilt_weights(points, strata, target, 50.0)
    assert weights.sum() == pytest.approx(1.0)
    if np.isnan(target[0]):
        np.testing.assert_allclose(weights, 1 / points.shape[1])
        return
    expected = points.mean() + strength * (anchor - points.mean())
    assert target[0] == pytest.approx(expected)
    # Reachable means lie strictly inside the stratum-wise value range.
    lo = sum(
        points[strata == s].min() * (strata == s).mean()
        for s in range(3)
        if (strata == s).any()
    )
    hi = sum(
        points[strata == s].max() * (strata == s).mean()
        for s in range(3)
        if (strata == s).any()
    )
    mean = float((weights * points).sum())
    if lo + 0.05 < expected < hi - 0.05:
        assert mean == pytest.approx(expected, abs=1e-6)
    else:
        assert lo - 1e-9 <= mean <= hi + 1e-9


# --- spec and construction ---------------------------------------------------


def test_released_spec_is_production_plus_the_a1a_anchor_and_tilt() -> None:
    specs = load_model_specs()
    spec = specs[_RELEASED]
    production = specs["dc_layered_defcon_minutes_v1"]
    scaled = specs["dc_layered_anchored_v1"]
    assert spec.kind == "dc_layered_anchored_tilt"
    # Layered slots and MC params are production's (empirical defcon minutes).
    layered = {k: v for k, v in spec.components.items() if k != "anchor"}
    assert layered == production.components
    plain = {k: v for k, v in spec.params.items() if not k.startswith("anchor_")}
    assert plain == production.params
    # Anchor and target settings are A1a's, so only the transform differs.
    assert spec.components["anchor"] == specs["lgbm_direct_v2"]
    assert spec.components["anchor"] == scaled.components["anchor"]
    anchor_params = {k: v for k, v in spec.params.items() if k.startswith("anchor_")}
    assert anchor_params == {
        **{k: v for k, v in scaled.params.items() if k.startswith("anchor_")},
        "anchor_max_tilt": 0.5,
    }
    assert get_model("dc_layered_anchored_tilt") is TiltedAnchoredPredictor
    assert issubclass(TiltedAnchoredPredictor, AnchoredLayeredPredictor)


def test_construction_rejects_bad_settings_and_layered_anchors() -> None:
    with pytest.raises(ValueError, match="anchor_max_tilt"):
        TiltedAnchoredPredictor(_spec(anchor_max_tilt=0.0))
    spec = _spec()
    tilt_anchor = {**spec.components, "anchor": spec}
    with pytest.raises(ValueError, match="direct predictor"):
        TiltedAnchoredPredictor(spec.model_copy(update={"components": tilt_anchor}))


def test_required_tables_cover_layered_and_anchor_inputs() -> None:
    specs = load_model_specs()
    tables = required_tables(specs[_RELEASED])
    assert tables == required_tables(specs["dc_layered_anchored_v1"])
    assert required_tables(specs["dc_layered_v4"]) <= tables


# --- predict / sample --------------------------------------------------------


def test_unfitted_model_refuses_to_predict_or_sample(league: DataStore) -> None:
    view = PITData(league).view(_AS_OF)
    model = TiltedAnchoredPredictor(_spec())
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(view, [_AS_OF])
    with pytest.raises(RuntimeError, match="fit"):
        model.sample(view, [_AS_OF], 5)


def test_empty_horizon_gives_empty_frames(league: DataStore) -> None:
    model, view = _fitted(league, _spec(), _StubAnchor({}))
    assert model.predict(view, [GWKey("2024-25", 30)]).is_empty()
    samples = model.sample(view, [GWKey("2024-25", 30)], 5)
    assert samples.is_empty()
    assert samples.columns == list(PredictionSampleSchema.to_schema().columns)
    with pytest.raises(ValueError, match="positive"):
        model.sample(view, [_AS_OF], 0)


def test_strength_zero_is_the_plain_layered_model(league: DataStore) -> None:
    model, view = _fitted(
        league, _spec(anchor_strength=0.0), _StubAnchor({100: 9.0, 200: 9.0})
    )
    plain = _LAYERS["plain"]
    with paired_eval_seed(11):
        got = model.predict(view, [_AS_OF]).sort(_KEYS)
        want = plain.predict(view, [_AS_OF]).sort(_KEYS)
        got_s = model.sample(view, [_AS_OF], 50).sort([*_KEYS, "sim"])
        want_s = plain.sample(view, [_AS_OF], 50).sort([*_KEYS, "sim"])
    cols = ["xpts", "xpts_sd", "p_haul", "p_goal", "p_assist", "p_cs", *_MINUTE_COLS]
    for col in cols:
        np.testing.assert_allclose(got[col].to_numpy(), want[col].to_numpy())
    assert got_s.equals(want_s)


def test_full_strength_matches_the_anchor_with_integer_draws(
    league: DataStore,
) -> None:
    anchor = _StubAnchor({100: 4.0, 200: 3.0})
    full, view = _fitted(league, _wide_spec(), anchor)
    off, _ = _fitted(league, _wide_spec(anchor_strength=0.0), anchor)
    with paired_eval_seed(3):
        got = full.predict(view, [_AS_OF]).sort(_KEYS)
        base = off.predict(view, [_AS_OF]).sort(_KEYS)
        draws = full.sample(view, [_AS_OF], 400)
        base_draws = off.sample(view, [_AS_OF], 400)
    PredictionSchema.validate(got)
    np.testing.assert_allclose(got["xpts"].to_numpy(), [4.0, 3.0], atol=1e-8)
    # Minutes probabilities are exactly the simulation's.
    assert got.select(_MINUTE_COLS).equals(base.select(_MINUTE_COLS))
    # The anchor sits below the simulated mean here, so the tilt moves the
    # goal and haul mass down with it (one measure for EV and events).
    assert (got["p_goal"] < base["p_goal"]).all()
    assert (got["p_haul"] <= base["p_haul"]).all()
    PredictionSampleSchema.validate(draws)
    points = draws["points"].to_numpy()
    assert np.all(points == np.round(points))
    assert set(points.tolist()) <= set(base_draws["points"].to_list())
    joined = draws.join(base_draws, on=[*_KEYS, "sim"], suffix="_base")
    assert joined["minutes"].equals(joined["minutes_base"])
    means = draws.group_by("player_key").agg(pl.col("points").mean())
    np.testing.assert_allclose(
        means.sort("player_key")["points"].to_numpy(), [4.0, 3.0], atol=0.2
    )


def test_bounded_tilt_matches_the_anchor_only_partly(league: DataStore) -> None:
    anchor = _StubAnchor({100: 2.5, 200: 2.5})
    tight, view = _fitted(league, _spec(anchor_max_tilt=0.01), anchor)
    off, _ = _fitted(league, _spec(anchor_strength=0.0), anchor)
    with paired_eval_seed(4):
        got = tight.predict(view, [_AS_OF]).sort(_KEYS)["xpts"].to_numpy()
        base = off.predict(view, [_AS_OF]).sort(_KEYS)["xpts"].to_numpy()
    assert np.all(got < base)
    assert np.all(got > 2.5)


def test_all_zero_anchor_skips_calibration_with_a_warning(
    league: DataStore, caplog: pytest.LogCaptureFixture
) -> None:
    zero, view = _fitted(league, _spec(), _StubAnchor({}))
    off, _ = _fitted(league, _spec(anchor_strength=0.0), _StubAnchor({}))
    with caplog.at_level(logging.WARNING), paired_eval_seed(5):
        got = zero.predict(view, [_AS_OF]).sort(_KEYS)
        want = off.predict(view, [_AS_OF]).sort(_KEYS)
    np.testing.assert_allclose(got["xpts"].to_numpy(), want["xpts"].to_numpy())
    assert any("calibration skipped" in r.getMessage() for r in caplog.records)


def test_save_load_round_trip(league: DataStore, tmp_path: Path) -> None:
    spec = _spec()
    view = PITData(league).view(_AS_OF)
    model = TiltedAnchoredPredictor(spec)
    model.fit(view)
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = TiltedAnchoredPredictor.load(dest, spec)
    assert isinstance(loaded, TiltedAnchoredPredictor)
    first = model.predict(view, [_AS_OF]).sort(_KEYS)
    assert loaded.predict(view, [_AS_OF]).sort(_KEYS).equals(first)


@pytest.mark.skipif(not native_kernel_available(), reason="fplt-mc wheel missing")
def test_native_backend_tilts_sample_planes(league: DataStore) -> None:
    anchor = _StubAnchor({100: 4.0, 200: 3.0})
    model, view = _fitted(league, _wide_spec("native"), anchor)
    got = model.predict(view, [_AS_OF]).sort(_KEYS)
    np.testing.assert_allclose(got["xpts"].to_numpy(), [4.0, 3.0], atol=1e-8)
    samples = model.sample(view, [_AS_OF], 50)
    assert samples.height == 2 * 50
    points = samples["points"].to_numpy()
    assert np.all(points == np.round(points))


# --- EvalSpec ----------------------------------------------------------------


def test_anchored_shape_eval_spec_gates_rmse_with_distribution_guardrails() -> None:
    spec = load_eval_spec("anchored_shape_ab")
    assert (spec.control, spec.treatment) == ("dc_layered_defcon_minutes_v1", _RELEASED)
    assert spec.extra_arms == []
    assert spec.change.allow_multi_lever is False
    window = spec.window
    assert (window.seasons, window.from_gw, window.to_gw) == (["2024-25"], 1, 38)
    assert spec.protocol is None
    assert "2025-26 holdout" in window.note
    assert structural_eval_failures(spec) == []
    gate = spec.gate
    assert gate is not None
    assert gate.metric == "rmse"
    assert {g.metric: g.max_worsening for g in gate.guardrails} == {
        "log_haul": 0.002,
        "log_goal": 0.001,
    }
    assert spec.screen_metric is not None
    assert parse_screen_metric(spec.screen_metric) == gate_screen_metric(gate)
