"""Mean-anchored layered model (model-review A1a)."""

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
import fplt.models.ensemble  # noqa: F401 — registers dc_layered_anchored
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.composite import CompositePredictor
from fplt.models.ensemble.anchored import (
    AnchorCalibration,
    AnchoredLayeredPredictor,
    anchor_ratios,
    rescale_points,
)
from fplt.models.predictions import prediction_frame
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import ModelSpec, get_model, load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.models.universe import player_fixtures
from fplt.schemas.predictions import PredictionSchema
from fplt.schemas.scenarios import PredictionSampleSchema
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from fplt.utils.rng import paired_eval_seed
from tests.builders import add_declared_sources, build_league

_AS_OF = GWKey("2024-25", 1)
_KEYS = ["player_key", "fixture_id"]
_WIDE = AnchorCalibration(
    strength=1.0, min_ratio=1e-6, max_ratio=1e6, min_layered_xpts=1e-9
)
_EVENT_COLS = ["p_played", "p_60", "p_goal", "p_assist", "p_cs"]


def _spec(backend: str = "python", **anchor: float) -> ModelSpec:
    base = load_model_specs()["dc_layered_anchored_v1"]
    params = {**base.params, "n_sims": 200, "mc_backend": backend, **anchor}
    return base.model_copy(update={"params": params})


class _StubAnchor:
    """Anchor returning fixed ``xpts`` per player (no fit)."""

    def __init__(self, by_player: dict[int, float]) -> None:
        self.by_player = by_player
        self.fitted_on: list[GWKey] = []

    def fit(self, view: PITView) -> None:
        self.fitted_on.append(view.as_of)

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        rows = player_fixtures(view, horizon)
        values = pl.col("player_key").replace_strict(
            self.by_player, default=0.0, return_dtype=pl.Float64
        )
        spec = ModelSpec(name="stub", kind="stub")
        null = pl.lit(None)
        return prediction_frame(spec, view.as_of, rows, values, null, null, null)


# Plain dc_layered_v4 components, fitted once per module.
_LAYERS: dict[str, Any] = {}


def _plain_spec() -> ModelSpec:
    """``dc_layered_v4`` at this file's sim count."""
    plain = load_model_specs()["dc_layered_v4"]
    return plain.model_copy(update={"params": {**plain.params, "n_sims": 200}})


def _fitted(
    store: DataStore, spec: ModelSpec, anchor: _StubAnchor | None = None
) -> tuple[AnchoredLayeredPredictor, PITView]:
    """Fit ``spec`` on ``store``, reusing the module's layered components.

    A stub anchor is installed before ``fit`` so the direct model is not
    trained and thrown away. Save/load fits a fresh model itself.
    """
    view = PITData(store).view(_AS_OF)
    model = AnchoredLayeredPredictor(spec)
    if anchor is not None:
        model._anchor = anchor
    precomputed = _LAYERS.get("pre") if id(store) == _LAYERS.get("store_id") else None
    model.fit(view, precomputed=precomputed)
    return model, view


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """One builder league. These tests only read it."""
    return add_declared_sources(
        build_league(DataStore(tmp_path_factory.mktemp("league")))
    )


@pytest.fixture(scope="module", autouse=True)
def _fit_plain_layers(league: DataStore) -> Any:
    """Fit ``dc_layered_v4`` once and share its components."""
    plain_spec = _plain_spec()
    anchored = _spec()
    for slot in ("score", "minutes", "involvement", "other"):
        if spec_hash(plain_spec.components[slot]) != spec_hash(
            anchored.components[slot]
        ):
            raise AssertionError(f"{slot} spec drifted from the anchored model")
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


# --- calibration maths -------------------------------------------------------


def test_from_params_reads_the_released_spec() -> None:
    cal = AnchorCalibration.from_params(
        load_model_specs()["dc_layered_anchored_v1"].params
    )
    assert cal == AnchorCalibration(
        strength=1.0, min_ratio=0.5, max_ratio=2.0, min_layered_xpts=0.2
    )


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("anchor_strength", None, "must be a number"),
        ("anchor_strength", True, "must be a number"),
        ("anchor_strength", 1.5, r"\[0, 1\]"),
        ("anchor_min_ratio", 0.0, r"\(0, 1\]"),
        ("anchor_min_ratio", 1.2, r"\(0, 1\]"),
        ("anchor_max_ratio", 0.9, ">= 1"),
        ("anchor_min_layered_xpts", 0.0, "> 0"),
    ],
)
def test_from_params_rejects_bad_values(key: str, value: object, match: str) -> None:
    params = {
        "anchor_strength": 1.0,
        "anchor_min_ratio": 0.5,
        "anchor_max_ratio": 2.0,
        "anchor_min_layered_xpts": 0.2,
        key: value,
    }
    with pytest.raises(ValueError, match=match):
        AnchorCalibration.from_params(params)


def test_ratios_match_the_anchor_mean_when_unclipped() -> None:
    points = np.array([[0.0, 2.0, 6.0, 0.0], [1.0, 1.0, 2.0, 0.0]])
    minutes = np.array([[0, 90, 90, 0], [30, 90, 90, 0]])
    anchor = np.array([3.0, 0.5])
    ratios = anchor_ratios(points, minutes, anchor, _WIDE)
    rescaled = rescale_points(points, minutes, ratios)
    np.testing.assert_allclose(rescaled.mean(axis=1), anchor)
    np.testing.assert_allclose(ratios, [1.5, 0.5])


def test_strength_moves_part_of_the_gap() -> None:
    points = np.array([[2.0, 2.0]])
    minutes = np.array([[90, 90]])
    half = AnchorCalibration(0.5, 1e-6, 1e6, 1e-9)
    ratios = anchor_ratios(points, minutes, np.array([4.0]), half)
    np.testing.assert_allclose(ratios, [1.5])  # target 3 = 2 + 0.5 × (4 − 2)


def test_ratios_clip_and_skip() -> None:
    points = np.array([[4.0, 4.0], [4.0, 4.0], [0.1, 0.0], [4.0, 4.0], [-1.0, -1.0]])
    minutes = np.full((5, 2), 90)
    anchor = np.array([40.0, -3.0, 5.0, np.nan, 2.0])
    cal = AnchorCalibration(1.0, 0.5, 2.0, 0.2)
    ratios = anchor_ratios(points, minutes, anchor, cal)
    # clip high, clip low, below floor, missing anchor, negative layered mean
    np.testing.assert_allclose(ratios, [2.0, 0.5, 1.0, 1.0, 1.0])


def test_ratios_on_empty_planes_are_ones() -> None:
    assert anchor_ratios(
        np.zeros((0, 5)), np.zeros((0, 5)), np.zeros(0), _WIDE
    ).shape == (0,)
    np.testing.assert_array_equal(
        anchor_ratios(np.zeros((2, 0)), np.zeros((2, 0)), np.ones(2), _WIDE), [1.0, 1.0]
    )


def test_zero_minute_sims_keep_their_points() -> None:
    points = np.array([[0.0, 3.0, 0.5]])
    minutes = np.array([[0, 90, 0]])
    rescaled = rescale_points(points, minutes, np.array([2.0]))
    np.testing.assert_array_equal(rescaled, [[0.0, 6.0, 0.5]])


@given(
    st.lists(
        st.tuples(st.integers(0, 90), st.floats(0.0, 20.0)), min_size=2, max_size=30
    ),
    st.floats(0.05, 15.0),
    st.floats(0.0, 1.0),
)
def test_rescale_hits_the_target_and_never_touches_benched_sims(
    draws: list[tuple[int, float]], anchor: float, strength: float
) -> None:
    minutes = np.array([[m for m, _ in draws]])
    # FPL scores 0 without minutes; keep that structure in the draws.
    points = np.array([[p if m > 0 else 0.0 for m, p in draws]])
    cal = AnchorCalibration(strength, 1e-6, 1e6, 1e-3)
    ratios = anchor_ratios(points, minutes, np.array([anchor]), cal)
    rescaled = rescale_points(points, minutes, ratios)
    assert np.all(rescaled[minutes == 0] == points[minutes == 0])
    assert np.all((rescaled >= 0.0) == (points >= 0.0))
    layered = points.mean()
    if layered >= 1e-3:
        expected = layered + strength * (anchor - layered)
        np.testing.assert_allclose(rescaled.mean(), expected, rtol=1e-9, atol=1e-9)
    else:
        assert ratios[0] == 1.0


# --- spec and construction ---------------------------------------------------


def test_released_spec_is_production_layered_plus_lgbm_direct_v2() -> None:
    specs = load_model_specs()
    spec = specs["dc_layered_anchored_v1"]
    native = specs["dc_layered_v4_native"]
    assert spec.kind == "dc_layered_anchored"
    assert spec.components["anchor"] == specs["lgbm_direct_v2"]
    layered = {k: v for k, v in spec.components.items() if k != "anchor"}
    assert layered == native.components
    plain = {k: v for k, v in spec.params.items() if not k.startswith("anchor_")}
    assert plain == native.params
    assert get_model("dc_layered_anchored") is AnchoredLayeredPredictor


def test_construction_rejects_missing_or_layered_anchor() -> None:
    spec = _spec()
    no_anchor = {k: v for k, v in spec.components.items() if k != "anchor"}
    with pytest.raises(ValueError, match="anchor"):
        AnchoredLayeredPredictor(spec.model_copy(update={"components": no_anchor}))
    layered_anchor = {**spec.components, "anchor": load_model_specs()["dc_layered_v4"]}
    with pytest.raises(ValueError, match="direct predictor"):
        AnchoredLayeredPredictor(spec.model_copy(update={"components": layered_anchor}))
    with pytest.raises(ValueError, match="anchor_strength"):
        AnchoredLayeredPredictor(_spec(anchor_strength=2.0))


def test_required_tables_cover_layered_and_anchor_inputs() -> None:
    specs = load_model_specs()
    tables = required_tables(specs["dc_layered_anchored_v1"])
    assert required_tables(specs["dc_layered_v4"]) <= tables
    assert required_tables(specs["lgbm_direct_v2"]) <= tables


# --- predict / sample --------------------------------------------------------


def test_unfitted_model_refuses_to_predict_or_sample(league: DataStore) -> None:
    view = PITData(league).view(_AS_OF)
    model = AnchoredLayeredPredictor(_spec())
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


def test_fit_fits_the_anchor_on_the_same_view(league: DataStore) -> None:
    view = PITData(league).view(_AS_OF)
    model = AnchoredLayeredPredictor(_spec())
    stub = _StubAnchor({})
    model._anchor = stub
    model.fit(view)
    assert stub.fitted_on == [_AS_OF]
    assert model.anchor_model is stub


def test_strength_zero_is_the_plain_layered_model(league: DataStore) -> None:
    spec = _spec(anchor_strength=0.0)
    model, view = _fitted(league, spec, _StubAnchor({100: 9.0, 200: 9.0}))
    plain = _LAYERS["plain"]
    with paired_eval_seed(11):
        got = model.predict(view, [_AS_OF]).sort(_KEYS)
        want = plain.predict(view, [_AS_OF]).sort(_KEYS)
    cols = ["xpts", "xpts_sd", "p_haul", *_EVENT_COLS]
    assert got.select(cols).equals(want.select(cols))


def test_full_strength_matches_the_anchor_and_keeps_event_probs(
    league: DataStore,
) -> None:
    anchor = _StubAnchor({100: 4.0, 200: 1.5})
    full, view = _fitted(
        league, _spec(anchor_min_ratio=0.01, anchor_max_ratio=50.0), anchor
    )
    off, _ = _fitted(league, _spec(anchor_strength=0.0), anchor)
    with paired_eval_seed(3):
        got = full.predict(view, [_AS_OF]).sort(_KEYS)
        base = off.predict(view, [_AS_OF]).sort(_KEYS)
    PredictionSchema.validate(got)
    np.testing.assert_allclose(got["xpts"].to_numpy(), [4.0, 1.5])
    assert got.select(_EVENT_COLS).equals(base.select(_EVENT_COLS))
    ratio = got["xpts"].to_numpy() / base["xpts"].to_numpy()
    np.testing.assert_allclose(got["xpts_sd"].to_numpy(), base["xpts_sd"] * ratio)


def test_all_zero_anchor_skips_calibration_with_a_warning(
    league: DataStore, caplog: pytest.LogCaptureFixture
) -> None:
    zero, view = _fitted(league, _spec(), _StubAnchor({}))
    off, _ = _fitted(league, _spec(anchor_strength=0.0), _StubAnchor({}))
    with caplog.at_level(logging.WARNING), paired_eval_seed(5):
        got = zero.predict(view, [_AS_OF]).sort(_KEYS)
        want = off.predict(view, [_AS_OF]).sort(_KEYS)
    assert got["xpts"].equals(want["xpts"])
    assert any("calibration skipped" in r.getMessage() for r in caplog.records)


def test_samples_carry_the_same_rescale(league: DataStore) -> None:
    anchor = _StubAnchor({100: 4.0, 200: 1.5})
    full, view = _fitted(
        league, _spec(anchor_min_ratio=0.01, anchor_max_ratio=50.0), anchor
    )
    off, _ = _fitted(league, _spec(anchor_strength=0.0), anchor)
    with paired_eval_seed(9):
        got = full.sample(view, [_AS_OF], 300)
        base = off.sample(view, [_AS_OF], 300)
    PredictionSampleSchema.validate(got)
    joined = got.join(base, on=["player_key", "fixture_id", "sim"], suffix="_base")
    assert joined["minutes"].equals(joined["minutes_base"])
    benched = joined.filter(pl.col("minutes") == 0)
    assert benched["points"].equals(benched["points_base"])
    means = got.group_by("player_key").agg(pl.col("points").mean()).sort("player_key")
    np.testing.assert_allclose(means["points"].to_numpy(), [4.0, 1.5])


def test_save_load_restores_the_anchor(league: DataStore, tmp_path: Path) -> None:
    spec = _spec()
    view = PITData(league).view(_AS_OF)
    model = AnchoredLayeredPredictor(spec)
    model.fit(view)
    dest = tmp_path / "artifact"
    model.save(dest)
    assert (dest / "anchor" / "spec.json").is_file()
    loaded = AnchoredLayeredPredictor.load(dest, spec)
    assert type(loaded.anchor_model) is type(model.anchor_model)
    first = model.predict(view, [_AS_OF]).sort(_KEYS)
    assert loaded.predict(view, [_AS_OF]).sort(_KEYS).equals(first)


@pytest.mark.skipif(not native_kernel_available(), reason="fplt-mc wheel missing")
def test_native_backend_rescales_sample_planes(league: DataStore) -> None:
    anchor = _StubAnchor({100: 4.0, 200: 1.5})
    model, view = _fitted(
        league, _spec("native", anchor_min_ratio=0.01, anchor_max_ratio=50.0), anchor
    )
    got: Any = model.predict(view, [_AS_OF]).sort(_KEYS)
    np.testing.assert_allclose(got["xpts"].to_numpy(), [4.0, 1.5])
    samples = model.sample(view, [_AS_OF], 50)
    assert samples.height == 2 * 50
