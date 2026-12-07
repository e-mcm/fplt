"""LightGBM P(played) / P(≥60) minutes component (``lgbm_minutes``)."""

from __future__ import annotations

import pickle
import shutil
from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

import fplt.models.components.minutes  # noqa: F401 — registers components
import fplt.models.components.minutes.lgbm as lgbm_minutes
import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.eval_spec import load_eval_spec
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import (
    changed_slots,
    screen_candidates_for,
    screen_candidates_with_gate,
    screen_guardrails_for,
)
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.components.minutes.empirical_v2 import EmpiricalMinutesV2
from fplt.models.components.minutes.isotonic import played_and_long, rescale_minutes
from fplt.models.components.minutes.lgbm import LGBMMinutes
from fplt.models.distributions import MINUTE_BINS, MinutesDist
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import ModelSpec, get_component, get_model, load_model_specs
from fplt.models.spec_identity import without_data_sources as _undeclared
from fplt.schemas.predictions import PredictionSchema
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from tests.builders import build_league
from tests.unit.test_minutes_v2 import _SEASON, _kick, _spec, _store, _utc

_FEATURES = ["context@1", "rolling_form@2", "opponent_strength@1"]
_FAST = {
    "num_boost_round": 20,
    "num_leaves": 4,
    "min_child_samples": 1,
    "feature_fraction": 1.0,
    "bagging_fraction": 1.0,
    "bagging_freq": 0,
}
_CAMEO = (MINUTE_BINS > 0) & (MINUTE_BINS < 60)
_LONG = MINUTE_BINS >= 60
# (player, position, team, gw, minutes, starts) over GW1-7; GW8 is the target.
# 1 starts every game, 2 is a cameo sub, 3 is never used, 4 (other club)
# starts, 5 started every game but is now injured (chance 0).
_HISTORY = [
    (player, position, team, gw, minutes, int(minutes >= 60))
    for gw in range(1, 8)
    for player, position, team, minutes in [
        (1, "MID", 1, 90),
        (2, "MID", 1, 20),
        (3, "DEF", 1, 0),
        (4, "FWD", 2, 90),
        (5, "DEF", 1, 90),
    ]
]
_STATUS: dict[int, tuple[str, float | None]] = {
    1: ("a", 100.0),
    2: ("a", 100.0),
    3: ("a", 100.0),
    4: ("a", 100.0),
    5: ("i", 0.0),
}


def _lgbm_spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="lgbm_minutes_test",
        kind="lgbm_minutes",
        params={**_FAST, **params},
        features=_FEATURES,
        components={"base": _spec()},
    )


def _view(store: DataStore, gw: int = 8) -> PITView:
    return PITData(store).view(GWKey(_SEASON, gw))


def _keys(players: list[int], fixture: int = 8) -> pl.DataFrame:
    return pl.DataFrame({"player_key": players, "fixture_id": [fixture] * len(players)})


def _fitted(store: DataStore, **params: object) -> tuple[LGBMMinutes, PITView]:
    model = LGBMMinutes(_lgbm_spec(**params))
    view = _view(store)
    model.fit(view)
    return model, view


def _shape(pmf: np.ndarray, mask: np.ndarray) -> np.ndarray:
    block = pmf[:, mask]
    return block / block.sum(axis=1, keepdims=True)


@pytest.fixture
def league(tmp_path: Path) -> DataStore:
    return _store(tmp_path, stats=_HISTORY, status=_STATUS)


# --- bucket mapping -----------------------------------------------------------


def test_rescale_hits_targets_keeps_shapes_and_caps_long() -> None:
    keys = _keys([1, 2, 3])
    base = np.array(
        [
            [0.4, 0.1, 0.1, 0.0, 0.1, 0.1, 0.2],
            [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5],
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ]
    )
    dist = MinutesDist(keys, MINUTE_BINS, base)
    out = rescale_minutes(dist, np.array([0.9, 0.8, 0.7]), np.array([0.6, 1.2, 0.5]))
    played, long = played_and_long(out)
    assert np.allclose(out.pmf.sum(axis=1), 1.0)
    # Row 2: long target above played is capped; empty cameo group takes the
    # fallback shape. Row 3: a hard zero stays at 0 minutes.
    assert np.allclose(played, [0.9, 0.8, 0.0])
    assert np.allclose(long, [0.6, 0.8, 0.0])
    assert np.allclose(_shape(out.pmf[:1], _CAMEO), _shape(base[:1], _CAMEO))
    assert np.allclose(_shape(out.pmf[:1], _LONG), _shape(base[:1], _LONG))
    assert np.allclose(out.pmf[1, _CAMEO], 0.0)
    assert out.pmf[2, 0] == 1.0


def test_rescale_fallback_shape_when_a_group_gains_mass() -> None:
    dist = MinutesDist(_keys([1]), MINUTE_BINS, np.array([[0.5, 0.5, 0, 0, 0, 0, 0]]))
    out = rescale_minutes(dist, np.array([0.9]), np.array([0.6]))
    played, long = played_and_long(out)
    assert played[0] == pytest.approx(0.9)
    assert long[0] == pytest.approx(0.6)
    assert out.pmf[0, MINUTE_BINS == 90][0] > 0.0


def test_rescale_empty_dist_is_passthrough() -> None:
    empty = MinutesDist(_keys([]), MINUTE_BINS, np.zeros((0, len(MINUTE_BINS))))
    assert rescale_minutes(empty, np.zeros(0), np.zeros(0)) is empty


_PMF_ROWS = arrays(
    np.float64,
    st.tuples(st.integers(1, 6), st.just(len(MINUTE_BINS))),
    elements=st.floats(0.0, 1.0),
)


@settings(max_examples=60)
@given(pmf=_PMF_ROWS, data=st.data())
def test_rescaled_buckets_form_a_distribution(
    pmf: np.ndarray, data: st.DataObject
) -> None:
    pmf = pmf.copy()
    pmf[pmf.sum(axis=1) <= 0, 0] = 1.0
    rows = pmf.shape[0]
    unit = st.floats(-0.5, 1.5, allow_nan=False)
    played = np.asarray(data.draw(st.lists(unit, min_size=rows, max_size=rows)))
    long = np.asarray(data.draw(st.lists(unit, min_size=rows, max_size=rows)))
    dist = MinutesDist(_keys(list(range(rows))), MINUTE_BINS, pmf)
    out = rescale_minutes(dist, played, long)
    zero = 1.0 - out.pmf[:, 0]
    got_played, got_long = played_and_long(out)
    assert np.all(out.pmf >= 0.0)
    assert np.allclose(out.pmf.sum(axis=1), 1.0)
    assert np.all(got_long <= got_played + 1e-12)
    assert np.allclose(got_played, zero)
    hard = played_and_long(dist)[0] <= 0.0
    expected = np.where(hard, 0.0, np.clip(played, 0.0, 1.0))
    assert np.allclose(got_played, expected)


# --- component ----------------------------------------------------------------


def test_heads_order_players_and_respect_p60_le_played(league: DataStore) -> None:
    model, view = _fitted(league)
    dist = model.predict(view, _keys([1, 2, 3, 4]))
    played, long = played_and_long(dist)
    assert np.allclose(dist.pmf.sum(axis=1), 1.0)
    assert np.all(long <= played + 1e-12)
    assert long[0] > long[1]
    assert played[1] > played[2]
    assert played[0] > played[2]
    # The cameo sub and the unused player are not starters.
    assert long[0] > 0.5
    assert long[1] < 0.5
    # Narrower key dtypes from a caller join the same scores.
    narrow = model.predict(view, _keys([1, 2, 3, 4]).cast(pl.Int32))
    assert np.array_equal(narrow.pmf, dist.pmf)


def test_within_bucket_shape_comes_from_the_base(league: DataStore) -> None:
    model, view = _fitted(league)
    keys = _keys([1, 2])
    base = EmpiricalMinutesV2(_spec())
    base.fit(view)
    want = base.predict(view, keys).pmf
    got = model.predict(view, keys).pmf
    for mask in (_CAMEO, _LONG):
        has = (want[:, mask].sum(axis=1) > 0) & (got[:, mask].sum(axis=1) > 0)
        assert has.any()
        assert np.allclose(_shape(got[has], mask), _shape(want[has], mask))


def test_hard_zero_stays_zero(league: DataStore) -> None:
    model, view = _fitted(league)
    dist = model.predict(view, _keys([5, 1]))
    assert dist.pmf[0, 0] == 1.0
    assert dist.pmf[1, 0] < 1.0


def test_new_player_keeps_the_base_until_min_history(tmp_path: Path) -> None:
    """Regression (2025-26 GW1 smoke): debutants read as unused squad players.

    With no visible appearance the zero-filled form matches the never-used
    player 3, so the heads put the debutant near 0 (GW1 smoke: 0.13 vs 0.42
    realised for new players). ``min_history`` hands those rows to the base.
    """
    store = _store(
        tmp_path,
        stats=_HISTORY,
        status={**_STATUS, 9: ("a", 100.0)},
        extra_players=[(9, "MID", 1)],
    )
    keys = _keys([9, 1])
    model, view = _fitted(store)
    dist = model.predict(view, keys)
    base = EmpiricalMinutesV2(_spec())
    base.fit(view)
    want = base.predict(view, keys).pmf
    assert np.allclose(dist.pmf[0], want[0])
    assert not np.allclose(dist.pmf[1], want[1])
    # min_history 0 always uses the heads, debutants included.
    heads_only, _ = _fitted(store, min_history=0)
    scored = heads_only.predict(view, keys)
    played, long = played_and_long(scored)
    assert np.isfinite(scored.pmf).all()
    assert 0.0 <= long[0] <= played[0] <= 1.0
    assert not np.allclose(scored.pmf[0], want[0])
    assert np.allclose(scored.pmf[1], dist.pmf[1])
    # A threshold above the history length hands every row to the base.
    strict, _ = _fitted(store, min_history=8)
    assert np.allclose(strict.predict(view, keys).pmf, want)


def test_double_gameweek_rows_and_one_matrix_per_gameweek(
    league: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    second = league.read("fixtures").filter(pl.col("gw") == 8)
    league.write(
        "fixtures",
        _utc(
            second.with_columns(
                pl.lit(9, dtype=second["fixture_id"].dtype).alias("fixture_id"),
                pl.lit(_kick(8) + timedelta(days=3)).alias("kickoff_time"),
            )
        ),
    )
    model, view = _fitted(league)
    calls: list[GWKey] = []
    real = lgbm_minutes.build_feature_matrix

    def counting(v: PITView, features: list[str], horizon: list[GWKey]):
        calls.extend(horizon)
        return real(v, features, horizon)

    monkeypatch.setattr(lgbm_minutes, "build_feature_matrix", counting)
    first = model.predict(view, _keys([1, 2], fixture=8))
    other = model.predict(view, _keys([1, 2], fixture=9))
    both = model.predict(
        view, pl.DataFrame({"player_key": [1, 1], "fixture_id": [8, 9]})
    )
    assert calls == [GWKey(_SEASON, 8)]
    assert both.pmf.shape == (2, len(MINUTE_BINS))
    assert np.allclose(both.pmf[0], first.pmf[0])
    assert np.allclose(both.pmf[1], other.pmf[0])
    # A new view (another deadline) drops the memo.
    model.predict(_view(league, 7), _keys([1], fixture=8))
    assert calls == [GWKey(_SEASON, 8), GWKey(_SEASON, 8)]


def test_blank_gameweek_and_unknown_fixture(league: DataStore) -> None:
    model, view = _fitted(league)
    empty = model.predict(view, _keys([]))
    assert empty.pmf.shape == (0, len(MINUTE_BINS))
    # No fixture row: the heads have nothing to score, so the base PMF stays.
    base = EmpiricalMinutesV2(_spec())
    base.fit(view)
    unknown = _keys([1], fixture=99)
    assert np.allclose(
        model.predict(view, unknown).pmf, base.predict(view, unknown).pmf
    )
    # A gameweek without fixtures scores no rows.
    scored = model._score(view, GWKey(_SEASON, 30))  # pyright: ignore[reportPrivateUsage]
    assert scored.is_empty()
    assert scored.columns == ["player_key", "fixture_id", "p_played", "p_60"]


def test_cold_start_returns_the_base(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_HISTORY, status=_STATUS)
    early = PITData(store).view(GWKey(_SEASON, 1))
    model = LGBMMinutes(_lgbm_spec())
    model.fit(early)
    base = EmpiricalMinutesV2(_spec())
    base.fit(early)
    keys = _keys([1, 2], fixture=1)
    assert np.allclose(model.predict(early, keys).pmf, base.predict(early, keys).pmf)


def test_single_class_labels_fall_back_to_the_prior(tmp_path: Path) -> None:
    starters = [row for row in _HISTORY if row[0] in (1, 4)]
    store = _store(tmp_path, stats=starters, status=_STATUS)
    model, view = _fitted(store)
    played, long = played_and_long(model.predict(view, _keys([1, 4])))
    assert np.allclose(played, 1.0)
    assert np.allclose(long, 1.0)


def test_pickle_round_trip_and_determinism(league: DataStore) -> None:
    model, view = _fitted(league)
    keys = _keys([1, 2, 3, 4])
    before = model.predict(view, keys).pmf
    restored = pickle.loads(pickle.dumps(model))
    assert restored._memo == {}  # pyright: ignore[reportPrivateUsage]
    assert np.array_equal(restored.predict(view, keys).pmf, before)
    again, _ = _fitted(league)
    assert np.array_equal(again.predict(view, keys).pmf, before)


def test_rows_after_the_cutoff_do_not_change_predictions(
    league: DataStore,
) -> None:
    model, view = _fitted(league)
    keys = _keys([1, 2, 3, 4])
    before = model.predict(view, keys).pmf
    late = view.cutoff + timedelta(days=1)
    stats = league.read("player_fixture_stats")
    leak = stats.filter(pl.col("gw") <= 3).with_columns(
        pl.lit(0, dtype=stats["minutes"].dtype).alias("minutes"),
        pl.lit(late).alias("available_at"),
    )
    league.write("player_fixture_stats", _utc(leak))
    again, rerun = _fitted(league)
    assert np.array_equal(again.predict(rerun, keys).pmf, before)


def test_errors(league: DataStore) -> None:
    with pytest.raises(ValueError, match="components.base"):
        LGBMMinutes(ModelSpec(name="x", kind="lgbm_minutes", features=_FEATURES))
    with pytest.raises(ValueError, match="features"):
        LGBMMinutes(
            ModelSpec(name="x", kind="lgbm_minutes", components={"base": _spec()})
        )
    with pytest.raises(ValueError, match="num_leaves"):
        LGBMMinutes(_lgbm_spec(num_leaves=1))
    with pytest.raises(ValueError, match="extra"):
        LGBMMinutes(_lgbm_spec(objective="regression"))
    with pytest.raises(RuntimeError, match="fit"):
        LGBMMinutes(_lgbm_spec()).predict(_view(league), _keys([1]))


# --- availability gate (apply_availability_gate) -------------------------------


def test_gate_scales_the_heads_by_the_base_flag(tmp_path: Path) -> None:
    """Regression: v1's heads ignored a live doubtful flag.

    Player 1 starts every game but is flagged 50%. Without the gate the heads
    keep the history-only P(played); with it both heads carry the base's gate.
    """
    store = _store(tmp_path, stats=_HISTORY, status={**_STATUS, 1: ("d", 50.0)})
    keys = _keys([1, 2, 4])
    plain, view = _fitted(store)
    gated, _ = _fitted(store, apply_availability_gate=True)
    gate = gated._base.availability_gates(view, keys)  # pyright: ignore[reportPrivateUsage]
    assert gate[0] < 1.0
    assert np.allclose(gate[1:], 1.0)
    want_played, want_long = played_and_long(plain.predict(view, keys))
    got_played, got_long = played_and_long(gated.predict(view, keys))
    assert np.allclose(got_played, want_played * gate)
    assert np.allclose(got_long, np.minimum(want_long * gate, got_played))
    assert got_played[0] < want_played[0]


@pytest.mark.parametrize("chance", [100.0, None])
def test_gate_is_identity_without_flags(tmp_path: Path, chance: float | None) -> None:
    """v2 == v1 where nobody is flagged (history has no flags), so v1's
    walk-forward evidence carries over to the gated spec."""
    status: dict[int, tuple[str, float | None]] = {
        player: ("a", chance) for player in (1, 2, 3, 4, 5)
    }
    store = _store(tmp_path, stats=_HISTORY, status=status)
    keys = _keys([1, 2, 3, 4, 5])
    plain, view = _fitted(store)
    gated, _ = _fitted(store, apply_availability_gate=True)
    assert np.array_equal(
        gated._base.availability_gates(view, keys),  # pyright: ignore[reportPrivateUsage]
        np.ones(5),
    )
    assert np.array_equal(gated.predict(view, keys).pmf, plain.predict(view, keys).pmf)


def test_hard_zero_stays_zero_with_the_gate(league: DataStore) -> None:
    model, view = _fitted(league, apply_availability_gate=True)
    dist = model.predict(view, _keys([5, 1]))
    assert dist.pmf[0, 0] == 1.0
    assert dist.pmf[1, 0] < 1.0


class _NoGateBase:
    """A minutes component without ``availability_gates``."""

    def __init__(self, inner: EmpiricalMinutesV2) -> None:
        self._inner = inner

    def fit(self, view: PITView) -> None:
        self._inner.fit(view)

    def predict(self, view: PITView, keys: pl.DataFrame) -> MinutesDist:
        return self._inner.predict(view, keys)


def test_gate_needs_a_base_with_availability_gates(league: DataStore) -> None:
    model = LGBMMinutes(_lgbm_spec(apply_availability_gate=True))
    model._base = _NoGateBase(EmpiricalMinutesV2(_spec()))  # pyright: ignore[reportPrivateUsage]
    view = _view(league)
    model.fit(view)
    with pytest.raises(TypeError, match="availability_gates"):
        model.predict(view, _keys([1]))


def test_availability_gates_errors_and_empty(league: DataStore) -> None:
    base = EmpiricalMinutesV2(_spec())
    view = _view(league)
    with pytest.raises(RuntimeError, match="fit"):
        base.availability_gates(view, _keys([1]))
    base.fit(view)
    assert base.availability_gates(view, _keys([])).shape == (0,)
    gates = base.availability_gates(view, _keys([1, 5]))
    assert gates.tolist() == [1.0, 0.0]


# --- specs ----------------------------------------------------------------------


def test_specs_load_register_and_swap_only_the_minutes_slot() -> None:
    specs = load_model_specs()
    assert get_component("lgbm_minutes") is LGBMMinutes
    component = specs["lgbm_minutes_v1"]
    assert component.features == _FEATURES
    assert component.components["base"].kind == "empirical_minutes_v2"
    treatment = specs["dc_layered_lgbm_minutes_v1"]
    control = specs["dc_layered_defcon_minutes_v1"]
    assert treatment.params == control.params
    assert treatment.params["mc_backend"] == "native"
    for slot in ("score", "involvement", "other"):
        assert treatment.components[slot] == control.components[slot]
    minutes = treatment.components["minutes"]
    # Until the composites declare data_sources (F1 step 28), compare
    # the standalone spec without its declarations.
    assert minutes.model_dump() == _undeclared(component).model_dump()
    assert (
        minutes.components["base"].model_dump()
        == control.components["minutes"].model_dump()
    )


def test_v2_spec_is_v1_plus_the_availability_gate() -> None:
    specs = load_model_specs()
    v1, v2 = specs["dc_layered_lgbm_minutes_v1"], specs["dc_layered_lgbm_minutes_v2"]
    assert v2.params == v1.params
    for slot in ("score", "involvement", "other"):
        assert v2.components[slot] == v1.components[slot]
    old, new = v1.components["minutes"], v2.components["minutes"]
    assert new.name == "lgbm_minutes_v2"
    assert new.params == {**old.params, "apply_availability_gate": True}
    assert "apply_availability_gate" not in old.params
    assert new.model_dump(exclude={"name", "params"}) == old.model_dump(
        exclude={"name", "params"}
    )


def test_required_tables_cover_training_and_feature_inputs() -> None:
    tables = required_tables(load_model_specs()["dc_layered_lgbm_minutes_v1"])
    assert {"players", "fixtures", "player_status", "player_fixture_stats"} <= tables
    assert "predicted_lineups" in tables  # from the base minutes component


@pytest.mark.skipif(not native_kernel_available(), reason="fplt-mc wheel missing")
def test_full_spec_predicts_on_a_synthetic_league(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path / "league"))
    spec = load_model_specs()["dc_layered_lgbm_minutes_v1"]
    spec = spec.model_copy(update={"params": {**spec.params, "n_sims": 40}})
    model = get_model(spec.kind)(spec)
    view = PITData(store).view(GWKey("2024-25", 1))
    model.fit(view)
    frame = model.predict(view, [GWKey("2024-25", 1), GWKey("2024-25", 2)])
    PredictionSchema.validate(frame)
    assert frame.height == 4
    assert (frame["p_60"] <= frame["p_played"]).all()
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = get_model(spec.kind).load(dest, spec)
    again = loaded.predict(view, [GWKey("2024-25", 1), GWKey("2024-25", 2)])
    assert again.sort(["fixture_id", "player_key"]).equals(
        frame.sort(["fixture_id", "player_key"])
    )
    shutil.rmtree(dest)


def test_eval_spec_confirm_protocol_gate_and_minutes_screen() -> None:
    spec = load_eval_spec("lgbm_minutes_ab")
    assert (spec.control, spec.treatment) == (
        "dc_layered_defcon_minutes_v1",
        "dc_layered_lgbm_minutes_v1",
    )
    assert spec.protocol == "confirm"
    assert spec.confirm_window is not None
    window, confirm = spec.window, spec.confirm_window
    assert (window.seasons, window.from_gw, window.to_gw) == (["2025-26"], 1, 19)
    assert (confirm.season, confirm.from_gw, confirm.to_gw) == ("2025-26", 20, 38)
    assert structural_eval_failures(spec) == []
    assert spec.gate is not None
    assert spec.gate.metrics() == ("rmse", "log_played", "log_60", "brier_60")
    specs = load_model_specs()
    slots = changed_slots(specs[spec.control], specs[spec.treatment])
    assert slots == frozenset({"minutes"})
    # No screen_metric: the RMSE gate screens first and the minutes slot
    # guardrail (components/log_60) still applies.
    candidates = screen_candidates_with_gate(screen_candidates_for(slots), spec.gate)
    assert candidates[0] == ("prediction", "mse_mean")
    assert screen_guardrails_for(candidates) == (("components", "log_60"),)
