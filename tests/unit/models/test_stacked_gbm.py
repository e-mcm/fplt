"""Stacked residual model (model-review A1b)."""

from __future__ import annotations

import logging
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

import fplt.models.composite  # noqa: F401 — registers dc_layered
import fplt.models.direct  # noqa: F401 — registers lgbm_direct
import fplt.models.ensemble  # noqa: F401 — registers stacked_gbm
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.features.form import FEATURE_COLUMNS
from fplt.models.composite import CompositePredictor
from fplt.models.ensemble.stacked import (
    LAYERED_COLUMNS,
    StackedGBMPredictor,
    _labels,
    _past_gameweeks,
    _team_lambdas,
)
from fplt.models.spec import ModelSpec, get_model, load_model_specs
from fplt.schemas.predictions import PredictionSchema
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from fplt.utils.rng import paired_eval_seed
from tests.builders import add_declared_sources, build_league
from tests.reference_fit import copy_store

_GW1 = GWKey("2024-25", 1)
_GW2 = GWKey("2024-25", 2)
_KEYS = ["player_key", "fixture_id"]
_MEMBER = "dc_layered_v4_native"


def _member() -> ModelSpec:
    member = load_model_specs()["stacked_gbm_v1"].components[_MEMBER]
    params = {**member.params, "n_sims": 60, "mc_backend": "python"}
    return member.model_copy(update={"params": params})


def _spec(**params: object) -> ModelSpec:
    base = load_model_specs()["stacked_gbm_v1"]
    merged = {
        **base.params,
        "min_train_rows": 1,
        "num_boost_round": 5,
        "min_child_samples": 1,
        **params,
    }
    return base.model_copy(
        update={"components": {_MEMBER: _member()}, "params": merged}
    )


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """One builder league for the module. Tests that write copy it first."""
    return add_declared_sources(
        build_league(DataStore(tmp_path_factory.mktemp("league")))
    )


@pytest.fixture(scope="module")
def layered_reference(league: DataStore) -> dict[GWKey, pl.DataFrame]:
    """Layered member predictions at GW1 and GW2, fitted once."""
    return {gw: _layered(league, gw) for gw in (_GW1, _GW2)}


@pytest.fixture(scope="module")
def stacked_reference(
    league: DataStore,
) -> dict[GWKey, tuple[StackedGBMPredictor, pl.DataFrame]]:
    """Default stacked fit at GW1 and GW2. Save/load and walk-forward fit again."""
    return {gw: _fit_predict(league, _spec(), gw) for gw in (_GW1, _GW2)}


def _fit_predict(
    store: DataStore, spec: ModelSpec, as_of: GWKey
) -> tuple[StackedGBMPredictor, pl.DataFrame]:
    view = PITData(store).view(as_of)
    model = StackedGBMPredictor(spec)
    with paired_eval_seed(7):
        model.fit(view)
        frame = model.predict(view, [as_of]).sort(_KEYS)
    return model, frame


def _layered(store: DataStore, as_of: GWKey) -> pl.DataFrame:
    view = PITData(store).view(as_of)
    model = CompositePredictor(_member())
    with paired_eval_seed(7):
        model.fit(view)
        return model.predict(view, [as_of]).sort(_KEYS)


# --- spec and construction ---------------------------------------------------


def test_released_spec_stacks_the_production_layered_model() -> None:
    specs = load_model_specs()
    spec = specs["stacked_gbm_v1"]
    assert spec.kind == "stacked_gbm"
    assert spec.components == {_MEMBER: specs[_MEMBER]}
    assert "members" not in spec.params
    assert spec.features == specs["lgbm_direct_v2"].features
    assert set(spec.params["layered_columns"]) == set(LAYERED_COLUMNS)
    assert get_model("stacked_gbm") is StackedGBMPredictor


def test_required_tables_cover_member_features_and_labels() -> None:
    specs = load_model_specs()
    tables = required_tables(specs["stacked_gbm_v1"])
    assert required_tables(specs["dc_layered_v4"]) <= tables
    assert required_tables(specs["lgbm_direct_v2"]) <= tables
    assert "player_fixture_stats" in tables


def test_construction_rejects_bad_specs() -> None:
    spec = _spec()
    two = {_MEMBER: _member(), "other": _member()}
    with pytest.raises(ValueError, match="exactly one"):
        StackedGBMPredictor(spec.model_copy(update={"components": two}))
    direct = {"lgbm_direct_v2": load_model_specs()["lgbm_direct_v2"]}
    with pytest.raises(ValueError, match="layered"):
        StackedGBMPredictor(spec.model_copy(update={"components": direct}))


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        ("stack_gws", 0, "stack_gws"),
        ("stack_gws", True, "stack_gws"),
        ("min_train_rows", "10", "min_train_rows"),
        ("layered_columns", [], "non-empty"),
        ("layered_columns", ["xpts", "nope"], "unknown"),
        ("layered_columns", ["xpts", "xpts"], "repeat"),
    ],
)
def test_construction_rejects_bad_params(key: str, value: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        StackedGBMPredictor(_spec(**{key: value}))


def test_missing_lightgbm_keys_are_rejected() -> None:
    spec = _spec()
    params = {k: v for k, v in spec.params.items() if k != "learning_rate"}
    with pytest.raises(ValueError, match="learning_rate"):
        StackedGBMPredictor(spec.model_copy(update={"params": params}))


# --- helpers -------------------------------------------------------------------


def test_labels_are_the_latest_visible_points(league: DataStore) -> None:
    labels = _labels(PITData(league).view(_GW2)).sort("player_key")
    # The 40-point correction lands after the GW2 deadline: invisible here.
    assert labels["total_points"].to_list() == [8.0, 2.0]
    assert _labels(PITData(league).view(_GW1)).is_empty()


def test_past_gameweeks_take_the_latest_before_as_of(league: DataStore) -> None:
    view = PITData(league).view(_GW2)
    labels = pl.DataFrame(
        {
            "season": ["2023-24", "2023-24", "2024-25", "2024-25"],
            "gw": [37, 38, 1, 2],
            "player_key": [1, 1, 1, 1],
        }
    )
    assert _past_gameweeks(view, labels, 2) == [
        GWKey("2023-24", 38),
        GWKey("2024-25", 1),
    ]
    assert _past_gameweeks(view, labels, 10)[0] == GWKey("2023-24", 37)
    assert _past_gameweeks(view, labels.clear(), 3) == []


# --- fit / predict -------------------------------------------------------------


def test_predict_before_fit_raises(league: DataStore) -> None:
    with pytest.raises(RuntimeError, match="fit"):
        StackedGBMPredictor(_spec()).predict(PITData(league).view(_GW1), [_GW1])


def test_empty_horizon_gives_an_empty_frame(
    league: DataStore,
    stacked_reference: dict[GWKey, tuple[StackedGBMPredictor, pl.DataFrame]],
) -> None:
    model, _ = stacked_reference[_GW1]
    assert model.predict(PITData(league).view(_GW1), [GWKey("2024-25", 30)]).is_empty()


def test_no_history_falls_back_to_layered_xpts(
    league: DataStore,
    layered_reference: dict[GWKey, pl.DataFrame],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The log line is emitted by this fit, so it stays fresh.
    with caplog.at_level(logging.INFO):
        model, got = _fit_predict(league, _spec(), _GW1)
    assert model.train_rows == 0
    assert any("min_train_rows" in r.getMessage() for r in caplog.records)
    want = layered_reference[_GW1]
    PredictionSchema.validate(got)
    np.testing.assert_allclose(got["xpts"].to_numpy(), want["xpts"].to_numpy())
    for column in ("p_played", "p_60", "p_goal", "p_assist", "p_cs"):
        assert got[column].equals(want[column])
    assert got["xpts_sd"].is_null().all()
    assert got["p_haul"].is_null().all()


def test_booster_trains_on_out_of_sample_layered_rows(
    league: DataStore,
    layered_reference: dict[GWKey, pl.DataFrame],
    stacked_reference: dict[GWKey, tuple[StackedGBMPredictor, pl.DataFrame]],
) -> None:
    model, got = stacked_reference[_GW2]
    assert model.train_rows == 2
    # Trained on labels 8 and 2: predictions stay inside that range and are
    # the booster's, not the layered xpts.
    values = got["xpts"].to_numpy()
    assert np.all((values > 2.0) & (values < 8.0))
    assert not np.allclose(values, layered_reference[_GW2]["xpts"].to_numpy())
    # The GW1 training row is the layered forecast made at the GW1 deadline.
    oos = model._oos[(_GW1.season, _GW1.gw, league.deadline(_GW1))].sort(_KEYS)
    np.testing.assert_allclose(
        oos["xpts"].to_numpy(), layered_reference[_GW1]["xpts"].to_numpy()
    )
    assert set(FEATURE_COLUMNS) <= set(oos.columns)
    assert oos["team_lambda"].is_not_null().all()
    # One fixture: each side's λ is the other side's opponent λ.
    assert oos["team_lambda"].to_list() == oos["opp_lambda"].reverse().to_list()


def test_min_train_rows_gates_the_booster(
    league: DataStore, layered_reference: dict[GWKey, pl.DataFrame]
) -> None:
    model, got = _fit_predict(league, _spec(min_train_rows=3), _GW2)
    assert model.train_rows == 2
    want = layered_reference[_GW2]
    np.testing.assert_allclose(got["xpts"].to_numpy(), want["xpts"].to_numpy())


def test_walk_forward_reuses_the_forecast_issued_last_week(
    league: DataStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    pit = PITData(league)
    model = StackedGBMPredictor(_spec())
    built: list[int] = []
    original = StackedGBMPredictor._new_member

    def counting(self: StackedGBMPredictor) -> Any:
        built.append(1)
        return original(self)

    monkeypatch.setattr(StackedGBMPredictor, "_new_member", counting)
    with paired_eval_seed(7):
        model.fit(pit.view(_GW1))
        model.predict(pit.view(_GW1), [_GW1])
        model.fit(pit.view(_GW2))
    # GW1 outer fit, GW2 outer fit; the GW1 OOS row came from the GW1 predict.
    assert len(built) == 2
    assert model.train_rows == 2


def test_future_rows_do_not_change_predictions(
    league: DataStore,
    stacked_reference: dict[GWKey, tuple[StackedGBMPredictor, pl.DataFrame]],
    tmp_path: Path,
) -> None:
    # Reference fit is the module's. This fit is on the mutated copy.
    _, before = stacked_reference[_GW2]
    mutated = copy_store(league, tmp_path / "mutated")
    cutoff = mutated.deadline(_GW2)
    stats = mutated.read("player_fixture_stats")
    assert stats.filter(pl.col("available_at") > cutoff).height == 1
    mutated.write(
        "player_fixture_stats",
        stats.with_columns(
            pl.when(pl.col("available_at") > cutoff)
            .then(pl.col("total_points") + 100)
            .otherwise(pl.col("total_points"))
            .alias("total_points")
        ),
    )
    late = cutoff + timedelta(hours=1)
    status = mutated.read("player_status")
    mutated.write(
        "player_status",
        pl.concat(
            [
                status,
                status.with_columns(
                    pl.lit(late).cast(pl.Datetime("us", "UTC")).alias("available_at"),
                    pl.lit("i").alias("status"),
                    pl.lit(0.0).alias("chance_of_playing"),
                ),
            ]
        ),
    )
    _, after = _fit_predict(mutated, _spec(), _GW2)
    assert after.equals(before)


def test_save_load_round_trip_with_a_booster(league: DataStore, tmp_path: Path) -> None:
    model, expected = _fit_predict(league, _spec(), _GW2)
    dest = tmp_path / "artifact"
    model.save(dest)
    assert (dest / "stack.txt").is_file()
    assert (dest / "layered" / "state.pkl").is_file()
    loaded = StackedGBMPredictor.load(dest, model.spec)
    assert loaded.train_rows == 2
    with paired_eval_seed(7):
        got = loaded.predict(PITData(league).view(_GW2), [_GW2]).sort(_KEYS)
    assert got.equals(expected)
    with pytest.raises(FileExistsError):
        model.save(dest)


def test_save_load_of_an_unfitted_model(tmp_path: Path) -> None:
    spec = _spec()
    StackedGBMPredictor(spec).save(tmp_path / "blank")
    loaded = StackedGBMPredictor.load(tmp_path / "blank", spec)
    assert loaded.train_rows == 0
    with pytest.raises(RuntimeError, match="fit"):
        loaded.predict(
            PITData(add_declared_sources(build_league(DataStore(tmp_path / "l")))).view(
                _GW1
            ),
            [_GW1],
        )


def test_future_only_horizon_is_not_cached_as_a_training_row(
    league: DataStore,
) -> None:
    model, _ = _fit_predict(league, _spec(), _GW1)
    model._oos.clear()
    view = PITData(league).view(_GW1)
    with paired_eval_seed(7):
        frame = model.predict(view, [_GW2])
    assert frame["target_gw"].unique().to_list() == [2]
    assert model._oos == {}


def test_team_lambdas_of_no_rows_is_empty(league: DataStore) -> None:
    rows = pl.DataFrame(
        schema={"season": pl.Utf8(), "player_key": pl.Int64(), "fixture_id": pl.Int64()}
    )
    out = _team_lambdas(None, PITData(league).view(_GW1), rows)
    assert out.is_empty()
    assert {"team_lambda", "opp_lambda"} <= set(out.columns)
