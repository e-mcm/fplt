"""Crowd ownership / net-transfer feature (``crowd_transfers@1``) and its use."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import fplt.models.components.minutes  # noqa: F401 — registers components
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import changed_slots
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.features.crowd import CROWD_COLUMNS, crowd_shares, crowd_transfers_v1
from fplt.features.form import FEATURE_COLUMNS, training_frame
from fplt.features.registry import build_feature_matrix, get_feature
from fplt.models.components.minutes.isotonic import played_and_long
from fplt.models.components.minutes.lgbm import LGBMMinutes
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.schemas.features import CrowdTransfersFeatureSchema
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from tests.unit.eval_fixtures import load_fixture_eval
from tests.unit.test_lgbm_minutes import _FAST, _HISTORY, _STATUS
from tests.unit.test_minutes_v2 import _SEASON, _kick, _spec, _store, _utc

_CROWD = ["context@1", "rolling_form@2", "opponent_strength@1", "crowd_transfers@1"]


def _deadline(gw: int):  # noqa: ANN202 — datetime
    return _kick(gw) - timedelta(hours=21)


def _write_transfers(
    store: DataStore, rows: list[tuple[int, int, int, int]], *, late: bool = False
) -> None:
    """``rows`` are ``(player_key, gw, transfers_balance, selected)``."""
    frame = pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "gw": [gw for _, gw, _, _ in rows],
            "player_key": [player for player, _, _, _ in rows],
            "transfers_in": [max(balance, 0) for _, _, balance, _ in rows],
            "transfers_out": [max(-balance, 0) for _, _, balance, _ in rows],
            "transfers_balance": [balance for _, _, balance, _ in rows],
            "selected": [selected for _, _, _, selected in rows],
            "available_at": [
                _deadline(gw) + (timedelta(days=30) if late else timedelta(0))
                for _, gw, _, _ in rows
            ],
            "source": ["vaastav"] * len(rows),
        }
    )
    store.write("player_transfers", _utc(frame))


@pytest.fixture
def league(tmp_path: Path) -> DataStore:
    store = _store(tmp_path, stats=_HISTORY, status=_STATUS)
    # Players 1-4 keep their ownership; 5 (now injured) is sold before GW8.
    rows = [
        (player, gw, -400 if (player == 5 and gw == 8) else 10, 300)
        for gw in range(1, 9)
        for player in (1, 2, 3, 4, 5)
    ]
    _write_transfers(store, rows)
    return store


def _view(store: DataStore, gw: int = 8) -> PITView:
    return PITData(store).view(GWKey(_SEASON, gw))


def test_shares_are_fractions_of_managers(league: DataStore) -> None:
    shares = crowd_shares(_view(league)).filter(pl.col("gw") == 8)
    # Five players x 300 selections = 1500 squad slots = 100 managers.
    assert shares["crowd_ownership"].to_list() == [3.0] * 5
    net = dict(zip(shares["player_key"], shares["crowd_net_transfers"], strict=True))
    assert net[5] == pytest.approx(-4.0)
    assert net[1] == pytest.approx(0.1)


def test_feature_reads_target_gw_and_falls_back_to_latest(league: DataStore) -> None:
    frame = crowd_transfers_v1(_view(league), [GWKey(_SEASON, 8)])
    CrowdTransfersFeatureSchema.validate(frame)
    net = dict(zip(frame["player_key"], frame["crowd_net_transfers"], strict=True))
    assert net[5] == pytest.approx(-4.0)


def test_feature_falls_back_to_the_latest_visible_gw(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_HISTORY, status=_STATUS)
    _write_transfers(store, [(5, 6, -100, 300), (5, 7, 10, 300)])
    older = crowd_transfers_v1(_view(store), [GWKey(_SEASON, 8)])
    # GW7 is the latest visible row: 300 selections = 20 managers.
    row = older.filter(pl.col("player_key") == 5)
    assert row["crowd_net_transfers"].item() == pytest.approx(0.5)
    assert older.filter(pl.col("player_key") == 1)["crowd_ownership"].is_null().all()


def test_rows_after_the_cutoff_are_invisible(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_HISTORY, status=_STATUS)
    _write_transfers(store, [(1, 8, 50, 300)], late=True)
    frame = crowd_transfers_v1(_view(store), [GWKey(_SEASON, 8)])
    assert frame["crowd_ownership"].null_count() == frame.height > 0


def test_empty_horizon_and_missing_table(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=_HISTORY, status=_STATUS)
    view = _view(store)
    empty = crowd_transfers_v1(view, [])
    assert empty.is_empty()
    assert empty.columns == ["player_key", "fixture_id", *CROWD_COLUMNS]
    # No staged player_transfers: the feature joins, all null.
    frame = crowd_transfers_v1(view, [GWKey(_SEASON, 8)])
    assert frame.height > 0
    assert frame["crowd_net_transfers"].null_count() == frame.height


def test_registered_and_joined_by_the_matrix(league: DataStore) -> None:
    spec = get_feature("crowd_transfers", 1)
    assert spec.grain == "player_fixture"
    assert spec.inputs == ("players", "player_transfers", "fixtures")
    matrix = build_feature_matrix(_view(league), ["crowd_transfers@1"])
    assert set(CROWD_COLUMNS) <= set(matrix.columns)


def test_training_frame_keys_leave_rows_unchanged(league: DataStore) -> None:
    view = _view(league)
    plain = training_frame(view, unique=True)
    keyed = training_frame(view, unique=True, with_keys=True)
    assert keyed.select(plain.columns).equals(plain)
    assert {"season", "gw", "player_key"} <= set(keyed.columns)
    bare = _store(league.root / "bare", stats=[], status={})
    empty = training_frame(_view(bare), with_keys=True)
    assert empty.is_empty()
    assert "player_key" in empty.columns


def _crowd_spec() -> ModelSpec:
    return ModelSpec(
        name="lgbm_minutes_crowd_test",
        kind="lgbm_minutes",
        params={**_FAST, "min_history": 0},
        features=_CROWD,
        components={"base": _spec()},
    )


def test_lgbm_minutes_trains_and_scores_with_crowd_columns(league: DataStore) -> None:
    model = LGBMMinutes(_crowd_spec())
    assert model._columns == [*FEATURE_COLUMNS, *CROWD_COLUMNS]
    view = _view(league)
    model.fit(view)
    keys = pl.DataFrame({"player_key": [1, 2, 3, 4], "fixture_id": [8] * 4})
    dist = model.predict(view, keys)
    played, long = played_and_long(dist)
    assert np.allclose(dist.pmf.sum(axis=1), 1.0)
    assert np.all(long <= played + 1e-12)
    # Crowd rows published after the cutoff change nothing.
    late = league.read("player_transfers").with_columns(
        pl.lit(view.cutoff + timedelta(days=1)).alias("available_at"),
        pl.lit(-999, dtype=pl.Int64).alias("transfers_balance"),
    )
    league.write(
        "player_transfers",
        pl.concat([league.read("player_transfers"), _utc(late)]),
    )
    again = LGBMMinutes(_crowd_spec())
    rerun = _view(league)
    again.fit(rerun)
    assert np.array_equal(again.predict(rerun, keys).pmf, dist.pmf)


def test_required_tables_include_player_transfers() -> None:
    assert "player_transfers" in required_tables(_crowd_spec())


def test_crowd_spec_cold_start_returns_the_base(tmp_path: Path) -> None:
    store = _store(tmp_path, stats=[], status={})
    model = LGBMMinutes(_crowd_spec())
    view = _view(store)
    model.fit(view)
    assert model._heads == {}


def test_crowd_model_spec_adds_only_the_feature_to_production() -> None:
    specs = load_model_specs()
    control, treatment = (
        specs["dc_layered_lgbm_minutes_v2"],
        specs["dc_layered_lgbm_crowd_v1"],
    )
    assert treatment.params == control.params
    for slot in ("score", "involvement", "other"):
        assert treatment.components[slot] == control.components[slot]
    old, new = control.components["minutes"], treatment.components["minutes"]
    assert new.features == [*old.features, "crowd_transfers@1"]
    assert new.params == old.params
    assert new.components == old.components
    assert "player_transfers" in required_tables(treatment)


def test_crowd_eval_spec_is_one_feature_lever_with_the_hist_gate() -> None:
    spec = load_fixture_eval("crowd_transfers_ab")
    hist = load_fixture_eval("lgbm_minutes_hist_ab")
    assert (spec.control, spec.treatment) == (
        "dc_layered_lgbm_minutes_v2",
        "dc_layered_lgbm_crowd_v1",
    )
    assert (spec.kind, spec.change.lever) == ("feature", "feature_version")
    assert spec.change.features == ["crowd_transfers@1"]
    assert structural_eval_failures(spec) == []
    fields = {"note"}
    assert spec.window.model_dump(exclude=fields) == hist.window.model_dump(
        exclude=fields
    )
    assert spec.confirm_window == hist.confirm_window
    assert spec.gate == hist.gate
    specs = load_model_specs()
    assert changed_slots(specs[spec.control], specs[spec.treatment]) == frozenset(
        {"minutes"}
    )
