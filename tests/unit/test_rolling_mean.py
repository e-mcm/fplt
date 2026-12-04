"""rolling_mean v1 vs v2 on snapshot-copied stats (#609)."""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.baselines.rolling_mean import RollingMeanPredictor
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.types import GWKey
from tests.builders import add_recaptured_history, build_league


def _summary(store: DataStore, spec: ModelSpec) -> dict[str, float]:
    model = RollingMeanPredictor(spec)
    model.fit(PITData(store).view(GWKey("2024-25", 2)))
    row = model._summary.filter(pl.col("player_key") == 300).row(0, named=True)
    return row


def test_v1_window_is_mostly_copies_and_v2_counts_appearances(tmp_path: Path) -> None:
    store = add_recaptured_history(build_league(DataStore(tmp_path)))
    specs = load_model_specs()
    v1 = _summary(store, specs["rolling_mean_v1"])
    v2 = _summary(store, specs["rolling_mean_v2"])
    # v1: the five newest rows are copies of the GW6 match.
    assert v1["xpts"] == pytest.approx(6.0)
    assert v1["xpts_sd"] == pytest.approx(0.0)
    # v2: last five distinct appearances GW2..6 in first-seen order.
    assert v2["xpts"] == pytest.approx(4.0)
    assert v2["xpts_sd"] == pytest.approx(pl.Series([2, 3, 4, 5, 6]).std(ddof=0))


def test_v2_spec_only_adds_unique_appearances() -> None:
    specs = load_model_specs()
    v1, v2 = specs["rolling_mean_v1"], specs["rolling_mean_v2"]
    assert v2.kind == v1.kind == "rolling_mean"
    assert v2.params == {**v1.params, "unique_appearances": True}
