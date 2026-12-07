"""Every registered feature reads exactly its ``@feature(inputs=…)`` (F3).

``call_feature`` narrows a feature's view to its inputs, so an input list that
leaves out a table the function reads breaks every model using it. Five
feature versions read ``players`` / ``fixtures`` (and ``player_status``)
through ``player_fixtures`` without listing them. Listing them changes no
output, which the second test shows, so their versions stay.
"""

from __future__ import annotations

import inspect
from datetime import datetime

import polars as pl
import pytest

from fplt.data.pit import PITView
from fplt.data.store import DataStore
from fplt.features.registry import Feature, call_feature, registered_features
from fplt.store.fingerprint import ensure_features_registered
from fplt.types import GWKey
from tests.builders import build_league

_AS_OF = GWKey("2024-25", 1)
_HORIZON = [GWKey("2024-25", 1), GWKey("2024-25", 2)]

ensure_features_registered()


class _Recording:
    """``TableSource`` that remembers every table name asked for."""

    def __init__(self, inner: DataStore) -> None:
        self.inner = inner
        self.seen: set[str] = set()

    def table(self, name: str) -> pl.LazyFrame:
        self.seen.add(name)
        return self.inner.table(name)

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


@pytest.fixture(scope="module")
def league(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    return build_league(DataStore(tmp_path_factory.mktemp("league")))


def _view(source: _Recording | DataStore, store: DataStore) -> PITView:
    return PITView(as_of=_AS_OF, cutoff=store.deadline(_AS_OF), _source=source)


def _raw(feature: Feature, view: PITView) -> pl.DataFrame:
    if len(inspect.signature(feature.fn).parameters) >= 2:
        return feature.fn(view, _HORIZON)
    return feature.fn(view)


def _id(feature: Feature) -> str:
    return f"{feature.name}@{feature.version}"


@pytest.mark.parametrize("feature", registered_features(), ids=_id)
def test_feature_reads_exactly_its_inputs(feature: Feature, league: DataStore) -> None:
    source = _Recording(league)
    call_feature(feature, _view(source, league), _HORIZON)
    assert source.seen == set(feature.inputs)


@pytest.mark.parametrize("feature", registered_features(), ids=_id)
def test_narrowed_view_leaves_feature_output_unchanged(
    feature: Feature, league: DataStore
) -> None:
    scoped = call_feature(feature, _view(league, league), _HORIZON)
    raw = _raw(feature, _view(league, league))
    # ``PITView.latest`` does not keep row order; compare as sets of rows.
    assert scoped.sort(scoped.columns).equals(raw.sort(raw.columns))


def test_the_five_fixed_feature_versions_are_parametrised() -> None:
    names = {_id(feature) for feature in registered_features()}
    fixed = {
        "availability@1",
        "crowd_transfers@1",
        "opponent_strength@1",
        "rolling_form@1",
        "rolling_form@2",
    }
    assert fixed <= names
