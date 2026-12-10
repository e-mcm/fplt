"""Every registered predictor ignores duplicated and reordered input rows (C2).

Metamorphic contract: on ``tests.builders.build_squad_league``, writing every
staged table with exact copies, restaged copies (same values, later
``available_at``) and in a seeded random order must leave predictions
bit-identical. A model either deduplicates (``PITView.latest`` /
``unique_appearances``) or raises; silently counting a copy twice is the
#609 bug class. Unit-level, per-table versions for production live in
``tests/unit/test_metamorphic_layered.py``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, get_model
from fplt.schemas.staged import STAGED_SCHEMAS
from tests.builders import (
    SQUAD_AS_OF,
    SQUAD_HORIZON,
    add_declared_sources,
    build_squad_league,
    with_duplicated_rows,
    with_shuffled_rows,
    write_staged_unvalidated,
)
from tests.contracts.fit_cache import readonly_fit_world
from tests.contracts.test_predictors import _contract_specs

_KEYS = ["target_season", "target_gw", "player_key", "fixture_id"]
_TABLES = (
    "teams",
    "players",
    "gameweeks",
    "fixtures",
    "player_fixture_stats",
    "player_status",
    "match_odds",
)
# Released specs frozen with the #609 behaviour (their _v2 successors fix it).
# forecast_combine_*_v1 still list lgbm_direct_v1 as a member. Strict xfail:
# drop an entry once its spec is retired or its members are moved.
_KNOWN_DUPLICATE_SENSITIVE = {
    "rolling_mean_v1": "#609: raw-row window counts snapshot copies",
    "lgbm_probs_v1": "#609: rolled form over snapshot copies",
    "forecast_combine_pos_v1": "member lgbm_direct_v1 is pre-#609",
    "forecast_combine_probs_v1": "member lgbm_direct_v1 is pre-#609",
}


def _params() -> list[object]:
    params: list[object] = []
    for spec in _contract_specs():
        reason = _KNOWN_DUPLICATE_SENSITIVE.get(spec.name)
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        params.append(pytest.param(spec, id=spec.name, marks=marks))
    return params


def _predict(spec: ModelSpec, store: DataStore, *, cache: bool = False) -> pl.DataFrame:
    """Fit ``spec`` on ``store`` and predict the squad horizon.

    Args:
        spec: Predictor under test.
        store: Staged league to fit on.
        cache: When true, reuse components already fitted on the immutable
            squad world. The duplicated-row store passes false so that fit
            sees the copies.
    """
    model = get_model(spec.kind)(spec)
    view = PITData(store).view(SQUAD_AS_OF)
    if cache:
        with readonly_fit_world("squad"):
            model.fit(view)
    else:
        model.fit(view)
    return model.predict(view, SQUAD_HORIZON).sort(_KEYS)


def _mutated_copy(
    squad_store: DataStore,
    squad_tables: dict[str, pl.DataFrame],
    dest: Path,
) -> DataStore:
    """Copy ``squad_store`` and overwrite the contract tables with duplicates."""
    shutil.copytree(squad_store.root, dest)
    store = DataStore(dest)
    for index, (name, frame) in enumerate(squad_tables.items()):
        if name not in _TABLES:
            continue
        mutated = with_shuffled_rows(with_duplicated_rows(frame), seed=index)
        path = store.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        mutated.write_parquet(path)
    return store


@pytest.fixture(scope="module")
def squad_tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pl.DataFrame]:
    """Staged tables of the squad league, built once per worker."""
    store = add_declared_sources(
        build_squad_league(DataStore(tmp_path_factory.mktemp("squad")))
    )
    return {
        name: store.read(name) for name in STAGED_SCHEMAS if store.path(name).exists()
    }


@pytest.fixture(scope="module")
def squad_store(
    tmp_path_factory: pytest.TempPathFactory, squad_tables: dict[str, pl.DataFrame]
) -> DataStore:
    """Canonical squad league. Duplicated-row tests copy this directory."""
    root = tmp_path_factory.mktemp("squad_ref")
    return write_staged_unvalidated(DataStore(root), squad_tables)


def test_known_duplicate_sensitive_specs_are_registered() -> None:
    """The strict-xfail list only names specs the parametrised suite runs."""
    names = {spec.name for spec in _contract_specs()}
    assert set(_KNOWN_DUPLICATE_SENSITIVE) <= names


def test_duplicated_rows_are_written_on_a_copy(
    tmp_path: Path, squad_store: DataStore, squad_tables: dict[str, pl.DataFrame]
) -> None:
    """The reference store stays intact when the variant copy gains rows."""
    before = squad_store.read("players").height
    variant = _mutated_copy(squad_store, squad_tables, tmp_path / "var")
    assert squad_store.read("players").height == before
    assert variant.read("players").height > before


@pytest.mark.slow
# stacked_gbm refits its layered base walk-forward; two runs take ~1 min.
@pytest.mark.timeout(240)
@pytest.mark.parametrize("spec", _params())
def test_duplicated_and_shuffled_rows_do_not_change_predictions(
    spec: ModelSpec,
    tmp_path: Path,
    squad_store: DataStore,
    squad_tables: dict[str, pl.DataFrame],
) -> None:
    """Copies plus a seeded shuffle of every staged table: identical output.

    The reference fit may reuse components fitted on the canonical squad
    store. The variant is a copy of that store with duplicated rows, fitted
    from scratch.
    """
    reference = _predict(spec, squad_store, cache=True)
    got = _predict(spec, _mutated_copy(squad_store, squad_tables, tmp_path / "var"))
    assert got.equals(reference), (
        f"{spec.name} predictions changed. Bisect one table and transform at a "
        "time with with_duplicated_rows / with_shuffled_rows, as the per-table "
        "tests in tests/unit/test_metamorphic_layered.py do."
    )
