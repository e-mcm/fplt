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

from pathlib import Path

import polars as pl
import pytest

from fplt.data.coverage import MissingDataError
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
from tests.contracts.test_predictors import (
    _contract_specs,
    _declares_unstaged_column,  # pyright: ignore[reportPrivateUsage]
)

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
    "lgbm_direct_v1": "#609: rolled form over snapshot copies (raises TypeError)",
    "lgbm_probs_v1": "#609: rolled form over snapshot copies",
    "forecast_combine_equal_v1": "member lgbm_direct_v1 is pre-#609",
    "forecast_combine_pos_v1": "member lgbm_direct_v1 is pre-#609",
    "forecast_combine_probs_v1": "member lgbm_direct_v1 is pre-#609",
}


def _params() -> list[object]:
    params: list[object] = []
    for spec in _contract_specs():
        reason = _KNOWN_DUPLICATE_SENSITIVE.get(spec.name)
        marks = [pytest.mark.xfail(strict=True, reason=reason)] if reason else []
        if _declares_unstaged_column(spec):
            marks = [
                pytest.mark.xfail(
                    raises=MissingDataError,
                    strict=True,
                    reason="declares player_injuries.fixture_id, never staged "
                    "(known bug)",
                )
            ]
        params.append(pytest.param(spec, id=spec.name, marks=marks))
    return params


def _predict(spec: ModelSpec, store: DataStore) -> pl.DataFrame:
    model = get_model(spec.kind)(spec)
    view = PITData(store).view(SQUAD_AS_OF)
    model.fit(view)
    return model.predict(view, SQUAD_HORIZON).sort(_KEYS)


@pytest.fixture(scope="module")
def squad_tables(tmp_path_factory: pytest.TempPathFactory) -> dict[str, pl.DataFrame]:
    """Staged tables of the squad league, built once per worker."""
    store = add_declared_sources(
        build_squad_league(DataStore(tmp_path_factory.mktemp("squad")))
    )
    return {
        name: store.read(name) for name in STAGED_SCHEMAS if store.path(name).exists()
    }


def test_known_duplicate_sensitive_specs_are_registered() -> None:
    """The strict-xfail list only names specs the parametrised suite runs."""
    names = {spec.name for spec in _contract_specs()}
    assert set(_KNOWN_DUPLICATE_SENSITIVE) <= names


@pytest.mark.slow
# stacked_gbm refits its layered base walk-forward; two runs take ~1 min.
@pytest.mark.timeout(240)
@pytest.mark.parametrize("spec", _params())
def test_duplicated_and_shuffled_rows_do_not_change_predictions(
    spec: ModelSpec, tmp_path: Path, squad_tables: dict[str, pl.DataFrame]
) -> None:
    """Copies plus a seeded shuffle of every staged table: identical output."""
    reference = _predict(
        spec, write_staged_unvalidated(DataStore(tmp_path / "ref"), squad_tables)
    )
    # The side tables add_declared_sources stages (for F4 coverage) pass
    # through unchanged; only the tables this contract has always varied are
    # copied and shuffled.
    variant = {
        name: with_shuffled_rows(with_duplicated_rows(frame), seed=index)
        if name in _TABLES
        else frame
        for index, (name, frame) in enumerate(squad_tables.items())
    }
    got = _predict(spec, write_staged_unvalidated(DataStore(tmp_path / "var"), variant))
    assert got.equals(reference), (
        f"{spec.name} predictions changed. Bisect one table and transform at a "
        "time with with_duplicated_rows / with_shuffled_rows, as the per-table "
        "tests in tests/unit/test_metamorphic_layered.py do."
    )
