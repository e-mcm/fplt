"""Every registered predictor honours the schema, the horizon, and the cutoff."""

from __future__ import annotations

import shutil
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import fplt.models.baselines  # noqa: F401 — runs @register_model
import fplt.models.composite  # noqa: F401 — runs @register_model
import fplt.models.direct  # noqa: F401 — runs @register_model
import fplt.models.ensemble  # noqa: F401 — runs @register_model
import fplt.models.external.openfpl  # noqa: F401 — runs @register_model
from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.data_sources import resolved_data_sources
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import ModelSpec, get_model, load_model_specs, registered_kinds
from fplt.models.universe import player_fixtures
from fplt.schemas.predictions import PredictionSchema
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league

_ECHO = Path(__file__).parents[1] / "fixtures" / "openfpl_echo.py"
_AS_OF = GWKey("2024-25", 1)
_HORIZON = [GWKey("2024-25", 1), GWKey("2024-25", 2)]
_KEYS = ["target_season", "target_gw", "player_key", "fixture_id"]
# Contract assertions are schema / horizon / seed / leakage — not MC SE.
# Cap production 5k–10k sims so the parametrised suite stays cheap.
_CONTRACT_N_SIMS = 40


def _with_contract_params(spec: ModelSpec) -> ModelSpec:
    """Apply contract-only overrides (echo OpenFPL; cheap ``n_sims``).

    Recurses into ``forecast_combine`` members so nested layered arms are
    capped too. Never raises an already-low ``n_sims`` (e.g. e2e's 32).
    """
    update: dict[str, object] = {}
    params = dict(spec.params)
    if spec.kind == "openfpl":
        # The published ensemble is fetched on first real predict and is too
        # large for this suite. The echo runner still exercises schema,
        # horizon, and leakage.
        params["command"] = [sys.executable, str(_ECHO), "length"]
        update["params"] = params
    n_sims = params.get("n_sims")
    if isinstance(n_sims, int) and n_sims > _CONTRACT_N_SIMS:
        params["n_sims"] = _CONTRACT_N_SIMS
        update["params"] = params
    if spec.components:
        update["components"] = {
            name: _with_contract_params(member)
            for name, member in spec.components.items()
        }
    return spec.model_copy(update=update) if update else spec


def _contract_specs() -> list[ModelSpec]:
    """Every PointsPredictor YAML. Multiple versions of one kind are allowed."""
    kinds = set(registered_kinds())
    native_ok = native_kernel_available()
    specs: list[ModelSpec] = []
    for spec in load_model_specs().values():
        if spec.kind not in kinds:
            continue
        backend = str(spec.params.get("mc_backend", "python")).strip().lower()
        if backend == "native" and not native_ok:
            # Optional fplt-mc wheel; CI installs it, local may not.
            continue
        specs.append(_with_contract_params(spec))
    return specs


def _declares_unstaged_column(spec: ModelSpec) -> bool:
    """``player_injuries.fixture_id``: never staged (known bug), so F4 raises."""
    source = resolved_data_sources(spec).get("player_injuries")
    return source is not None and "fixture_id" in source.columns


def _contract_params() -> list[Any]:
    """``_contract_specs`` as params; unstaged-column specs strictly xfail.

    Removed with the injury staging fix (tests/unit/test_injury_fixture_mapping.py).
    """
    mark = pytest.mark.xfail(
        raises=MissingDataError,
        strict=True,
        reason="declares player_injuries.fixture_id, never staged (known bug)",
    )
    return [
        pytest.param(
            spec,
            id=spec.name,
            marks=[mark] if _declares_unstaged_column(spec) else [],
        )
        for spec in _contract_specs()
    ]


def _predict(spec: ModelSpec, store: DataStore) -> pl.DataFrame:
    model = get_model(spec.kind)(spec)
    view = PITData(store).view(_AS_OF)
    model.fit(view)
    return model.predict(view, _HORIZON)


def _sorted(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.sort(_KEYS)


@pytest.fixture(scope="module")
def contract_league_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the synthetic league once per worker; tests copy into tmp_path."""
    root = tmp_path_factory.mktemp("contract_league")
    add_declared_sources(build_league(DataStore(root)))
    return root


@pytest.fixture
def league_store(tmp_path: Path, contract_league_template: Path) -> DataStore:
    """Fresh DataStore with the shared synthetic league copied in."""
    dest = tmp_path / "league"
    shutil.copytree(contract_league_template, dest)
    return DataStore(dest)


@pytest.mark.parametrize("spec", _contract_params())
def test_predictions_match_the_schema_and_cover_the_horizon(
    spec: ModelSpec, league_store: DataStore
) -> None:
    frame = _predict(spec, league_store)
    checked = PredictionSchema.validate(frame)
    assert isinstance(checked, pl.DataFrame)
    view = PITData(league_store).view(_AS_OF)
    expected = player_fixtures(view, _HORIZON).select(
        pl.col("season").alias("target_season"),
        pl.col("gw").alias("target_gw"),
        "player_key",
        "fixture_id",
    )
    got = checked.select(_KEYS)
    assert _sorted(got).equals(_sorted(expected))
    assert not got.is_empty()


@pytest.mark.parametrize("spec", _contract_specs(), ids=lambda item: item.name)
def test_degraded_status_covers_the_horizon_or_raises(
    spec: ModelSpec, league_store: DataStore
) -> None:
    """Kind guard (meaning): never a short frame without an error.

    The latest visible status is a vaastav row, which has no ``ep_next`` and
    no availability. A predictor either still scores every player-fixture in
    the horizon or raises ``MissingDataError``; dropping rows silently (an
    empty frame for a non-empty slate) is the bug this guards against.
    """
    vaastav = league_store.read("player_status").with_columns(
        pl.lit("vaastav").alias("source"),
        pl.lit(league_store.deadline(_AS_OF) - timedelta(days=1))
        .cast(pl.Datetime("us", "UTC"))
        .alias("available_at"),
        pl.lit(None).cast(pl.Float64).alias("ep_next"),
        pl.lit(None).cast(pl.Float64).alias("chance_of_playing"),
    )
    league_store.write("player_status", vaastav)
    view = PITData(league_store).view(_AS_OF)
    expected = player_fixtures(view, _HORIZON)
    assert not expected.is_empty()
    try:
        frame = _predict(spec, league_store)
    except MissingDataError:
        return
    got = frame.select("target_season", "target_gw", "player_key", "fixture_id")
    want = expected.select(
        pl.col("season").alias("target_season"),
        pl.col("gw").alias("target_gw"),
        "player_key",
        "fixture_id",
    )
    assert _sorted(got).equals(_sorted(want))


@pytest.mark.parametrize("spec", _contract_params())
def test_predictions_are_deterministic(
    spec: ModelSpec, league_store: DataStore
) -> None:
    first = _sorted(_predict(spec, league_store))
    second = _sorted(_predict(spec, league_store))
    assert first.equals(second)


@pytest.mark.parametrize("spec", _contract_params())
def test_save_and_load_round_trip(
    spec: ModelSpec, league_store: DataStore, tmp_path: Path
) -> None:
    model = get_model(spec.kind)(spec)
    view = PITData(league_store).view(_AS_OF)
    model.fit(view)
    expected = _sorted(model.predict(view, _HORIZON))
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = get_model(spec.kind).load(dest, spec)
    assert _sorted(loaded.predict(view, _HORIZON)).equals(expected)
    with pytest.raises(FileExistsError):
        model.save(dest)


@pytest.mark.parametrize("spec", _contract_params())
def test_rows_after_the_cutoff_do_not_change_predictions(
    spec: ModelSpec, league_store: DataStore
) -> None:
    cutoff = league_store.deadline(_AS_OF)
    later = cutoff + timedelta(days=1)
    status = league_store.read("player_status").with_columns(
        pl.lit(later).cast(pl.Datetime("us", "UTC")).alias("available_at"),
        (pl.col("ep_next") + 5).alias("ep_next"),
    )
    league_store.write("player_status", status)
    before = _sorted(_predict(spec, league_store))
    future_points = _future_values(
        league_store, "player_fixture_stats", "total_points", cutoff
    )
    _bump(league_store, "player_fixture_stats", "total_points", cutoff)
    _bump(league_store, "player_status", "ep_next", cutoff)
    assert _future_values(
        league_store, "player_fixture_stats", "total_points", cutoff
    ) != (future_points)
    after = _sorted(_predict(spec, league_store))
    assert after.equals(before)


def test_contract_specs_keep_every_registered_predictor() -> None:
    """T9 must not drop parametrised models while speeding the suite."""
    kinds = set(registered_kinds())
    native_ok = native_kernel_available()
    expected: set[str] = set()
    for spec in load_model_specs().values():
        if spec.kind not in kinds:
            continue
        backend = str(spec.params.get("mc_backend", "python")).strip().lower()
        if backend == "native" and not native_ok:
            continue
        expected.add(spec.name)
    got = {spec.name for spec in _contract_specs()}
    assert got == expected
    assert "dc_layered_v4" in got
    assert "openfpl_v1" in got
    assert "rolling_mean_v1" in got
    if native_ok:
        assert "dc_layered_v4_native" in got
        assert "dc_layered_lgbm_minutes_v1" in got


def test_contract_n_sims_cap_preserves_low_and_nested() -> None:
    """Cheap MC must cap production sims without raising e2e or skipping nest."""
    by_name = {spec.name: spec for spec in _contract_specs()}
    assert by_name["dc_layered_v4"].params["n_sims"] == _CONTRACT_N_SIMS
    assert by_name["dc_layered_v4_e2e"].params["n_sims"] == 32
    if "dc_layered_v4_native" in by_name:
        native = by_name["dc_layered_v4_native"]
        assert native.params["n_sims"] == _CONTRACT_N_SIMS
        assert str(native.params.get("mc_backend")).strip().lower() == "native"
    combine = by_name["forecast_combine_probs_v1"]
    assert combine.components is not None
    member = combine.components["dc_layered_v4"]
    assert member.params["n_sims"] == _CONTRACT_N_SIMS


def test_league_template_survives_store_mutation(
    league_store: DataStore, contract_league_template: Path
) -> None:
    """Shared league copies must isolate leakage-style writes from the template."""
    template = DataStore(contract_league_template)
    cutoff = league_store.deadline(_AS_OF)
    before = _future_values(template, "player_fixture_stats", "total_points", cutoff)
    _bump(league_store, "player_fixture_stats", "total_points", cutoff)
    assert (
        _future_values(league_store, "player_fixture_stats", "total_points", cutoff)
        != before
    )
    assert (
        _future_values(template, "player_fixture_stats", "total_points", cutoff)
        == before
    )


def _bump(store: DataStore, name: str, column: str, cutoff: object) -> None:
    frame = store.read(name)
    bumped = frame.with_columns(
        pl.when(pl.col("available_at") > cutoff)
        .then(pl.col(column) + 1)
        .otherwise(pl.col(column))
        .alias(column)
    )
    store.write(name, bumped)


def _future_values(store: DataStore, name: str, column: str, cutoff: object) -> list:
    frame = store.read(name).filter(pl.col("available_at") > cutoff)
    assert not frame.is_empty()
    return frame[column].sort().to_list()
