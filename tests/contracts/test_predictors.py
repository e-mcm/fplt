"""Every registered predictor honours the schema, the horizon, and the cutoff."""

from __future__ import annotations

import shutil
import sys
from datetime import timedelta
from pathlib import Path

import polars as pl
import pytest

import fplt.models.baselines  # noqa: F401 — runs @register_model
import fplt.models.composite  # noqa: F401 — runs @register_model
import fplt.models.direct  # noqa: F401 — runs @register_model
import fplt.models.ensemble  # noqa: F401 — runs @register_model
import fplt.models.external.openfpl  # noqa: F401 — runs @register_model
from fplt.automation.production import load_production_ops
from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import ModelSpec, get_model, load_model_specs, registered_kinds
from fplt.models.universe import player_fixtures
from fplt.schemas.predictions import PredictionSchema
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league
from tests.contracts.fit_cache import readonly_fit_world

_ECHO = Path(__file__).parents[1] / "fixtures" / "openfpl_echo.py"
_TABICL_STUB = Path(__file__).parents[1] / "fixtures" / "tabicl_stub.py"
_TABICL_KINDS = frozenset({"tabicl_direct", "tabicl_minutes"})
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
    if spec.kind in _TABICL_KINDS:
        # The real runner needs torch and the pre-trained checkpoint. The stub
        # answers from the context alone, so leakage and schema still bite.
        params["command"] = [sys.executable, str(_TABICL_STUB)]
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


def _backend(spec: ModelSpec) -> str:
    return str(spec.params.get("mc_backend", "python")).strip().lower()


def _eligible_specs() -> list[ModelSpec]:
    """Every PointsPredictor YAML this environment can run, in file order."""
    kinds = set(registered_kinds())
    native_ok = native_kernel_available()
    return [
        spec
        for spec in load_model_specs().values()
        if spec.kind in kinds
        # Optional fplt-mc wheel; CI installs it, local may not.
        and (_backend(spec) != "native" or native_ok)
    ]


def _structure(spec: ModelSpec) -> tuple[object, ...]:
    """Kind, MC backend and component tree: what picks a spec's code paths."""
    children = tuple(
        sorted((slot, _structure(child)) for slot, child in spec.components.items())
    )
    return (spec.kind, _backend(spec), children)


def _live_spec_names() -> set[str]:
    """Specs on any line of ``configs/ops/production.yaml`` (no env override)."""
    ops = load_production_ops(environ={})
    return {line.spec for line in ops.lines} | set(ops.models)


# Representative of its structure ahead of the newest name: the parent the
# param-only dc_layered forks extend.
_PREFERRED = frozenset({"dc_layered_v4"})


def _contract_specs() -> list[ModelSpec]:
    """Live specs plus one representative per spec structure.

    Specs that share a kind, MC backend and component tree differ only in
    params, so they run the same code (design §9.2 contract suite). Every live
    spec runs. Each structure also runs one non-live representative (the
    ``_PREFERRED`` name, else the newest by name), so a live spec frozen with
    a known bug (``rolling_mean_v1``) does not hide its fixed successor.
    """
    eligible = _eligible_specs()
    live = _live_spec_names()
    chosen: dict[tuple[object, ...], str] = {}
    for spec in eligible:
        if spec.name in live:
            continue
        key = _structure(spec)
        current = chosen.get(key)
        if current is None or (
            current not in _PREFERRED
            and (spec.name in _PREFERRED or spec.name > current)
        ):
            chosen[key] = spec.name
    keep = live | set(chosen.values())
    return [_with_contract_params(spec) for spec in eligible if spec.name in keep]


def _predict(spec: ModelSpec, store: DataStore) -> pl.DataFrame:
    """Fit ``spec`` from scratch and predict ``_HORIZON``.

    Determinism, leakage, and degraded status call this so they do not reuse
    the session component cache. Each of those tests already holds a copy of
    the league template.
    """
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
    """Copy of the shared league.

    Leakage and degraded-status tests write this copy. The template stays
    immutable so a cached fit from a read-only check is not trained on
    mutated rows.
    """
    dest = tmp_path / "league"
    shutil.copytree(contract_league_template, dest)
    return DataStore(dest)


@pytest.mark.parametrize("spec", _contract_specs(), ids=lambda item: item.name)
def test_predictions_cover_the_horizon_and_are_reproducible(
    spec: ModelSpec, league_store: DataStore, tmp_path: Path
) -> None:
    """Schema + horizon, save/load round trip, and determinism on one fit.

    The first fit may reuse layered components already fitted on the league
    world. Determinism still fits a second model from scratch via ``_predict``.
    """
    model = get_model(spec.kind)(spec)
    view = PITData(league_store).view(_AS_OF)
    with readonly_fit_world("league"):
        model.fit(view)
    frame = model.predict(view, _HORIZON)

    checked = PredictionSchema.validate(frame)
    assert isinstance(checked, pl.DataFrame)
    horizon = player_fixtures(view, _HORIZON).select(
        pl.col("season").alias("target_season"),
        pl.col("gw").alias("target_gw"),
        "player_key",
        "fixture_id",
    )
    got = checked.select(_KEYS)
    assert not got.is_empty()
    assert _sorted(got).equals(_sorted(horizon)), "rows do not match the horizon"

    expected = _sorted(frame)
    dest = tmp_path / "artifact"
    model.save(dest)
    loaded = get_model(spec.kind).load(dest, spec)
    assert _sorted(loaded.predict(view, _HORIZON)).equals(expected), (
        "save/load changed predictions"
    )
    with pytest.raises(FileExistsError):
        model.save(dest)

    assert _sorted(_predict(spec, league_store)).equals(expected), (
        "a second fit gave different predictions"
    )


def test_reproducible_check_fits_twice(
    league_store: DataStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Determinism keeps a second fit even when the first fit is cached."""
    spec = next(item for item in _contract_specs() if item.name == "rolling_mean_v2")
    calls = {"n": 0}
    cls = get_model(spec.kind)
    original = cls.fit

    def wrapped(self: object, view: object, *args: object, **kwargs: object) -> object:
        name = getattr(getattr(self, "spec", None), "name", None)
        if name == spec.name:
            calls["n"] += 1
        return original(self, view, *args, **kwargs)

    monkeypatch.setattr(cls, "fit", wrapped)
    test_predictions_cover_the_horizon_and_are_reproducible(
        spec, league_store, tmp_path
    )
    assert calls["n"] == 2


def test_readonly_fit_world_resets() -> None:
    """A read-only fit must not leave later leakage fits on the cached world."""
    from tests.contracts.fit_cache import _WORLD  # pyright: ignore[reportPrivateUsage]

    assert _WORLD.get() is None
    with readonly_fit_world("league"):
        assert _WORLD.get() == "league"
    assert _WORLD.get() is None


@pytest.mark.parametrize("spec", _contract_specs(), ids=lambda item: item.name)
def test_degraded_status_covers_the_horizon_or_raises(
    spec: ModelSpec, league_store: DataStore
) -> None:
    """Kind guard (meaning): never a short frame without an error.

    The latest visible status is a vaastav row, which has no ``ep_next`` and
    no availability. A predictor either still scores every player-fixture in
    the horizon or raises ``MissingDataError``; dropping rows silently (an
    empty frame for a non-empty slate) is the bug this guards against. The
    fit runs on this test's copy of the league, not a cached clean model.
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


@pytest.mark.parametrize("spec", _contract_specs(), ids=lambda item: item.name)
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


def test_contract_specs_cover_every_live_spec_kind_and_structure() -> None:
    """Fewer specs must still reach every code path the full list did."""
    eligible = _eligible_specs()
    got = {spec.name: spec for spec in _contract_specs()}
    assert {spec.kind for spec in got.values()} == {spec.kind for spec in eligible}
    assert {_structure(spec) for spec in got.values()} == {
        _structure(spec) for spec in eligible
    }
    live = _live_spec_names()
    assert live <= set(got), "every production line spec runs the contracts"
    assert got["dc_layered_v4"].params["n_sims"] == _CONTRACT_N_SIMS
    # A live spec frozen with a known bug keeps its fixed successor in.
    assert {"rolling_mean_v1", "rolling_mean_v2"} <= set(got)
    if native_kernel_available():
        assert "dc_layered_v4_native" in got
    assert len(got) < len(eligible)


def test_structure_separates_kind_backend_and_components() -> None:
    specs = load_model_specs()
    assert _structure(specs["dc_layered_nopens_v1"]) == _structure(
        specs["dc_layered_v4"]
    )
    assert _structure(specs["dc_layered_v4_native"]) != _structure(
        specs["dc_layered_v4"]
    )
    assert _structure(specs["dc_layered_lgbm_minutes_v3"]) != _structure(
        specs["dc_layered_v4"]
    )


def test_contract_n_sims_cap_preserves_low_and_nested() -> None:
    """Cheap MC must cap production sims without raising e2e or skipping nest."""
    specs = load_model_specs()
    capped = _with_contract_params(specs["dc_layered_v4"])
    assert capped.params["n_sims"] == _CONTRACT_N_SIMS
    e2e = _with_contract_params(specs["dc_layered_v4_e2e"])
    assert e2e.params["n_sims"] == 32
    native = _with_contract_params(specs["dc_layered_v4_native"])
    assert native.params["n_sims"] == _CONTRACT_N_SIMS
    assert _backend(native) == "native"
    combine = _with_contract_params(specs["forecast_combine_probs_v1"])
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
