"""Read-set contract (F3, design §4.4): each spec reads exactly what it declares.

Every spec in ``configs/models`` (points predictors and standalone
components) is fitted and then predicted on the D1 tiny world, each phase
through its own recording view. The tables a phase reads must equal the
spec's effective sources for that phase: those with ``train_coverage`` set
at fit, those with ``predict_coverage`` set at predict (§5.2). That catches
undeclared reads and declared-but-unused sources. Columns are not recorded:
the scoped view projects every frame to the declared columns, so a read of
an undeclared column already fails (the design's table-equality fallback).

Transitional (until the F1 migration, #28, declares every spec): a spec with
no ``data_sources`` must be on ``_UNDECLARED_SPECS``, which only shrinks.
Its reads are still recorded, through a view in which every node is scoped
to its kind's capability (``can_read`` plus its features' inputs), so a node
that reads beyond what its kind may read fails here too.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import polars as pl
import pytest

from fplt.automation.production import load_production_ops
from fplt.data.pit import PITView, UndeclaredTableError
from fplt.data.store import DataStore
from fplt.features.registry import get_feature
from fplt.models.data_sources import resolved_data_sources
from fplt.models.simulation_native import native_kernel_available
from fplt.models.spec import (
    DataSource,
    ModelSpec,
    get_component,
    get_model,
    kind_class,
    load_model_specs,
    registered_kinds,
)
from fplt.models.universe import player_fixtures
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.store.fingerprint import ensure_features_registered, ensure_kinds_registered
from fplt.types import GWKey
from tests.contracts.test_predictors import (
    _with_contract_params,  # pyright: ignore[reportPrivateUsage]
)
from tests.tiny_world import (
    BLANK_GW,
    DOUBLE_GW,
    TINY_SEASON,
    TINY_TICK_GW,
    build_tiny_world,
    write_tiny_world_staged,
)

ensure_kinds_registered()
ensure_features_registered()

_AS_OF = GWKey(TINY_SEASON, TINY_TICK_GW)
# GW3 deadline: GW3, blank GW4 and double GW5.
_HORIZON = [GWKey(TINY_SEASON, gw) for gw in (TINY_TICK_GW, BLANK_GW, DOUBLE_GW)]

# Specs that declare no data_sources yet (F1 migration, #28). Only shrinks:
# remove a name in the PR that declares its sources.
_UNDECLARED_SPECS: frozenset[str] = frozenset(
    {
        "bench_minutes_v1",
        "dc_layered_1x2_prematch_v1",
        "dc_layered_1x2_v1",
        "dc_layered_anchored_tilt_v1",
        "dc_layered_anchored_v1",
        "dc_layered_bench_match_other_v1",
        "dc_layered_bench_minutes_nohard_v1",
        "dc_layered_bench_minutes_v1",
        "dc_layered_covariate_v1",
        "dc_layered_cs_v1",
        "dc_layered_defcon_mean_v1",
        "dc_layered_defcon_minutes_v1",
        "dc_layered_defcon_rate_v1",
        "dc_layered_history_v1",
        "dc_layered_injuries_v1",
        "dc_layered_lgbm_crowd_v1",
        "dc_layered_lgbm_crowd_v2",
        "dc_layered_lgbm_minutes_v1",
        "dc_layered_lgbm_minutes_v2",
        "dc_layered_lgbm_minutes_v3",
        "dc_layered_match_other_v1",
        "dc_layered_minutes_isotonic_v1",
        "dc_layered_minutes_order_v1",
        "dc_layered_minutes_pre_p1p6_v1",
        "dc_layered_noavail_v1",
        "dc_layered_nocs_v1",
        "dc_layered_nodefcon_v1",
        "dc_layered_nohard_v1",
        "dc_layered_nopens_v1",
        "dc_layered_odds_v1",
        "dc_layered_pen_dose_01_v1",
        "dc_layered_pen_dose_0_v1",
        "dc_layered_pen_fallback_v1",
        "dc_layered_penalty_event_v1",
        "dc_layered_predicted_xi_v1",
        "dc_layered_rate_unc_v1",
        "dc_layered_setpieces_v1",
        "dc_layered_shares_v2",
        "dc_layered_v1",
        "dc_layered_v2",
        "dc_layered_v3",
        "dc_layered_v4",
        "dc_layered_v4_e2e",
        "dc_layered_v4_native",
        "dc_layered_v4_twoscale",
        "dc_layered_xg_blend_05_v1",
        "dc_layered_xg_blend_1_v1",
        "dixon_coles_1x2_prematch_v1",
        "dixon_coles_1x2_v1",
        "dixon_coles_covariate_v1",
        "dixon_coles_cs_v1",
        "dixon_coles_history_v1",
        "dixon_coles_odds_v1",
        "dixon_coles_v1",
        "dixon_coles_v2",
        "empirical_minutes_v1",
        "empirical_minutes_v2",
        "empirical_minutes_v2_injuries",
        "empirical_minutes_v2_noavail",
        "empirical_minutes_v2_pre_p1p6",
        "ep_next_v1",
        "forecast_combine_equal_v1",
        "forecast_combine_pos_v1",
        "forecast_combine_probs_v1",
        "involvement_shares_nopens_v1",
        "involvement_shares_v1",
        "involvement_xg_blend_05_v1",
        "involvement_xg_blend_1_v1",
        "involvement_xg_gamma_v1",
        "involvement_xg_nopens_v1",
        "involvement_xg_penalty_event_v1",
        "involvement_xg_setpieces_v1",
        "involvement_xg_v1",
        "involvement_xg_v2",
        "isotonic_minutes_v1",
        "lgbm_direct_v1",
        "lgbm_direct_v2",
        "lgbm_minutes_v1",
        "lgbm_probs_v1",
        "lgbm_probs_v2",
        "odds_1x2_v1",
        "odds_poisson_v1",
        "openfpl_v1",
        "openfpl_v2",
        "other_match_conditioned_v1",
        "other_match_conditioned_v2",
        "other_player_defcon_rate_v1",
        "other_player_defcon_rate_v2",
        "other_player_nodefcon_v1",
        "other_player_v1",
        "other_priors_v1",
        "poisson_score_v1",
        "rolling_mean_v1",
        "rolling_mean_v2",
        "stacked_gbm_v1",
    }
)

_SPECS = load_model_specs()
_MODEL_KINDS = frozenset(registered_kinds())
# Score components predict on fixture rows, the others on player-fixtures.
# A kind counts as a score kind when its class is (a subclass of) the class of
# a kind used in some spec's ``score`` slot (``poisson_score`` shares one).
_SCORE_CLASSES = tuple(
    {
        kind_class(child.kind)
        for spec in _SPECS.values()
        for slot, child in spec.components.items()
        if slot == "score"
    }
)


def _is_score(kind: str) -> bool:
    return kind not in _MODEL_KINDS and issubclass(kind_class(kind), _SCORE_CLASSES)


# Known read-set violations, each a strict xfail removed with its fix (an
# owner decision, not settled here). The ``dixon_coles`` kind's schedule
# covariates (rest / congestion) read ``competition_fixtures``, which its
# ``can_read`` does not list.
_KNOWN_VIOLATIONS: dict[str, str] = {
    "dixon_coles_covariate_v1": "dixon_coles reads competition_fixtures "
    "outside its can_read (schedule covariates)",
    "dc_layered_covariate_v1": "its dixon_coles score node reads "
    "competition_fixtures outside the kind's can_read (schedule covariates)",
}


def _params() -> list[Any]:
    params: list[Any] = []
    for name in sorted(_SPECS):
        reason = _KNOWN_VIOLATIONS.get(name)
        marks = (
            [pytest.mark.xfail(raises=UndeclaredTableError, strict=True, reason=reason)]
            if reason
            else []
        )
        params.append(pytest.param(name, marks=marks, id=name))
    return params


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
def tiny_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """The D1 tiny world, staged once per worker and only read."""
    store = DataStore(tmp_path_factory.mktemp("tiny_world"))
    write_tiny_world_staged(store, build_tiny_world())
    return store


def _view(source: _Recording | DataStore, store: DataStore) -> PITView:
    return PITView(as_of=_AS_OF, cutoff=store.deadline(_AS_OF), _source=source)


def _capability_sources(spec: ModelSpec) -> dict[str, DataSource]:
    tables = set(kind_class(spec.kind).can_read)
    for feature_id in spec.features:
        name, version = feature_id.split("@", maxsplit=1)
        tables |= set(get_feature(name, int(version)).inputs)
    return {
        table: DataSource(
            columns=sorted(STAGED_SCHEMAS[table].to_schema().columns),
            train_coverage=1.0,
            predict_coverage=1.0,
        )
        for table in sorted(tables)
    }


def _capability_scoped(spec: ModelSpec) -> ModelSpec:
    """``spec`` with every node declaring its kind's whole capability."""
    return spec.model_copy(
        update={
            "data_sources": _capability_sources(spec),
            "components": {
                slot: _capability_scoped(child)
                for slot, child in spec.components.items()
            },
        }
    )


def _asked(spec: ModelSpec, store: DataStore) -> Any:
    """Second ``predict`` argument for ``spec``, built from the unrecorded store."""
    if spec.kind in _MODEL_KINDS:
        return _HORIZON
    view = _view(store, store)
    if _is_score(spec.kind):
        gws = [key.gw for key in _HORIZON]
        return (
            view.latest("fixtures", by=["season", "fixture_id"])
            .filter(pl.col("gw").is_in(gws))
            .select("season", "fixture_id", "gw", "team_h_key", "team_a_key")
            .sort("fixture_id")
            .collect()
        )
    return player_fixtures(view, _HORIZON).select("player_key", "fixture_id")


def _reads(spec: ModelSpec, store: DataStore) -> tuple[set[str], set[str]]:
    """Tables read at fit and at predict, each through a recording view."""
    cls = get_model(spec.kind) if spec.kind in _MODEL_KINDS else None
    model = (cls or get_component(spec.kind))(spec)
    asked = _asked(spec, store)
    fit = _Recording(store)
    model.fit(_view(fit, store))
    predict = _Recording(store)
    model.predict(_view(predict, store), asked)
    return fit.seen, predict.seen


def _phase_tables(spec: ModelSpec) -> tuple[set[str], set[str]]:
    sources = resolved_data_sources(spec)
    fit = {table for table, src in sources.items() if src.train_coverage is not None}
    predict = {
        table for table, src in sources.items() if src.predict_coverage is not None
    }
    return fit, predict


def _check(spec: ModelSpec, store: DataStore) -> tuple[set[str], set[str]]:
    """Assert the read-set contract for ``spec``; return its phase reads."""
    if resolved_data_sources(spec):
        fit, predict = _reads(spec, store)
        want_fit, want_predict = _phase_tables(spec)
        assert (fit - want_fit, want_fit - fit) == (set(), set()), (
            f"{spec.name} fit: (undeclared reads, declared but unused)"
        )
        assert (predict - want_predict, want_predict - predict) == (set(), set()), (
            f"{spec.name} predict: (undeclared reads, declared but unused)"
        )
        return fit, predict
    assert spec.name in _UNDECLARED_SPECS, (
        f"{spec.name} declares no data_sources; declare them (design §5.2)"
    )
    fit, predict = _reads(_capability_scoped(spec), store)
    assert fit | predict, f"{spec.name}: the recording saw no reads"
    return fit, predict


def _contract_ready(spec: ModelSpec) -> ModelSpec:
    backend = str(spec.params.get("mc_backend", "python")).strip().lower()
    if backend == "native" and not native_kernel_available():
        pytest.skip("optional fplt-mc wheel is not installed")
    return _with_contract_params(spec)


@pytest.mark.parametrize("name", _params())
def test_reads_match_declared_sources(name: str, tiny_store: DataStore) -> None:
    _check(_contract_ready(_SPECS[name]), tiny_store)


def test_undeclared_allowlist_only_shrinks() -> None:
    """Every undeclared spec is listed, and every listed spec is undeclared."""
    undeclared = {
        name for name, spec in _SPECS.items() if not resolved_data_sources(spec)
    }
    assert sorted(undeclared - _UNDECLARED_SPECS) == []
    assert sorted(_UNDECLARED_SPECS - undeclared) == []


def _declared(spec: ModelSpec, fit: set[str], predict: set[str]) -> ModelSpec:
    sources = {
        table: DataSource(
            columns=sorted(STAGED_SCHEMAS[table].to_schema().columns),
            train_coverage=1.0 if table in fit else None,
            predict_coverage=1.0 if table in predict else None,
        )
        for table in sorted(fit | predict)
    }
    return spec.model_copy(update={"data_sources": sources})


def test_a_spec_declared_from_its_reads_passes(tiny_store: DataStore) -> None:
    spec = _SPECS["rolling_mean_v1"]
    fit, predict = _check(spec, tiny_store)
    assert fit != predict  # the phases are checked separately
    declared = _declared(spec, fit, predict)
    assert _check(declared, tiny_store) == (fit, predict)


def test_an_unused_or_wrong_phase_declaration_fails(tiny_store: DataStore) -> None:
    spec = _SPECS["rolling_mean_v1"]
    fit, predict = _reads(_capability_scoped(spec), tiny_store)
    unused = _declared(spec, fit | {"teams"}, predict)
    with pytest.raises(AssertionError, match="fit: .undeclared reads, declared"):
        _check(unused, tiny_store)
    both = _declared(spec, fit | predict, fit | predict)
    with pytest.raises(AssertionError, match="unused"):
        _check(both, tiny_store)


def test_an_undeclared_table_raises_through_the_scope(tiny_store: DataStore) -> None:
    spec = _SPECS["rolling_mean_v1"]
    fit, predict = _reads(_capability_scoped(spec), tiny_store)
    missing = _declared(spec, fit - {"player_fixture_stats"}, predict)
    with pytest.raises(UndeclaredTableError) as caught:
        _check(missing, tiny_store)
    assert caught.value.owner == "rolling_mean_v1"


def test_an_unlisted_undeclared_spec_fails(tiny_store: DataStore) -> None:
    stray = _SPECS["rolling_mean_v1"].model_copy(update={"name": "not_listed_v1"})
    with pytest.raises(AssertionError, match="declares no data_sources"):
        _check(stray, tiny_store)


# Design §5.2 (F6, "production specs declare only what the live build has"):
# the specs on production decision and shadow lines do not read these tables,
# which the live build lacks. The four shadow lines below leave production.yaml
# when the F6 gate turns on (decision 2b), so their specs are not held to it.
_LIVE_BUILD_LACKS = frozenset(
    {
        "understat_player_matches",
        "understat_team_matches",
        "player_injuries",
        "competition_fixtures",
    }
)
_LEAVING_SHADOW_LINES = frozenset(
    {"openfpl_h1", "dc_v3_h1", "dc_v2_h1", "forecast_combine_h1"}
)
# Known: both layered production specs read understat_player_matches at fit
# (involvement xG) and competition_fixtures at predict (minutes congestion).
# The owner decides whether the specs or the design change.
_PRODUCTION_VIOLATIONS: dict[str, str] = {
    "dc_layered_lgbm_minutes_v3": "reads understat_player_matches at fit and "
    "competition_fixtures at predict, which the live build lacks",
    "dc_layered_lgbm_crowd_v2": "reads understat_player_matches at fit and "
    "competition_fixtures at predict, which the live build lacks",
}


def _production_specs() -> list[Any]:
    lines = load_production_ops().lines
    names = sorted(
        {line.spec for line in lines if line.line not in _LEAVING_SHADOW_LINES}
    )
    params: list[Any] = []
    for name in names:
        reason = _PRODUCTION_VIOLATIONS.get(name)
        marks = (
            [pytest.mark.xfail(raises=AssertionError, strict=True, reason=reason)]
            if reason
            else []
        )
        params.append(pytest.param(name, marks=marks, id=name))
    return params


@pytest.mark.parametrize("name", _production_specs())
def test_production_specs_read_only_what_the_live_build_has(
    name: str, tiny_store: DataStore
) -> None:
    fit, predict = _check(_contract_ready(_SPECS[name]), tiny_store)
    assert (sorted(fit & _LIVE_BUILD_LACKS), sorted(predict & _LIVE_BUILD_LACKS)) == (
        [],
        [],
    )


def test_production_violations_name_live_production_specs() -> None:
    names = {param.values[0] for param in _production_specs()}
    assert set(_PRODUCTION_VIOLATIONS) <= names
    assert "ep_next_v1" in names
    assert "dc_layered_v2" not in names


def test_components_and_predictors_are_both_covered() -> None:
    kinds = {spec.kind for spec in _SPECS.values()}
    assert kinds & _MODEL_KINDS
    assert kinds - _MODEL_KINDS
    assert _is_score("dixon_coles")
    assert _is_score("poisson_score")
    assert not _is_score("empirical_minutes_v2")
    assert not _is_score("dc_layered")
    assert set(_KNOWN_VIOLATIONS) <= set(_SPECS)
