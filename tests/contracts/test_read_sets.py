"""Read-set contract (F3, design §4.4): each spec reads exactly what it declares.

Every spec in ``configs/models`` (points predictors and standalone
components) is fitted and then predicted on the D1 tiny world, each phase
through its own recording view. The world is its ``gw3_checked`` variant at
the GW5 deadline (horizon: double GW5), so GW1 and GW3 results are visible
and every player who did not blank has two appearances. With one appearance
each (the GW3 deadline, where GW2 is not yet checked), the rolling-history
training paths return early and their reads (the minutes models' fixture
calendar at fit) went unrecorded. The tables a phase reads must equal the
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
from tests.builders import add_declared_sources
from tests.contracts.fit_cache import (
    cached_phase_reads,
    readonly_fit_world,
    remember_phase_reads,
)
from tests.contracts.test_predictors import (
    _with_contract_params,  # pyright: ignore[reportPrivateUsage]
)
from tests.tiny_world import (
    DOUBLE_GW,
    TINY_SEASON,
    build_tiny_world,
    write_tiny_world_staged,
)

ensure_kinds_registered()
ensure_features_registered()

# GW5 deadline of the gw3_checked world: GW1 and GW3 results are visible.
_AS_OF = GWKey(TINY_SEASON, DOUBLE_GW)
_HORIZON = [_AS_OF]

# Specs that declare no data_sources yet (F1 migration, #28). Only shrinks:
# remove a name in the PR that declares its sources.
_UNDECLARED_SPECS: frozenset[str] = frozenset({})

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
# owner decision, not settled here).
_KNOWN_VIOLATIONS: dict[str, str] = {
    # The stacked model fits by predicting its member at past deadlines, so
    # the member's predict-only match_odds read happens in the stacked fit
    # phase, and no node in the tree may declare a train floor for it.
    "stacked_gbm_v1": "member match_odds read at the stacked fit has no train "
    "floor (nested walk-forward phases; owner decision)",
}


def _params() -> list[Any]:
    params: list[Any] = []
    for name in sorted(_SPECS):
        reason = _KNOWN_VIOLATIONS.get(name)
        marks = (
            [
                pytest.mark.xfail(
                    raises=(UndeclaredTableError, AssertionError),
                    strict=True,
                    reason=reason,
                )
            ]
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


@pytest.fixture(autouse=True)
def _no_coverage_reads(skip_coverage_check: None) -> None:
    """Record the model's reads only, not the F4 check's schedule reads.

    The coverage check runs on the unscoped view before narrowing it (§5.2)
    and reads ``gameweeks`` / ``fixtures`` / ``players`` whatever the spec
    declares. ``test_tiny_world_covers_every_declared_source`` runs it.
    """
    del skip_coverage_check


@pytest.fixture(scope="module")
def tiny_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """The D1 tiny world (``gw3_checked``), staged once per worker, only read."""
    store = DataStore(tmp_path_factory.mktemp("tiny_world"))
    write_tiny_world_staged(store, build_tiny_world(gw3_checked=True))
    return add_declared_sources(store)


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
    """Tables read at fit and at predict, each through a recording view.

    The tiny world is immutable here, so a spec already recorded in this
    worker returns those tables. Layered components fitted for an earlier
    spec on this world are reused; their fit reads are replayed.
    """
    cached = cached_phase_reads("tiny", spec)
    if cached is not None:
        return cached
    cls = get_model(spec.kind) if spec.kind in _MODEL_KINDS else None
    model = (cls or get_component(spec.kind))(spec)
    asked = _asked(spec, store)
    fit = _Recording(store)
    with readonly_fit_world("tiny"):
        model.fit(_view(fit, store))
    predict = _Recording(store)
    model.predict(_view(predict, store), asked)
    remember_phase_reads("tiny", spec, fit.seen, predict.seen)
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


@pytest.mark.parametrize("name", sorted(_SPECS))
def test_tiny_world_covers_every_declared_source(
    name: str, tiny_store: DataStore
) -> None:
    """F4 (§5.2): the world these contracts run on meets every spec's floors."""
    from fplt.data.coverage import check_coverage

    view = _view(tiny_store, tiny_store)
    check_coverage(view, _SPECS[name], "fit")
    check_coverage(view, _SPECS[name], "predict", _HORIZON)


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
    stray = _SPECS["rolling_mean_v1"].model_copy(
        update={"name": "not_listed_v1", "data_sources": {}}
    )
    with pytest.raises(AssertionError, match="declares no data_sources"):
        _check(stray, tiny_store)


# Design §5.2 (F6, "production specs declare only what the live build has"):
# the specs on production decision and shadow lines do not read these tables,
# which the live build lacks. The four shadow lines whose specs need them left
# production.yaml with the F6 gate (decision 2b, step 30).
_LIVE_BUILD_LACKS = frozenset(
    {
        "understat_player_matches",
        "understat_team_matches",
        "player_injuries",
        "competition_fixtures",
    }
)
# Known violations, each a strict xfail removed with its fix. None open: the
# layered production specs turned their Understat and competition_fixtures
# reads off in their F1 move (owner decision 2026-12-07).
_PRODUCTION_VIOLATIONS: dict[str, str] = {}


def _production_specs() -> list[Any]:
    lines = load_production_ops().lines
    names = sorted({line.spec for line in lines})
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


# Kind guard (bug kind workflow, step 28/30 follow-up): four proposals under
# configs/experiments/proposals carried inline component nodes without
# data_sources. They passed `fplt exp validate` (config only) and then raised
# UndeclaredTableError at their first fit, because an undeclared node inherits
# its parent's scope, which no longer holds the tables only the replaced node
# declared. Every resolved proposal arm is checked here like a registered spec.
def _proposal_arms() -> list[Any]:
    """``(arm id, resolved model)`` for each distinct arm of every proposal."""
    from fplt.backtest.component_experiment import load_base_pipeline
    from fplt.loop.ideas import intervention_to_patches, load_proposal_spec
    from fplt.loop.validate import default_proposals_dir
    from fplt.models.pipeline_patch import apply_patch, expand_grid
    from fplt.models.pipeline_spec import resolve_pipeline_model
    from fplt.models.spec_identity import spec_hash

    seen: set[str] = set()
    params: list[Any] = []
    for path in sorted(default_proposals_dir().glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        proposal = load_proposal_spec(path)
        base = load_base_pipeline(proposal.base, specs=_SPECS)
        intervention = proposal.intervention
        arms = (
            expand_grid(base, intervention.sweep, specs=_SPECS)
            if intervention.sweep is not None
            else [
                apply_patch(base, patch, specs=_SPECS)
                for patch in intervention_to_patches(intervention)
            ]
        )
        for arm in arms:
            model = resolve_pipeline_model(arm.pipeline, specs=_SPECS)
            digest = spec_hash(model)
            if digest not in seen:
                seen.add(digest)
                params.append(pytest.param(model, id=f"{path.stem}:{arm.label}"))
    return params


_PROPOSAL_ARMS = _proposal_arms()


def _undeclared_nodes(spec: ModelSpec, path: str = "model") -> list[str]:
    out = [] if spec.data_sources else [f"{path} ({spec.name})"]
    for slot, child in sorted(spec.components.items()):
        out.extend(_undeclared_nodes(child, f"{path}.{slot}"))
    return out


@pytest.mark.parametrize("model", _PROPOSAL_ARMS)
def test_every_proposal_arm_node_declares_its_sources(model: ModelSpec) -> None:
    """Every node of a resolved arm declares data_sources that pass F2."""
    from fplt.models.data_sources import validate_data_sources

    assert _undeclared_nodes(model) == [], "declare data_sources (design §5.2)"
    validate_data_sources(model)


@pytest.mark.slow
@pytest.mark.timeout(120)
@pytest.mark.parametrize("model", _PROPOSAL_ARMS)
def test_proposal_arms_read_what_they_declare(
    model: ModelSpec, tiny_store: DataStore
) -> None:
    """F3: a resolved proposal arm reads exactly its declared sources."""
    _check(_contract_ready(model), tiny_store)


def test_undeclared_node_check_names_the_node() -> None:
    v4 = _SPECS["dc_layered_v4"]
    bare = v4.components["score"].model_copy(update={"data_sources": {}})
    arm = v4.model_copy(update={"components": {**v4.components, "score": bare}})
    assert _undeclared_nodes(v4) == []
    assert _undeclared_nodes(arm) == ["model.score (dixon_coles_cs_v1)"]


def test_proposal_arms_include_the_inline_node_proposals() -> None:
    stems = {str(param.id).split(":", 1)[0] for param in _PROPOSAL_ARMS}
    assert {
        "example_data_odds_prior",
        "minutes_gate_relative_ab",
        "predicted_xi_ab",
        "prematch_1x2_prior_ab",
    } <= stems


def test_components_and_predictors_are_both_covered() -> None:
    kinds = {spec.kind for spec in _SPECS.values()}
    assert kinds & _MODEL_KINDS
    assert kinds - _MODEL_KINDS
    assert _is_score("dixon_coles")
    assert _is_score("poisson_score")
    assert not _is_score("empirical_minutes_v2")
    assert not _is_score("dc_layered")
    assert set(_KNOWN_VIOLATIONS) <= set(_SPECS)


def test_the_tick_runs_the_history_paths(tiny_store: DataStore) -> None:
    """Players have two visible appearances, so training paths read fixtures."""
    stats = _view(tiny_store, tiny_store).table("player_fixture_stats").collect()
    per_player = stats.group_by("player_key").len()
    assert per_player["len"].max() == 2
    fit, _ = _reads(_capability_scoped(_SPECS["empirical_minutes_v2"]), tiny_store)
    assert "fixtures" in fit
