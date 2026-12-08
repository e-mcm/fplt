"""F3 wiring: registered models, components and features read scoped views."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, ClassVar

import pandera.polars as pa
import polars as pl
import pytest

from fplt.data.pit import PITView, UndeclaredTableError
from fplt.features.registry import Feature, call_feature
from fplt.models import spec as spec_module
from fplt.models.data_sources import scope_view
from fplt.models.spec import DataSource, ModelSpec, register_component, register_model
from fplt.types import GWKey

_AS_OF = GWKey("2024-25", 2)
_CUTOFF = datetime(2024, 8, 23, 17, 0, tzinfo=UTC)
_AT = datetime(2024, 8, 1, tzinfo=UTC)
_KINDS = ("f3_probe_model", "f3_probe_model_alias", "f3_probe_child", "f3_probe_sub")


@pytest.fixture(autouse=True)
def _no_coverage_check(skip_coverage_check: None) -> None:
    """These probes test F3 scoping on fake sources; F4 has its own tests."""
    del skip_coverage_check


class _Source:
    def table(self, name: str) -> pl.LazyFrame:
        return pl.DataFrame(
            {
                "season": ["2024-25"],
                "player_key": [1],
                "fixture_id": [10],
                "available_at": [_AT],
                "position": ["MID"],
                "minutes": [90],
                "table": [name],
            }
        ).lazy()

    def deadline(self, gw: GWKey) -> datetime:
        del gw
        return _AT


def _view() -> PITView:
    return PITView(as_of=_AS_OF, cutoff=_CUTOFF, _source=_Source())


def _source(*columns: str) -> DataSource:
    return DataSource(columns=list(columns), train_coverage=1.0)


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    yield
    for kind in _KINDS:
        spec_module._REGISTRY.pop(kind, None)  # pyright: ignore[reportPrivateUsage]
        spec_module._COMPONENTS.pop(kind, None)  # pyright: ignore[reportPrivateUsage]


class _Child:
    can_read: ClassVar[frozenset[str]] = frozenset({"players"})

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.seen: list[PITView] = []

    def fit(self, view: PITView) -> None:
        self.seen.append(view)

    def predict(self, view: PITView, rows: pl.DataFrame) -> pl.DataFrame:
        del rows
        return view.table("players").collect()


class _Model:
    can_read: ClassVar[frozenset[str]] = frozenset({"players", "fixtures"})
    child_cls: ClassVar[type[_Child]] = _Child

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        self.seen: list[PITView] = []
        self.child = (
            self.child_cls(spec.components["child"])
            if "child" in spec.components
            else None
        )

    def fit(self, view: PITView, *, extra: int = 0) -> int:
        self.seen.append(view)
        if self.child is not None:
            self.child.fit(view)
        return extra

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        del horizon
        return view.table("players").collect()


def _fresh(cls: type[Any], **attrs: Any) -> type[Any]:
    """A subclass to register, so wrapping never touches the shared class."""
    return type(cls.__name__, (cls,), attrs)


def _spec(**sources: DataSource) -> ModelSpec:
    return ModelSpec(name="probe", kind="f3_probe_model", data_sources=sources)


def test_registered_model_reads_a_view_scoped_to_its_spec() -> None:
    cls = register_model("f3_probe_model")(_fresh(_Model))
    model = cls(_spec(players=_source("position")))
    assert model.fit(_view(), extra=3) == 3
    (seen,) = model.seen
    with pytest.raises(UndeclaredTableError) as caught:
        seen.table("fixtures")
    assert caught.value.owner == "probe"
    frame = model.predict(_view(), [_AS_OF])
    assert "position" in frame.columns
    assert "minutes" not in frame.columns
    assert {"season", "player_key", "available_at"} <= set(frame.columns)


def test_an_undeclared_spec_tree_gets_the_view_it_was_given() -> None:
    cls = register_model("f3_probe_model")(_fresh(_Model))
    model = cls(_spec())
    view = _view()
    model.fit(view)
    assert model.seen == [view]
    assert model.seen[0] is view
    assert "minutes" in model.predict(view, [_AS_OF]).columns


def test_a_component_gets_its_own_narrower_scope() -> None:
    child_cls = register_component("f3_probe_child")(_fresh(_Child))
    model_cls = register_model("f3_probe_model")(_fresh(_Model, child_cls=child_cls))
    child = ModelSpec(
        name="child_spec",
        kind="f3_probe_child",
        data_sources={"players": _source("minutes")},
    )
    spec = ModelSpec(
        name="parent_spec",
        kind="f3_probe_model",
        components={"child": child},
        data_sources={"fixtures": _source("fixture_id")},
    )
    model = model_cls(spec)
    model.fit(_view())
    (parent_view,) = model.seen
    parent_view.table("players")  # the parent's effective sources include it
    assert model.child is not None
    (child_view,) = model.child.seen
    with pytest.raises(UndeclaredTableError) as caught:
        child_view.table("fixtures")
    assert caught.value.owner == "child_spec"
    frame = model.child.predict(parent_view, pl.DataFrame())
    assert "minutes" in frame.columns
    assert "position" not in frame.columns


def test_methods_are_wrapped_once_across_kinds_and_subclasses() -> None:
    cls = register_model("f3_probe_model")(_fresh(_Model))
    wrapped_fit = cls.fit
    register_model("f3_probe_model_alias")(cls)
    assert cls.fit is wrapped_fit
    assert inspect.unwrap(cls.fit) is _Model.fit
    assert not hasattr(cls, "sample")
    assert not hasattr(_Model.fit, "__wrapped__")

    class _Sub(_Model):
        def fit(self, view: PITView, *, extra: int = 0) -> int:
            return super().fit(view, extra=extra) + 1

    sub = register_model("f3_probe_sub")(_fresh(_Sub))
    model = sub(_spec(players=_source("position")))
    assert model.fit(_view()) == 1
    (seen,) = model.seen
    # The parent's wrapper re-scopes with the same spec: the view is reused.
    assert scope_view(seen, model.spec) is seen


def test_sample_is_scoped_too() -> None:
    class _Sampler(_Model):
        def sample(self, view: PITView, horizon: list[GWKey], n: int) -> Any:
            del horizon, n
            return view

    cls = register_model("f3_probe_model")(_fresh(_Sampler))
    seen = cls(_spec(players=_source("position"))).sample(_view(), [_AS_OF], 2)
    with pytest.raises(UndeclaredTableError):
        seen.table("fixtures")


class _AnySchema(pa.DataFrameModel):
    player_key: int


def test_call_feature_narrows_the_view_to_the_feature_inputs() -> None:
    def probe(view: PITView) -> pl.DataFrame:
        return view.table("players").collect()

    def leaky(view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        del horizon
        return view.table("fixtures").collect()

    good = Feature("probe", 1, "player_gw", ("players",), _AnySchema, probe)
    assert "minutes" in call_feature(good, _view()).columns
    bad = Feature("leaky", 3, "player_fixture", ("players",), _AnySchema, leaky)
    with pytest.raises(UndeclaredTableError) as caught:
        call_feature(bad, _view(), [_AS_OF])
    assert (caught.value.table, caught.value.owner) == ("fixtures", "leaky@3")
