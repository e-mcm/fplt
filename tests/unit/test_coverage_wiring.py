"""F4 wiring (design §5.2): registered fit / predict / sample check coverage.

The check runs once, in ``scope_view``, on the outermost (still unscoped)
view. These tests reuse the in-memory world of ``test_check_coverage``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, ClassVar

import polars as pl
import pytest

from fplt.data import coverage as coverage_module
from fplt.data.coverage import MissingDataError, check_call_coverage, target_gws
from fplt.data.pit import PITView
from fplt.models import spec as spec_module
from fplt.models.data_sources import scope_view
from fplt.models.spec import (
    DataSource,
    ModelSpec,
    TrainWindow,
    register_component,
    register_model,
)
from fplt.types import GWKey
from tests.unit.test_check_coverage import (
    _SEASON,  # pyright: ignore[reportPrivateUsage]
    _both,  # pyright: ignore[reportPrivateUsage]
    _view,  # pyright: ignore[reportPrivateUsage]
    _world,  # pyright: ignore[reportPrivateUsage]
)

_KINDS = ("f4_probe_model", "f4_probe_child")
_STATUS = {"player_status": _both(["ep_next"])}
_HORIZON = [GWKey(_SEASON, 3)]


@pytest.fixture(autouse=True)
def _clean_registry() -> Iterator[None]:
    yield
    for kind in _KINDS:
        spec_module._REGISTRY.pop(kind, None)  # pyright: ignore[reportPrivateUsage]
        spec_module._COMPONENTS.pop(kind, None)  # pyright: ignore[reportPrivateUsage]


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, list[GWKey]]]:
    """Record each ``check_coverage`` call as ``(phase, gws)``; never raise."""
    seen: list[tuple[str, list[GWKey]]] = []

    def record(view: PITView, spec: ModelSpec, phase: str, gws: Any = ()) -> None:
        del view, spec
        seen.append((phase, list(gws)))

    monkeypatch.setattr(coverage_module, "check_coverage", record)
    return seen


def _spec(kind: str = "f4_probe_model", **sources: DataSource) -> ModelSpec:
    return ModelSpec(
        name=f"{kind}_spec",
        kind=kind,
        train_window=TrainWindow(seasons_back=2),
        data_sources=sources,
    )


class _Child:
    can_read: ClassVar[frozenset[str]] = frozenset({"player_status"})

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec

    def fit(self, view: PITView) -> PITView:
        return view

    def predict(self, view: PITView, rows: pl.DataFrame) -> PITView:
        del rows
        return view


class _Model:
    can_read: ClassVar[frozenset[str]] = frozenset({"player_status"})
    child_cls: ClassVar[type[Any] | None] = None

    def __init__(self, spec: ModelSpec) -> None:
        self.spec = spec
        child = spec.components.get("child")
        self.child = self.child_cls(child) if self.child_cls and child else None

    def fit(self, view: PITView) -> PITView:
        if self.child is not None:
            self.child.fit(view)
        return view

    def predict(self, view: PITView, horizon: list[GWKey]) -> PITView:
        del horizon
        return view

    def sample(self, view: PITView, horizon: list[GWKey], n: int) -> int:
        del view, horizon
        return n


def _fresh(cls: type[Any], **attrs: Any) -> type[Any]:
    return type(cls.__name__, (cls,), attrs)


def test_is_scoped_sees_a_scope_under_any_season_window() -> None:
    view = _view(_world())
    assert not view.is_scoped
    assert not view.within_seasons({_SEASON}).is_scoped
    scoped = view.scoped({"players": None}, owner="probe")
    assert scoped.is_scoped
    assert scoped.within_seasons({_SEASON}).is_scoped
    assert scoped.rewind(GWKey(_SEASON, 2)).is_scoped  # rewind keeps the scope
    assert view.within_seasons({_SEASON}).scoped({}, owner="probe").is_scoped


def test_target_gws_from_a_horizon_is_sorted() -> None:
    view = _view(_world())
    horizon = [GWKey(_SEASON, 4), GWKey(_SEASON, 3)]
    assert target_gws(view, horizon) == [GWKey(_SEASON, 3), GWKey(_SEASON, 4)]


def test_target_gws_from_frames_with_and_without_gw() -> None:
    view = _view(_world())
    with_gw = pl.DataFrame({"season": [_SEASON] * 3, "gw": [4, 3, 3]})
    assert target_gws(view, with_gw) == [GWKey(_SEASON, 3), GWKey(_SEASON, 4)]
    # No season: the as-of season.
    assert target_gws(view, pl.DataFrame({"gw": [3]})) == [GWKey(_SEASON, 3)]
    # Player-fixture rows: the GW comes from the visible fixtures.
    rows = pl.DataFrame({"player_key": [11, 12, 21], "fixture_id": [41, 31, 31]})
    assert target_gws(view, rows) == [GWKey(_SEASON, 3), GWKey(_SEASON, 4)]


def test_check_call_coverage_passes_targets_at_predict_only(
    calls: list[tuple[str, list[GWKey]]],
) -> None:
    view = _view(_world())
    spec = _spec(**_STATUS)
    check_call_coverage(view, spec, "fit", _HORIZON)
    check_call_coverage(view, spec, "predict", _HORIZON)
    assert calls == [("fit", []), ("predict", _HORIZON)]


def test_scope_view_checks_only_an_unscoped_view_with_a_phase(
    calls: list[tuple[str, list[GWKey]]],
) -> None:
    view = _view(_world())
    spec = _spec(**_STATUS)
    scoped = scope_view(view, spec)  # no phase: narrow only
    assert scoped.is_scoped
    assert calls == []
    again = scope_view(scoped, spec, phase="fit")  # nested: already checked
    assert again.is_scoped
    assert calls == []
    scope_view(view, spec, phase="predict", asked=_HORIZON)
    assert calls == [("predict", _HORIZON)]
    # A tree that declares nothing is not scoped, so it is not checked.
    assert scope_view(view, _spec(), phase="fit") is view
    assert calls == [("predict", _HORIZON)]


def test_registered_methods_check_once_at_the_outermost_call(
    calls: list[tuple[str, list[GWKey]]],
) -> None:
    child_cls = register_component("f4_probe_child")(_fresh(_Child))
    model_cls = register_model("f4_probe_model")(_fresh(_Model, child_cls=child_cls))
    child = _spec("f4_probe_child", **_STATUS)
    spec = _spec(**_STATUS).model_copy(update={"components": {"child": child}})
    model = model_cls(spec)
    view = _view(_world())
    model.fit(view)  # the child's fit gets the scoped view: not re-checked
    model.predict(view, horizon=_HORIZON)  # the horizon passed by keyword
    assert model.sample(view, _HORIZON, 5) == 5
    assert calls == [("fit", []), ("predict", _HORIZON), ("predict", _HORIZON)]
    # A component called directly is the outermost call: it is checked.
    rows = pl.DataFrame({"player_key": [11], "fixture_id": [31]})
    child_cls(child).predict(view, rows)
    assert calls[-1] == ("predict", _HORIZON)


def test_a_registered_model_raises_on_a_missing_source() -> None:
    """Kind guard: no wrapped method runs on a source below its floor."""
    model_cls = register_model("f4_probe_model")(_fresh(_Model))
    model = model_cls(_spec(**_STATUS))
    world = _world()
    model.fit(_view(world))
    model.predict(_view(world), _HORIZON)
    world["player_status"] = []
    for call in (
        lambda view: model.fit(view),
        lambda view: model.predict(view, _HORIZON),
        lambda view: model.sample(view, _HORIZON, 1),
    ):
        with pytest.raises(MissingDataError) as caught:
            call(_view(world))
        assert caught.value.table == "player_status"
