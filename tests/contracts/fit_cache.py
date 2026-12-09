"""Session cache of layered components for read-only contract checks.

Read-only fits (declared reads, schema / horizon / save-load, and the
metamorphic reference) reuse a component already fitted on the same immutable
world at the same deadline. Leakage, degraded status, and duplicated-row fits
do not enter :func:`readonly_fit_world`, so they fit from scratch on a copy of
the store. Determinism keeps its own second fit outside the cache.

The cache lives for the worker process (one pytest session per xdist worker).
Keys include the world name the test passes in, so a model fitted on the tiny
league is never reused for the contract league or the squad league.
"""

from __future__ import annotations

import pickle
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, cast

from fplt.data.pit import PITView
from fplt.models.component_cache import LAYERED_COMPONENT_SLOTS
from fplt.models.composite import CompositePredictor
from fplt.models.spec import ModelSpec
from fplt.models.spec_identity import spec_hash


@dataclass(frozen=True, slots=True)
class _FittedComponent:
    """Pickled component plus the tables its fit read, if that was recorded."""

    blob: bytes
    reads: frozenset[str] | None


_WORLD: ContextVar[str | None] = ContextVar("fplt_contract_fit_world", default=None)

# (world, (season, gw, cutoff iso), component spec hash) -> fitted component.
_COMPONENTS: dict[tuple[object, ...], _FittedComponent] = {}
# (world, full spec hash) -> (fit tables, predict tables).
_PHASE_READS: dict[tuple[str, str], tuple[frozenset[str], frozenset[str]]] = {}


def _deadline_key(view: PITView) -> tuple[str, int, str]:
    return (view.as_of.season, view.as_of.gw, view.cutoff.isoformat())


def _component_key(
    world: str, view: PITView, component: ModelSpec
) -> tuple[object, ...]:
    return (world, _deadline_key(view), spec_hash(component))


def _recording_source(view: PITView) -> Any | None:
    """Recording wrapper under ``view``, if this fit is being traced."""
    source: Any = getattr(view, "_source", None)
    for _ in range(8):
        seen: Any = getattr(source, "seen", None)
        if isinstance(seen, set) and callable(getattr(source, "table", None)):
            return source
        source = getattr(source, "inner", None)
        if source is None:
            return None
    return None


def _load_component(entry: _FittedComponent) -> Any | None:
    try:
        # Test cache of a component this process just fitted.
        return pickle.loads(entry.blob)  # noqa: S301
    except (
        pickle.UnpicklingError,
        TypeError,
        AttributeError,
        EOFError,
        ModuleNotFoundError,
    ):
        return None


def _remember_component(
    model: Any,
    slot: str,
    key: tuple[object, ...],
    reads: frozenset[str] | None,
) -> None:
    existing = _COMPONENTS.get(key)
    if existing is not None and reads is None:
        return
    component = getattr(model, f"_{slot}")
    try:
        blob = pickle.dumps(component, protocol=pickle.HIGHEST_PROTOCOL)
    except (TypeError, pickle.PicklingError, AttributeError):
        return
    if reads is not None and existing is not None and existing.reads is not None:
        kept: frozenset[str] | None = existing.reads | reads
    elif reads is not None:
        kept = reads
    elif existing is not None:
        kept = existing.reads
    else:
        kept = None
    _COMPONENTS[key] = _FittedComponent(blob, kept)


def _install_read_taps(
    model: Any,
    slots: list[str],
    recorder: Any,
    captured: dict[str, frozenset[str]],
) -> list[Any]:
    """Record every table each missing slot reads, including ones already seen.

    A set-difference against the shared recorder drops a table that an earlier
    slot (or an out-of-sample predict) already touched, and the next spec then
    replays an empty read set.
    """
    tapped: list[Any] = []
    for slot in slots:
        component = getattr(model, f"_{slot}")
        original = component.fit

        def wrapped(
            view: PITView,
            *args: Any,
            _orig: Any = original,
            _slot: str = slot,
            **kwargs: Any,
        ) -> Any:
            local: set[str] = set()
            original_table = recorder.table

            def table(name: str) -> Any:
                local.add(name)
                return original_table(name)

            recorder.table = table
            try:
                return _orig(view, *args, **kwargs)
            finally:
                recorder.table = original_table
                captured[_slot] = frozenset(local)

        try:
            component.fit = wrapped  # type: ignore[method-assign]
        except (AttributeError, TypeError):
            continue
        tapped.append(component)
    return tapped


def _caching_fit(
    self: CompositePredictor,
    view: PITView,
    *,
    precomputed: dict[str, Any] | None = None,
) -> None:
    world = _WORLD.get()
    if world is None or precomputed is not None:
        _ORIGINAL_FIT(self, view, precomputed=precomputed)
        return
    ready: dict[str, Any] = {}
    missing: list[str] = []
    recorder = _recording_source(view)
    for slot in LAYERED_COMPONENT_SLOTS:
        child = self.spec.components[slot]
        key = _component_key(world, view, child)
        entry = _COMPONENTS.get(key)
        loaded: Any | None = None
        if entry is not None and (recorder is None or entry.reads is not None):
            loaded = _load_component(entry)
            if loaded is None:
                _COMPONENTS.pop(key, None)
        if loaded is None:
            missing.append(slot)
            continue
        ready[slot] = loaded
        if recorder is not None and entry is not None and entry.reads is not None:
            cast(set[str], recorder.seen).update(entry.reads)
    captured: dict[str, frozenset[str]] = {}
    tapped: list[Any] = []
    try:
        if recorder is not None and missing:
            tapped = _install_read_taps(self, missing, recorder, captured)
        _ORIGINAL_FIT(self, view, precomputed=ready or None)
    finally:
        for component in tapped:
            delattr(component, "fit")
    for slot in missing:
        reads = captured.get(slot) if recorder is not None else None
        if recorder is not None and reads is None:
            continue
        child = self.spec.components[slot]
        _remember_component(self, slot, _component_key(world, view, child), reads)


_ORIGINAL_FIT = CompositePredictor.fit
setattr(_caching_fit, "__fplt_scoped_view__", True)  # noqa: B010
CompositePredictor.fit = _caching_fit  # type: ignore[method-assign]


@contextmanager
def readonly_fit_world(world: str) -> Iterator[None]:
    """Reuse fitted layered components while fitting on immutable ``world``.

    Args:
        world: Name of the canonical store (``tiny``, ``league``, or ``squad``).
            Callers that mutate a store must not enter this context.

    Yields:
        Nothing. Restores the previous world on exit, including on error.
    """
    if not world:
        raise ValueError("readonly fit world name must be non-empty")
    token = _WORLD.set(world)
    try:
        yield
    finally:
        _WORLD.reset(token)


def cached_phase_reads(world: str, spec: ModelSpec) -> tuple[set[str], set[str]] | None:
    """Return tables a previous read-only fit/predict recorded for ``spec``.

    Args:
        world: Canonical store name passed to :func:`readonly_fit_world`.
        spec: Spec whose fit and predict reads were recorded.

    Returns:
        ``(fit tables, predict tables)``, or ``None`` when this worker has not
        recorded that pair yet.
    """
    hit = _PHASE_READS.get((world, spec_hash(spec)))
    if hit is None:
        return None
    return set(hit[0]), set(hit[1])


def remember_phase_reads(
    world: str, spec: ModelSpec, fit: set[str], predict: set[str]
) -> None:
    """Remember ``spec``'s fit and predict tables on ``world``.

    The first recording wins. A later call for the same spec does not replace
    it, so a failed assertion cannot overwrite a good recording with a partial
    one from a retried call that did not happen.

    Args:
        world: Canonical store name.
        spec: Spec that was fitted and predicted.
        fit: Tables read during fit.
        predict: Tables read during predict.
    """
    _PHASE_READS.setdefault(
        (world, spec_hash(spec)), (frozenset(fit), frozenset(predict))
    )
