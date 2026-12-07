"""Declared data sources: spec validation and composite resolution (F1 / F2).

A ``ModelSpec`` lists the staged tables and columns it reads under
``data_sources`` (design §5.2). This module checks those declarations against
each kind's ``can_read`` / ``must_read`` and the staged schemas, and merges a
composite's sources with its components'.

Until the F1 migration (sequencing #28) has declared sources on every spec,
only nodes that declare ``data_sources`` are checked, so undeclared specs keep
loading. ``required_tables`` does not read ``data_sources`` yet either; it
moves with that migration. ``scope_view`` builds the F3 scoped view each
model and component is given.
"""

from __future__ import annotations

from fplt.data.coverage import Phase, check_call_coverage
from fplt.data.pit import PITView
from fplt.models.spec import DataSource, ModelSpec, kind_class
from fplt.schemas.staged import STAGED_SCHEMAS


class DataSourcesError(ValueError):
    """A spec's ``data_sources`` break the F2 rules (design §5.2)."""


def validate_data_sources(spec: ModelSpec) -> None:
    """Check every node of ``spec`` that declares ``data_sources``.

    For each such node: every declared table is a staged table the kind may
    read (``can_read``) or an input of one of the node's ``features``; the
    kind's ``must_read`` and every feature input are declared; and every
    declared column exists in ``STAGED_SCHEMAS[table]``.

    Args:
        spec: Loaded (extends-resolved) spec; components are walked.

    Raises:
        DataSourcesError: A node breaks one of the rules above, or its kind is
            not registered.
        KeyError: A node lists a feature that is not registered.
    """
    for node in _nodes(spec):
        if node.data_sources:
            _validate_node(node)


def resolved_data_sources(spec: ModelSpec) -> dict[str, DataSource]:
    """Merge ``spec``'s sources with every component's (its effective sources).

    Columns are unioned (sorted). Each floor takes the stricter (max) value;
    a phase stays ``None`` only when no node reads the source in that phase.

    Args:
        spec: Spec whose tree is merged.

    Returns:
        Effective sources keyed by staged table name, sorted by table.
    """
    merged: dict[str, DataSource] = {}
    for node in _nodes(spec):
        for table, source in node.data_sources.items():
            seen = merged.get(table)
            if seen is not None:
                source = DataSource(
                    columns=sorted(set(seen.columns) | set(source.columns)),
                    train_coverage=_stricter(
                        seen.train_coverage, source.train_coverage
                    ),
                    predict_coverage=_stricter(
                        seen.predict_coverage, source.predict_coverage
                    ),
                )
            else:
                source = source.model_copy(update={"columns": sorted(source.columns)})
            merged[table] = source
    return dict(sorted(merged.items()))


def scope_view(
    view: PITView,
    spec: ModelSpec,
    *,
    phase: Phase | None = None,
    asked: object = None,
) -> PITView:
    """Narrow ``view`` to ``spec``'s effective sources (F3, design §4.4).

    ``@register_model`` / ``@register_component`` run this on the view passed
    to every ``fit`` / ``predict`` / ``sample``, so a predictor, component or
    sub-model only sees its own resolved sources and no caller can skip it.
    A child's sources are a subset of its parent's, so the nested scope it
    gets from its parent's view is exactly its own.

    Transitional: a spec tree that declares no ``data_sources`` at all gets
    ``view`` unchanged, so it inherits the scope of the view it is given (the
    full view for an undeclared top-level spec). The read-set contract test
    keeps the undeclared specs on a shrink-only list. Remove this branch once
    the F1 migration (#28) has declared sources on every spec.

    F4 (design §5.2): when ``phase`` is given and ``view`` is not scoped yet
    (the outermost call), ``check_coverage`` runs on it first, so no caller
    can skip the coverage check either. A nested component or sub-model gets
    an already scoped view from that checked call: its sources are a subset
    of the resolved ones, with floors no stricter than their merged maxima,
    so it is not re-checked. A ``rewind`` keeps the scope for the same reason.

    Args:
        view: The view the caller passes in.
        spec: The spec of the model or component about to read it.
        phase: ``fit`` or ``predict`` to run the coverage check; ``None``
            narrows only.
        asked: At predict, the call's horizon or fixtures frame
            (``fplt.data.coverage.check_call_coverage``).

    Returns:
        ``view.scoped(...)`` owned by ``spec.name``, or ``view`` itself while
        the tree declares nothing.

    Raises:
        MissingDataError: A declared source is below its floor for ``phase``.
    """
    sources = resolved_data_sources(spec)
    if not sources:
        return view
    if phase is not None and not view.is_scoped:
        check_call_coverage(view, spec, phase, asked)
    return view.scoped(
        {table: source.columns for table, source in sources.items()}, owner=spec.name
    )


def _validate_node(node: ModelSpec) -> None:
    from fplt.features.registry import get_feature
    from fplt.store.fingerprint import (
        ensure_features_registered,
        ensure_kinds_registered,
    )

    ensure_kinds_registered()
    ensure_features_registered()
    label = f"spec node {node.name!r} (kind {node.kind!r})"
    try:
        cls = kind_class(node.kind)
    except KeyError as exc:
        raise DataSourcesError(f"{label}: kind is not registered") from exc
    feature_inputs: set[str] = set()
    for feature_id in node.features:
        name, version = feature_id.split("@", maxsplit=1)
        feature_inputs |= set(get_feature(name, int(version)).inputs)
    declared = set(node.data_sources)
    unknown = sorted(declared - set(STAGED_SCHEMAS))
    if unknown:
        raise DataSourcesError(f"{label}: {unknown} are not staged tables")
    can_read: frozenset[str] = cls.can_read
    must_read: frozenset[str] = getattr(cls, "must_read", frozenset[str]())
    beyond = sorted(declared - can_read - feature_inputs)
    if beyond:
        raise DataSourcesError(
            f"{label}: declares {beyond}, outside the kind's can_read and its "
            "features' inputs"
        )
    missing = sorted((must_read | feature_inputs) - declared)
    if missing:
        raise DataSourcesError(
            f"{label}: must declare {missing} (the kind's must_read or its "
            "features' inputs)"
        )
    for table, source in sorted(node.data_sources.items()):
        columns = set(STAGED_SCHEMAS[table].to_schema().columns)
        bad = sorted(set(source.columns) - columns)
        if bad:
            raise DataSourcesError(f"{label}: {table} has no columns {bad}")


def _stricter(left: float | None, right: float | None) -> float | None:
    if left is None:
        return right
    if right is None:
        return left
    return max(left, right)


def _nodes(spec: ModelSpec) -> list[ModelSpec]:
    out = [spec]
    for child in spec.components.values():
        out.extend(_nodes(child))
    return out
