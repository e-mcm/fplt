"""Parameter sweeps: grid arms, response curves, holdout re-test (toolkit §2.7).

Expands patch-path grids via ``pipeline_patch.expand_grid``, builds
response-curve (1-D) and heatmap (2-D) tables from selection-window metrics,
and re-tests only the selected point on the holdout
(``fplt-experiments.md`` §8 / §2 rule 4).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import polars as pl
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fplt.backtest.decision_engine import holdout_arms_to_test, select_arm
from fplt.models.pipeline_patch import ResolvedArm, expand_grid
from fplt.models.pipeline_spec import PipelineSpec
from fplt.models.spec import ModelSpec
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.schemas.sweeps import (
    HEATMAP_COLUMNS,
    RESPONSE_CURVE_COLUMNS,
    HeatmapSchema,
    ResponseCurveSchema,
)
from fplt.utils.frames import require_dataframe


class SweepGrid(BaseModel):
    """Cartesian grid of dotted patch paths → value sequences.

    Path key order does not affect arm hashes; expansion sorts paths before
    the product (same contract as ``expand_grid``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    paths: dict[str, tuple[Any, ...]] = Field(default_factory=dict)

    @field_validator("paths", mode="before")
    @classmethod
    def _tupleise(cls, value: object) -> dict[str, tuple[Any, ...]]:
        if not isinstance(value, Mapping):
            raise ValueError("paths must be a mapping of path → sequence")
        mapping = cast(Mapping[object, object], value)
        out: dict[str, tuple[Any, ...]] = {}
        for raw_path, raw_vals in mapping.items():
            path = str(raw_path).strip()
            if not path:
                raise ValueError("sweep paths must be non-empty strings")
            if not isinstance(raw_vals, Sequence) or isinstance(raw_vals, (str, bytes)):
                raise ValueError(f"grid values for {path!r} must be a sequence")
            seq = cast(Sequence[Any], raw_vals)
            vals = tuple(seq)
            if not vals:
                raise ValueError(f"grid values for {path!r} must be non-empty")
            out[path] = vals
        return out


@dataclass(frozen=True)
class SweepResult:
    """Resolved grid arms plus selection / holdout readout and tables."""

    arms: tuple[ResolvedArm, ...]
    selected_arm: str | None
    holdout_arms: tuple[str, ...]
    response_curve: pl.DataFrame | None
    heatmap: pl.DataFrame | None


def grid_paths_ordered(
    grid: Mapping[str, Sequence[Any]] | SweepGrid,
) -> tuple[str, ...]:
    """Return sorted patch paths used for cartesian expansion order."""
    paths = _as_path_map(grid)
    return tuple(sorted(paths))


def grid_resolution(grid: Mapping[str, Sequence[Any]] | SweepGrid) -> int:
    """Return the number of arms a grid expands to (1 for an empty grid)."""
    paths = _as_path_map(grid)
    if not paths:
        return 1
    n = 1
    for values in paths.values():
        n *= len(values)
    return n


def expand_sweep_arms(
    base: PipelineSpec,
    grid: Mapping[str, Sequence[Any]] | SweepGrid,
    *,
    specs: dict[str, ModelSpec] | None = None,
    base_label: str | None = None,
) -> list[ResolvedArm]:
    """Expand a sweep grid into resolved pipeline arms.

    Ordering matches ``expand_grid``: sorted path names, then
    ``itertools.product`` over each path's value list. Empty grids yield the
    single control (empty-patch) arm.

    Args:
        base: Pipeline to patch.
        grid: Path → values (or a ``SweepGrid``).
        specs: Optional ModelSpec registry.
        base_label: Name used in auto-labels.

    Returns:
        One ``ResolvedArm`` per grid combination.
    """
    path_map = _as_path_map(grid)
    return expand_grid(base, path_map, specs=specs, base_label=base_label)


def arm_key(arm: ResolvedArm) -> str:
    """Stable key for an arm in metric maps (auto-label)."""
    return arm.label


def build_response_curve(
    arms: Sequence[ResolvedArm],
    metrics: Mapping[str, float],
    *,
    path: str,
    metric: str,
    window: str = "primary",
    ci: Mapping[str, tuple[float | None, float | None]] | None = None,
    selected_arm: str | None = None,
) -> pl.DataFrame:
    """Build a one-parameter response-curve table ordered by ``param_value``.

    Args:
        arms: Resolved sweep arms (each must carry ``path`` in its patch).
        metrics: Oriented metric values keyed by ``arm_key`` / label
            (higher ⇒ better for selection).
        path: The single swept dotted path.
        metric: Metric name recorded on each row.
        window: Window label (selection window, e.g. ``primary``).
        ci: Optional ``(ci_lo, ci_hi)`` per arm key.
        selected_arm: Arm label marked ``selected=True`` (holdout candidate).

    Returns:
        ``ResponseCurveSchema`` table sorted by ``param_value``.

    Raises:
        ValueError: Arms missing ``path``, non-numeric values, or duplicate
            param values.
    """
    if not path.strip():
        raise ValueError("path must be a non-empty string")
    rows: list[dict[str, object]] = []
    seen_values: set[float] = set()
    for arm in arms:
        if path not in arm.patch:
            raise ValueError(
                f"arm {arm.label!r} patch does not include swept path {path!r}"
            )
        raw = arm.patch[path]
        param_value = _as_float(raw, path=path)
        if param_value in seen_values:
            raise ValueError(f"duplicate param_value {param_value!r} on path {path!r}")
        seen_values.add(param_value)
        key = arm_key(arm)
        lo, hi = (None, None) if ci is None else ci.get(key, (None, None))
        rows.append(
            {
                "arm": key,
                "param_path": path,
                "param_value": param_value,
                "metric": metric,
                "window": window,
                "value": _finite_or_none(metrics.get(key, float("nan"))),
                "ci_lo": _finite_or_none(lo) if lo is not None else None,
                "ci_hi": _finite_or_none(hi) if hi is not None else None,
                "selected": key == selected_arm,
                "schema_version": SCHEMA_VERSION,
            }
        )
    rows.sort(key=lambda r: float(r["param_value"]))  # type: ignore[arg-type]
    frame = pl.DataFrame(rows, schema=RESPONSE_CURVE_COLUMNS)
    return require_dataframe(ResponseCurveSchema.validate(frame))


def build_heatmap(
    arms: Sequence[ResolvedArm],
    metrics: Mapping[str, float],
    *,
    path_x: str,
    path_y: str,
    metric: str,
    window: str = "primary",
    ci: Mapping[str, tuple[float | None, float | None]] | None = None,
    selected_arm: str | None = None,
) -> pl.DataFrame:
    """Build a two-parameter heatmap table ordered by ``(x, y)`` values.

    Args:
        arms: Resolved sweep arms (each must carry both paths).
        metrics: Oriented metric values keyed by arm label.
        path_x: First swept dotted path (columns).
        path_y: Second swept dotted path (rows).
        metric: Metric name recorded on each row.
        window: Window label.
        ci: Optional CI bounds per arm key.
        selected_arm: Arm label marked ``selected=True``.

    Returns:
        ``HeatmapSchema`` table sorted by ``param_value_x`` then
        ``param_value_y``.

    Raises:
        ValueError: Missing paths, non-numeric values, or identical paths.
    """
    if not path_x.strip() or not path_y.strip():
        raise ValueError("path_x and path_y must be non-empty strings")
    if path_x == path_y:
        raise ValueError("path_x and path_y must differ for a heatmap")
    rows: list[dict[str, object]] = []
    seen: set[tuple[float, float]] = set()
    for arm in arms:
        if path_x not in arm.patch or path_y not in arm.patch:
            raise ValueError(
                f"arm {arm.label!r} patch must include {path_x!r} and {path_y!r}"
            )
        x = _as_float(arm.patch[path_x], path=path_x)
        y = _as_float(arm.patch[path_y], path=path_y)
        if (x, y) in seen:
            raise ValueError(f"duplicate heatmap cell ({x!r}, {y!r})")
        seen.add((x, y))
        key = arm_key(arm)
        lo, hi = (None, None) if ci is None else ci.get(key, (None, None))
        rows.append(
            {
                "arm": key,
                "param_path_x": path_x,
                "param_value_x": x,
                "param_path_y": path_y,
                "param_value_y": y,
                "metric": metric,
                "window": window,
                "value": _finite_or_none(metrics.get(key, float("nan"))),
                "ci_lo": _finite_or_none(lo) if lo is not None else None,
                "ci_hi": _finite_or_none(hi) if hi is not None else None,
                "selected": key == selected_arm,
                "schema_version": SCHEMA_VERSION,
            }
        )
    rows.sort(
        key=lambda r: (float(r["param_value_x"]), float(r["param_value_y"]))  # type: ignore[arg-type]
    )
    frame = pl.DataFrame(rows, schema=HEATMAP_COLUMNS)
    return require_dataframe(HeatmapSchema.validate(frame))


def select_sweep_point(
    selection_scores: Mapping[str, float],
    *,
    exclude: Sequence[str] = (),
    control_arm: str = "control",
) -> str:
    """Pick the best non-control arm on the selection window.

    Scores are oriented (higher ⇒ better). Delegates to
    ``decision_engine.select_arm``.
    """
    return select_arm(
        selection_scores,
        exclude=exclude,
        control_arm=control_arm,
    )


def holdout_series_for_selected(
    holdout_series: Mapping[str, Sequence[float]],
    selected_arm: str,
    *,
    control_arm: str = "control",
) -> dict[str, list[float]]:
    """Keep only the selected treatment arm's holdout series.

    Extra arms in ``holdout_series`` are dropped (multiple-comparison guard).
    Control is never required in the treatment-keyed map.

    Args:
        holdout_series: Treatment arm → paired ``d_t`` on the holdout.
        selected_arm: Arm chosen on primary/confirm.
        control_arm: Control label (excluded from the returned map).

    Returns:
        Mapping with at most the selected arm's series.

    Raises:
        ValueError: ``selected_arm`` equals ``control_arm``.
    """
    if selected_arm == control_arm:
        raise ValueError("selected_arm must be a treatment arm, not control")
    series = holdout_series.get(selected_arm)
    if series is None:
        return {}
    return {selected_arm: list(series)}


def run_sweep(
    base: PipelineSpec,
    grid: Mapping[str, Sequence[Any]] | SweepGrid,
    *,
    selection_scores: Mapping[str, float],
    metric: str,
    window: str = "primary",
    ci: Mapping[str, tuple[float | None, float | None]] | None = None,
    holdout_series: Mapping[str, Sequence[float]] | None = None,
    exclude: Sequence[str] = (),
    control_arm: str = "control",
    specs: dict[str, ModelSpec] | None = None,
    base_label: str | None = None,
) -> SweepResult:
    """Expand a grid, build curve/heatmap tables, select and gate holdout.

    Selection uses ``selection_scores`` only. When ``holdout_series`` is
    provided, only the selected arm is retained for re-test reporting
    (extras ignored). One-path grids yield a response curve; two-path grids
    a heatmap; wider grids leave both tables ``None``.

    Args:
        base: Pipeline to patch.
        grid: Sweep grid.
        selection_scores: Oriented scores keyed by arm label.
        metric: Metric name for tables.
        window: Selection-window label on tables.
        ci: Optional CI bounds per arm.
        holdout_series: Optional holdout ``d_t`` keyed by treatment arm
            (extras beyond the selected point are ignored).
        exclude: Arms barred from winning (e.g. oracle).
        control_arm: Control label.
        specs: Optional ModelSpec registry.
        base_label: Auto-label base name.

    Returns:
        ``SweepResult`` with arms, selected point, holdout arm set, and
        tables.
    """
    arms = tuple(expand_sweep_arms(base, grid, specs=specs, base_label=base_label))
    paths = grid_paths_ordered(grid)

    selected: str | None = None
    holdout_arms: tuple[str, ...] = ()
    if selection_scores:
        selected = select_sweep_point(
            selection_scores,
            exclude=exclude,
            control_arm=control_arm,
        )
        holdout_arms = holdout_arms_to_test(selected, control_arm=control_arm)
        if holdout_series is not None:
            # Drop extras so callers cannot accidentally score other arms.
            _ = holdout_series_for_selected(
                holdout_series,
                selected,
                control_arm=control_arm,
            )

    response: pl.DataFrame | None = None
    heatmap: pl.DataFrame | None = None
    if len(paths) == 1:
        response = build_response_curve(
            arms,
            selection_scores,
            path=paths[0],
            metric=metric,
            window=window,
            ci=ci,
            selected_arm=selected,
        )
    elif len(paths) == 2:
        heatmap = build_heatmap(
            arms,
            selection_scores,
            path_x=paths[0],
            path_y=paths[1],
            metric=metric,
            window=window,
            ci=ci,
            selected_arm=selected,
        )
    # Wider grids still expand arms; curve/heatmap need 1-D or 2-D.

    return SweepResult(
        arms=arms,
        selected_arm=selected,
        holdout_arms=holdout_arms,
        response_curve=response,
        heatmap=heatmap,
    )


def _as_path_map(
    grid: Mapping[str, Sequence[Any]] | SweepGrid,
) -> dict[str, Sequence[Any]]:
    """Normalise a grid input to a path → sequence mapping."""
    if isinstance(grid, SweepGrid):
        return dict(grid.paths)
    return {str(k): v for k, v in grid.items()}


def _as_float(value: object, *, path: str) -> float:
    """Coerce a patch value to float for curve/heatmap axes."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"swept path {path!r} requires a numeric value, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"swept path {path!r} value must be finite, got {value!r}")
    return out


def _finite_or_none(value: float) -> float | None:
    """Convert non-finite floats to ``None`` for nullable schema fields."""
    if not math.isfinite(value):
        return None
    return float(value)


__all__ = [
    "SweepGrid",
    "SweepResult",
    "arm_key",
    "build_heatmap",
    "build_response_curve",
    "expand_sweep_arms",
    "grid_paths_ordered",
    "grid_resolution",
    "holdout_series_for_selected",
    "run_sweep",
    "select_sweep_point",
]
