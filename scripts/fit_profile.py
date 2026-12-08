#!/usr/bin/env python3
"""Split one warm fit+predict's wall clock between the data layer and the model.

A profiler inflates small polars calls about 2.5 times, so this script uses
none. It wraps a few library functions by name for the length of one run,
times them with ``time.perf_counter`` and restores them afterwards. Regions
are exclusive and the outermost wins: a table read inside the coverage check
counts as coverage. ``remainder`` is the model's own work (fit, simulation and
the collects it issues), so the regions sum to the total.

=============  ==========================================================
Region         Wrapped functions
=============  ==========================================================
``coverage``   ``fplt.models.data_sources.check_call_coverage`` (F4 check)
``pandera``    ``pandera`` polars ``DataFrameSchema.validate``
``reads``      ``PITView.latest`` / ``PITView.table`` / ``DataStore.table`` /
               ``CuratedBuildSource.table`` (lazy plan build only)
=============  ==========================================================

It also counts ``PITView.latest`` calls against distinct
``(table, by, cutoff, scope)`` keys (scope = ``PITView.cache_identity``) and
distinct ``(table, by, cutoff)`` keys, source table reads and
``LazyFrame.collect`` calls by region. The view is built as the live predict
path builds it (``within_seasons`` of the spec's train window). A warm-up run
first fills import and in-process caches; then the fastest of ``--repeats``
instrumented runs is reported. The wrappers add a few microseconds per call.

If a wrapped name disappears from the library, the run stops with
``WrapTargetMissingError`` before anything is patched; update
``DEFAULT_TARGETS`` below. No library code is changed.

Usage::

    make fit-profile ARGS='dc_layered_v4 --season 2025-26 --gw 20'
    uv run python scripts/fit_profile.py dc_layered_v4 --season 2025-26 --gw 20 \
        --horizon 3 --per-table
    uv run python scripts/fit_profile.py dc_layered_v4 --season 2025-26 --gw 20 \
        --build-id <id> --json
"""

from __future__ import annotations

import argparse
import functools
import importlib
import inspect
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# Importing the packages registers the predictors with get_model.
import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.direct  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.ensemble  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.external.openfpl  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.walk_forward import allowed_seasons, horizon_for
from fplt.data.pit import PITData, TableSource
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, get_model, load_model_specs
from fplt.settings import get_settings
from fplt.store.builds import CuratedBuildSource
from fplt.types import GWKey

REGIONS: tuple[str, ...] = ("coverage", "pandera", "reads")
REMAINDER = "remainder"
# Region label for calls made outside every wrapped region (the model's code).
MODEL = "model"
PHASES: tuple[str, ...] = ("fit", "predict")
_LATEST = "PITView.latest"


@dataclass(frozen=True, slots=True)
class WrapTarget:
    """One library function wrapped by name for the length of a profiled run.

    Attributes:
        module: Importable module that owns the name.
        qualname: ``function`` or ``Class.method`` inside ``module``.
        region: Region the call opens when no region is active, or ``None``
            to count and time the call without opening one.
        per_table: Whether the second positional argument is a table name to
            count reads by.
    """

    module: str
    qualname: str
    region: str | None
    per_table: bool = False

    @property
    def label(self) -> str:
        """Display label (the qualname)."""
        return self.qualname


DEFAULT_TARGETS: tuple[WrapTarget, ...] = (
    WrapTarget("fplt.models.data_sources", "check_call_coverage", "coverage"),
    WrapTarget("pandera.api.polars.container", "DataFrameSchema.validate", "pandera"),
    WrapTarget("fplt.data.pit", _LATEST, "reads", per_table=True),
    WrapTarget("fplt.data.pit", "PITView.table", "reads", per_table=True),
    WrapTarget("fplt.data.store", "DataStore.table", "reads", per_table=True),
    WrapTarget(
        "fplt.store.builds", "CuratedBuildSource.table", "reads", per_table=True
    ),
    WrapTarget("polars", "LazyFrame.collect", None),
)
_SOURCE_READS = ("DataStore.table", "CuratedBuildSource.table")


class WrapTargetMissingError(LookupError):
    """A wrapped library name no longer exists (or is no longer a function)."""

    def __init__(self, target: WrapTarget, reason: str) -> None:
        """Name the target and say what to update."""
        super().__init__(
            f"cannot wrap {target.module}.{target.qualname}: {reason}. The "
            "library renamed or removed it; update DEFAULT_TARGETS in "
            "scripts/fit_profile.py."
        )
        self.target = target


@dataclass(slots=True)
class Recorder:
    """Accumulates timings and counts from the wrapped calls of one run."""

    phase: str = "fit"
    # Active region stack; only the outermost entry is ever pushed.
    stack: list[str] = field(default_factory=list[str])
    depth: Counter[str] = field(default_factory=Counter[str])
    region_seconds: defaultdict[tuple[str, str], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    phase_seconds: defaultdict[str, float] = field(
        default_factory=lambda: defaultdict(float)
    )
    calls: Counter[tuple[str, str]] = field(default_factory=Counter[tuple[str, str]])
    seconds: defaultdict[tuple[str, str], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    table_calls: Counter[tuple[str, str]] = field(
        default_factory=Counter[tuple[str, str]]
    )
    latest_keys: set[tuple[Hashable, ...]] = field(default_factory=set[Any])
    latest_unscoped: set[tuple[Hashable, ...]] = field(default_factory=set[Any])
    latest_by_table: dict[str, set[tuple[Hashable, ...]]] = field(
        default_factory=dict[str, set[Any]]
    )

    @property
    def region(self) -> str:
        """Region the current call runs in (``model`` outside every region)."""
        return self.stack[0] if self.stack else MODEL

    def record_latest(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        """Record the read key of one ``PITView.latest(name, by)`` call.

        Raises:
            WrapTargetMissingError: The call no longer passes ``name`` / ``by``.
        """
        try:
            view = args[0]
            name = args[1] if len(args) > 1 else kwargs["name"]
            by = args[2] if len(args) > 2 else kwargs["by"]
            scope = view.cache_identity
        except (IndexError, KeyError, AttributeError) as exc:
            target = next(t for t in DEFAULT_TARGETS if t.label == _LATEST)
            raise WrapTargetMissingError(
                target, f"expected latest(name, by) and cache_identity ({exc!r})"
            ) from exc
        unscoped = (name, tuple(by), view.cutoff)
        self.latest_unscoped.add(unscoped)
        self.latest_keys.add((*unscoped, scope))
        self.latest_by_table.setdefault(name, set()).add((*unscoped, scope))


def _wrap(
    target: WrapTarget, original: Callable[..., Any], recorder: Recorder
) -> Callable[..., Any]:
    """Return ``original`` wrapped to time and count each call into ``recorder``."""
    label = target.label

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        region = recorder.region
        recorder.calls[(label, region)] += 1
        if target.per_table and len(args) > 1 and isinstance(args[1], str):
            recorder.table_calls[(label, args[1])] += 1
        if label == _LATEST:
            recorder.record_latest(args, kwargs)
        opens = target.region is not None and not recorder.stack
        if opens:
            recorder.stack.append(str(target.region))
        recorder.depth[label] += 1
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            elapsed = time.perf_counter() - start
            recorder.depth[label] -= 1
            if recorder.depth[label] == 0:
                recorder.seconds[(label, region)] += elapsed
            if opens:
                recorder.stack.pop()
                recorder.region_seconds[(recorder.phase, str(target.region))] += elapsed

    return wrapper


def resolve_target(target: WrapTarget) -> tuple[Any, str, Callable[..., Any], bool]:
    """Find the function a target names.

    Returns:
        ``(owner, attribute, original function, owner defines it itself)``.

    Raises:
        WrapTargetMissingError: The module, owner or attribute is gone, or the
            attribute is not a plain function.
    """
    try:
        owner: Any = importlib.import_module(target.module)
    except ModuleNotFoundError as exc:
        raise WrapTargetMissingError(target, "module not found") from exc
    *path, name = target.qualname.split(".")
    for part in path:
        if not hasattr(owner, part):
            raise WrapTargetMissingError(target, f"{part!r} not found")
        owner = getattr(owner, part)
    try:
        original = inspect.getattr_static(owner, name)
    except AttributeError as exc:
        raise WrapTargetMissingError(target, f"{name!r} not found") from exc
    if not inspect.isfunction(original):
        raise WrapTargetMissingError(
            target, f"{name!r} is a {type(original).__name__}, not a function"
        )
    return owner, name, original, name in vars(owner)


@contextmanager
def instrumented(
    recorder: Recorder, targets: Sequence[WrapTarget] = DEFAULT_TARGETS
) -> Iterator[Recorder]:
    """Wrap ``targets`` for the block and restore them on exit, even on error.

    Every target is resolved before anything is patched, so a missing name
    leaves the library untouched.

    Raises:
        WrapTargetMissingError: A target no longer exists.
    """
    resolved = [(t, *resolve_target(t)) for t in targets]
    patched: list[tuple[Any, str, Callable[..., Any], bool]] = []
    try:
        for target, owner, name, original, own in resolved:
            setattr(owner, name, _wrap(target, original, recorder))
            patched.append((owner, name, original, own))
        yield recorder
    finally:
        for owner, name, original, own in reversed(patched):
            if own:
                setattr(owner, name, original)
            else:
                delattr(owner, name)


@dataclass(frozen=True, slots=True)
class FunctionStats:
    """Calls and inclusive seconds of one wrapped function, split by region."""

    label: str
    calls: int
    seconds: float
    by_region: dict[str, dict[str, float]]


@dataclass(frozen=True, slots=True)
class TableReads:
    """Read counts of one table in one run."""

    table: str
    latest: int
    latest_distinct: int
    pit_table: int
    source_reads: int


@dataclass(frozen=True, slots=True)
class FitProfile:
    """Wall-clock split and call counts of one fit+predict (the fastest run).

    ``regions`` maps each region and ``remainder`` to ``fit`` / ``predict`` /
    ``total`` seconds; regions sum to ``phases`` by construction.
    """

    spec: str
    as_of: str
    horizon: list[str]
    source: str
    warmup: int
    run_totals: list[float]
    phases: dict[str, float]
    total: float
    regions: dict[str, dict[str, float]]
    counts: dict[str, int]
    functions: list[FunctionStats]
    tables: list[TableReads]


def summarise(
    recorder: Recorder,
    *,
    spec: str,
    as_of: GWKey,
    horizon: Sequence[GWKey],
    source: str,
    warmup: int,
    run_totals: Sequence[float],
) -> FitProfile:
    """Build the report of one instrumented run from its recorder."""
    phases = {phase: float(recorder.phase_seconds[phase]) for phase in PHASES}
    regions: dict[str, dict[str, float]] = {}
    for region in REGIONS:
        row = {p: float(recorder.region_seconds[(p, region)]) for p in PHASES}
        regions[region] = row
    regions[REMAINDER] = {
        phase: phases[phase] - sum(regions[r][phase] for r in REGIONS)
        for phase in PHASES
    }
    for row in regions.values():
        row["total"] = sum(row[phase] for phase in PHASES)
    functions: list[FunctionStats] = []
    for target in DEFAULT_TARGETS:
        label = target.label
        by_region = {
            region: {
                "calls": recorder.calls[(label, region)],
                "seconds": float(recorder.seconds[(label, region)]),
            }
            for region in (*REGIONS, MODEL)
            if recorder.calls[(label, region)]
        }
        functions.append(
            FunctionStats(
                label=label,
                calls=sum(int(v["calls"]) for v in by_region.values()),
                seconds=sum(v["seconds"] for v in by_region.values()),
                by_region=by_region,
            )
        )
    stats = {f.label: f for f in functions}
    names = sorted({name for _, name in recorder.table_calls})
    tables = [
        TableReads(
            table=name,
            latest=recorder.table_calls[(_LATEST, name)],
            latest_distinct=len(recorder.latest_by_table.get(name, ())),
            pit_table=recorder.table_calls[("PITView.table", name)],
            source_reads=sum(recorder.table_calls[(s, name)] for s in _SOURCE_READS),
        )
        for name in names
    ]
    tables.sort(key=lambda t: (-t.latest, -t.source_reads, t.table))
    counts = {
        "latest": stats[_LATEST].calls,
        "latest_distinct_scoped": len(recorder.latest_keys),
        "latest_distinct_unscoped": len(recorder.latest_unscoped),
        "pit_table": stats["PITView.table"].calls,
        "source_reads": sum(stats[s].calls for s in _SOURCE_READS),
        "collect": stats["LazyFrame.collect"].calls,
        "pandera_validations": stats["DataFrameSchema.validate"].calls,
        "coverage_checks": stats["check_call_coverage"].calls,
    }
    return FitProfile(
        spec=spec,
        as_of=f"{as_of.season} GW{as_of.gw}",
        horizon=[f"{gw.season} GW{gw.gw}" for gw in horizon],
        source=source,
        warmup=warmup,
        run_totals=list(run_totals),
        phases=phases,
        total=sum(phases.values()),
        regions=regions,
        counts=counts,
        functions=functions,
        tables=tables,
    )


def cap_n_sims(spec: ModelSpec, n_sims: int) -> ModelSpec:
    """Lower ``params.n_sims`` to ``n_sims`` in ``spec`` and its components.

    A spec whose ``n_sims`` is already lower, or unset, keeps it.
    """
    update: dict[str, object] = {}
    current = spec.params.get("n_sims")
    if isinstance(current, int) and current > n_sims:
        update["params"] = {**spec.params, "n_sims": n_sims}
    if spec.components:
        update["components"] = {
            slot: cap_n_sims(child, n_sims) for slot, child in spec.components.items()
        }
    return spec.model_copy(update=update) if update else spec


def open_source(data_dir: Path, build_id: str | None) -> tuple[TableSource, str]:
    """Open the staged tree (as live predict does) or one curated build.

    Returns:
        ``(source, description)``.

    Raises:
        FileNotFoundError: No staged tables under ``data_dir``, or the build
            manifest is missing.
    """
    if build_id is not None:
        source = CuratedBuildSource.load(data_dir, build_id)
        return source, f"curated build {build_id} under {data_dir}"
    staged = data_dir / "staged"
    if not staged.is_dir():
        raise FileNotFoundError(
            f"no staged tables at {staged}; set FPLT_DATA_DIR, pass --data-dir, "
            "or pass --build-id for a curated build"
        )
    return DataStore(data_dir), f"staged tree under {data_dir}"


def profile_fit_predict(
    spec: ModelSpec,
    source: TableSource,
    as_of: GWKey,
    horizon: int,
    *,
    source_label: str = "",
    warmup: int = 1,
    repeats: int = 1,
    targets: Sequence[WrapTarget] = DEFAULT_TARGETS,
) -> FitProfile:
    """Run ``warmup`` plain then ``repeats`` instrumented fit+predicts.

    Args:
        spec: Model spec to fit and predict.
        source: Staged ``DataStore`` or ``CuratedBuildSource``.
        as_of: Deadline gameweek.
        horizon: Number of gameweeks to predict, from ``as_of``.
        source_label: Description of ``source`` for the report.
        warmup: Uninstrumented runs first (imports, in-process caches).
        repeats: Instrumented runs; the fastest is reported.
        targets: Functions to wrap (tests pass a broken one).

    Returns:
        The ``FitProfile`` of the fastest instrumented run.

    Raises:
        ValueError: ``repeats`` < 1, ``warmup`` < 0 or ``horizon`` < 1.
        WrapTargetMissingError: A wrapped name no longer exists.
    """
    if repeats < 1 or warmup < 0 or horizon < 1:
        raise ValueError(
            f"need repeats >= 1, warmup >= 0, horizon >= 1; got {repeats=}, "
            f"{warmup=}, {horizon=}"
        )
    gws = horizon_for(as_of, horizon)
    seasons = allowed_seasons(as_of, spec.train_window.seasons_back)
    pit = PITData(source)

    def run(recorder: Recorder | None) -> float:
        view = pit.view(as_of).within_seasons(seasons)
        model = get_model(spec.kind)(spec)
        start = time.perf_counter()
        model.fit(view)
        fitted = time.perf_counter()
        if recorder is not None:
            recorder.phase = "predict"
        model.predict(view, gws)
        end = time.perf_counter()
        if recorder is not None:
            recorder.phase_seconds["fit"] += fitted - start
            recorder.phase_seconds["predict"] += end - fitted
        return end - start

    for _ in range(warmup):
        run(None)
    measured: list[tuple[float, Recorder]] = []
    for _ in range(repeats):
        recorder = Recorder()
        with instrumented(recorder, targets):
            measured.append((run(recorder), recorder))
    best = min(measured, key=lambda item: item[0])[1]
    return summarise(
        best,
        spec=spec.name,
        as_of=as_of,
        horizon=gws,
        source=source_label,
        warmup=warmup,
        run_totals=[total for total, _ in measured],
    )


_COUNT_LABELS: tuple[tuple[str, str], ...] = (
    ("latest", "PITView.latest calls"),
    ("latest_distinct_scoped", "  distinct (table, by, cutoff, scope)"),
    ("latest_distinct_unscoped", "  distinct (table, by, cutoff)"),
    ("pit_table", "PITView.table calls (incl. from latest)"),
    ("source_reads", "source table reads (DataStore / build)"),
    ("collect", "LazyFrame.collect calls"),
    ("pandera_validations", "pandera validations"),
    ("coverage_checks", "coverage checks"),
)


def _ms(seconds: float) -> str:
    return f"{seconds * 1000:9.1f}"


def format_profile(profile: FitProfile, *, per_table: bool = False) -> str:
    """Render a ``FitProfile`` as plain-text tables."""
    total = profile.total or 1.0
    runs = ", ".join(f"{t * 1000:.0f}" for t in profile.run_totals)
    lines = [
        f"fit-profile {profile.spec}  as_of={profile.as_of}  "
        f"horizon={len(profile.horizon)} GW  source={profile.source}",
        f"warm-up runs {profile.warmup}; instrumented run totals (ms) [{runs}]; "
        "fastest shown",
        "",
        f"{'region':<12}{'fit ms':>9}{'pred ms':>9}{'total ms':>9}{'share':>8}",
    ]
    for region, row in profile.regions.items():
        lines.append(
            f"{region:<12}{_ms(row['fit'])}{_ms(row['predict'])}{_ms(row['total'])}"
            f"{row['total'] / total:8.1%}"
        )
    lines.append(
        f"{'total':<12}{_ms(profile.phases['fit'])}{_ms(profile.phases['predict'])}"
        f"{_ms(profile.total)}{1:8.0%}"
    )
    c = profile.counts
    lines += [
        "",
        "counts",
        *(f"  {text:<43}{c[key]:6d}" for key, text in _COUNT_LABELS),
        "",
        "wrapped functions (inclusive ms; calls by region they ran in)",
    ]
    for fn in profile.functions:
        split = (
            "  ".join(
                f"{region} {int(v['calls'])}/{v['seconds'] * 1000:.1f}"
                for region, v in fn.by_region.items()
            )
            or "-"
        )
        lines.append(f"  {fn.label:<26}{fn.calls:6d}{_ms(fn.seconds)}  {split}")
    if per_table:
        lines += [
            "",
            f"  {'table':<30}{'latest':>7}{'distinct':>9}{'table()':>8}{'source':>7}",
        ]
        for t in profile.tables:
            lines.append(
                f"  {t.table:<30}{t.latest:7d}{t.latest_distinct:9d}"
                f"{t.pit_table:8d}{t.source_reads:7d}"
            )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("spec", help="ModelSpec name (configs/models/*.yaml)")
    parser.add_argument("--season", required=True, help="As-of season, e.g. 2025-26")
    parser.add_argument("--gw", type=int, required=True, help="As-of gameweek")
    parser.add_argument(
        "--horizon", type=int, default=3, help="Gameweeks to predict (default 3)"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data root (default: fplt.settings data_dir / FPLT_DATA_DIR)",
    )
    parser.add_argument(
        "--build-id",
        default=None,
        help="Read one curated build instead of the staged tree",
    )
    parser.add_argument(
        "--warmup", type=int, default=1, help="Uninstrumented runs first (default 1)"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Instrumented runs; the fastest is shown (default 1)",
    )
    parser.add_argument(
        "--n-sims",
        type=int,
        default=None,
        help="Cap params.n_sims in the spec tree (default: the spec's own)",
    )
    parser.add_argument(
        "--per-table", action="store_true", help="Also print reads per table"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print the report as JSON instead"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry: profile one warm fit+predict and print the report.

    Returns:
        0 on success, 2 when the spec, data or build is missing.
    """
    args = _build_parser().parse_args(argv)
    data_dir: Path = args.data_dir or get_settings().data_dir
    specs = load_model_specs()
    if args.spec not in specs:
        print(f"unknown ModelSpec {args.spec!r}", file=sys.stderr)
        return 2
    spec = specs[args.spec]
    if args.n_sims is not None:
        spec = cap_n_sims(spec, args.n_sims)
    try:
        source, label = open_source(data_dir, args.build_id)
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    profile = profile_fit_predict(
        spec,
        source,
        GWKey(args.season, args.gw),
        args.horizon,
        source_label=label,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    if args.json:
        print(json.dumps(asdict(profile), indent=2))
    else:
        print(format_profile(profile, per_table=args.per_table))
    return 0


if __name__ == "__main__":
    sys.exit(main())
