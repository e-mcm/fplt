"""Component A/B experiment runner (toolkit §2.4 / ``fplt exp component``).

Fits a base layered pipeline once per deadline, caches component outputs
(§2.2), applies arm patches (§2.1), reuses unchanged upstream fits, then
scores via the Measure interface (§2.3) at the component stage and the
player-fixture (prediction) stage. Results land under ``experiments/`` for
``fplt-lab``.

``score_only`` (score-model programme §4) fits just the score slot per arm and
deadline and scores fixtures, skipping minutes / involvement / other and the
Monte Carlo, so score levers can be screened over long (vaastav-era) history.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import polars as pl

import fplt.models.ensemble  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.component_eval import (
    SCORE_JOINT_METRICS,
    scoreline_fixture_metrics,
)
from fplt.backtest.experiment_speed import (
    n_sims_for_screening_stage,
    production_n_sims_from_params,
    reuse_fitted_component,
    upstream_fit_fp,
    write_experiment_timing,
)
from fplt.backtest.forecast_scores import compute_forecast_scores
from fplt.backtest.measure import (
    empty_measure_metrics,
    get_measure,
    validate_measure_metrics,
)
from fplt.backtest.metrics import event_score_rows
from fplt.backtest.minutes_measurement import brier_score, log_score
from fplt.backtest.produce_ledger import uv_lock_sha256
from fplt.backtest.walk_forward import allowed_seasons
from fplt.data.outcomes import build_player_fixture_outcomes
from fplt.data.pit import PITData, PITView, staged_as_ofs
from fplt.data.pit_digest import pit_inputs_digest
from fplt.data.store import DataStore
from fplt.models.code_fingerprint import component_code_fingerprint
from fplt.models.component_cache import (
    LAYERED_COMPONENT_SLOTS,
    component_hashes_for_spec,
    fit_or_load_component,
    reusable_slots,
    upstream_component_hashes,
)
from fplt.models.composite import CompositePredictor
from fplt.models.distributions import MinutesDist
from fplt.models.pipeline_patch import ResolvedArm, apply_patch
from fplt.models.pipeline_spec import (
    PipelineSpec,
    live_pipeline_defaults,
    pipeline_hash,
    resolve_pipeline_model,
)
from fplt.models.spec import (
    ModelSpec,
    get_component,
    get_model,
    git_sha,
    load_model_specs,
)
from fplt.models.universe import player_fixtures
from fplt.schemas.component_eval import COMPONENT_EVAL_COLUMNS
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.manifests import (
    ExperimentArm,
    ExperimentEvent,
    ExperimentManifest,
    ExperimentWindow,
)
from fplt.store.experiments import (
    append_experiment_event,
    experiment_dir,
    submit_experiment,
    write_experiment_results,
)
from fplt.store.fingerprint import component_input_tables
from fplt.store.points_pmf import points_pmf_tables_from_sample
from fplt.store.runs import detect_host
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe
from fplt.utils.timing import timed_phase, timing_session

logger = logging.getLogger(__name__)

ScreeningStageArg = Literal["stage1", "stage2"]

_WINDOW_RE = re.compile(
    r"^(?P<start>\d{4}-\d{2})(?:\.\.(?P<end>\d{4}-\d{2}))?"
    r"(?::(?P<from_gw>\d{1,2})-(?P<to_gw>\d{1,2}))?$"
)
_ARM_KV_RE = re.compile(r"^([A-Za-z_][\w.]*)=(.+)$")
CONTROL_ARM = "control"


@dataclass(frozen=True)
class ParsedWindow:
    """Ordered seasons + inclusive GW range (shared by every season)."""

    seasons: tuple[str, ...]
    from_gw: int
    to_gw: int

    def __post_init__(self) -> None:
        """Reject an empty season list (nothing to label or score)."""
        if not self.seasons:
            raise ValueError("ParsedWindow needs at least one season")

    def as_ofs(self) -> list[GWKey]:
        """Return nominal ``GWKey`` deadlines season by season, ``from_gw``…``to_gw``.

        Blank gameweeks are *not* dropped (no store here); pass the result
        through ``fplt.data.pit.staged_as_ofs`` before reading views.
        """
        return [
            GWKey(season, gw)
            for season in self.seasons
            for gw in range(self.from_gw, self.to_gw + 1)
        ]

    def label(self) -> str:
        """Stable window label for Measure / arm_metrics rows.

        Single-season labels are unchanged (``2024-25``, ``2024-25:1-19``) so
        existing experiment ids do not move; ranges read ``2017-18..2022-23``.
        """
        seasons = self.seasons[0]
        if len(self.seasons) > 1:
            seasons = f"{seasons}..{self.seasons[-1]}"
        if self.from_gw == 1 and self.to_gw == 38:
            return seasons
        return f"{seasons}:{self.from_gw}-{self.to_gw}"


@dataclass
class CacheStats:
    """Per-slot fit_or_load hit / miss counts across the run."""

    hits: dict[str, int] = field(default_factory=dict[str, int])
    misses: dict[str, int] = field(default_factory=dict[str, int])
    # Slots reused via fit_fp (toolkit §4) without calling the component fit.
    reused_fit_fps: dict[str, str] = field(default_factory=dict[str, str])

    def record(self, slot: str, *, hit: bool) -> None:
        """Increment hit or miss for ``slot``."""
        bucket = self.hits if hit else self.misses
        bucket[slot] = bucket.get(slot, 0) + 1

    def record_reuse(self, slot: str, fit_fp: str) -> None:
        """Record a fit_fp-addressed upstream reuse (no refit)."""
        self.reused_fit_fps[slot] = fit_fp
        self.record(slot, hit=True)


@dataclass(frozen=True)
class ComponentExperimentResult:
    """Outcome of ``run_component_experiment``."""

    experiment_id: str
    arm_metrics: pl.DataFrame
    measure_metrics: pl.DataFrame
    cache: CacheStats
    phases: Mapping[str, float]
    window: ParsedWindow
    arms: tuple[str, ...]
    stage1_n_sims: int | None = None
    production_n_sims: int | None = None
    timing_path: Path | None = None
    arm_metrics_by_gw: pl.DataFrame = field(
        default_factory=lambda: empty_arm_metrics_by_gw()
    )
    """Per-deadline arm metrics (``ArmMetricsByGwSchema``) behind ``arm_metrics``."""


SCORE_SLOT_METRICS = (
    "rps",
    "logloss",
    "brier_cs_home",
    "brier_cs_away",
    *SCORE_JOINT_METRICS,
)


def _season_start_year(season: str) -> int:
    """Start year of ``YYYY-YY``; the end must be start + 1 (mod 100)."""
    start, end = int(season[:4]), int(season[5:])
    if end != (start + 1) % 100:
        raise ValueError(f"season {season!r} must span consecutive years")
    return start


def parse_component_window(raw: str) -> ParsedWindow:
    """Parse ``season[..season][:gw-gw]`` into a ``ParsedWindow``.

    A range ``YYYY-YY..YYYY-YY`` is inclusive and its GW range applies to
    every season.

    Args:
        raw: CLI ``--window`` value (e.g. ``2024-25``, ``2024-25:1-10`` or
            ``2017-18..2022-23:1-19``).

    Returns:
        Parsed ordered seasons and inclusive GW bounds (default ``1``…``38``).

    Raises:
        ValueError: Malformed window or season label, reversed season range,
            or ``from_gw`` > ``to_gw``.
    """
    cleaned = raw.strip()
    match = _WINDOW_RE.match(cleaned)
    if match is None:
        raise ValueError(
            "window must be 'YYYY-YY[..YYYY-YY]' optionally followed by ':gw-gw', "
            f"got {raw!r}"
        )
    first = _season_start_year(match.group("start"))
    end_raw = match.group("end")
    last = first if end_raw is None else _season_start_year(end_raw)
    if last < first:
        raise ValueError(f"season range is reversed: {raw!r}")
    seasons = tuple(f"{y}-{(y + 1) % 100:02d}" for y in range(first, last + 1))
    from_raw, to_raw = match.group("from_gw"), match.group("to_gw")
    from_gw = 1 if from_raw is None else int(from_raw)
    to_gw = 38 if to_raw is None else int(to_raw)
    if not 1 <= from_gw <= 38 or not 1 <= to_gw <= 38:
        raise ValueError(f"gameweeks must be in 1..38, got {from_gw}-{to_gw}")
    if from_gw > to_gw:
        raise ValueError(f"from_gw ({from_gw}) must be <= to_gw ({to_gw})")
    return ParsedWindow(seasons=seasons, from_gw=from_gw, to_gw=to_gw)


def parse_arm_patch(raw: str, *, component: str) -> dict[str, Any]:
    """Parse one ``--arm`` value into a flat pipeline patch.

    Accepted forms:
    - JSON object (``{"model.components.minutes.params.logistic_blend": 0.8}``)
    - dotted ``path=value`` (JSON-decoded value when possible)
    - registered ModelSpec name → ``model.components.<component>: <name>``
    - path to a YAML/JSON file containing a mapping

    Args:
        raw: CLI arm string.
        component: Slot being experimented on (e.g. ``minutes``).

    Returns:
        Flat dotted-path patch for ``apply_patch``.

    Raises:
        ValueError: Empty / unparseable arm.
        FileNotFoundError: Path form points at a missing file.
    """
    text = raw.strip()
    if not text:
        raise ValueError("arm patch must be non-empty")
    path = Path(text)
    if path.suffix in {".yaml", ".yml", ".json"} and path.is_file():
        payload = path.read_text(encoding="utf-8")
        if path.suffix == ".json":
            loaded = json.loads(payload)
        else:
            import yaml

            loaded = yaml.safe_load(payload)
        if not isinstance(loaded, Mapping):
            raise ValueError(f"arm file {path} must contain a mapping")
        mapping = cast(Mapping[Any, Any], loaded)
        return {str(key): value for key, value in mapping.items()}
    if text.startswith(("{", "[")):
        loaded = json.loads(text)
        if not isinstance(loaded, Mapping):
            raise ValueError("JSON arm must be an object")
        mapping = cast(Mapping[Any, Any], loaded)
        return {str(key): value for key, value in mapping.items()}
    kv = _ARM_KV_RE.match(text)
    if kv is not None:
        key, value_raw = kv.group(1), kv.group(2)
        try:
            value: Any = json.loads(value_raw)
        except json.JSONDecodeError:
            value = value_raw
        return {key: value}
    specs = load_model_specs()
    if text in specs:
        return {f"model.components.{component}": text}
    raise ValueError(
        f"unrecognised arm {raw!r}; pass JSON, path=value, "
        f"a registered ModelSpec name, or a YAML/JSON file"
    )


def load_base_pipeline(
    base: str, *, specs: dict[str, ModelSpec] | None = None
) -> PipelineSpec:
    """Resolve ``--base`` to a ``PipelineSpec``.

    ``production`` loads the live ops pipeline. A registered ModelSpec name is
    wrapped with ``live_pipeline_defaults`` (python MC for experiment VMs).

    Args:
        base: ``production`` or a ModelSpec / pipeline label.
        specs: Optional ModelSpec registry override.

    Returns:
        The base pipeline to patch.

    Raises:
        KeyError: Named model is not registered.
        ValueError: Blank base.
    """
    name = base.strip()
    if not name:
        raise ValueError("base pipeline must be non-empty")
    if name == "production":
        from fplt.automation.production import load_production_pipeline

        return load_production_pipeline()
    loaded = specs if specs is not None else load_model_specs()
    if name not in loaded:
        raise KeyError(f"unknown base pipeline / ModelSpec {name!r}")
    model = loaded[name]
    backend = str(model.params.get("mc_backend", "python"))
    if backend not in {"python", "native"}:
        backend = "python"
    return live_pipeline_defaults(
        model=name,
        name=name,
        mc_backend=backend,  # type: ignore[arg-type]
    )


def model_for_pipeline(pipeline: PipelineSpec) -> ModelSpec:
    """Resolve the layered ``ModelSpec``, honouring ``env.mc_backend``."""
    model = resolve_pipeline_model(pipeline)
    desired = pipeline.env.mc_backend
    current = str(model.params.get("mc_backend", "python"))
    if current == desired:
        return model
    return model.model_copy(update={"params": {**model.params, "mc_backend": desired}})


def measure_to_arm_metrics(measure: pl.DataFrame) -> pl.DataFrame:
    """Project Measure rows onto ``ArmMetricsSchema`` (preferred slices).

    Keeps ``overall`` / ``decision_pool`` / ``source=fpl_api`` for components
    and ``all`` for prediction; drops the ``slice`` column.
    """
    if measure.is_empty():
        return require_dataframe(
            ArmMetricsSchema.validate(
                pl.DataFrame(
                    schema={
                        "arm": pl.Utf8(),
                        "window": pl.Utf8(),
                        "metric": pl.Utf8(),
                        "value": pl.Float64(),
                        "se": pl.Float64(),
                        "n": pl.Int64(),
                        "stage": pl.Utf8(),
                        "schema_version": pl.Int64(),
                    }
                )
            )
        )
    preferred = measure.filter(
        (
            (pl.col("stage") == "components")
            & pl.col("slice").is_in(["overall", "decision_pool", "source=fpl_api"])
        )
        | ((pl.col("stage") == "prediction") & (pl.col("slice") == "all"))
    )
    if preferred.is_empty():
        preferred = measure
    # One row per arm×window×metric×stage (prefer overall over source=…).
    ranked = preferred.with_columns(
        pl.when(pl.col("slice") == "overall")
        .then(0)
        .when(pl.col("slice") == "decision_pool")
        .then(1)
        .when(pl.col("slice") == "all")
        .then(0)
        .otherwise(2)
        .alias("_rank")
    ).sort("_rank")
    deduped = ranked.unique(
        subset=["arm", "window", "metric", "stage"], keep="first"
    ).drop(["slice", "_rank"])
    return require_dataframe(ArmMetricsSchema.validate(deduped))


def run_component_experiment(
    data_dir: Path,
    *,
    base: str | PipelineSpec,
    component: str,
    arms: Sequence[str | Mapping[str, Any]],
    window: str | ParsedWindow,
    code_sha: str | None = None,
    lockfile_hash: str | None = None,
    build_id: str = "local",
    experiment_id: str | None = None,
    submitted_by: str = "exp-component",
    host: str | None = None,
    n_sims_override: int | None = None,
    screening_stage: ScreeningStageArg | None = None,
    stage1_n_sims: int | None = None,
    skip_submit: bool = False,
    arm_labels: Sequence[str] | None = None,
    score_only: bool = False,
) -> ComponentExperimentResult:
    """Run a component A/B with cached upstream fits and Measure scoring.

    Args:
        data_dir: Local data root (``$FPLT_DATA_DIR`` / lab mirror).
        base: ``production``, a ModelSpec name, or an inline ``PipelineSpec``.
        component: Slot under test (``minutes``, ``score``, …).
        arms: Treatment arm patches (control is always added). Each entry is a
            CLI string (see ``parse_arm_patch``) or a flat mapping.
        window: ``season[..season][:gw-gw]`` string or a ``ParsedWindow``.
        code_sha: Git HEAD; default ``git_sha()``.
        lockfile_hash: ``uv.lock`` digest; default ``uv_lock_sha256()``.
        build_id: Curated build id recorded on the manifest. Cache keys use
            the per-deadline input digest instead (``pit_inputs_digest``).
        experiment_id: Optional explicit experiment id (tests).
        submitted_by: Manifest author label.
        host: Host label; default ``detect_host()``.
        n_sims_override: Optional absolute sim count (tests). Wins over
            screening-stage resolution when set.
        screening_stage: When ``stage1`` / ``stage2``, resolve ``n_sims`` via
            toolkit §4 fidelity rules and record both counts on the manifest.
        stage1_n_sims: Reduced stage-1 sim count (ignored for stage 2).
        skip_submit: When true, write results into an already-submitted
            experiment (``experiment_id`` required); do not mint a new one.
        arm_labels: Optional explicit labels for treatment arms (must match
            ``arms`` length); defaults to patch auto-labels.
        score_only: Fit only the score slot (control + arms) per deadline and
            emit ``component:score`` metrics; skip the other slots, ``predict``
            and the Monte Carlo (no prediction-stage rows). Same ``PITView``
            per deadline as the full path, so score metrics are identical.

    Returns:
        Experiment id, Measure + arm_metrics tables, and cache stats.

    Raises:
        ValueError: Unknown component slot, empty arms, bad window, or
            ``score_only`` with a component other than ``score``.
        KeyError: Base / arm ModelSpec missing from the registry.
        FileNotFoundError: ``skip_submit`` and the experiment is missing.
    """
    if component not in LAYERED_COMPONENT_SLOTS:
        raise ValueError(
            f"component must be one of {LAYERED_COMPONENT_SLOTS}, got {component!r}"
        )
    if skip_submit and not experiment_id:
        raise ValueError("skip_submit requires experiment_id")
    if score_only and component != "score":
        raise ValueError(f"score_only requires component 'score', got {component!r}")
    parsed = (
        window if isinstance(window, ParsedWindow) else parse_component_window(window)
    )
    base_pipeline = base if isinstance(base, PipelineSpec) else load_base_pipeline(base)
    specs = load_model_specs()
    base_model = model_for_pipeline(base_pipeline)
    production_n_sims = production_n_sims_from_params(base_model.params)
    effective_sims = n_sims_override
    recorded_stage1 = stage1_n_sims
    if screening_stage is not None and n_sims_override is None:
        effective_sims = n_sims_for_screening_stage(
            screening_stage,
            production_n_sims=production_n_sims,
            stage1_n_sims=stage1_n_sims,
        )
    resolved_arms = _resolve_arms(
        base_pipeline,
        component=component,
        arms=arms,
        specs=specs,
        n_sims_override=effective_sims,
        arm_labels=arm_labels,
    )
    sha = code_sha if code_sha is not None else git_sha()
    lock_hash = lockfile_hash if lockfile_hash is not None else uv_lock_sha256()
    host_label = host if host is not None else detect_host()
    window_label = parsed.label()

    store = DataStore(data_dir)
    pit = PITData(store)
    outcomes = build_player_fixture_outcomes(store)
    cache = CacheStats()
    component_summaries: list[pl.DataFrame] = []
    forecast_scores: list[pl.DataFrame] = []
    event_summaries: list[pl.DataFrame] = []
    by_gw_rows: list[pl.DataFrame] = []

    def _score_tracked(arm_label: str, model: CompositePredictor, **kw: Any) -> None:
        """Score one arm × deadline and keep that deadline's own metric rows."""
        c0, f0 = len(component_summaries), len(forecast_scores)
        e0 = len(event_summaries)
        _score_arm(
            arm_label=arm_label,
            model=model,
            component=component,
            component_summaries=component_summaries,
            forecast_scores=forecast_scores,
            event_summaries=event_summaries,
            **kw,
        )
        by_gw_rows.append(
            _gw_arm_metrics(
                arm_label,
                kw["as_of"],
                component_summaries[c0:],
                forecast_scores[f0:],
                event_summaries[e0:],
            )
        )

    as_ofs = staged_as_ofs(store, parsed.as_ofs())
    with timing_session() as session:
        with timed_phase("exp_component"):
            for as_of in as_ofs:
                full_view = pit.view(as_of)
                if score_only:
                    for arm in resolved_arms:
                        with timed_phase(f"arm/{arm.label}"):
                            by_gw_rows.append(
                                _score_only_arm(
                                    data_dir,
                                    arm=arm,
                                    view=train_window_view(full_view, arm.model),
                                    as_of=as_of,
                                    store=store,
                                    lockfile_hash=lock_hash,
                                    cache=cache,
                                    component_summaries=component_summaries,
                                )
                            )
                    continue
                control_spec = resolved_arms[0].model
                view = train_window_view(full_view, control_spec)
                with timed_phase(f"arm/{CONTROL_ARM}"), timed_phase("fit"):
                    control_fitted = _fit_layered_cached(
                        data_dir,
                        spec=control_spec,
                        view=view,
                        as_of=as_of,
                        lockfile_hash=lock_hash,
                        cache=cache,
                    )
                    control_model = layered_model(control_spec)
                    control_model.fit(view, precomputed=control_fitted)
                with timed_phase(f"arm/{CONTROL_ARM}"), timed_phase("predict"):
                    _score_tracked(
                        CONTROL_ARM,
                        control_model,
                        view=view,
                        as_of=as_of,
                        store=store,
                        outcomes=outcomes,
                    )
                for arm in resolved_arms[1:]:
                    reuse = reusable_slots(control_spec, arm.model)
                    view = train_window_view(full_view, arm.model)
                    with timed_phase(f"arm/{arm.label}"), timed_phase("fit"):
                        arm_fitted = _fit_layered_cached(
                            data_dir,
                            spec=arm.model,
                            view=view,
                            as_of=as_of,
                            lockfile_hash=lock_hash,
                            cache=cache,
                            precomputed_prefer=control_fitted,
                            reusable=reuse,
                        )
                        treatment = layered_model(arm.model)
                        treatment.fit(view, precomputed=arm_fitted)
                    with timed_phase(f"arm/{arm.label}"), timed_phase("predict"):
                        _score_tracked(
                            arm.label,
                            treatment,
                            view=view,
                            as_of=as_of,
                            store=store,
                            outcomes=outcomes,
                        )

        with timed_phase("write"):
            measure_rows = _score_measures(
                component_summaries=component_summaries,
                forecast_scores=forecast_scores,
                window_label=window_label,
                event_summaries=event_summaries,
            )
            arm_metrics = measure_to_arm_metrics(measure_rows)
            arm_metrics_by_gw = _concat_arm_metrics_by_gw(by_gw_rows)

            exp_arms = [
                ExperimentArm(
                    arm=CONTROL_ARM,
                    role="control",
                    spec_hash=pipeline_hash(resolved_arms[0].pipeline, specs=specs),
                    spec_label=resolved_arms[0].label,
                )
            ]
            for arm in resolved_arms[1:]:
                exp_arms.append(
                    ExperimentArm(
                        arm=arm.label,
                        role="treatment",
                        spec_hash=arm.pipeline_hash,
                        spec_label=arm.label,
                    )
                )
            if skip_submit:
                if experiment_id is None:  # pragma: no cover - guarded above
                    raise ValueError("skip_submit requires experiment_id")
                from fplt.store.experiments import load_experiment_manifest

                manifest = load_experiment_manifest(data_dir, experiment_id)
            else:
                manifest = submit_experiment(
                    data_dir,
                    flavour="comparison",
                    question=(
                        f"Component A/B on {component} over {window_label} "
                        f"(base={_base_label(base_pipeline)})"
                    ),
                    arms=exp_arms,
                    windows=[
                        ExperimentWindow(
                            role="primary",
                            seasons=list(parsed.seasons),
                            from_gw=parsed.from_gw,
                            to_gw=parsed.to_gw,
                        )
                    ],
                    horizon=1,
                    code_sha=sha,
                    lockfile_hash=lock_hash,
                    gates={},
                    metrics=[
                        "brier_played",
                        "brier_60",
                        "mean_rps",
                        "mean_log_score",
                    ],
                    build_id=build_id,
                    submitted_by=submitted_by,
                    host=host_label,
                    experiment_id=experiment_id,
                    stage1_n_sims=recorded_stage1,
                    production_n_sims=production_n_sims,
                )
            write_experiment_results(
                data_dir,
                manifest.experiment_id,
                arm_metrics=arm_metrics if not arm_metrics.is_empty() else None,
                # Write-once: a rerun after a partial resume keeps the first file.
                arm_metrics_by_gw=(
                    arm_metrics_by_gw
                    if not arm_metrics_by_gw.is_empty()
                    and not (
                        experiment_dir(data_dir, manifest.experiment_id)
                        / "results"
                        / "arm_metrics_by_gw.parquet"
                    ).is_file()
                    else None
                ),
            )
            append_experiment_event(
                data_dir,
                manifest.experiment_id,
                ExperimentEvent(event="analysed", at=datetime.now(UTC)),
            )

        phases = dict(session.phases())
        timing_path = write_experiment_timing(
            data_dir,
            manifest.experiment_id,
            session,
            meta={
                "component": component,
                "window": window_label,
                "stage1_n_sims": recorded_stage1,
                "production_n_sims": production_n_sims,
                "screening_stage": screening_stage,
                "n_sims": effective_sims,
                "score_only": score_only,
            },
        )

    logger.info(
        "component experiment %s arms=%s window=%s cache_hits=%s",
        manifest.experiment_id,
        [a.arm for a in exp_arms],
        window_label,
        cache.hits,
    )
    return ComponentExperimentResult(
        experiment_id=manifest.experiment_id,
        arm_metrics=arm_metrics,
        measure_metrics=measure_rows,
        cache=cache,
        phases=phases,
        window=parsed,
        arms=tuple(a.arm for a in exp_arms),
        stage1_n_sims=recorded_stage1,
        production_n_sims=production_n_sims,
        timing_path=timing_path,
        arm_metrics_by_gw=arm_metrics_by_gw,
    )


def run_component_experiment_bench(
    data_dir: Path,
    *,
    base: str = "dc_layered_v4",
    component: str = "minutes",
    blend: float = 0.85,
    window: str = "2024-25:1-1",
    n_sims: int = 40,
) -> dict[str, float]:
    """Timed minutes A/B for the nightly bench (toolkit §2.4 ≤10 min/season).

    Args:
        data_dir: Local data root with staged builder / fixture data.
        base: Base ModelSpec name.
        component: Slot under test.
        blend: Treatment ``logistic_blend`` override.
        window: Screening window (default one GW).
        n_sims: Reduced sim count for the bench arm.

    Returns:
        ``{"exp_component": seconds}`` for ``tracked_phases``.
    """
    patch = {f"model.components.{component}.params.logistic_blend": blend}
    result = run_component_experiment(
        data_dir,
        base=base,
        component=component,
        arms=[patch],
        window=window,
        n_sims_override=n_sims,
        build_id="bench",
        submitted_by="bench",
    )
    seconds = float(result.phases.get("exp_component", 0.0))
    return {"exp_component": seconds}


@dataclass(frozen=True)
class _ArmModel:
    """Resolved arm: patched pipeline + layered model + label."""

    pipeline: PipelineSpec
    model: ModelSpec
    pipeline_hash: str
    label: str
    patch: dict[str, Any]


def _base_label(pipeline: PipelineSpec) -> str:
    return pipeline.name or pipeline.model_name


def _resolve_arms(
    base: PipelineSpec,
    *,
    component: str,
    arms: Sequence[str | Mapping[str, Any]],
    specs: dict[str, ModelSpec],
    n_sims_override: int | None,
    arm_labels: Sequence[str] | None = None,
) -> list[_ArmModel]:
    if not arms:
        raise ValueError("at least one treatment --arm is required")
    if arm_labels is not None and len(arm_labels) != len(arms):
        raise ValueError(
            f"arm_labels length ({len(arm_labels)}) must match arms ({len(arms)})"
        )
    control_pipe = base
    control_model = _maybe_override_sims(
        model_for_pipeline(control_pipe), n_sims_override
    )
    if n_sims_override is not None:
        control_pipe = _pipeline_with_model(control_pipe, control_model)
    out: list[_ArmModel] = [
        _ArmModel(
            pipeline=control_pipe,
            model=control_model,
            pipeline_hash=pipeline_hash(control_pipe, specs=specs),
            label=CONTROL_ARM,
            patch={},
        )
    ]
    seen: set[str] = {CONTROL_ARM}
    for index, raw in enumerate(arms, start=1):
        patch = (
            dict(raw)
            if isinstance(raw, Mapping)
            else parse_arm_patch(str(raw), component=component)
        )
        resolved: ResolvedArm = apply_patch(
            base, patch, specs=specs, base_label=_base_label(base)
        )
        model = _maybe_override_sims(
            model_for_pipeline(resolved.pipeline), n_sims_override
        )
        pipe = (
            _pipeline_with_model(resolved.pipeline, model)
            if n_sims_override is not None
            else resolved.pipeline
        )
        if arm_labels is not None:
            label = str(arm_labels[index - 1])
        else:
            label = resolved.label
        if label in seen or label == CONTROL_ARM:
            label = f"arm{index}"
        seen.add(label)
        out.append(
            _ArmModel(
                pipeline=pipe,
                model=model,
                pipeline_hash=pipeline_hash(pipe, specs=specs),
                label=label,
                patch=dict(resolved.patch),
            )
        )
    return out


def resolve_arm_models(
    base: str | PipelineSpec,
    *,
    component: str,
    arms: Sequence[str | Mapping[str, Any]],
    n_sims_override: int | None = None,
    arm_labels: Sequence[str] | None = None,
) -> dict[str, ModelSpec]:
    """Resolve arm label -> layered ``ModelSpec`` (control included).

    Uses the same arm resolution as ``run_component_experiment`` so stage 2
    simulates exactly the models stage 1 screened, at production fidelity
    unless ``n_sims_override`` is given.

    Args:
        base: ``production``, a ModelSpec name, or an inline ``PipelineSpec``.
        component: Slot under test.
        arms: Treatment arm patches.
        n_sims_override: Optional absolute sim count (tests / smoke).
        arm_labels: Optional explicit treatment labels.

    Returns:
        Mapping from arm label (``control`` first) to its ``ModelSpec``.
    """
    pipeline = base if isinstance(base, PipelineSpec) else load_base_pipeline(base)
    resolved = _resolve_arms(
        pipeline,
        component=component,
        arms=arms,
        specs=load_model_specs(),
        n_sims_override=n_sims_override,
        arm_labels=arm_labels,
    )
    return {arm.label: arm.model for arm in resolved}


def resolve_arm_pipelines(
    base: str | PipelineSpec,
    *,
    component: str,
    arms: Sequence[str | Mapping[str, Any]],
    arm_labels: Sequence[str] | None = None,
) -> dict[str, PipelineSpec]:
    """Resolve arm label -> patched ``PipelineSpec`` (control included).

    Same resolution and labels as ``resolve_arm_models``; stage 2 reads the
    arms' pipeline fields beyond the model (``decision_chip_policies``).

    Args:
        base: ``production``, a ModelSpec name, or an inline ``PipelineSpec``.
        component: Slot under test.
        arms: Treatment arm patches.
        arm_labels: Optional explicit treatment labels.

    Returns:
        Mapping from arm label (``control`` first) to its pipeline.
    """
    pipeline = base if isinstance(base, PipelineSpec) else load_base_pipeline(base)
    resolved = _resolve_arms(
        pipeline,
        component=component,
        arms=arms,
        specs=load_model_specs(),
        n_sims_override=None,
        arm_labels=arm_labels,
    )
    return {arm.label: arm.pipeline for arm in resolved}


def _maybe_override_sims(model: ModelSpec, n_sims: int | None) -> ModelSpec:
    if n_sims is None:
        return model
    return model.model_copy(update={"params": {**model.params, "n_sims": int(n_sims)}})


def _pipeline_with_model(pipeline: PipelineSpec, model: ModelSpec) -> PipelineSpec:
    return pipeline.model_copy(update={"model": model})


def layered_model(spec: ModelSpec) -> CompositePredictor:
    """Build the registered predictor for a layered arm.

    Arms are built through the registry so a ``CompositePredictor`` subclass
    (e.g. ``dc_layered_anchored``) keeps its own behaviour; constructing
    ``CompositePredictor`` directly silently dropped the subclass (the arm
    then scored as plain ``dc_layered``).

    Args:
        spec: Arm ModelSpec.

    Returns:
        The predictor, ready for ``fit(view, precomputed=…)``.

    Raises:
        ValueError: ``spec.kind`` is not a layered (``CompositePredictor``) kind.
    """
    model = get_model(spec.kind)(spec)
    if not isinstance(model, CompositePredictor):
        raise ValueError(
            f"component experiments need a layered arm; {spec.name!r} has kind "
            f"{spec.kind!r}"
        )
    return model


def train_window_view(view: PITView, spec: ModelSpec) -> PITView:
    """Limit ``view`` to the seasons ``spec`` trains on, as ``walk_forward`` does.

    Stage 1 fits and predicts through this view, so it screens the model that
    stage 2 and the backtests play, and stage 2 finds stage 1's cached fits
    (the cache key digests the rows a view shows).

    Args:
        view: Point-in-time view at one deadline.
        spec: Top-level arm spec; its ``train_window`` decides.

    Returns:
        The view without seasons outside ``spec.train_window``.
    """
    seasons = allowed_seasons(view.as_of, spec.train_window.seasons_back)
    return view.within_seasons(seasons)


def _fit_layered_cached(
    data_dir: Path,
    *,
    spec: ModelSpec,
    view: PITView,
    as_of: GWKey,
    lockfile_hash: str,
    cache: CacheStats,
    precomputed_prefer: Mapping[str, Any] | None = None,
    reusable: frozenset[str] | None = None,
    slots: Sequence[str] = LAYERED_COMPONENT_SLOTS,
) -> dict[str, Any]:
    """Fit or load each of ``slots``; reuse preferred fits for reusable slots.

    Reusable upstream slots (toolkit §4) are injected via ``fit_fp`` without
    calling the component ``fit`` — a minutes arm never refits Dixon–Coles.
    ``slots`` defaults to every layered slot; score-only mode passes
    ``("score",)``.
    """
    hashes = component_hashes_for_spec(spec)
    # Per-component code fingerprint (B6a), not the repo commit.
    fingerprints = {
        slot: component_code_fingerprint(spec.components[slot].kind) for slot in slots
    }
    # Content of each slot's input tables visible in ``view``, not the build id.
    digests = {
        slot: pit_inputs_digest(view, component_input_tables(spec.components[slot]))
        for slot in slots
    }
    fitted: dict[str, Any] = {}
    prefer = dict(precomputed_prefer or {})
    reuse: frozenset[str] = reusable if reusable is not None else frozenset()
    for slot in slots:
        if slot in reuse and slot in prefer:
            slot_name = slot

            def _refit_forbidden(name: str = slot_name) -> Any:
                # Guard only — reuse_fitted_component never calls fit.
                raise AssertionError(  # pragma: no cover
                    f"upstream slot {name!r} must not refit when fit_fp reuse applies"
                )

            component, _reused = reuse_fitted_component(
                precomputed=prefer[slot_name],
                fit=_refit_forbidden,
            )
            fit_fp = upstream_fit_fp(
                component_spec_hash=hashes[slot_name],
                upstream_hashes=upstream_component_hashes(slot_name, hashes),
                code_fingerprint=fingerprints[slot_name],
                lockfile_hash=lockfile_hash,
                data_digest=digests[slot_name],
                deadline=as_of,
            )
            # Persist under the fit_fp address so a later run hits disk.
            fit_or_load_component(
                data_dir,
                slot=slot_name,
                component_spec=spec.components[slot_name],
                component_hashes=hashes,
                lockfile_hash=lockfile_hash,
                data_digest=digests[slot_name],
                deadline=as_of,
                fit=lambda cached=component: cached,
            )
            cache.record_reuse(slot_name, fit_fp)
            fitted[slot_name] = component
            continue

        def _fit(slot_name: str = slot) -> Any:
            model = get_component(spec.components[slot_name].kind)(
                spec.components[slot_name]
            )
            model.fit(view)
            return model

        component, _key, hit = fit_or_load_component(
            data_dir,
            slot=slot,
            component_spec=spec.components[slot],
            component_hashes=hashes,
            lockfile_hash=lockfile_hash,
            data_digest=digests[slot],
            deadline=as_of,
            fit=_fit,
        )
        cache.record(slot, hit=hit)
        fitted[slot] = component
    return fitted


@dataclass(frozen=True)
class FitCacheAddress:
    """Component-cache address fields shared by stage 1 and stage 2 (B6c).

    Taken from the experiment manifest, so stage 2 looks fits up under the
    exact keys stage 1 wrote for the same component spec and deadline. Code
    identity is the per-component code fingerprint (B6a), computed from the
    slot kind, and data identity is the input digest of each deadline's view,
    so neither is part of the address.
    """

    lockfile_hash: str

    @classmethod
    def from_manifest(cls, manifest: ExperimentManifest) -> FitCacheAddress:
        """Address stage 1 used: the manifest's ``lockfile_hash``."""
        return cls(lockfile_hash=manifest.lockfile_hash)


class CachedFitPredictor:
    """``dc_layered`` predictor whose component fits go through the cache.

    Stage 2 (``DecisionSeriesProducer``) walks deadlines stage 1 already
    fitted. Each ``fit(view)`` looks every layered slot up in the component
    cache under the key stage 1 wrote (component ``spec_hash``, address,
    input digest of ``view``, ``view.as_of``) and fits only the misses,
    which are cached for the next run. Stage 2's production ``n_sims`` is a
    top-level param, so it changes no component key. Predictions are not
    reused: stage 1 screens at reduced ``n_sims`` on the production seed
    streams, while stage 2 needs production fidelity on the paired (CRN)
    evaluation seed.

    Attributes:
        spec: The arm ``ModelSpec`` (``dc_layered``).
        cache: Hit / miss counts across every ``fit``.
    """

    def __init__(
        self,
        spec: ModelSpec,
        *,
        data_dir: Path,
        address: FitCacheAddress,
        cache: CacheStats | None = None,
    ) -> None:
        self.spec = spec
        self.cache = cache if cache is not None else CacheStats()
        self._data_dir = data_dir
        self._address = address
        self._inner = CompositePredictor(spec)

    def fit(self, view: PITView) -> None:
        """Inject cached component fits for ``view.as_of``; fit only misses."""
        fitted = _fit_layered_cached(
            self._data_dir,
            spec=self.spec,
            view=view,
            as_of=view.as_of,
            lockfile_hash=self._address.lockfile_hash,
            cache=self.cache,
        )
        self._inner.fit(view, precomputed=fitted)

    def predict(self, view: PITView, horizon: list[GWKey]) -> pl.DataFrame:
        """Delegate to the wrapped ``CompositePredictor``."""
        return self._inner.predict(view, horizon)

    def save(self, path: Path) -> None:
        """Delegate to the wrapped ``CompositePredictor``."""
        self._inner.save(path)

    @classmethod
    def load(cls, path: Path, spec: ModelSpec) -> CompositePredictor:
        """Load a saved artifact as a plain ``CompositePredictor``."""
        return CompositePredictor.load(path, spec)


def cached_fit_predictor(
    spec: ModelSpec,
    *,
    data_dir: Path,
    address: FitCacheAddress,
    cache: CacheStats | None = None,
) -> CachedFitPredictor | None:
    """Return a ``CachedFitPredictor`` for a layered spec, else ``None``.

    Only ``dc_layered`` specs that carry every layered slot go through the
    component cache; any other kind is fitted normally by ``produce_ledger``.
    """
    if spec.kind != "dc_layered":
        return None
    if any(slot not in spec.components for slot in LAYERED_COMPONENT_SLOTS):
        return None
    return CachedFitPredictor(spec, data_dir=data_dir, address=address, cache=cache)


def _score_only_arm(
    data_dir: Path,
    *,
    arm: _ArmModel,
    view: PITView,
    as_of: GWKey,
    store: DataStore,
    lockfile_hash: str,
    cache: CacheStats,
    component_summaries: list[pl.DataFrame],
) -> pl.DataFrame:
    """Fit only the score slot for one arm × deadline and score its fixtures.

    Appends the deadline's ``component:score`` rows to ``component_summaries``
    and returns that deadline's ``ArmMetricsByGwSchema`` rows.
    """
    with timed_phase("fit"):
        fitted = _fit_layered_cached(
            data_dir,
            spec=arm.model,
            view=view,
            as_of=as_of,
            lockfile_hash=lockfile_hash,
            cache=cache,
            slots=("score",),
        )
    with timed_phase("predict"):
        start = len(component_summaries)
        scored = scoreline_fixture_metrics(fitted["score"], view, as_of, store)
        if scored is not None:
            component_summaries.append(_score_eval_from_fixtures(scored, arm.label))
        return _gw_arm_metrics(arm.label, as_of, component_summaries[start:], [])


def _score_arm(
    *,
    arm_label: str,
    model: CompositePredictor,
    view: PITView,
    as_of: GWKey,
    store: DataStore,
    outcomes: pl.DataFrame,
    component: str,
    component_summaries: list[pl.DataFrame],
    forecast_scores: list[pl.DataFrame],
    event_summaries: list[pl.DataFrame] | None = None,
) -> None:
    """Append component-stage and prediction-stage rows for one arm × deadline.

    ``event_summaries`` receives player-fixture event log losses (``log_*``
    for played / 60 / goal / assist / CS / haul) from ``predict``,
    scored at the prediction stage, so involvement and other-points levers
    have a slot-specific stage-1 metric.
    """
    if component == "minutes":
        detail = _minutes_detail_rows(model.minutes_model, view, store, as_of)
        if not detail.is_empty():
            component_summaries.append(_component_eval_from_detail(detail, arm_label))
    elif component == "score":
        scored = scoreline_fixture_metrics(model.score_model, view, as_of, store)
        if scored is not None:
            component_summaries.append(_score_eval_from_fixtures(scored, arm_label))
    else:
        component_summaries.append(pl.DataFrame(schema=COMPONENT_EVAL_COLUMNS))

    preds = model.predict(view, [as_of])
    if preds.is_empty():
        return
    if event_summaries is not None:
        events = _event_eval_rows(preds, outcomes, as_of, arm_label)
        if not events.is_empty():
            event_summaries.append(events)
    players = (
        view.latest("players", by=["season", "player_key"])
        .select("player_key", "team_key", "position")
        .unique(subset=["player_key"], keep="last")
        .collect()
    )
    deadline = _deadline_utc(store, as_of)
    n_sims = int(model.spec.params.get("n_sims", 40))

    def _sample(keys: Sequence[GWKey]) -> pl.DataFrame:
        return model.sample(view, list(keys), n_sims)

    try:
        pmf, _gw = points_pmf_tables_from_sample(
            _sample,
            horizon_keys=[as_of],
            players=players.select("player_key", "team_key"),
            run_id=f"exp_{arm_label}",
            as_of=as_of,
            deadline_utc=deadline,
        )
    except ValueError:
        return
    gw_outcomes = outcomes.filter(
        (pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw)
    )
    if gw_outcomes.is_empty() or pmf.is_empty():
        return
    scores = _forecast_score_rows(
        model_id=arm_label,
        as_of=as_of,
        points_pmf=pmf,
        predictions=preds,
        outcomes=gw_outcomes,
        players=players,
    )
    if not scores.is_empty():
        forecast_scores.append(scores)


def empty_arm_metrics_by_gw() -> pl.DataFrame:
    """Return an empty ``ArmMetricsByGwSchema`` frame."""
    return require_dataframe(
        ArmMetricsByGwSchema.validate(
            pl.DataFrame(
                schema={
                    "arm": pl.Utf8(),
                    "season": pl.Utf8(),
                    "gw": pl.Int64(),
                    "metric": pl.Utf8(),
                    "value": pl.Float64(),
                    "n": pl.Int64(),
                    "stage": pl.Utf8(),
                    "schema_version": pl.Int64(),
                }
            )
        )
    )


def _concat_arm_metrics_by_gw(frames: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Concatenate per-deadline frames (empty-safe) and validate."""
    non_empty = [f for f in frames if not f.is_empty()]
    if not non_empty:
        return empty_arm_metrics_by_gw()
    return require_dataframe(ArmMetricsByGwSchema.validate(pl.concat(non_empty)))


def _gw_arm_metrics(
    arm: str,
    as_of: GWKey,
    components: Sequence[pl.DataFrame],
    forecasts: Sequence[pl.DataFrame],
    events: Sequence[pl.DataFrame] = (),
) -> pl.DataFrame:
    """One arm × one deadline of arm metrics, same definitions as the aggregate.

    Runs the same Measure adapters on just this deadline's frames, so a
    per-GW value is exactly what the aggregate would be on a one-GW window.
    Rows with a null value (no usable observations) are dropped.
    """
    measured = _score_measures(
        component_summaries=components,
        forecast_scores=forecasts,
        window_label=f"{as_of.season}:{as_of.gw}-{as_of.gw}",
        event_summaries=events,
    )
    metrics = measure_to_arm_metrics(measured).filter(pl.col("value").is_not_null())
    if metrics.is_empty():
        return empty_arm_metrics_by_gw()
    return metrics.select(
        pl.lit(arm).alias("arm"),
        pl.lit(as_of.season).alias("season"),
        pl.lit(as_of.gw).cast(pl.Int64).alias("gw"),
        "metric",
        "value",
        "n",
        "stage",
        "schema_version",
    )


def _score_measures(
    *,
    component_summaries: Sequence[pl.DataFrame],
    forecast_scores: Sequence[pl.DataFrame],
    window_label: str,
    event_summaries: Sequence[pl.DataFrame] = (),
) -> pl.DataFrame:
    """Run Measure adapters and concatenate validated metrics.

    Player-fixture event scores go through the ``component_eval`` adapter at
    stage ``prediction`` (deadline-weighted mean, so pooled Brier / log loss).
    """
    frames: list[pl.DataFrame] = []
    non_empty_events = [frame for frame in event_summaries if not frame.is_empty()]
    if non_empty_events:
        events = _aggregate_component_eval(
            pl.concat(non_empty_events, how="vertical_relaxed")
        )
        if not events.is_empty():
            frames.append(
                get_measure("component_eval").score(
                    "prediction", events, pl.DataFrame(), window=window_label
                )
            )
    non_empty_components = [
        frame for frame in component_summaries if not frame.is_empty()
    ]
    if non_empty_components:
        summary = pl.concat(non_empty_components, how="vertical_relaxed")
        summary = _aggregate_component_eval(summary)
        if not summary.is_empty():
            frames.append(
                get_measure("component_eval").score(
                    "components",
                    summary,
                    pl.DataFrame(),
                    window=window_label,
                )
            )
    if forecast_scores:
        scores = pl.concat(list(forecast_scores), how="vertical_relaxed")
        # The aggregator keys on the first ``model_id`` only, so score each arm
        # separately or every treatment is silently dropped.
        for arm_scores in scores.partition_by("model_id", maintain_order=True):
            frames.append(
                get_measure("forecast_scores").score(
                    "prediction",
                    arm_scores,
                    pl.DataFrame(),
                    window=window_label,
                    slices=["all"],
                )
            )
    if not frames:
        return empty_measure_metrics()
    return validate_measure_metrics(pl.concat(frames, how="vertical_relaxed"))


def _minutes_detail_rows(
    minutes_model: Any,
    view: PITView,
    store: DataStore,
    as_of: GWKey,
) -> pl.DataFrame:
    """Build a minutes-measurement detail frame for one fitted deadline."""
    asked = player_fixtures(view, [as_of])
    if asked.is_empty():
        return pl.DataFrame()
    dist: MinutesDist = minutes_model.predict(
        view, asked.select("player_key", "fixture_id")
    )
    probs = _minutes_event_probs(dist)
    actuals = (
        store.read("player_fixture_stats")
        .filter((pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw))
        .sort("available_at")
        .unique(subset=["player_key", "fixture_id"], keep="last")
        .select(
            "player_key",
            "fixture_id",
            "source",
            (pl.col("minutes") > 0).cast(pl.Float64).alias("played"),
            (pl.col("minutes") >= 60).cast(pl.Float64).alias("is_60"),
            (pl.col("starts") > 0).cast(pl.Float64).alias("started"),
        )
    )
    joined = probs.join(
        actuals, on=["player_key", "fixture_id"], how="inner", validate="m:1"
    )
    if joined.is_empty():
        return pl.DataFrame()
    position_frame = (
        view.latest("players", by=["season", "player_key"])
        .select("player_key", "position")
        .unique(subset=["player_key"], keep="last")
        .collect()
    )
    positions = {
        int(row["player_key"]): str(row["position"])
        for row in position_frame.iter_rows(named=True)
    }
    rows: list[dict[str, object]] = []
    for row in joined.iter_rows(named=True):
        player = int(row["player_key"])
        started = float(row["started"]) >= 1.0
        rows.append(
            {
                "season": as_of.season,
                "gw": as_of.gw,
                "player_key": player,
                "fixture_id": int(row["fixture_id"]),
                "position": positions.get(player, "UNK"),
                "source": str(row["source"]),
                "regime": "available_started" if started else "available_benched",
                "fpl_flag": "a",
                "returning_from_absence": False,
                "p_played": float(row["p_played"]),
                "p_60": float(row["p_60"]),
                "p_start": float(row["p_60"]),
                "played": float(row["played"]),
                "is_60": float(row["is_60"]),
                "started": float(started),
                "xpts_weight": float(row["p_60"]),
                "status": "a",
                "in_decision_pool": True,
            }
        )
    return pl.DataFrame(rows)


def _minutes_event_probs(dist: MinutesDist) -> pl.DataFrame:
    bins = np.asarray(dist.bins)
    pmf = np.asarray(dist.pmf, dtype=np.float64)
    zero = np.where(bins == 0)[0]
    p_zero = pmf[:, int(zero[0])] if len(zero) else np.zeros(pmf.shape[0])
    p_60 = (
        pmf[:, bins >= 60].sum(axis=1) if np.any(bins >= 60) else np.zeros(pmf.shape[0])
    )
    return dist.keys.with_columns(
        pl.Series("p_played", 1.0 - p_zero),
        pl.Series("p_60", p_60),
    )


def _component_eval_from_detail(detail: pl.DataFrame, arm: str) -> pl.DataFrame:
    """One-deadline component_eval rows (Brier + log) for Measure."""
    if detail.is_empty():
        return pl.DataFrame(schema=COMPONENT_EVAL_COLUMNS)
    rows: list[dict[str, object]] = []
    for slice_name, part in (
        ("overall", detail),
        ("source=fpl_api", detail.filter(pl.col("source") == "fpl_api")),
        ("decision_pool", detail.filter(pl.col("in_decision_pool"))),
    ):
        if part.is_empty() and slice_name != "overall":
            continue
        for metric, p_col, y_col in (
            ("brier_played", "p_played", "played"),
            ("brier_60", "p_60", "is_60"),
            ("log_played", "p_played", "played"),
            ("log_60", "p_60", "is_60"),
        ):
            if part.is_empty():
                value: float | None = None
                n = 0
            elif metric.startswith("brier"):
                value = brier_score(part[p_col].to_numpy(), part[y_col].to_numpy())
                n = part.height
            else:
                value = log_score(part[p_col].to_numpy(), part[y_col].to_numpy())
                n = part.height
            rows.append(
                {
                    "component": "minutes",
                    "metric": metric,
                    "model_name": arm,
                    "slice": slice_name,
                    "value": value,
                    "n": n,
                }
            )
    return pl.DataFrame(rows, schema=COMPONENT_EVAL_COLUMNS)


def _event_eval_rows(
    preds: pl.DataFrame, outcomes: pl.DataFrame, as_of: GWKey, arm: str
) -> pl.DataFrame:
    """One-deadline player-fixture event scores as ``component_eval`` rows.

    Joins ``predict`` rows for ``as_of``'s own GW to realised outcomes and
    keeps the ``log_<event>`` rows of ``metrics.event_score_rows`` (``slice``
    ``all``). ``forecast_scores`` already reports ``brier_<event>`` at the
    prediction stage, so only the log losses are added here.
    """
    keys = ["target_season", "target_gw", "player_key", "fixture_id"]
    gw_preds = preds.filter(
        (pl.col("target_season") == as_of.season) & (pl.col("target_gw") == as_of.gw)
    )
    actual = outcomes.filter(
        (pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw)
    ).select(
        pl.col("season").alias("target_season"),
        pl.col("gw").cast(pl.Int64).alias("target_gw"),
        pl.col("player_key"),
        pl.col("fixture_id"),
        pl.col("pts").alias("actual_pts"),
        pl.col("minutes").alias("actual_minutes"),
        pl.col("goals").alias("actual_goals"),
        pl.col("assists").alias("actual_assists"),
        pl.col("clean_sheets").alias("actual_cs"),
    )
    if gw_preds.is_empty() or actual.is_empty():
        return pl.DataFrame(schema=COMPONENT_EVAL_COLUMNS)
    joined = gw_preds.with_columns(pl.col("target_gw").cast(pl.Int64)).join(
        actual, on=keys, how="inner", validate="m:1"
    )
    rows = [
        {
            "component": "player_fixture",
            "metric": row["metric"],
            "model_name": arm,
            "slice": "all",
            "value": row["value"],
            "n": row["n"],
        }
        for row in event_score_rows(joined)
        if str(row["metric"]).startswith("log_")
    ]
    return pl.DataFrame(rows, schema=COMPONENT_EVAL_COLUMNS)


def _score_eval_from_fixtures(scored: pl.DataFrame, arm: str) -> pl.DataFrame:
    """One-deadline ``score`` component_eval rows (mean per metric over fixtures)."""
    rows = [
        {
            "component": "score",
            "metric": metric,
            "model_name": arm,
            "slice": "overall",
            "value": float(scored[metric].mean()),  # type: ignore[arg-type]
            "n": scored.height,
        }
        for metric in SCORE_SLOT_METRICS
    ]
    return pl.DataFrame(rows, schema=COMPONENT_EVAL_COLUMNS)


def _aggregate_component_eval(summary: pl.DataFrame) -> pl.DataFrame:
    """Mean component_eval values across deadlines (weighted by ``n``)."""
    if summary.is_empty():
        return summary
    rows: list[dict[str, object]] = []
    for keys, group in summary.group_by(["component", "metric", "model_name", "slice"]):
        component, metric, model_name, slice_name = keys  # type: ignore[misc]
        n = int(group["n"].sum())
        if n <= 0 or group["value"].null_count() == group.height:
            value = None
        else:
            weights = group["n"].to_numpy().astype(np.float64)
            vals = group["value"].to_numpy().astype(np.float64)
            mask = np.isfinite(vals) & (weights > 0)
            value = (
                float(np.average(vals[mask], weights=weights[mask]))
                if mask.any()
                else None
            )
        rows.append(
            {
                "component": str(component),
                "metric": str(metric),
                "model_name": str(model_name),
                "slice": str(slice_name),
                "value": value,
                "n": n,
            }
        )
    return pl.DataFrame(rows, schema=COMPONENT_EVAL_COLUMNS)


def _forecast_score_rows(
    *,
    model_id: str,
    as_of: GWKey,
    points_pmf: pl.DataFrame,
    predictions: pl.DataFrame,
    outcomes: pl.DataFrame,
    players: pl.DataFrame,
) -> pl.DataFrame:
    """Build a ``ForecastScoresSchema`` frame for the Measure adapter."""
    if "price" not in players.columns:
        meta = players.select("player_key", "position").with_columns(
            pl.lit(60).cast(pl.Int64).alias("price")
        )
    else:
        meta = players.select("player_key", "position", "price")
    pred = predictions.with_columns(pl.lit(model_id).alias("model_id"))
    return compute_forecast_scores(
        model_id=model_id,
        key=as_of,
        points_pmf=points_pmf,
        predictions=pred,
        outcomes=outcomes,
        meta=meta,
    )


def _deadline_utc(store: DataStore, as_of: GWKey) -> datetime:
    gws = (
        store.read("gameweeks")
        .filter((pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw))
        .sort("available_at")
    )
    if gws.is_empty():
        return datetime(2024, 8, 16, 17, 0, tzinfo=UTC)
    value = gws["deadline_time"][0]
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return datetime(2024, 8, 16, 17, 0, tzinfo=UTC)


__all__ = [
    "CONTROL_ARM",
    "CacheStats",
    "CachedFitPredictor",
    "ComponentExperimentResult",
    "FitCacheAddress",
    "cached_fit_predictor",
    "ParsedWindow",
    "ScreeningStageArg",
    "empty_arm_metrics_by_gw",
    "load_base_pipeline",
    "measure_to_arm_metrics",
    "model_for_pipeline",
    "resolve_arm_models",
    "resolve_arm_pipelines",
    "parse_arm_patch",
    "parse_component_window",
    "run_component_experiment",
    "run_component_experiment_bench",
]
