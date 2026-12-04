"""Fit or load a predictor and write live predictions for the next gameweeks."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

# Importing the package registers the predictors with get_model.
import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.direct  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.ensemble  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.external.openfpl  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.walk_forward import allowed_seasons, horizon_for, ledger_rows
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.contracts import PointsPredictor
from fplt.models.predictions import require_scored_predictions
from fplt.models.spec import ModelSpec, artifact_dir, get_model, load_model_specs
from fplt.schemas.manifests import RunKind
from fplt.store.runs import run_dir, write_predict_run
from fplt.types import GWKey

logger = logging.getLogger(__name__)


def resolve_as_of(
    store: DataStore,
    *,
    season: str | None = None,
    gw: int | None = None,
    now: datetime | None = None,
) -> GWKey:
    """Pick the deadline to predict from.

    When ``season`` and ``gw`` are set, that deadline is used. Otherwise the
    earliest staged gameweek whose deadline is still after ``now`` wins. If
    every deadline has passed, the earliest unchecked gameweek is used.

    Args:
        store: Staged tables, including ``gameweeks``.
        season: Optional season label such as ``"2024-25"``.
        gw: Optional gameweek number. Must be set with ``season``.
        now: Clock reading. Defaults to the current UTC time.

    Returns:
        The as-of gameweek key.

    Raises:
        ValueError: ``season``/``gw`` are mismatched, out of range, or no
            staged gameweek can be predicted.
        KeyError: An explicit ``season``/``gw`` is not in the store.
    """
    if (season is None) != (gw is None):
        raise ValueError("season and gw must be given together")
    if season is not None and gw is not None:
        if not 1 <= gw <= 38:
            raise ValueError(f"gameweek must be in 1..38, got {gw}")
        key = GWKey(season, gw)
        store.deadline(key)
        return key

    frame = store.read("gameweeks")
    if frame.is_empty():
        raise ValueError("no staged gameweeks to predict")
    latest = frame.sort("available_at").unique(subset=["season", "gw"], keep="last")
    moment = _aware(now if now is not None else datetime.now(UTC))
    upcoming: list[tuple[datetime, GWKey]] = []
    unchecked: list[GWKey] = []
    for row in latest.iter_rows(named=True):
        key = GWKey(str(row["season"]), int(row["gw"]))
        deadline = _aware(row["deadline_time"])
        if deadline > moment:
            upcoming.append((deadline, key))
        if not bool(row["data_checked"]):
            unchecked.append(key)
    if upcoming:
        upcoming.sort(key=lambda item: (item[0], item[1]))
        return upcoming[0][1]
    if unchecked:
        return sorted(unchecked)[0]
    raise ValueError("no upcoming gameweek to predict")


def run_predict(
    data_dir: Path,
    model_name: str,
    horizon: int,
    *,
    season: str | None = None,
    gw: int | None = None,
    now: datetime | None = None,
    append_ledger: bool = True,
    kind: RunKind = "adhoc",
    ledger_run_kind: str = "live",
    purpose: str = "",
) -> Path:
    """Fit or load ``model_name`` and write a predict run for the next gameweeks.

    Loads an existing artifact for the resolved as-of deadline when present;
    otherwise fits on the PIT view and saves the artifact. Predictions are
    written only under ``runs/…/predictions/player_fixture.parquet``.

    Args:
        data_dir: Root that contains ``staged/`` and receives ``runs/``.
        model_name: Spec name from ``configs/models``.
        horizon: Number of gameweeks to predict, starting at the as-of.
        season: Optional season override for the as-of deadline.
        gw: Optional gameweek override. Must be set with ``season``.
        now: Clock used when resolving the as-of automatically.
        append_ledger: Ignored (CLI compatibility). Ledger rows always go
            through the run folder; there is no mutable ledger.
        kind: Run manifest kind (``benchmark`` for post-GW challengers).
        ledger_run_kind: ``run_kind`` written on the prediction rows
            (``backtest`` for a retro predict of an already-played GW).
        purpose: Optional manifest purpose (default ``predict <spec> …``).

    Returns:
        The parquet path written inside the predict run.

    Raises:
        ValueError: The horizon, model name, or as-of resolution is invalid,
            or every predicted ``xpts`` is 0.
        KeyError: The model kind is unregistered, or an explicit gameweek is
            missing from staged data.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be positive, got {horizon}")
    specs = load_model_specs()
    if model_name not in specs:
        raise ValueError(f"unknown model spec {model_name!r}")
    spec = specs[model_name]
    store = DataStore(data_dir)
    as_of = resolve_as_of(store, season=season, gw=gw, now=now)
    logger.info(
        "predict model=%s as_of=%s horizon=%s",
        model_name,
        as_of,
        horizon,
    )
    pit = PITData(store)
    seasons = allowed_seasons(as_of, spec.train_window.seasons_back)
    view = pit.view(as_of).within_seasons(seasons)
    model = fit_or_load_predictor(data_dir, spec, as_of, view)
    predicted = model.predict(view, horizon_for(as_of, horizon))
    require_scored_predictions(predicted, model_name)
    _ = append_ledger  # CLI flag retained; mutation path removed in B9.
    rows = ledger_rows(predicted, view, as_of, ledger_run_kind)
    deadline_utc = store.deadline(as_of)
    run = write_predict_run(
        data_dir,
        spec=spec,
        as_of=as_of,
        deadline_utc=deadline_utc,
        horizon=horizon,
        frame=rows,
        kind=kind,
        purpose=purpose,
        components_for_run_id=component_builder_for(
            model, view, as_of=as_of, deadline_utc=deadline_utc, horizon=horizon
        ),
    )
    path = run_dir(data_dir, run.run_id) / "predictions" / "player_fixture.parquet"
    logger.info("wrote %s prediction rows to run_id=%s", predicted.height, run.run_id)
    return path


def component_builder_for(
    model: PointsPredictor,
    view: PITView,
    *,
    as_of: GWKey,
    deadline_utc: datetime,
    horizon: int,
):
    """Return a ``run_id -> RunComponentTables | None`` builder for layered models."""
    from fplt.optimise.component_tables import build_run_component_tables
    from fplt.optimise.explain import layered_explain_parts

    parts = layered_explain_parts(model)
    if parts is None:
        return None
    keys = horizon_for(as_of, horizon)

    def _build(run_id: str):
        return build_run_component_tables(
            view,
            parts=parts,
            horizon=keys,
            run_id=run_id,
            as_of=as_of,
            deadline_utc=deadline_utc,
        )

    return _build


def fit_or_load_predictor(
    data_dir: Path,
    spec: ModelSpec,
    as_of: GWKey,
    view: PITView,
    *,
    fit_fp: str | None = None,
) -> PointsPredictor:
    """Load an existing artifact for ``as_of``, or fit and save a new one.

    When ``fit_fp`` is set (#346), artifacts live under
    ``artifacts/<model_id>/as_of=…/fit_fp=<fp>/`` so a matching fingerprint
    reuses the fit and a changed fingerprint never overwrites the prior one.
    """
    dest = artifact_dir(data_dir, spec, as_of)
    if fit_fp is not None:
        dest = dest / f"fit_fp={fit_fp}"
    cls = get_model(spec.kind)
    if (dest / "spec.json").exists():
        if fit_fp is not None:
            recorded = (dest / "fit_fp.txt").read_text(encoding="utf-8").strip()
            if recorded != fit_fp:
                raise RuntimeError(
                    f"artifact fit_fp mismatch at {dest}: {recorded!r} != {fit_fp!r}"
                )
        logger.info("loading artifact from %s", dest)
        loaded: PointsPredictor = cls.load(dest, spec)
        return loaded
    logger.info("fitting %s and saving to %s", spec.name, dest)
    model: PointsPredictor = cls(spec)
    model.fit(view)
    model.save(dest)
    if fit_fp is not None:
        (dest / "fit_fp.txt").write_text(fit_fp + "\n", encoding="utf-8")
    return model


# Back-compat aliases for older callers / tests.
_component_builder = component_builder_for
_fit_or_load = fit_or_load_predictor


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)
