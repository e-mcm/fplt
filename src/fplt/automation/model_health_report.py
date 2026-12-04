"""Run, write and alert on the model-health board (B7; ``fplt model-health``).

``fplt.automation.model_health`` computes the tables; this module resolves
production / challenger ids, reads the ledger, writes parquet + markdown under
``status/model_health/season=<s>/`` (derived, rewritable), and sends one alert
per alert episode. An episode is ``(season, production, challenger, first GW
of the beyond streak)``; sent episodes are recorded in ``alerts_sent.json``
next to the reports so re-runs do not repeat the alert.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import polars as pl

from fplt.automation.model_health import (
    ModelHealthBoard,
    ModelHealthConfig,
    build_model_health,
    format_alert_lines,
    format_model_health_markdown,
    load_model_health_config,
    resolve_model_id,
)
from fplt.automation.notify import notify_recommendation
from fplt.automation.runbook import MODEL_HEALTH
from fplt.settings import Settings
from fplt.types import GWKey

logger = logging.getLogger(__name__)

MODEL_HEALTH_RELATIVE = Path("status") / "model_health"
ALERTS_SENT_FILE = "alerts_sent.json"


@dataclass(frozen=True)
class ModelHealthResult:
    """Outcome of one ``run_model_health`` call."""

    board: ModelHealthBoard
    labels: dict[str, str]
    paths: tuple[Path, ...]
    notified: tuple[str, ...]


def model_health_dir(data_dir: Path) -> Path:
    """Default output root: ``<data_dir>/status/model_health``."""
    return data_dir / MODEL_HEALTH_RELATIVE


def resolve_board_models(
    config: ModelHealthConfig,
    *,
    model_ids: Mapping[str, str],
    primary_spec: str,
) -> tuple[str, tuple[str, ...], dict[str, str]]:
    """Resolve production and challenger ledger ids plus display labels.

    Args:
        config: Board settings (``production`` null = ``primary_spec``).
        model_ids: ModelSpec name → ``model_id``.
        primary_spec: ModelSpec of the primary official line.

    Returns:
        ``(production_id, challenger_ids, labels)`` with labels id → name.

    Raises:
        KeyError: A configured ModelSpec name is unknown.
    """
    names = [config.production or primary_spec, *config.challengers]
    labels = {resolve_model_id(name, model_ids): name for name in names}
    production = resolve_model_id(names[0], model_ids)
    challengers = tuple(resolve_model_id(name, model_ids) for name in names[1:])
    return production, challengers, labels


def default_season(ledger: pl.DataFrame, model_id: str) -> str | None:
    """Latest target season with scored rows for ``model_id`` (None if none)."""
    seasons = (
        ledger.filter(
            (pl.col("model_id") == model_id) & pl.col("actual_pts").is_not_null()
        )["target_season"]
        .unique()
        .sort()
        .to_list()
    )
    return str(seasons[-1]) if seasons else None


def write_model_health(
    board: ModelHealthBoard, out_dir: Path, labels: Mapping[str, str]
) -> tuple[Path, ...]:
    """Write ``gaps`` / ``summary`` / ``calibration`` parquet and ``summary.md``.

    Files go to ``out_dir/season=<season>/`` and are replaced on every run
    (derived data). Tables were validated by ``build_model_health``.

    Returns:
        Written paths.
    """
    target = out_dir / f"season={board.season}"
    target.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for name, frame in (
        ("gaps", board.gaps),
        ("summary", board.summary),
        ("calibration", board.calibration),
    ):
        path = target / f"{name}.parquet"
        frame.write_parquet(path)
        paths.append(path)
    md = target / "summary.md"
    md.write_text(format_model_health_markdown(board, labels), encoding="utf-8")
    paths.append(md)
    return tuple(paths)


def episode_key(row: Mapping[str, object]) -> str:
    """Stable id of one alert episode from a ``ModelHealthSummarySchema`` row."""
    return "|".join(
        str(row[col])
        for col in (
            "target_season",
            "production_model_id",
            "challenger_model_id",
            "streak_start_gw",
        )
    )


def load_sent_episodes(path: Path) -> set[str]:
    """Read sent episode keys (empty when the file is missing or unreadable)."""
    if not path.is_file():
        return set()
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        logger.warning("model health: unreadable %s; treating as empty", path)
        return set()
    if not isinstance(loaded, list):
        return set()
    return {str(item) for item in cast(list[Any], loaded)}


def notify_model_health(
    settings: Settings,
    board: ModelHealthBoard,
    labels: Mapping[str, str],
    *,
    state_path: Path,
    post: Any | None = None,
) -> tuple[str, ...]:
    """Alert once per new alert episode; record sent episodes in ``state_path``.

    Nothing is recorded when no channel sent (e.g. ntfy not configured), so a
    later run with a channel still alerts.

    Returns:
        Episode keys alerted by this call.
    """
    sent = load_sent_episodes(state_path)
    fresh = [
        row
        for row in board.alerts.iter_rows(named=True)
        if episode_key(row) not in sent
    ]
    if not fresh:
        return ()
    keys = tuple(episode_key(row) for row in fresh)
    body = format_alert_lines(board, labels)
    body += "\nAlert only. Inspect: uv run fplt model-health"
    if not notify_recommendation(
        settings,
        f"fplt model health {board.season}",
        body,
        post=post,
        runbook_anchor=MODEL_HEALTH,
    ):
        return ()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(
        json.dumps(sorted(sent | set(keys)), indent=2) + "\n", encoding="utf-8"
    )
    return keys


def run_model_health(
    data_dir: Path,
    *,
    season: str | None = None,
    from_gw: int | None = None,
    to_gw: int | None = None,
    output_dir: Path | None = None,
    notify: bool = False,
    settings: Settings | None = None,
    config: ModelHealthConfig | None = None,
    ledger: pl.DataFrame | None = None,
    model_ids: Mapping[str, str] | None = None,
    primary_spec: str | None = None,
    post: Any | None = None,
) -> ModelHealthResult | None:
    """Build, write and (optionally) alert on the board for one season window.

    Args:
        data_dir: ``$FPLT_DATA_DIR`` root (ledger view source).
        season: Target season; default the latest with scored production rows.
        from_gw: Optional first target GW.
        to_gw: Optional last target GW.
        output_dir: Report root; default ``<data_dir>/status/model_health``.
        notify: When True, alert once per new alert episode.
        settings: Settings for notify (default ``get_settings()``).
        config: Board settings (default ``configs/ops/model_health.yaml``).
        ledger: Optional ledger frame (default ``Store(data_dir).ledger()``).
        model_ids: Optional ModelSpec name → id map (default committed specs).
        primary_spec: Optional primary spec (default ``configs/ops/production.yaml``).
        post: Optional ntfy HTTP fake for tests.

    Returns:
        The result, or None when no season has scored production rows.
    """
    cfg = load_model_health_config() if config is None else config
    if model_ids is None:
        from fplt.models.spec import load_model_specs

        model_ids = {name: spec.model_id for name, spec in load_model_specs().items()}
    if primary_spec is None:
        from fplt.automation.production import load_production_ops

        primary_spec = load_production_ops().primary_line().spec
    production, challengers, labels = resolve_board_models(
        cfg, model_ids=model_ids, primary_spec=primary_spec
    )
    if ledger is None:
        from fplt.store import Store

        ledger = Store(data_dir).ledger()
    chosen = season or default_season(ledger, production)
    if chosen is None:
        logger.info("model health: no scored rows for production %s", production)
        return None
    board = build_model_health(
        ledger,
        season=chosen,
        production_model_id=production,
        challenger_model_ids=challengers,
        config=cfg,
        from_gw=from_gw,
        to_gw=to_gw,
    )
    out = model_health_dir(data_dir) if output_dir is None else output_dir
    paths = write_model_health(board, out, labels)
    notified: tuple[str, ...] = ()
    if notify:
        from fplt.settings import get_settings

        notified = notify_model_health(
            get_settings() if settings is None else settings,
            board,
            labels,
            state_path=out / ALERTS_SENT_FILE,
            post=post,
        )
    for row in board.alerts.iter_rows(named=True):
        logger.warning("model health alert: %s", episode_key(row))
    return ModelHealthResult(board=board, labels=labels, paths=paths, notified=notified)


PredictFn = Callable[..., Path]


def predict_post_gw_challengers(
    data_dir: Path,
    key: GWKey,
    *,
    config: ModelHealthConfig,
    predict: PredictFn | None = None,
) -> tuple[str, ...]:
    """Retro-predict ``config.post_gw_predict`` specs for a just-checked GW.

    Each spec is fitted / loaded on the PIT view at ``key``'s deadline and
    predicts horizon 1 as a ``benchmark`` run whose rows carry
    ``run_kind=backtest``: it is a walk-forward step, not a live forecast,
    and never an official line. Failures are logged and skipped so one bad
    challenger cannot block the board.

    Args:
        data_dir: ``$FPLT_DATA_DIR`` root (staged tables, ``runs/``).
        key: Checked gameweek to predict.
        config: Board settings (``post_gw_predict``).
        predict: Injected predictor (default ``run_predict``) for tests.

    Returns:
        Spec names that wrote a run.
    """
    if predict is None:
        from fplt.backtest.predict_live import run_predict

        predict = run_predict
    done: list[str] = []
    for name in config.post_gw_predict:
        try:
            predict(
                data_dir,
                name,
                1,
                season=key.season,
                gw=key.gw,
                kind="benchmark",
                ledger_run_kind="backtest",
                purpose=f"model_health challenger {name} {key.season} gw{key.gw}",
            )
        except Exception:
            logger.exception("model health: challenger %s failed for %s", name, key)
            continue
        done.append(name)
    return tuple(done)


def post_gw_model_health(
    data_dir: Path,
    keys: Sequence[GWKey],
    *,
    settings: Settings | None = None,
    notify: bool = True,
    config: ModelHealthConfig | None = None,
    predict: PredictFn | None = None,
    output_dir: Path | None = None,
) -> list[ModelHealthResult]:
    """Post-GW step: challenger predicts for new checked GWs, then the board.

    Called by ``ops_tick`` after write-once post_gw runs, so each checked GW
    is handled once. The board runs once per season touched, through the
    latest new GW, and alerts once per episode.

    Returns:
        One result per season with scored production rows.
    """
    cfg = load_model_health_config() if config is None else config
    ordered = sorted(keys)
    for key in ordered:
        predict_post_gw_challengers(data_dir, key, config=cfg, predict=predict)
    latest: dict[str, int] = {}
    for key in ordered:
        latest[key.season] = key.gw
    results: list[ModelHealthResult] = []
    for season, gw in latest.items():
        result = run_model_health(
            data_dir,
            season=season,
            to_gw=gw,
            output_dir=output_dir,
            notify=notify,
            settings=settings,
            config=cfg,
        )
        if result is not None:
            results.append(result)
    return results
