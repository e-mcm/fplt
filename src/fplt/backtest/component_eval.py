"""Walk-forward eval for layered components and an ``n_sims`` stability sweep.

Scorelines: mean RPS, categorical log-loss (home/draw/away), and clean-sheet
Brier (home & away) for Dixon-Coles, independent Poisson, and the odds
Poisson baseline. Minutes: Brier on P(played) and P(≥60), sliced by stats
``source``. Involvement: MAE of predicted goal share vs realised share among
players with minutes. The sims sweep refits ``dc_layered`` once and
re-predicts one deadline under several ``n_sims`` values.
"""

from __future__ import annotations

import json
import logging
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

import fplt.models.baselines  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.components.involvement  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.components.minutes  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.components.score  # noqa: F401  # pyright: ignore[reportUnusedImport]
import fplt.models.composite  # noqa: F401  # pyright: ignore[reportUnusedImport]
from fplt.backtest.components import ranked_probability_score, record_scorelines
from fplt.backtest.horizon_skill import (
    run_horizon_skill,
    skill_rows_for_component_eval,
)
from fplt.backtest.horizons import DEFAULT_SKILL_STEPS
from fplt.backtest.walk_forward import allowed_seasons, should_refit
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.distributions import MAX_GOALS, MinutesDist, ScorelineDist
from fplt.models.spec import ModelSpec, get_component, get_model, load_model_specs
from fplt.models.universe import player_fixtures
from fplt.schemas.component_eval import (
    COMPONENT_EVAL_COLUMNS,
    PER_MATCH_COLUMNS,
    SIMS_SWEEP_COLUMNS,
    ComponentEvalPerMatchSchema,
    ComponentEvalSummarySchema,
    SimsSweepSchema,
)
from fplt.schemas.horizon_skill import HORIZON_SKILL_COLUMNS
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe, require_not_none

logger = logging.getLogger(__name__)

DEFAULT_SIMS = (1000, 2000, 5000, 10_000, 20_000)
_DEFAULT_SCORE = ("dixon_coles_v1", "poisson_score_v1", "odds_poisson_v1")
_DEFAULT_MINUTES = ("empirical_minutes_v1",)
_DEFAULT_INVOLVEMENT = ("involvement_shares_v1",)
_EPS = 1e-12
SCORE_JOINT_METRICS = (
    "scoreline_logloss",
    "goals_logloss_home",
    "goals_logloss_away",
    "total_goals_rps",
)


@dataclass(frozen=True)
class ComponentEvalResult:
    """Summary tables and the directory they were written to."""

    summary: pl.DataFrame
    sims: pl.DataFrame
    output_dir: Path
    per_match: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=PER_MATCH_COLUMNS)
    )
    horizon_skill: pl.DataFrame = field(
        default_factory=lambda: pl.DataFrame(schema=HORIZON_SKILL_COLUMNS)
    )


def run_component_eval(
    data_dir: Path,
    season: str,
    *,
    from_gw: int = 1,
    to_gw: int = 10,
    fit_gw: int | None = None,
    score_models: list[str] | None = None,
    minutes_model: str | list[str] | None = "empirical_minutes_v1",
    involvement_model: str | list[str] | None = "involvement_shares_v1",
    layered_model: str | None = "dc_layered_v1",
    sims: tuple[int, ...] | list[int] | None = None,
    output_dir: Path | None = None,
    write_per_match: bool = False,
    extra_score_specs: list[ModelSpec] | None = None,
    points_models: list[str] | None = None,
    steps: int = DEFAULT_SKILL_STEPS,
) -> ComponentEvalResult:
    """Evaluate layered components over ``from_gw``..``to_gw`` and sweep sims.

    Args:
        data_dir: Root with ``staged/``.
        season: Evaluation season such as ``"2024-25"``.
        from_gw: First as-of gameweek scored.
        to_gw: Last as-of gameweek, inclusive.
        fit_gw: Deadline used for the sims sweep fit (default: ``from_gw``).
        score_models: YAML score specs; default DC, Poisson, and odds Poisson.
            Pass ``[]`` to skip the named score suite.
        minutes_model: Minutes YAML name(s); default ``empirical_minutes_v1``.
            Pass ``[]`` to skip.
        involvement_model: Involvement YAML name(s); default
            ``involvement_shares_v1``. Pass ``[]`` to skip.
        layered_model: Composite YAML used for the ``n_sims`` sweep. Ignored
            when ``sims`` is empty. Pass ``None`` with a non-empty sweep to
            raise.
        sims: ``n_sims`` values to sweep; ``None`` uses defaults; ``[]`` skips.
        output_dir: Where to write summary parquet/JSON.
        write_per_match: When true, also write fixture × arm × metric rows for
            scoreline models under ``per_match.parquet``.
        extra_score_specs: Inline score ``ModelSpec`` objects scored alongside
            ``score_models`` (e.g. a raw de-vig 1X2 market arm).
        points_models: Optional PointsPredictor YAML names. When set, runs a
            walk-forward skill-by-horizon curve (MAE/RMSE for H=1…``steps``)
            via ``run_horizon_skill`` and appends ``component="points"`` rows.
        steps: Lead times for ``points_models`` (default 10). Ignored when
            ``points_models`` is empty or omitted.

    Returns:
        Validated summary frames and the output path.

    Raises:
        ValueError: Empty window or unknown YAML names.
        KeyError: A component kind is not registered.
    """
    if from_gw > to_gw:
        raise ValueError(f"from_gw ({from_gw}) must be <= to_gw ({to_gw})")
    if steps < 1:
        raise ValueError(f"steps must be positive, got {steps}")
    specs = load_model_specs()
    score_names = list(_DEFAULT_SCORE) if score_models is None else list(score_models)
    minutes_names = _as_name_list(minutes_model, default=_DEFAULT_MINUTES)
    involvement_names = _as_name_list(involvement_model, default=_DEFAULT_INVOLVEMENT)
    points_names = list(points_models) if points_models else []
    needed = [*score_names, *minutes_names, *involvement_names, *points_names]
    sweep_ns = tuple(sims) if sims is not None else DEFAULT_SIMS
    if sweep_ns:
        if layered_model is None:
            raise ValueError("layered_model is required when running the sims sweep")
        needed.append(layered_model)
    for name in needed:
        if name not in specs:
            raise ValueError(f"unknown model spec {name!r}")
    score_spec_list = [specs[name] for name in score_names]
    if extra_score_specs:
        score_spec_list.extend(extra_score_specs)

    store = DataStore(data_dir)
    pit = PITData(store)
    as_ofs = pit.window(season, from_gw, to_gw)
    rows: list[dict[str, object]] = []
    per_match_rows: list[dict[str, object]] = []
    if score_spec_list:
        summary_rows, match_rows = _eval_scorelines(
            pit,
            as_ofs,
            score_spec_list,
            store,
            collect_per_match=write_per_match,
        )
        rows.extend(summary_rows)
        per_match_rows.extend(match_rows)
    for name in minutes_names:
        rows.extend(_eval_minutes(pit, as_ofs, specs[name], store))
    for name in involvement_names:
        rows.extend(_eval_involvement(pit, as_ofs, specs[name], store))

    if sweep_ns:
        layered_model = require_not_none(layered_model, what="layered_model")
        sims_frame = _sweep_n_sims(
            pit,
            specs[layered_model],
            season=season,
            fit_gw=from_gw if fit_gw is None else fit_gw,
            sims=sweep_ns,
        )
    else:
        sims_frame = pl.DataFrame(schema=SIMS_SWEEP_COLUMNS)

    out = output_dir or (data_dir / "component_eval" / f"{season}_gw{from_gw}-{to_gw}")
    out.mkdir(parents=True, exist_ok=True)
    horizon_skill = pl.DataFrame(schema=HORIZON_SKILL_COLUMNS)
    if points_names:
        skill = run_horizon_skill(
            data_dir,
            season,
            models=points_names,
            from_gw=from_gw,
            to_gw=to_gw,
            steps=steps,
            output_dir=out / "horizon_skill",
        )
        horizon_skill = skill.curve
        rows.extend(skill_rows_for_component_eval(horizon_skill))

    summary = _validated_summary(
        pl.DataFrame(rows, schema=COMPONENT_EVAL_COLUMNS)
        if rows
        else pl.DataFrame(schema=COMPONENT_EVAL_COLUMNS)
    )
    sims_out = _validated_sims(sims_frame)
    per_match = _validated_per_match(
        pl.DataFrame(per_match_rows, schema=PER_MATCH_COLUMNS)
        if per_match_rows
        else pl.DataFrame(schema=PER_MATCH_COLUMNS)
    )
    summary.write_parquet(out / "summary.parquet")
    sims_out.write_parquet(out / "sims_sweep.parquet")
    if write_per_match:
        per_match.write_parquet(out / "per_match.parquet")
    if not horizon_skill.is_empty():
        horizon_skill.write_parquet(out / "horizon_skill.parquet")
    payload = {
        "season": season,
        "from_gw": from_gw,
        "to_gw": to_gw,
        "fit_gw": from_gw if fit_gw is None else fit_gw,
        "score_models": score_names,
        "minutes_models": minutes_names,
        "involvement_models": involvement_names,
        "layered_model": layered_model,
        "points_models": points_names,
        "steps": steps if points_names else None,
        "summary": summary.to_dicts(),
        "sims_sweep": sims_out.to_dicts(),
        "per_match": per_match.to_dicts() if write_per_match else [],
        "horizon_skill": horizon_skill.to_dicts(),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    logger.info("wrote component eval under %s", out)
    return ComponentEvalResult(
        summary=summary,
        sims=sims_out,
        output_dir=out,
        per_match=per_match,
        horizon_skill=horizon_skill,
    )


def _as_name_list(
    value: str | list[str] | None, *, default: tuple[str, ...]
) -> list[str]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        return [value]
    return list(value)


def format_component_table(summary: pl.DataFrame) -> str:
    """Pretty-print the summary for the CLI."""
    if summary.is_empty():
        return "(no component metrics)"
    return str(
        summary.sort(["component", "model_name", "metric", "slice"]).select(
            "component", "model_name", "metric", "slice", "value", "n"
        )
    )


def scoreline_fixture_metrics(
    model: Any, view: PITView, as_of: GWKey, store: DataStore
) -> pl.DataFrame | None:
    """Score a fitted scoreline model on one gameweek's finished fixtures.

    Predicts with the deadline ``view`` and scores against the final results in
    ``store`` (post-deadline), so it is shared by ``eval-components`` and the
    stage-1 component experiment.

    Args:
        model: Fitted score component (``predict`` returns a ``ScoreDist``).
        view: PIT view at the deadline.
        as_of: Target gameweek.
        store: Store holding the realised ``fixtures`` rows.

    Returns:
        One row per finished fixture with ``fixture_id``, ``rps``, ``logloss``,
        ``brier_cs_home``, ``brier_cs_away`` and the joint-based
        ``scoreline_logloss``, ``goals_logloss_home``, ``goals_logloss_away``,
        ``total_goals_rps`` (see ``score_joint_metrics``); ``None`` when the
        gameweek has no fixtures or none finished.
    """
    fixtures = _target_fixtures(view, as_of)
    if fixtures.is_empty():
        return None
    # ``record_scorelines`` carries null ``actual_home`` / ``actual_away``
    # placeholders (results are unknown at the deadline). Drop them before
    # joining the realised scores, or the join suffixes the real values as
    # ``*_right`` and every metric is scored against null outcomes.
    frame = record_scorelines(model, view, fixtures).drop(
        "actual_home", "actual_away", strict=False
    )
    dist = model.predict(view, fixtures)
    joined = frame.join(
        _score_actuals(store, as_of), on="fixture_id", how="inner", validate="m:1"
    )
    if joined.is_empty():
        return None
    home = joined["actual_home"].to_numpy().astype(np.float64)
    away = joined["actual_away"].to_numpy().astype(np.float64)
    p_home = joined["p_home"].to_numpy()
    p_draw = joined["p_draw"].to_numpy()
    p_away = joined["p_away"].to_numpy()
    order = {int(fid): i for i, fid in enumerate(dist.fixture_ids.tolist())}
    idx = [order[int(fid)] for fid in joined["fixture_id"].to_list()]
    return pl.DataFrame(
        {
            "fixture_id": joined["fixture_id"],
            "rps": ranked_probability_score(p_home, p_draw, p_away, home, away),
            "logloss": _outcome_logloss(p_home, p_draw, p_away, home, away),
            "brier_cs_home": (dist.p_clean_sheet("home")[idx] - (away == 0.0)) ** 2,
            "brier_cs_away": (dist.p_clean_sheet("away")[idx] - (home == 0.0)) ** 2,
            **score_joint_metrics(dist, idx, home, away),
        }
    )


def score_joint_metrics(
    dist: ScorelineDist, idx: list[int], home: np.ndarray, away: np.ndarray
) -> dict[str, np.ndarray]:
    """Score realised results against the full scoreline joint.

    ``ScorelineDist`` truncates at ``MAX_GOALS`` and renormalises, so a realised
    count beyond the grid has no modelled mass: it gets the ``_EPS`` floor
    (a large but finite penalty) instead of ``-log 0``.

    Args:
        dist: Predicted scoreline joint.
        idx: Row of ``dist`` for each realised fixture, shape ``(N,)``.
        home: Realised home goals, shape ``(N,)``.
        away: Realised away goals, shape ``(N,)``.

    Returns:
        ``scoreline_logloss`` (-log P(exact score)), ``goals_logloss_home`` /
        ``goals_logloss_away`` (-log of each side's marginal) and
        ``total_goals_rps`` (sum over thresholds of the squared gap between the
        predicted and realised total-goals CDFs), each shape ``(N,)``.
    """
    rows = np.asarray(idx, dtype=np.intp)
    # A missing score (NaN) is treated like one beyond the grid: floored.
    beyond = 10 * MAX_GOALS
    h = np.nan_to_num(home, nan=beyond).astype(np.intp)
    a = np.nan_to_num(away, nan=beyond).astype(np.intp)
    grid = MAX_GOALS + 1
    inside = (h < grid) & (a < grid)
    pmf = dist.pmf[rows]
    joint = np.where(
        inside,
        pmf[np.arange(len(rows)), np.minimum(h, grid - 1), np.minimum(a, grid - 1)],
        0.0,
    )

    def _marginal(side: str, goals: np.ndarray) -> np.ndarray:
        marg = dist.marginal(side)[rows]  # pyright: ignore[reportArgumentType]
        ok = goals < grid
        return np.where(
            ok, marg[np.arange(len(rows)), np.minimum(goals, grid - 1)], 0.0
        )

    total_pmf = np.zeros((len(rows), 2 * MAX_GOALS + 1))
    for i in range(grid):
        total_pmf[:, i : i + grid] += pmf[:, i, :]
    thresholds = np.arange(2 * MAX_GOALS + 1)
    observed_cdf = (h + a)[:, None] <= thresholds[None, :]
    total_rps = ((np.cumsum(total_pmf, axis=1) - observed_cdf) ** 2).sum(axis=1)

    def _nll(prob: np.ndarray) -> np.ndarray:
        return -np.log(np.clip(prob, _EPS, 1.0))

    return {
        "scoreline_logloss": _nll(joint),
        "goals_logloss_home": _nll(_marginal("home", h)),
        "goals_logloss_away": _nll(_marginal("away", a)),
        "total_goals_rps": total_rps,
    }


def _eval_scorelines(
    pit: PITData,
    as_ofs: list[GWKey],
    specs: list[ModelSpec],
    store: DataStore,
    *,
    collect_per_match: bool = False,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    per_match: list[dict[str, object]] = []
    for spec in specs:
        model = get_component(spec.kind)(spec)
        rps_vals: list[float] = []
        logloss_vals: list[float] = []
        cs_home_vals: list[float] = []
        cs_away_vals: list[float] = []
        joint_vals: dict[str, list[float]] = {m: [] for m in SCORE_JOINT_METRICS}
        for index, as_of in enumerate(as_ofs):
            view = _view(pit, as_of, spec)
            if should_refit(spec, index):
                model.fit(view)
            scored = scoreline_fixture_metrics(model, view, as_of, store)
            if scored is None:
                continue
            joined = scored
            rps = scored["rps"].to_numpy()
            logloss = scored["logloss"].to_list()
            cs_home = scored["brier_cs_home"].to_list()
            cs_away = scored["brier_cs_away"].to_list()
            rps_vals.extend(float(value) for value in rps)
            logloss_vals.extend(logloss)
            cs_home_vals.extend(cs_home)
            cs_away_vals.extend(cs_away)
            for name in SCORE_JOINT_METRICS:
                joint_vals[name].extend(scored[name].to_list())
            if collect_per_match:
                fixture_ids = joined["fixture_id"].to_list()
                for i, fixture_id in enumerate(fixture_ids):
                    for metric, value in (
                        ("rps", float(rps[i])),
                        ("logloss", float(logloss[i])),
                        ("brier_cs_home", float(cs_home[i])),
                        ("brier_cs_away", float(cs_away[i])),
                        *((m, float(scored[m][i])) for m in SCORE_JOINT_METRICS),
                    ):
                        per_match.append(
                            {
                                "season": as_of.season,
                                "gw": as_of.gw,
                                "fixture_id": int(fixture_id),
                                "arm": spec.name,
                                "metric": metric,
                                "value": value,
                            }
                        )
        rows.append(_metric("score", "rps", spec.name, "overall", rps_vals))
        rows.append(_metric("score", "logloss", spec.name, "overall", logloss_vals))
        rows.append(
            _metric("score", "brier_cs_home", spec.name, "overall", cs_home_vals)
        )
        rows.append(
            _metric("score", "brier_cs_away", spec.name, "overall", cs_away_vals)
        )
        rows.extend(
            _metric("score", name, spec.name, "overall", joint_vals[name])
            for name in SCORE_JOINT_METRICS
        )
    return rows, per_match


def _eval_minutes(
    pit: PITData, as_ofs: list[GWKey], spec: ModelSpec, store: DataStore
) -> list[dict[str, object]]:
    model = get_component(spec.kind)(spec)
    by_slice: dict[str, dict[str, list[float]]] = {}
    for index, as_of in enumerate(as_ofs):
        view = _view(pit, as_of, spec)
        if should_refit(spec, index):
            model.fit(view)
        asked = player_fixtures(view, [as_of])
        if asked.is_empty():
            continue
        dist = model.predict(view, asked.select("player_key", "fixture_id"))
        probs = _minutes_probs(dist)
        actuals = _minutes_actuals(store, as_of)
        joined = probs.join(
            actuals, on=["player_key", "fixture_id"], how="inner", validate="m:1"
        )
        if joined.is_empty():
            continue
        for source in sorted(joined["source"].unique().to_list()):
            part = joined.filter(pl.col("source") == source)
            label = f"source={source}"
            bucket = by_slice.setdefault(label, {"brier_played": [], "brier_60": []})
            bucket["brier_played"].extend(
                ((part["p_played"] - part["played"]) ** 2).to_list()
            )
            bucket["brier_60"].extend(((part["p_60"] - part["is_60"]) ** 2).to_list())
        overall = by_slice.setdefault("overall", {"brier_played": [], "brier_60": []})
        overall["brier_played"].extend(
            ((joined["p_played"] - joined["played"]) ** 2).to_list()
        )
        overall["brier_60"].extend(((joined["p_60"] - joined["is_60"]) ** 2).to_list())
    rows: list[dict[str, object]] = []
    for label, metrics in sorted(by_slice.items()):
        rows.append(
            _metric(
                "minutes", "brier_played", spec.name, label, metrics["brier_played"]
            )
        )
        rows.append(
            _metric("minutes", "brier_60", spec.name, label, metrics["brier_60"])
        )
    return rows


def _eval_involvement(
    pit: PITData, as_ofs: list[GWKey], spec: ModelSpec, store: DataStore
) -> list[dict[str, object]]:
    model = get_component(spec.kind)(spec)
    errors: list[float] = []
    for index, as_of in enumerate(as_ofs):
        view = _view(pit, as_of, spec)
        if should_refit(spec, index):
            model.fit(view)
        asked = player_fixtures(view, [as_of])
        if asked.is_empty():
            continue
        weights = model.predict(view, asked.select("player_key", "fixture_id"))
        actuals = _goal_actuals(store, as_of)
        joined = (
            weights.join(
                actuals, on=["player_key", "fixture_id"], how="inner", validate="m:1"
            )
            .filter(pl.col("minutes") > 0)
            .with_columns(
                pl.col("goals_scored")
                .sum()
                .over("fixture_id", "team_key")
                .alias("team_goals")
            )
            .filter(pl.col("team_goals") > 0)
            .with_columns(
                (pl.col("goals_scored") / pl.col("team_goals")).alias("actual_share")
            )
        )
        if joined.is_empty():
            continue
        errors.extend((joined["goal_weight"] - joined["actual_share"]).abs().to_list())
    return [_metric("involvement", "mae_goal_share", spec.name, "overall", errors)]


def _sweep_n_sims(
    pit: PITData,
    spec: ModelSpec,
    *,
    season: str,
    fit_gw: int,
    sims: tuple[int, ...] | list[int],
) -> pl.DataFrame:
    if not sims:
        return pl.DataFrame(schema=SIMS_SWEEP_COLUMNS)
    as_of = GWKey(season, fit_gw)
    view = _view(pit, as_of, spec)
    ordered = sorted(int(value) for value in sims)
    ref_n = max(ordered)
    predictions: dict[int, pl.DataFrame] = {}
    times: dict[int, float] = {}
    for n_sims in ordered:
        variant = spec.model_copy(update={"params": {**spec.params, "n_sims": n_sims}})
        model = get_model(variant.kind)(variant)
        started = time.perf_counter()
        model.fit(view)
        frame = model.predict(view, [as_of])
        times[n_sims] = time.perf_counter() - started
        predictions[n_sims] = frame.select(
            "player_key", "fixture_id", "xpts", "xpts_sd"
        )
        logger.info("n_sims=%s wall=%.2fs rows=%s", n_sims, times[n_sims], frame.height)
    ref = predictions[ref_n].rename({"xpts": "xpts_ref", "xpts_sd": "xpts_sd_ref"})
    rows: list[dict[str, object]] = []
    for n_sims in ordered:
        frame = predictions[n_sims].join(
            ref, on=["player_key", "fixture_id"], how="inner", validate="1:1"
        )
        if frame.is_empty():
            rows.append(
                {
                    "n_sims": n_sims,
                    "wall_seconds": times[n_sims],
                    "mean_abs_delta_xpts": None,
                    "max_abs_delta_xpts": None,
                    "mean_xpts_sd": None,
                    "analytic_se": None,
                    "n_players": 0,
                }
            )
            continue
        delta = (frame["xpts"] - frame["xpts_ref"]).abs()
        mean_sd = _as_float(frame["xpts_sd"].drop_nulls().mean())
        rows.append(
            {
                "n_sims": n_sims,
                "wall_seconds": times[n_sims],
                "mean_abs_delta_xpts": _as_float(delta.mean()),
                "max_abs_delta_xpts": _as_float(delta.max()),
                "mean_xpts_sd": mean_sd,
                "analytic_se": mean_sd / math.sqrt(n_sims) if n_sims else None,
                "n_players": frame.height,
            }
        )
    return pl.DataFrame(rows, schema=SIMS_SWEEP_COLUMNS)


def _as_float(value: object) -> float:
    if value is None or isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    return 0.0


def _minutes_probs(dist: MinutesDist) -> pl.DataFrame:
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


def _score_actuals(store: DataStore, as_of: GWKey) -> pl.DataFrame:
    return (
        store.read("fixtures")
        .filter(
            (pl.col("season") == as_of.season)
            & (pl.col("gw") == as_of.gw)
            & pl.col("finished")
            & pl.col("team_h_score").is_not_null()
        )
        .sort("available_at")
        .unique(subset=["fixture_id"], keep="last")
        .select(
            "fixture_id",
            pl.col("team_h_score").alias("actual_home"),
            pl.col("team_a_score").alias("actual_away"),
        )
    )


def _minutes_actuals(store: DataStore, as_of: GWKey) -> pl.DataFrame:
    stats = (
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
        )
    )
    return stats


def _goal_actuals(store: DataStore, as_of: GWKey) -> pl.DataFrame:
    stats = (
        store.read("player_fixture_stats")
        .filter((pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw))
        .sort("available_at")
        .unique(subset=["player_key", "fixture_id"], keep="last")
        .select("player_key", "fixture_id", "minutes", "goals_scored")
    )
    players = (
        store.read("players")
        .filter(pl.col("season") == as_of.season)
        .sort("available_at")
        .unique(subset=["player_key"], keep="last")
        .select("player_key", "team_key")
    )
    return stats.join(players, on="player_key", how="inner", validate="m:1")


def _target_fixtures(view: PITView, as_of: GWKey) -> pl.DataFrame:
    return (
        view.latest("fixtures", by=["season", "fixture_id"])
        .filter((pl.col("season") == as_of.season) & (pl.col("gw") == as_of.gw))
        .select("season", "gw", "fixture_id", "team_h_key", "team_a_key")
        .collect()
    )


def _view(pit: PITData, as_of: GWKey, spec: ModelSpec) -> PITView:
    seasons = allowed_seasons(as_of, spec.train_window.seasons_back)
    return pit.view(as_of).within_seasons(seasons)


def _outcome_logloss(
    p_home: np.ndarray,
    p_draw: np.ndarray,
    p_away: np.ndarray,
    home_goals: np.ndarray,
    away_goals: np.ndarray,
) -> list[float]:
    home_win = home_goals > away_goals
    draw = home_goals == away_goals
    probs = np.where(home_win, p_home, np.where(draw, p_draw, p_away))
    return (-np.log(np.clip(probs, _EPS, 1.0))).tolist()


def _metric(
    component: str,
    metric: str,
    model_name: str,
    slice_name: str,
    values: list[float],
) -> dict[str, object]:
    if not values:
        return {
            "component": component,
            "metric": metric,
            "model_name": model_name,
            "slice": slice_name,
            "value": None,
            "n": 0,
        }
    return {
        "component": component,
        "metric": metric,
        "model_name": model_name,
        "slice": slice_name,
        "value": float(np.mean(np.asarray(values, dtype=np.float64))),
        "n": len(values),
    }


def _validated_summary(frame: pl.DataFrame) -> pl.DataFrame:
    checked = ComponentEvalSummarySchema.validate(frame)
    checked = require_dataframe(checked)
    return checked


def _validated_sims(frame: pl.DataFrame) -> pl.DataFrame:
    checked = SimsSweepSchema.validate(frame)
    checked = require_dataframe(checked)
    return checked


def _validated_per_match(frame: pl.DataFrame) -> pl.DataFrame:
    checked = ComponentEvalPerMatchSchema.validate(frame)
    checked = require_dataframe(checked)
    return checked


__all__ = [
    "ComponentEvalResult",
    "DEFAULT_SIMS",
    "format_component_table",
    "run_component_eval",
]
