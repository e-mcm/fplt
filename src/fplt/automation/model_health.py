"""Standing model-health board: production vs challengers + calibration (B7).

From the scored ledger (``fplt.store.api.Store.ledger``) for one season
window, build three tables:

* ``ModelHealthGapSchema`` — per target GW, the paired squared-error gap
  between production and each challenger on the same player–fixture rows,
  with its within-GW SE and the season-to-date mean / SE / z.
* ``ModelHealthSummarySchema`` — per challenger: mean gap, SE, GWs where
  production was worse, and an alert flag when the season-to-date gap sits
  beyond ``k`` SE for ``m`` consecutive GWs.
* ``ModelHealthCalibrationSchema`` — predicted vs realised means by xPts
  decile and position for xpts and the event probabilities.

Thresholds live in ``configs/ops/model_health.yaml``. Alert only: nothing
here changes production.

Why the alert uses the season-to-date gap rather than each week's own z:
one GW has a few hundred correlated rows (players share fixtures), so a
single week's z is noisy and a real 2% RMSE gap rarely clears 3 SE on its
own. The season-to-date mean of per-GW gaps, with its SE across GWs, treats
GWs as the independent unit and clears ``k`` quickly when production is
worse week after week.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from fplt.schemas.model_health import (
    HEALTH_MEASURES,
    MODEL_HEALTH_CALIBRATION_COLUMNS,
    MODEL_HEALTH_GAP_COLUMNS,
    MODEL_HEALTH_SUMMARY_COLUMNS,
    ModelHealthCalibrationSchema,
    ModelHealthGapSchema,
    ModelHealthSummarySchema,
)
from fplt.utils.frames import require_dataframe

_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ops" / "model_health.yaml"
)
ARCHIVE_PREFIX = "archive:"
_PAIR_KEYS = ["target_season", "target_gw", "player_key", "fixture_id"]
_PRED_COLS = list(HEALTH_MEASURES)
_ACTUAL_COLS = [
    "actual_pts",
    "actual_minutes",
    "actual_goals",
    "actual_assists",
    "actual_cs",
]


class ModelHealthAlert(BaseModel):
    """Alert rule: season-to-date gap beyond ``k`` SE for ``m`` GWs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    k: float = Field(default=3.0, gt=0.0)
    m: int = Field(default=4, ge=1)


class ModelHealthConfig(BaseModel):
    """Settings for the model-health board (``configs/ops/model_health.yaml``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    horizon: int = Field(default=1, ge=1)
    production: str | None = None
    challengers: tuple[str, ...] = Field(min_length=1)
    run_kinds: tuple[str, ...] = Field(min_length=1)
    n_deciles: int = Field(default=10, ge=1)
    haul_points: int = Field(default=10, ge=1)
    post_gw_predict: tuple[str, ...] = ()
    alert: ModelHealthAlert = ModelHealthAlert()


@dataclass(frozen=True)
class ModelHealthBoard:
    """All model-health tables for one season window."""

    season: str
    production_model_id: str
    challenger_model_ids: tuple[str, ...]
    gaps: pl.DataFrame
    summary: pl.DataFrame
    calibration: pl.DataFrame

    @property
    def alerts(self) -> pl.DataFrame:
        """Summary rows whose ``alert`` flag is set."""
        return self.summary.filter(pl.col("alert"))

    @property
    def missing_challengers(self) -> tuple[str, ...]:
        """Challenger ids with no paired scored rows in the window."""
        present = set(self.summary["challenger_model_id"].to_list())
        return tuple(c for c in self.challenger_model_ids if c not in present)


def default_model_health_path() -> Path:
    """Return the repo-root path to ``configs/ops/model_health.yaml``."""
    return _DEFAULT_PATH


def load_model_health_config(path: Path | None = None) -> ModelHealthConfig:
    """Load board settings from YAML (default ``configs/ops/model_health.yaml``).

    Raises:
        FileNotFoundError: The YAML path does not exist.
        ValueError: The file is not a mapping or fails validation.
    """
    source = default_model_health_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"model health config not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return ModelHealthConfig.model_validate(cast(dict[str, Any], loaded))


def resolve_model_id(name: str, model_ids: Mapping[str, str]) -> str:
    """Map a ModelSpec name (or an ``archive:<source>`` id) to a ledger model id.

    Args:
        name: ModelSpec name, or a raw ``archive:`` benchmark model id.
        model_ids: ModelSpec name → ``model_id``.

    Raises:
        KeyError: ``name`` is neither an ``archive:`` id nor a known spec.
    """
    if name.startswith(ARCHIVE_PREFIX):
        return name
    if name not in model_ids:
        raise KeyError(f"unknown ModelSpec {name!r} in model health config")
    return model_ids[name]


def select_scored_rows(
    ledger: pl.DataFrame,
    *,
    model_id: str,
    season: str,
    horizon: int,
    run_kinds: Sequence[str],
    from_gw: int | None = None,
    to_gw: int | None = None,
) -> pl.DataFrame:
    """Return one scored row per player–fixture for ``model_id`` in the window.

    Per target GW only the most-preferred ``run_kinds`` entry present is kept
    (live and backtest rows are never mixed for one GW). Remaining duplicates
    (several runs predicting the same GW) are averaged.

    Args:
        ledger: ``LedgerSchema`` rows.
        model_id: Ledger model id.
        season: Target season.
        horizon: Steps ahead to keep.
        run_kinds: Run kinds in preference order.
        from_gw: Optional first target GW (inclusive).
        to_gw: Optional last target GW (inclusive).

    Returns:
        Columns ``_PAIR_KEYS`` + ``position`` + the measure and actual columns.
    """
    lo = 1 if from_gw is None else from_gw
    hi = 38 if to_gw is None else to_gw
    rank = {kind: i for i, kind in enumerate(run_kinds)}
    rows = ledger.filter(
        (pl.col("model_id") == model_id)
        & (pl.col("target_season") == season)
        & (pl.col("horizon") == horizon)
        & pl.col("target_gw").is_between(lo, hi)
        & pl.col("run_kind").is_in(list(run_kinds))
        & pl.col("actual_pts").is_not_null()
    ).with_columns(
        pl.col("run_kind").replace_strict(rank, return_dtype=pl.Int64).alias("_rank")
    )
    rows = rows.filter(pl.col("_rank") == pl.col("_rank").min().over("target_gw"))
    return (
        rows.group_by(_PAIR_KEYS)
        .agg(
            pl.col("position").first(),
            *[pl.col(c).cast(pl.Float64).mean() for c in _PRED_COLS],
            *[pl.col(c).first() for c in _ACTUAL_COLS],
        )
        .sort(_PAIR_KEYS)
    )


def paired_gaps(
    production: pl.DataFrame,
    challenger: pl.DataFrame,
    *,
    production_model_id: str,
    challenger_model_id: str,
    k: float,
) -> pl.DataFrame:
    """Per-GW paired squared-error gap (production − challenger).

    Args:
        production: ``select_scored_rows`` output for production.
        challenger: ``select_scored_rows`` output for the challenger.
        production_model_id: Ledger id written to the output.
        challenger_model_id: Ledger id written to the output.
        k: SE multiple for ``beyond`` (season-to-date ``cum_z > k``).

    Returns:
        ``ModelHealthGapSchema`` rows sorted by GW (empty when no pairs).
    """
    joined = production.select(
        *_PAIR_KEYS, pl.col("xpts").alias("_xp"), "actual_pts"
    ).join(
        challenger.select(*_PAIR_KEYS, pl.col("xpts").alias("_xc")),
        on=_PAIR_KEYS,
        how="inner",
        validate="1:1",
    )
    if joined.is_empty():
        return _empty(MODEL_HEALTH_GAP_COLUMNS)
    y = pl.col("actual_pts").cast(pl.Float64)
    per_gw = (
        joined.with_columns(
            ((pl.col("_xp") - y) ** 2).alias("_ep"),
            ((pl.col("_xc") - y) ** 2).alias("_ec"),
        )
        .with_columns((pl.col("_ep") - pl.col("_ec")).alias("_d"))
        .group_by(["target_season", "target_gw"])
        .agg(
            pl.len().cast(pl.Int64).alias("n_rows"),
            pl.col("_ep").mean().alias("production_mse"),
            pl.col("_ec").mean().alias("challenger_mse"),
            pl.col("_d").mean().alias("gap"),
            pl.col("_d").std(ddof=1).alias("_sd"),
        )
        .sort("target_gw")
    )
    gaps: list[float] = []
    rows: list[dict[str, object]] = []
    for row in per_gw.iter_rows(named=True):
        n = int(row["n_rows"])
        sd = row["_sd"]
        gaps.append(float(row["gap"]))
        cum_mean, cum_se = _mean_se(gaps)
        cum_z = cum_mean / cum_se if cum_se else None
        rows.append(
            {
                "production_model_id": production_model_id,
                "challenger_model_id": challenger_model_id,
                "target_season": row["target_season"],
                "target_gw": row["target_gw"],
                "n_rows": n,
                "production_mse": row["production_mse"],
                "challenger_mse": row["challenger_mse"],
                "gap": row["gap"],
                "gap_se": None if sd is None else float(sd) / math.sqrt(n),
                "cum_n_gws": len(gaps),
                "cum_gap_mean": cum_mean,
                "cum_gap_se": cum_se,
                "cum_z": cum_z,
                "beyond": cum_z is not None and cum_z > k,
            }
        )
    out = pl.DataFrame(rows, schema=MODEL_HEALTH_GAP_COLUMNS)
    return require_dataframe(ModelHealthGapSchema.validate(out))


def summarise_gaps(gaps: pl.DataFrame, *, k: float, m: int) -> pl.DataFrame:
    """Summarise ``ModelHealthGapSchema`` rows per challenger with the alert flag.

    Args:
        gaps: Per-GW gap rows (one season).
        k: SE multiple used for ``beyond`` (recorded in the output).
        m: Consecutive ``beyond`` GWs needed for ``alert``.

    Returns:
        ``ModelHealthSummarySchema`` rows, one per challenger with pairs.
    """
    if gaps.is_empty():
        return _empty(MODEL_HEALTH_SUMMARY_COLUMNS)
    rows: list[dict[str, object]] = []
    keys = ["production_model_id", "challenger_model_id", "target_season"]
    for part in gaps.sort("target_gw").partition_by(keys, maintain_order=True):
        values = [float(v) for v in part["gap"].to_list()]
        mean, se = _mean_se(values)
        flags = [bool(v) for v in part["beyond"].to_list()]
        streak = _terminal_streak(flags)
        gws = [int(v) for v in part["target_gw"].to_list()]
        first = part.row(0, named=True)
        rows.append(
            {
                "production_model_id": first["production_model_id"],
                "challenger_model_id": first["challenger_model_id"],
                "target_season": first["target_season"],
                "first_gw": gws[0],
                "last_gw": gws[-1],
                "n_gws": len(values),
                "n_rows": int(part["n_rows"].sum()),
                "mean_gap": mean,
                "se_gap": se,
                "n_worse": sum(1 for v in values if v > 0),
                "streak": streak,
                "streak_start_gw": gws[-streak] if streak else None,
                "k": k,
                "m": m,
                "alert": streak >= m,
            }
        )
    out = pl.DataFrame(rows, schema=MODEL_HEALTH_SUMMARY_COLUMNS)
    return require_dataframe(ModelHealthSummarySchema.validate(out))


def calibration(
    rows: pl.DataFrame,
    *,
    model_id: str,
    role: str,
    season: str,
    n_deciles: int,
    haul_points: int,
) -> pl.DataFrame:
    """Predicted vs realised means by xPts decile and position.

    Deciles rank ``xpts`` over all of the model's scored rows (rank-based so
    ties cannot collapse bins); each measure then drops rows where its own
    prediction is null (e.g. mean-only benchmarks have no event probs).

    Args:
        rows: ``select_scored_rows`` output for one model.
        model_id: Ledger id written to the output.
        role: ``production`` or ``challenger``.
        season: Target season written to the output.
        n_deciles: Number of xPts bins.
        haul_points: Realised points that count as a haul for ``p_haul``.

    Returns:
        ``ModelHealthCalibrationSchema`` rows (empty when ``rows`` is empty).
    """
    if rows.is_empty():
        return _empty(MODEL_HEALTH_CALIBRATION_COLUMNS)
    height = float(rows.height)
    labeled = rows.with_columns(
        pl.lit("all").alias("_all"),
        (
            ((pl.col("xpts").rank(method="average") - 1.0) * n_deciles / height)
            .floor()
            .clip(0, n_deciles - 1)
            .cast(pl.Int64)
            + 1
        )
        .cast(pl.Utf8)
        .alias("_decile"),
    )
    realised = _realised(haul_points)
    frames: list[pl.DataFrame] = []
    for measure in HEALTH_MEASURES:
        part = labeled.filter(pl.col(measure).is_not_null()).with_columns(
            pl.col(measure).cast(pl.Float64).alias("_p"),
            realised[measure].alias("_y"),
        )
        part = part.filter(pl.col("_y").is_not_null())
        if part.is_empty():
            continue
        for kind, col in (
            ("all", "_all"),
            ("position", "position"),
            ("xpts_decile", "_decile"),
        ):
            frames.append(
                part.group_by(col)
                .agg(
                    pl.len().cast(pl.Int64).alias("n"),
                    pl.col("_p").mean().alias("predicted_mean"),
                    pl.col("_y").mean().alias("realised_mean"),
                )
                .select(
                    pl.lit(model_id).alias("model_id"),
                    pl.lit(role).alias("role"),
                    pl.lit(season).alias("target_season"),
                    pl.lit(measure).alias("measure"),
                    pl.lit(kind).alias("slice_kind"),
                    pl.col(col).cast(pl.Utf8).alias("slice_value"),
                    "n",
                    "predicted_mean",
                    "realised_mean",
                    (pl.col("realised_mean") - pl.col("predicted_mean")).alias("gap"),
                )
            )
    if not frames:
        return _empty(MODEL_HEALTH_CALIBRATION_COLUMNS)
    out = pl.concat(frames).sort(["measure", "slice_kind", "slice_value"])
    return require_dataframe(ModelHealthCalibrationSchema.validate(out))


def build_model_health(
    ledger: pl.DataFrame,
    *,
    season: str,
    production_model_id: str,
    challenger_model_ids: Sequence[str],
    config: ModelHealthConfig,
    from_gw: int | None = None,
    to_gw: int | None = None,
) -> ModelHealthBoard:
    """Build the gap, summary and calibration tables for one season window.

    Args:
        ledger: ``LedgerSchema`` rows (e.g. ``Store(data_dir).ledger()``).
        season: Target season.
        production_model_id: Ledger id of the production model.
        challenger_model_ids: Ledger ids of the challengers.
        config: Board settings (horizon, run kinds, deciles, alert rule).
        from_gw: Optional first target GW.
        to_gw: Optional last target GW.

    Returns:
        A ``ModelHealthBoard``; tables are empty when nothing is scored.
    """

    def scored(model_id: str) -> pl.DataFrame:
        return select_scored_rows(
            ledger,
            model_id=model_id,
            season=season,
            horizon=config.horizon,
            run_kinds=config.run_kinds,
            from_gw=from_gw,
            to_gw=to_gw,
        )

    prod_rows = scored(production_model_id)
    gap_frames: list[pl.DataFrame] = []
    cal_frames = [
        calibration(
            prod_rows,
            model_id=production_model_id,
            role="production",
            season=season,
            n_deciles=config.n_deciles,
            haul_points=config.haul_points,
        )
    ]
    challengers = tuple(c for c in challenger_model_ids if c != production_model_id)
    for challenger_id in challengers:
        rows = scored(challenger_id)
        gap_frames.append(
            paired_gaps(
                prod_rows,
                rows,
                production_model_id=production_model_id,
                challenger_model_id=challenger_id,
                k=config.alert.k,
            )
        )
        cal_frames.append(
            calibration(
                rows,
                model_id=challenger_id,
                role="challenger",
                season=season,
                n_deciles=config.n_deciles,
                haul_points=config.haul_points,
            )
        )
    gaps = pl.concat(gap_frames) if gap_frames else _empty(MODEL_HEALTH_GAP_COLUMNS)
    return ModelHealthBoard(
        season=season,
        production_model_id=production_model_id,
        challenger_model_ids=challengers,
        gaps=gaps,
        summary=summarise_gaps(gaps, k=config.alert.k, m=config.alert.m),
        calibration=pl.concat(cal_frames),
    )


def format_model_health_markdown(
    board: ModelHealthBoard, labels: Mapping[str, str] | None = None
) -> str:
    """Render the board as markdown (summary, per-GW gaps, calibration).

    Args:
        board: Tables from ``build_model_health``.
        labels: Optional ledger model id → display name (e.g. ModelSpec name).
    """
    name = _namer(labels)
    lines = [
        f"# Model health — {board.season}",
        "",
        f"Production {name(board.production_model_id)}. Gap = production MSE − "
        "challenger MSE on paired rows (positive = production worse).",
        "",
        "## Production vs challengers",
        "",
        "| challenger | GWs | rows | mean gap | SE | prod worse | streak | alert |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in board.summary.iter_rows(named=True):
        lines.append(
            f"| {name(row['challenger_model_id'])} | {row['first_gw']}–{row['last_gw']}"
            f" ({row['n_gws']}) | {row['n_rows']} | {row['mean_gap']:+.3f} | "
            f"{_fmt(row['se_gap'])} | {row['n_worse']}/{row['n_gws']} | "
            f"{row['streak']} | {'**ALERT**' if row['alert'] else 'ok'} |"
        )
    for missing in board.missing_challengers:
        lines.append(f"| {name(missing)} | — | 0 | — | — | — | — | no paired rows |")
    lines += ["", format_alert_lines(board, labels) or "No alerts.", ""]
    if not board.gaps.is_empty():
        lines += [
            "## Per-GW paired gap",
            "",
            "| challenger | GW | rows | prod RMSE | chal RMSE | gap | SE | cum z |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for row in board.gaps.iter_rows(named=True):
            lines.append(
                f"| {name(row['challenger_model_id'])} | {row['target_gw']} | "
                f"{row['n_rows']} | {math.sqrt(row['production_mse']):.3f} | "
                f"{math.sqrt(row['challenger_mse']):.3f} | {row['gap']:+.3f} | "
                f"{_fmt(row['gap_se'])} | {_fmt(row['cum_z'], '+.2f')} |"
            )
        lines.append("")
    position = board.calibration.filter(
        (pl.col("role") == "production") & (pl.col("slice_kind") != "xpts_decile")
    )
    if not position.is_empty():
        lines += [
            "## Production calibration by position",
            "",
            "| measure | slice | n | predicted | realised | gap |",
            "|---|---|---|---|---|---|",
        ]
        for row in position.iter_rows(named=True):
            lines.append(
                f"| {row['measure']} | {row['slice_value']} | {row['n']} | "
                f"{row['predicted_mean']:.3f} | {row['realised_mean']:.3f} | "
                f"{row['gap']:+.3f} |"
            )
        lines.append("")
    return "\n".join(lines)


def format_alert_lines(
    board: ModelHealthBoard, labels: Mapping[str, str] | None = None
) -> str:
    """One line per alerting challenger (empty string when none)."""
    name = _namer(labels)
    out: list[str] = []
    for row in board.alerts.iter_rows(named=True):
        out.append(
            f"ALERT: production {name(row['production_model_id'])} worse than "
            f"{name(row['challenger_model_id'])} beyond {row['k']:g} SE for "
            f"{row['streak']} consecutive GWs (since GW{row['streak_start_gw']}); "
            f"mean gap {row['mean_gap']:+.3f} MSE over {row['n_gws']} GWs, "
            f"worse in {row['n_worse']}."
        )
    return "\n".join(out)


def _namer(labels: Mapping[str, str] | None) -> Callable[[str], str]:
    names: Mapping[str, str] = {} if labels is None else labels

    def name(model_id: str) -> str:
        label = names.get(model_id)
        return f"`{model_id}`" if label is None else f"{label} (`{model_id}`)"

    return name


def _realised(haul_points: int) -> dict[str, pl.Expr]:
    minutes = pl.col("actual_minutes")
    return {
        "xpts": pl.col("actual_pts").cast(pl.Float64),
        "p_played": (minutes > 0).cast(pl.Float64),
        "p_60": (minutes >= 60).cast(pl.Float64),
        "p_goal": (pl.col("actual_goals") >= 1).cast(pl.Float64),
        "p_cs": (pl.col("actual_cs") >= 1).cast(pl.Float64),
        "p_haul": (pl.col("actual_pts") >= haul_points).cast(pl.Float64),
    }


def _mean_se(values: Sequence[float]) -> tuple[float, float | None]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, None
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var / n)


def _terminal_streak(flags: Sequence[bool]) -> int:
    streak = 0
    for flag in reversed(flags):
        if not flag:
            break
        streak += 1
    return streak


def _fmt(value: object, spec: str = ".3f") -> str:
    if value is None:
        return "—"
    return format(cast(float, value), spec)


def _empty(columns: Mapping[str, pl.DataType]) -> pl.DataFrame:
    return pl.DataFrame(schema=dict(columns))
