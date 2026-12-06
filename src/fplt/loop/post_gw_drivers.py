"""Post-GW analysis drivers: ``AnalysisContext -> DataFrame`` adapters (#495).

``fplt.automation.post_gw`` resolves these lazily. Both read only the local
``$FPLT_DATA_DIR`` mirror (store tables via ``PITData`` / ``DataStore``, stored
official run tables) and are capped so an ops-tick stays fast:

* the signal screen uses at most ``MAX_SCREEN_ROWS`` of the most recent
  residual rows (toolkit §1.2);
* the oracle attribution uses at most ``MAX_ORACLE_GWS`` most recent
  gameweeks with stored components and ``ORACLE_N_SIMS`` draws per fixture
  and arm (toolkit §1.1). The re-simulation cost is linear in
  fixtures × arms × draws, so this is the knob that bounds runtime.
"""

# pyright: reportPrivateUsage=false

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import polars as pl

from fplt.backtest.error_attribution import price_band
from fplt.backtest.oracle_driver import SUPPORTED_COMPONENTS, oracle_attribution
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.loop.signal_inputs import screen_pit_signals
from fplt.schemas.error_attribution import (
    ERROR_ATTRIBUTION_COLUMNS,
    ErrorAttributionSchema,
)
from fplt.schemas.signal_screen import SIGNAL_SCREEN_COLUMNS, SignalScreenSchema
from fplt.store.official import official_checkpoint_dir, pointer_path
from fplt.store.runs import run_dir
from fplt.utils.frames import require_dataframe

if TYPE_CHECKING:  # pragma: no cover - typing only
    from fplt.automation.post_gw import AnalysisContext

logger = logging.getLogger(__name__)

MAX_SCREEN_ROWS = 40_000
MAX_ORACLE_GWS = 8
ORACLE_N_SIMS = 400
ORACLE_BOOTSTRAP_REPS = 200
_CP = "T-90m"
_COMPONENT_TABLES = ("minutes", "scoreline", "involvement")
# Optional full-fidelity outputs (#523); older runs lack them (reconstruction).
_FULL_TABLES = ("scoreline_pmf", "minutes_pmf", "other")
_PANEL_SCHEMA: dict[str, pl.DataType] = {
    "season": pl.Utf8(),
    "gw": pl.Int64(),
    "player_key": pl.Int64(),
    "fixture_id": pl.Int64(),
    "position": pl.Utf8(),
    "mu_hat": pl.Float64(),
    "residual": pl.Float64(),
    "component": pl.Utf8(),
}
_SCORE_KEY = ["model_id", "season", "gw", "player_key", "fixture_id"]

__all__ = [
    "MAX_ORACLE_GWS",
    "MAX_SCREEN_ROWS",
    "ORACLE_N_SIMS",
    "error_attribution_driver",
    "oracle_inputs",
    "residual_panel",
    "signal_screen_driver",
]


def residual_panel(ctx: AnalysisContext) -> pl.DataFrame:
    """Build the points residual panel from season-to-date ``forecast_scores``.

    Combines earlier post_gw runs' scores with ``ctx.forecast_scores`` (this
    GW), keeps the primary model's rows up to ``ctx.key.gw``, and sets
    ``residual = y - mu_hat``. Only rows that have a ``forecast_scores``
    entry (i.e. a realised outcome) appear. At most ``MAX_SCREEN_ROWS`` of the
    latest rows are kept.

    Args:
        ctx: Post-GW analysis context.

    Returns:
        Frame with ``season``, ``gw``, ``player_key``, ``fixture_id``,
        ``position``, ``mu_hat``, ``residual`` and ``component`` (empty when
        no scores exist).
    """
    from fplt.automation.post_gw import _prior_forecast_scores  # noqa: PLC0415

    frames = [_prior_forecast_scores(ctx.data_dir, ctx.key, model_id=ctx.model_id)]
    if ctx.forecast_scores is not None and not ctx.forecast_scores.is_empty():
        frames.append(ctx.forecast_scores)
    present = [f for f in frames if not f.is_empty()]
    if not present:
        return pl.DataFrame(schema=_PANEL_SCHEMA)
    scores = pl.concat(present, how="diagonal_relaxed")
    scores = scores.filter(
        (pl.col("model_id") == ctx.model_id)
        & (pl.col("season") == ctx.key.season)
        & (pl.col("gw") <= ctx.key.gw)
    ).unique(subset=_SCORE_KEY, keep="last", maintain_order=True)
    return (
        scores.sort("gw", "fixture_id", "player_key")
        .tail(MAX_SCREEN_ROWS)
        .select(
            "season",
            "gw",
            "player_key",
            "fixture_id",
            "position",
            pl.col("mu_hat").cast(pl.Float64),
            (pl.col("y").cast(pl.Float64) - pl.col("mu_hat")).alias("residual"),
            pl.lit("points").alias("component"),
        )
    )


def signal_screen_driver(ctx: AnalysisContext) -> pl.DataFrame:
    """Screen season-to-date points residuals against PIT-safe covariates.

    Args:
        ctx: Post-GW analysis context (``data_dir``, ``key``, ``model_id``).

    Returns:
        ``SignalScreenSchema`` table; empty when no residual rows exist.
    """
    panel = residual_panel(ctx)
    if panel.is_empty():
        logger.info("post_gw signal_screen: no forecast_scores rows to screen")
        return require_dataframe(
            SignalScreenSchema.validate(pl.DataFrame(schema=SIGNAL_SCREEN_COLUMNS))
        )
    out = screen_pit_signals(panel, PITData(DataStore(ctx.data_dir)))
    return require_dataframe(SignalScreenSchema.validate(out))


def _component_frames(ctx: AnalysisContext) -> dict[str, pl.DataFrame]:
    """Concatenate stored official component tables over the last GWs.

    Reads each GW's T−90m ``line=<ctx.line>`` pointer up to ``ctx.key.gw``;
    GWs without a pointer, run or table are skipped. Keeps ``horizon == 1``
    so each fixture appears once per table.
    """
    root = official_checkpoint_dir(
        ctx.data_dir, season=ctx.key.season, gw=ctx.key.gw, checkpoint=_CP
    ).parents[1]
    gws = sorted(
        int(p.name.split("=", 1)[1])
        for p in root.glob("gw=*")
        if p.name.split("=", 1)[1].isdigit()
        and int(p.name.split("=", 1)[1]) <= ctx.key.gw
    )
    parts: dict[str, list[pl.DataFrame]] = {
        n: [] for n in (*_COMPONENT_TABLES, *_FULL_TABLES)
    }
    used = 0
    for gw in reversed(gws):
        if used >= MAX_ORACLE_GWS:
            break
        path = pointer_path(
            ctx.data_dir,
            season=ctx.key.season,
            gw=gw,
            line=ctx.line,
            checkpoint=_CP,
        )
        try:
            rid = str(json.loads(path.read_text(encoding="utf-8"))["predict_run_id"])
        except (OSError, KeyError, TypeError, ValueError):
            continue
        base = run_dir(ctx.data_dir, rid) / "predictions" / "components"
        tables = {n: base / f"{n}.parquet" for n in _COMPONENT_TABLES}
        if not all(p.is_file() for p in tables.values()):
            continue
        for name, file in tables.items():
            frame = pl.read_parquet(file).filter(pl.col("horizon") == 1)
            parts[name].append(frame)
        for name in _FULL_TABLES:
            if (base / f"{name}.parquet").is_file():
                parts[name].append(
                    pl.read_parquet(base / f"{name}.parquet").filter(
                        pl.col("horizon") == 1
                    )
                )
        used += 1
    return {
        name: pl.concat(frames, how="diagonal_relaxed") if frames else pl.DataFrame()
        for name, frames in parts.items()
    }


def oracle_inputs(ctx: AnalysisContext) -> dict[str, pl.DataFrame] | None:
    """Collect stored components, realised outcomes and results for the oracle.

    Args:
        ctx: Post-GW analysis context.

    Returns:
        Keyword arguments for ``oracle_attribution`` (``minutes``,
        ``scoreline``, ``involvement``, ``outcomes``, ``results``), or
        ``None`` when stored components or realised data are missing.
    """
    from fplt.automation.post_gw import _optional_table, _player_meta  # noqa: PLC0415

    frames = _component_frames(ctx)
    if any(frames[name].is_empty() for name in _COMPONENT_TABLES):
        return None
    for name in _FULL_TABLES:
        if frames[name].is_empty():
            del frames[name]
    store = DataStore(ctx.data_dir)
    season, gw = ctx.key.season, ctx.key.gw
    raw = _optional_table(store, "player_fixture_outcomes")
    results = _optional_table(store, "fixture_outcomes")
    if raw.is_empty() or results.is_empty():
        return None
    meta = _player_meta(store, season).with_columns(
        pl.col("price")
        .map_elements(lambda p: price_band(int(p)), return_dtype=pl.Utf8)
        .alias("price_band")
    )
    outcomes = raw.filter((pl.col("season") == season) & (pl.col("gw") <= gw)).join(
        meta.select("player_key", "position", "price_band"),
        on="player_key",
        validate="m:1",
    )
    return {
        **frames,
        "outcomes": outcomes,
        "results": results.filter((pl.col("season") == season) & (pl.col("gw") <= gw)),
    }


def error_attribution_driver(ctx: AnalysisContext) -> pl.DataFrame:
    """Attribute season-to-date points-PMF error to each oracle component.

    Args:
        ctx: Post-GW analysis context.

    Returns:
        ``ErrorAttributionSchema`` table; empty when stored official
        component tables or outcomes are unavailable.
    """
    inputs = oracle_inputs(ctx)
    if inputs is None:
        logger.info("post_gw error_attribution: no stored components to attribute")
        out = pl.DataFrame(schema=dict(ERROR_ATTRIBUTION_COLUMNS))
    else:
        out = oracle_attribution(
            model_id=ctx.model_id,
            components=SUPPORTED_COMPONENTS,
            n_sims=ORACLE_N_SIMS,
            bootstrap_reps=ORACLE_BOOTSTRAP_REPS,
            minutes=inputs["minutes"],
            scoreline=inputs["scoreline"],
            involvement=inputs["involvement"],
            outcomes=inputs["outcomes"],
            results=inputs["results"],
            scoreline_pmf=inputs.get("scoreline_pmf"),
            minutes_pmf=inputs.get("minutes_pmf"),
            other=inputs.get("other"),
        )
    return require_dataframe(ErrorAttributionSchema.validate(out))
