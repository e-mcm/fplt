"""Weekly divergence of our next-GW xpts from FPL's own ``ep_next``.

FPL's ``bootstrap-static`` ``elements[].ep_next`` is FPL's expected points
for the next gameweek, one number per player. It is staged on
``player_status``. A large gap between our player–GW xpts and ``ep_next`` is
cheap to spot and is how the #612 penalty double count was found (by eye).
This report lists the top-N absolute gaps with a component breakdown, plus
per-position sum ratios, so such bugs surface every week.

PIT: ``ep_next`` is read through the curated build the official predict run
used (``PITView.from_build`` at that run's deadline), i.e. the capture the
model saw. Before a GW's deadline the API's "next" event is that GW. When
the build is not local, the staged store is cut at the run's start time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path

import polars as pl
from polars.dataframe.group_by import GroupBy

from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.schemas.ep_next_divergence import (
    EP_NEXT_DIVERGENCE_COLUMNS,
    EpNextDivergenceSchema,
    EpNextDivergenceSummarySchema,
)
from fplt.schemas.manifests import OfficialPointer, RunManifest
from fplt.store.api import Store
from fplt.store.official import pointer_path
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

logger = logging.getLogger(__name__)

DEFAULT_TOP_N = 25
ALL_POSITIONS = "ALL"
_POSITIONS = ("GK", "DEF", "MID", "FWD")

__all__ = [
    "ALL_POSITIONS",
    "DEFAULT_TOP_N",
    "DivergenceInputs",
    "EpNextDivergence",
    "ep_next_at",
    "ep_next_divergence",
    "format_ep_next_divergence",
    "load_official_inputs",
    "run_ep_next_divergence",
]


@dataclass(frozen=True)
class EpNextDivergence:
    """Top-N player rows and the per-position aggregate for one deadline."""

    rows: pl.DataFrame
    summary: pl.DataFrame


@dataclass(frozen=True)
class DivergenceInputs:
    """One official predict run plus the ``ep_next`` visible to it."""

    model_id: str
    predictions: pl.DataFrame
    ep_next: pl.DataFrame
    components: pl.DataFrame | None


def ep_next_at(view: PITView) -> pl.DataFrame:
    """Return the latest visible FPL ``ep_next`` per player of ``view``'s season.

    Returns:
        ``player_key``, ``web_name``, ``position``, ``ep_next`` (FPL API
        snapshots only; vaastav seasons have no per-deadline ``ep_next``).
    """
    season = view.as_of.season
    status = (
        view.latest("player_status", ["season", "player_key"])
        .filter((pl.col("season") == season) & (pl.col("source") == "fpl_api"))
        .filter(pl.col("ep_next").is_not_null())
        .select("player_key", pl.col("ep_next").cast(pl.Float64))
    )
    players = (
        view.latest("players", ["season", "player_key"])
        .filter(pl.col("season") == season)
        .select("player_key", "web_name", "position")
    )
    return status.join(players, on="player_key", how="left", validate="1:1").collect()


def ep_next_divergence(
    predictions: pl.DataFrame,
    ep_next: pl.DataFrame,
    *,
    model_id: str,
    key: GWKey,
    components: pl.DataFrame | None = None,
    top_n: int = DEFAULT_TOP_N,
) -> EpNextDivergence:
    """Compare our player–GW xpts for ``key`` with FPL ``ep_next``.

    Our xpts are summed over the player's ``key`` fixtures (a double GW gives
    two rows). Every player with an ``ep_next`` is kept; one we predict no
    fixture for scores 0 with ``n_fixtures = 0``.

    Args:
        predictions: ``PredictionSchema`` rows (other targets are ignored).
        ep_next: Output of ``ep_next_at``.
        model_id: Written onto every row.
        key: Target gameweek (the predictions' ``as_of``).
        components: Optional ``player_key``, ``fixture_id``, ``xmins``,
            ``exp_goals``, ``exp_assists`` for ``key``'s fixtures.
        top_n: Rows to keep, by descending ``|xpts - ep_next|``.

    Returns:
        ``EpNextDivergenceSchema`` rows and ``EpNextDivergenceSummarySchema``.
    """
    target = predictions.filter(
        (pl.col("target_season") == key.season) & (pl.col("target_gw") == key.gw)
    )
    ours = target.group_by("player_key").agg(
        pl.col("xpts").sum(),
        pl.col("fixture_id").n_unique().cast(pl.Int64).alias("n_fixtures"),
        # Null (not 0) when the model publishes no clean-sheet probability.
        pl.when(pl.col("p_cs").is_not_null().any())
        .then(pl.col("p_cs").sum())
        .alias("exp_cs"),
    )
    if components is not None:
        parts = components.group_by("player_key").agg(
            pl.col("xmins", "exp_goals", "exp_assists").sum()
        )
        ours = ours.join(parts, on="player_key", how="left", validate="1:1")
    joined = (
        ep_next.join(ours, on="player_key", how="left", validate="1:1")
        .with_columns(
            pl.col("xpts").fill_null(0.0),
            pl.col("n_fixtures").fill_null(0),
        )
        .with_columns((pl.col("xpts") - pl.col("ep_next")).alias("diff"))
        .with_columns(pl.col("diff").abs().alias("abs_diff"))
    )
    meta = [
        pl.lit(model_id).alias("model_id"),
        pl.lit(key.season).alias("season"),
        pl.lit(key.gw).alias("gw"),
    ]
    rows = (
        joined.sort(["abs_diff", "player_key"], descending=[True, False])
        .head(top_n)
        .with_row_index("rank", offset=1)
        .with_columns(meta)
    )
    rows = pl.concat(
        [pl.DataFrame(schema=EP_NEXT_DIVERGENCE_COLUMNS), rows],
        how="diagonal_relaxed",
    ).select(list(EP_NEXT_DIVERGENCE_COLUMNS))
    by_position = joined.filter(pl.col("position").is_in(_POSITIONS))
    summary = pl.concat(
        [
            _sums(by_position.group_by("position")),
            _sums(
                joined.with_columns(pl.lit(ALL_POSITIONS).alias("position")).group_by(
                    "position"
                )
            ),
        ]
    ).with_columns(meta)
    return EpNextDivergence(
        rows=require_dataframe(EpNextDivergenceSchema.validate(rows)),
        summary=require_dataframe(
            EpNextDivergenceSummarySchema.validate(summary.sort("position"))
        ),
    )


def _sums(grouped: GroupBy) -> pl.DataFrame:
    """Per-group sums, ours ÷ FPL ratio (null unless FPL's sum is positive)."""
    return grouped.agg(
        pl.len().cast(pl.Int64).alias("n_players"),
        pl.col("xpts").sum().alias("xpts_sum"),
        pl.col("ep_next").sum().alias("ep_next_sum"),
        pl.col("abs_diff").mean().fill_null(0.0).alias("mean_abs_diff"),
    ).with_columns(
        pl.when(pl.col("ep_next_sum") > 0)
        .then(pl.col("xpts_sum") / pl.col("ep_next_sum"))
        .alias("ratio")
    )


def load_official_inputs(
    data_dir: Path, key: GWKey, *, line: str, checkpoint: str
) -> DivergenceInputs:
    """Load one official line's predict run and the ``ep_next`` it saw.

    Raises:
        FileNotFoundError: No pointer for ``line`` / ``checkpoint``, or the
            predict run is missing or incomplete.
        ValueError: The pointer file is not an ``OfficialPointer``.
    """
    path = pointer_path(
        data_dir, season=key.season, gw=key.gw, line=line, checkpoint=checkpoint
    )
    if not path.is_file():
        raise FileNotFoundError(f"no official pointer {path}")
    try:
        pointer = OfficialPointer.model_validate_json(path.read_text("utf-8"))
    except ValueError as exc:
        raise ValueError(f"{path} is not an official line pointer") from exc
    run_id = pointer.predict_run_id
    store = Store(data_dir)
    manifest = store.manifest(run_id)
    if manifest is None:
        raise FileNotFoundError(f"predict run {run_id} missing or incomplete")
    try:
        minutes = store.load("minutes", run=run_id).select(
            "target_gw", "fixture_id", "player_key", "xmins"
        )
        involvement = store.load("involvement", run=run_id).select(
            "target_gw", "fixture_id", "player_key", "exp_goals", "exp_assists"
        )
        components: pl.DataFrame | None = (
            minutes.join(
                involvement,
                on=["target_gw", "fixture_id", "player_key"],
                validate="1:1",
            )
            .filter(pl.col("target_gw") == key.gw)
            .collect()
        )
    except FileNotFoundError:
        components = None
    return DivergenceInputs(
        model_id=manifest.model_id,
        predictions=store.load("player_fixture", run=run_id).collect(),
        ep_next=ep_next_at(_run_view(data_dir, manifest, key)),
        components=components,
    )


def _run_view(data_dir: Path, manifest: RunManifest, key: GWKey) -> PITView:
    """The PIT view the run predicted from (its build, else store at start)."""
    deadline = next(
        (a.deadline_utc for a in manifest.as_of if (a.season, a.gw) == key),
        manifest.as_of[0].deadline_utc,
    )
    if manifest.build_id is not None:
        try:
            return PITView.from_build(
                data_dir, manifest.build_id, deadline=deadline, as_of=key
            )
        except FileNotFoundError:
            logger.warning("build %s not local; using staged store", manifest.build_id)
    view = PITData(DataStore(data_dir)).view(key)
    return replace(view, cutoff=min(deadline, manifest.started_at))


def run_ep_next_divergence(
    data_dir: Path,
    key: GWKey,
    *,
    line: str,
    checkpoint: str,
    top_n: int = DEFAULT_TOP_N,
) -> EpNextDivergence:
    """Build the divergence report for one official line and checkpoint."""
    inputs = load_official_inputs(data_dir, key, line=line, checkpoint=checkpoint)
    return ep_next_divergence(
        inputs.predictions,
        inputs.ep_next,
        model_id=inputs.model_id,
        key=key,
        components=inputs.components,
        top_n=top_n,
    )


def format_ep_next_divergence(report: EpNextDivergence) -> str:
    """Render the summary and top-N rows as markdown tables."""
    lines = [
        "| Position | Players | Ours | FPL ep_next | Ours/FPL | Mean abs diff |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.summary.iter_rows(named=True):
        ratio = "-" if row["ratio"] is None else f"{row['ratio']:.3f}"
        lines.append(
            f"| {row['position']} | {row['n_players']} | {row['xpts_sum']:.1f} "
            f"| {row['ep_next_sum']:.1f} | {ratio} | {row['mean_abs_diff']:.2f} |"
        )
    lines += [
        "",
        "| # | Player | Pos | Fx | Ours | ep_next | Diff | xMins | xG | xA | xCS |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in report.rows.iter_rows(named=True):
        name = row["web_name"] or str(row["player_key"])
        extra = [
            "-" if row[c] is None else f"{row[c]:.2f}"
            for c in ("xmins", "exp_goals", "exp_assists", "exp_cs")
        ]
        lines.append(
            f"| {row['rank']} | {name} | {row['position'] or '-'} "
            f"| {row['n_fixtures']} | {row['xpts']:.2f} | {row['ep_next']:.2f} "
            f"| {row['diff']:+.2f} | " + " | ".join(extra) + " |"
        )
    return "\n".join(lines)
