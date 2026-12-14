"""This-gameweek leaders prefixed to the production recommendation alert.

The T−6h and pre-deadline ntfy/SMTP body is still the newest plan
``report.md``. This module puts a short leaders block in front of it, from
the primary spec's newest predict run for that deadline:

* top players per position by summed ``xpts`` and by mean ``p_haul``
* top fixtures by absolute expected-goals gap (``|team_eg − opp_eg|``)
* top sides by clean-sheet probability (``p_cs``)

Double-gameweek rows are one player: ``xpts`` sums, ``p_haul`` is the mean
of the fixture probabilities (the same reduction as the This-week players
table). A later horizon week in the same run is ignored. A digest that
cannot be labelled does not fail the alert; the caller logs and sends the
plan report alone.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import polars as pl
from polars.exceptions import PolarsError

from fplt.analysis.this_week import latest_rows
from fplt.data.store import DataStore
from fplt.store.catalog import scan_succeeded_runs
from fplt.store.runs import run_dir
from fplt.types import GWKey

logger = logging.getLogger(__name__)

TOP_N = 5
_POSITIONS = ("GK", "DEF", "MID", "FWD")

_PREDICTION_COLUMNS = (
    "player_key",
    "fixture_id",
    "target_season",
    "target_gw",
    "xpts",
    "p_haul",
)
_SCORELINE_COLUMNS = (
    "fixture_id",
    "target_season",
    "target_gw",
    "team_key",
    "opponent_team_key",
    "is_home",
    "team_eg",
    "opp_eg",
    "p_cs",
)


class RecommendationDigestError(ValueError):
    """The this-gameweek leaders block cannot be built.

    Raised when the predict run, a player label, a team short name, or a
    home scoreline row is missing, or when ``p_haul`` is only partly filled
    for a player. The recommendation alert still sends without the block.
    """


def format_recommendation_digest(
    predictions: pl.DataFrame,
    players: pl.DataFrame,
    teams: pl.DataFrame,
    scoreline: pl.DataFrame | None,
    *,
    season: str,
    gw: int,
    spec_label: str,
    n: int = TOP_N,
) -> str:
    """Render this-gameweek player and fixture leaders as plain text.

    Args:
        predictions: Player–fixture rows for one predict run. Only
            ``target_season`` / ``target_gw`` matching ``season`` / ``gw``
            are ranked. Duplicate ``(player_key, fixture_id)`` rows keep the
            last.
        players: One row per ``player_key`` with ``web_name`` and ``position``.
        teams: One row per ``team_key`` with ``short_name``.
        scoreline: Team–fixture rows (``ComponentScorelineSchema`` columns),
            or ``None`` when the run wrote no scoreline component.
        season: Target season label.
        gw: Target gameweek. Later horizon weeks are left out.
        spec_label: Model spec name shown in the header.
        n: How many leaders to keep in each list. Must be positive.

    Returns:
        Plain text ending with a newline.

    Raises:
        RecommendationDigestError: A ranked player or fixture side has no
            label, ``position`` is not GK/DEF/MID/FWD, ``xpts`` is null,
            ``p_haul`` is only partly filled for a player, or a fixture has
            no single home scoreline row.
        ValueError: ``n`` is not positive.
    """
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    _require_columns(predictions, _PREDICTION_COLUMNS, "predictions")
    _require_unique(players, "player_key", "players")
    _require_columns(players, ("player_key", "web_name", "position"), "players")
    week = _this_gw(predictions, season=season, gw=gw)
    lines = [f"GW{gw} · {spec_label}", ""]
    lines.extend(_player_sections(week, players, season=season, gw=gw, n=n))
    lines.append("")
    lines.extend(_fixture_sections(scoreline, teams, season=season, gw=gw, n=n))
    return "\n".join(lines).rstrip() + "\n"


def build_recommendation_digest(
    data_dir: Path,
    key: GWKey,
    *,
    spec_label: str,
    n: int = TOP_N,
) -> str:
    """Load the newest predict run for ``spec_label`` at ``key`` and format it.

    Args:
        data_dir: Local data root (``runs/`` and ``staged/``).
        key: Deadline the alert is about.
        spec_label: YAML spec name (the primary official line).
        n: Leaders per list.

    Returns:
        Plain-text digest ending with a newline.

    Raises:
        RecommendationDigestError: No matching predict run, staged labels
            are missing, or :func:`format_recommendation_digest` rejects the
            frames.
    """
    run_id, deadline = _newest_predict(data_dir, key, spec_label)
    pred_path = run_dir(data_dir, run_id) / "predictions" / "player_fixture.parquet"
    if not pred_path.is_file():
        raise RecommendationDigestError(
            f"predict run {run_id} has no player_fixture parquet"
        )
    predictions = pl.read_parquet(pred_path)
    score_path = (
        run_dir(data_dir, run_id) / "predictions" / "components" / "scoreline.parquet"
    )
    scoreline = pl.read_parquet(score_path) if score_path.is_file() else None
    players = _staged_labels(
        data_dir,
        "players",
        "player_key",
        ("player_key", "web_name", "position"),
        season=key.season,
        as_of=deadline,
    )
    teams = _staged_labels(
        data_dir,
        "teams",
        "team_key",
        ("team_key", "short_name"),
        season=key.season,
        as_of=deadline,
    )
    return format_recommendation_digest(
        predictions,
        players,
        teams,
        scoreline,
        season=key.season,
        gw=key.gw,
        spec_label=spec_label,
        n=n,
    )


def attach_recommendation_digest(
    data_dir: Path,
    key: GWKey,
    message: str,
    *,
    spec_label: str,
    n: int = TOP_N,
) -> str:
    """Prefix ``message`` with this-gameweek leaders.

    A missing run, a labelling error, or a bad parquet is logged and
    ``message`` is returned unchanged in substance (still newline-terminated
    when non-empty). The plan alert must still go out.

    Args:
        data_dir: Local data root.
        key: Deadline the alert is about.
        message: Plan report (or the "no plan yet" line).
        spec_label: Primary official spec.
        n: Leaders per list.

    Returns:
        Alert body ending with a newline when it is non-empty.
    """
    try:
        digest = build_recommendation_digest(data_dir, key, spec_label=spec_label, n=n)
    except (RecommendationDigestError, OSError, PolarsError) as exc:
        logger.warning(
            "recommendation digest omitted for %s gw%s (%s): %s",
            key.season,
            key.gw,
            spec_label,
            exc,
        )
        text = message.strip()
        return f"{text}\n" if text else ""
    logger.info(
        "recommendation digest prefixed %s gw%s spec=%s",
        key.season,
        key.gw,
        spec_label,
    )
    block = digest.rstrip()
    text = message.strip()
    if not text:
        return block + "\n"
    return f"{block}\n\n{text}\n"


def _player_sections(
    week: pl.DataFrame,
    players: pl.DataFrame,
    *,
    season: str,
    gw: int,
    n: int,
) -> list[str]:
    if week.is_empty():
        return ["No player predictions for this gameweek."]
    if week["xpts"].null_count():
        raise RecommendationDigestError(f"null xpts for {season} gw{gw}")
    week = week.unique(subset=["player_key", "fixture_id"], keep="last")
    aggregated = week.group_by("player_key").agg(
        pl.col("xpts").sum().alias("xpts"),
        pl.col("p_haul").is_null().all().alias("_haul_missing"),
        pl.col("p_haul").is_null().any().alias("_haul_partial"),
        pl.col("p_haul").mean().alias("p_haul"),
    )
    partial = aggregated.filter(pl.col("_haul_partial") & ~pl.col("_haul_missing"))
    if not partial.is_empty():
        keys = [int(key) for key in partial["player_key"].to_list()]
        raise RecommendationDigestError(
            f"p_haul partly null for player_key {keys} in {season} gw{gw}"
        )
    labelled = aggregated.join(
        players.select("player_key", "web_name", "position"),
        on="player_key",
        how="left",
        validate="1:1",
    )
    missing = labelled.filter(
        pl.col("position").is_null() | pl.col("web_name").is_null()
    )
    if not missing.is_empty():
        keys = [int(key) for key in missing["player_key"].to_list()]
        raise RecommendationDigestError(
            f"no player label for player_key {keys} in {season}"
        )
    blank = labelled.filter(pl.col("web_name").str.len_chars() == 0)
    if not blank.is_empty():
        keys = [int(key) for key in blank["player_key"].to_list()]
        raise RecommendationDigestError(
            f"empty web_name for player_key {keys} in {season}"
        )
    unknown = labelled.filter(~pl.col("position").is_in(list(_POSITIONS)))
    if not unknown.is_empty():
        pairs = [
            f"{int(row['player_key'])}={row['position']}"
            for row in unknown.select("player_key", "position").iter_rows(named=True)
        ]
        raise RecommendationDigestError(
            f"position not in {list(_POSITIONS)} for {pairs} in {season}"
        )
    lines = ["xPts"]
    lines.extend(_position_lines(labelled, "xpts", n, _fmt_xpts))
    lines.append("")
    lines.append("P(haul)")
    if labelled["p_haul"].null_count() == labelled.height:
        lines.append("not on this predict run")
    else:
        ranked = labelled.filter(~pl.col("_haul_missing"))
        lines.extend(_position_lines(ranked, "p_haul", n, _fmt_prob))
    return lines


def _position_lines(
    labelled: pl.DataFrame,
    metric: str,
    n: int,
    fmt: Callable[[float], str],
) -> list[str]:
    lines: list[str] = []
    for position in _POSITIONS:
        part = (
            labelled.filter(pl.col("position") == position)
            .sort([metric, "player_key"], descending=[True, False])
            .head(n)
        )
        if part.is_empty():
            lines.append(f"{position}  —")
            continue
        bits = [
            f"{row['web_name']} {fmt(float(row[metric]))}"
            for row in part.iter_rows(named=True)
        ]
        lines.append(f"{position}  {', '.join(bits)}")
    return lines


def _fixture_sections(
    scoreline: pl.DataFrame | None,
    teams: pl.DataFrame,
    *,
    season: str,
    gw: int,
    n: int,
) -> list[str]:
    if scoreline is None:
        return ["Expected goals gap / clean sheet: no scoreline component"]
    _require_columns(scoreline, _SCORELINE_COLUMNS, "scoreline")
    _require_unique(teams, "team_key", "teams")
    _require_columns(teams, ("team_key", "short_name"), "teams")
    week = _this_gw(scoreline, season=season, gw=gw)
    if week.is_empty():
        return ["Expected goals gap / clean sheet: no fixtures this gameweek"]
    nulls = [
        name
        for name in ("team_eg", "opp_eg", "p_cs", "is_home")
        if week[name].null_count()
    ]
    if nulls:
        raise RecommendationDigestError(
            f"null {nulls} on scoreline for {season} gw{gw}"
        )
    names = _team_names(teams, week, season=season)
    home = _home_rows(week, season=season, gw=gw)
    lines = ["Expected goals gap"]
    ranked = home.with_columns(
        (pl.col("team_eg") - pl.col("opp_eg")).abs().alias("_gap")
    ).sort(["_gap", "fixture_id"], descending=[True, False])
    for index, row in enumerate(ranked.head(n).iter_rows(named=True), start=1):
        home_name = names[int(row["team_key"])]
        away_name = names[int(row["opponent_team_key"])]
        lines.append(
            f"{index}. {home_name} (H) {_fmt_xpts(float(row['team_eg']))}"
            f"–{_fmt_xpts(float(row['opp_eg']))} {away_name}"
            f"  Δ{_fmt_xpts(float(row['_gap']))}"
        )
    lines.append("")
    lines.append("Clean sheet")
    sides = week.sort(
        ["p_cs", "fixture_id", "team_key"], descending=[True, False, False]
    )
    for index, row in enumerate(sides.head(n).iter_rows(named=True), start=1):
        side = names[int(row["team_key"])]
        opp = names[int(row["opponent_team_key"])]
        venue = "H" if bool(row["is_home"]) else "A"
        lines.append(
            f"{index}. {side} vs {opp} ({venue}) {_fmt_prob(float(row['p_cs']))}"
        )
    return lines


def _home_rows(week: pl.DataFrame, *, season: str, gw: int) -> pl.DataFrame:
    home = week.filter(pl.col("is_home"))
    counts = home.group_by("fixture_id").agg(pl.len().alias("n_home"))
    fixtures = week.select("fixture_id").unique()
    joined = fixtures.join(counts, on="fixture_id", how="left", validate="1:1")
    bad = joined.filter(pl.col("n_home").is_null() | (pl.col("n_home") != 1))
    if not bad.is_empty():
        ids = [int(value) for value in bad["fixture_id"].to_list()]
        raise RecommendationDigestError(
            f"fixture_id {ids} in {season} gw{gw} needs exactly one home scoreline row"
        )
    return home


def _team_names(
    teams: pl.DataFrame, week: pl.DataFrame, *, season: str
) -> dict[int, str]:
    needed = {int(key) for key in week["team_key"].to_list()}
    needed.update(int(key) for key in week["opponent_team_key"].to_list())
    names: dict[int, str] = {}
    empty: list[int] = []
    for key, name in teams.select("team_key", "short_name").iter_rows():
        team_key = int(key)
        if name is None or str(name) == "":
            empty.append(team_key)
            continue
        names[team_key] = str(name)
    needed_empty = sorted(key for key in empty if key in needed)
    if needed_empty:
        raise RecommendationDigestError(
            f"empty short_name for team_key {needed_empty} in {season}"
        )
    missing = sorted(key for key in needed if key not in names)
    if missing:
        raise RecommendationDigestError(
            f"no short_name for team_key {missing} in {season}"
        )
    return names


def _this_gw(frame: pl.DataFrame, *, season: str, gw: int) -> pl.DataFrame:
    return frame.filter(
        (pl.col("target_season") == season) & (pl.col("target_gw") == gw)
    )


def _newest_predict(
    data_dir: Path, key: GWKey, spec_label: str
) -> tuple[str, datetime]:
    frame = scan_succeeded_runs(data_dir)
    if frame.is_empty():
        raise RecommendationDigestError(
            f"no succeeded runs under {data_dir}; cannot rank {spec_label} "
            f"{key.season} gw{key.gw}"
        )
    rows = frame.filter(
        (pl.col("run_type") == "predict")
        & (pl.col("spec_label") == spec_label)
        & (pl.col("as_of_season") == key.season)
        & (pl.col("as_of_gw") == key.gw)
    ).sort("run_id")
    if rows.is_empty():
        raise RecommendationDigestError(
            f"no predict run for {spec_label} {key.season} gw{key.gw}"
        )
    run_id = str(rows["run_id"][-1])
    deadline = rows["deadline_utc"][-1]
    if not isinstance(deadline, datetime):
        raise RecommendationDigestError(
            f"predict run {run_id} deadline_utc is {type(deadline).__name__}"
        )
    return run_id, deadline


def _staged_labels(
    data_dir: Path,
    table: str,
    key: str,
    columns: tuple[str, ...],
    *,
    season: str,
    as_of: datetime,
) -> pl.DataFrame:
    path = DataStore(data_dir).path(table)
    if not path.is_file():
        raise RecommendationDigestError(f"staged {table} missing at {path}")
    frame = pl.read_parquet(path)
    needed = set(columns) | {"season", "available_at"}
    missing = sorted(needed - set(frame.columns))
    if missing:
        raise RecommendationDigestError(f"staged {table} is missing {missing}")
    latest = latest_rows(frame, key, season=season, as_of=as_of)
    if latest.is_empty():
        raise RecommendationDigestError(
            f"no {table} rows for {season} at or before the deadline"
        )
    return latest.select(list(columns))


def _require_columns(frame: pl.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [name for name in columns if name not in frame.columns]
    if missing:
        raise RecommendationDigestError(f"{what} is missing {missing}")


def _require_unique(frame: pl.DataFrame, key: str, what: str) -> None:
    if key not in frame.columns:
        return
    if frame.height != frame[key].n_unique():
        raise RecommendationDigestError(f"{what} has duplicate {key}")


def _fmt_xpts(value: float) -> str:
    return f"{value:.1f}"


def _fmt_prob(value: float) -> str:
    return f"{value:.0%}"
