"""Library helpers for ``fplt players`` (#783).

Loads a predict run through ``Store``, shapes the labelled players table via
``fplt.analysis.this_week``, and formats md / csv / json. No Streamlit.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import polars as pl

from fplt.analysis.overview import official_pointers_frame
from fplt.analysis.this_week import (
    OfficialSelection,
    default_official_selection,
    player_drilldown,
    players_table,
    players_table_single_gw,
    squad_keys_from_plan,
)
from fplt.schemas.manifests import AppliedRecord, OfficialPointer, RunManifest
from fplt.store.api import Store
from fplt.store.builds import CuratedBuildSource
from fplt.store.official import official_checkpoint_dir
from fplt.store.pull_official import resolved_pointer_path

logger = logging.getLogger(__name__)

PlayersFormat = Literal["md", "csv", "json"]
_POSITIONS = frozenset({"GK", "DEF", "MID", "FWD"})
_OFFICIAL_RE = re.compile(
    r"^season=(?P<season>[^/]+)/gw=(?P<gw>\d+)/"
    r"checkpoint=(?P<checkpoint>[^/]+)/line=(?P<line>[^/]+)\.json$"
)


@dataclass(frozen=True)
class PlayersExport:
    """Shaped players / drill-down frame plus the resolved selection context."""

    frame: pl.DataFrame
    selection: OfficialSelection | None
    run_id: str
    season: str
    gw: int
    horizon: int
    mode: Literal["table", "single_gw", "drilldown"]


def scan_official_pointers(data_dir: Path) -> pl.DataFrame:
    """Return local official pointers as an overview frame."""
    root = data_dir / "official"
    if not root.is_dir():
        return official_pointers_frame([])
    rows: list[tuple[str, int, str, str, OfficialPointer]] = []
    for path in sorted(root.rglob("line=*.json")):
        rel = path.relative_to(root).as_posix()
        match = _OFFICIAL_RE.match(rel)
        if match is None:
            continue
        pointer = _read_pointer(path) or _read_pointer(resolved_pointer_path(path))
        if pointer is None:
            continue
        rows.append(
            (
                match.group("season"),
                int(match.group("gw")),
                match.group("checkpoint"),
                match.group("line"),
                pointer,
            )
        )
    return official_pointers_frame(rows)


def default_predict_selection(data_dir: Path) -> OfficialSelection:
    """Pick the primary-line predict run from the newest local official pointer.

    Raises:
        FileNotFoundError: No local ``official/`` pointers.
        ValueError: Pointers exist but none can be selected.
    """
    pointers = scan_official_pointers(data_dir)
    if pointers.is_empty():
        raise FileNotFoundError(
            f"no official pointers under {data_dir / 'official'}; "
            "pass --run or run `fplt data pull --official`"
        )
    latest_gw = int(pointers["gw"].max())  # type: ignore[arg-type]
    seasons = pointers.filter(pl.col("gw") == latest_gw)["season"].to_list()
    season_guess = str(seasons[0]) if seasons else str(pointers["season"][0])
    applied = _applied_line(
        data_dir, season=season_guess, gw=latest_gw, pointers=pointers
    )
    selection = default_official_selection(pointers, applied_line=applied)
    if selection is None:
        raise ValueError("could not pick an official pointer for default --run")
    return selection


def run_players(
    data_dir: Path,
    *,
    run_id: str | None = None,
    gw: int | None = None,
    horizon: int = 1,
    position: str | None = None,
    top: int | None = None,
    my_squad: bool = False,
    player_key: int | None = None,
) -> PlayersExport:
    """Build the labelled players table or one-player drill-down for a run.

    Args:
        data_dir: Local ``$FPLT_DATA_DIR`` mirror.
        run_id: Predict run id; default from ``default_predict_selection``.
        gw: Target / as-of gameweek (default: selection or manifest as_of).
        horizon: Horizon for ``players_table`` (1 → single-GW with ``opp``).
        position: Optional ``GK|DEF|MID|FWD`` filter.
        top: Keep the first N rows after sort (highest xPts).
        my_squad: Restrict to step-0 planned squad when a plan run is known.
        player_key: When set, return fixture drill-down for that player.

    Returns:
        ``PlayersExport`` with the shaped frame.

    Raises:
        FileNotFoundError: Run or curated inputs missing.
        ValueError: Bad ``position`` / ``horizon``.
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if position is not None and position not in _POSITIONS:
        raise ValueError(
            f"position must be one of {sorted(_POSITIONS)}, got {position}"
        )

    selection: OfficialSelection | None = None
    resolved_run = run_id
    if resolved_run is None:
        selection = default_predict_selection(data_dir)
        resolved_run = selection.predict_run_id
    store = Store(data_dir)
    manifest = store.manifest(resolved_run)
    if manifest is None:
        raise FileNotFoundError(f"predict run {resolved_run} missing or incomplete")

    season, as_of_gw, as_of = _as_of_context(manifest, selection=selection, gw=gw)
    predictions = store.load("player_fixture", run=resolved_run).collect()
    curated = _curated_tables(data_dir, manifest.build_id)
    squad_keys: list[int] = []
    if my_squad or selection is not None:
        plan_run = selection.plan_run_id if selection is not None else None
        if my_squad and plan_run is None:
            plan_run = _plan_run_for_predict(data_dir, resolved_run)
        if plan_run is not None:
            try:
                plan = store.load("plan", run=plan_run).collect()
            except FileNotFoundError:
                plan = pl.DataFrame()
            squad_keys = squad_keys_from_plan(plan)

    positions = [position] if position else None
    if player_key is not None:
        drill = player_drilldown(
            player_key,
            predictions,
            players=curated["players"],
            fixtures=curated["fixtures"],
            teams=curated["teams"],
            season=season,
            as_of_gw=as_of_gw,
        )
        frame = drill.fixtures
        mode: Literal["table", "single_gw", "drilldown"] = "drilldown"
    elif horizon == 1:
        frame = players_table_single_gw(
            predictions,
            players=curated["players"],
            teams=curated["teams"],
            status=curated["player_status"],
            fixtures=curated["fixtures"],
            as_of_gw=as_of_gw,
            squad_keys=squad_keys,
            positions=positions,
            my_squad_only=my_squad,
            season=season,
            as_of=as_of,
        )
        mode = "single_gw"
    else:
        frame = players_table(
            predictions,
            players=curated["players"],
            teams=curated["teams"],
            status=curated["player_status"],
            as_of_gw=as_of_gw,
            horizon=horizon,
            squad_keys=squad_keys,
            positions=positions,
            my_squad_only=my_squad,
            season=season,
            as_of=as_of,
        )
        mode = "table"

    if top is not None:
        if top < 1:
            raise ValueError(f"top must be >= 1, got {top}")
        frame = frame.head(top)
    return PlayersExport(
        frame=frame,
        selection=selection,
        run_id=resolved_run,
        season=season,
        gw=as_of_gw,
        horizon=horizon,
        mode=mode,
    )


def format_players_frame(frame: pl.DataFrame, fmt: PlayersFormat) -> str:
    """Render a players / drill-down frame as md, csv, or json."""
    if fmt == "csv":
        return frame.write_csv()
    if fmt == "json":
        return json.dumps(frame.to_dicts(), default=str, indent=2)
    if frame.is_empty():
        return "_No rows._\n"
    cols = frame.columns
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    lines = [header, sep]
    for row in frame.iter_rows(named=True):
        cells: list[str] = []
        for c in cols:
            val = row[c]
            if val is None:
                cells.append("")
            elif isinstance(val, float):
                cells.append(f"{val:.3g}")
            elif isinstance(val, bool):
                cells.append("true" if val else "false")
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _read_pointer(path: Path) -> OfficialPointer | None:
    if not path.is_file():
        return None
    try:
        return OfficialPointer.model_validate_json(path.read_text(encoding="utf-8"))
    except ValueError:
        return None


def _as_of_context(
    manifest: RunManifest,
    *,
    selection: OfficialSelection | None,
    gw: int | None,
) -> tuple[str, int, datetime | None]:
    if selection is not None:
        season = selection.season
        as_of_gw = gw if gw is not None else selection.gw
    elif manifest.as_of:
        season = manifest.as_of[0].season
        as_of_gw = gw if gw is not None else int(manifest.as_of[0].gw)
    else:
        raise ValueError(f"run {manifest.run_id} has no as_of deadline")
    deadline: datetime | None = None
    for item in manifest.as_of:
        if item.season == season and int(item.gw) == as_of_gw:
            deadline = item.deadline_utc
            break
    if deadline is None and manifest.as_of:
        deadline = manifest.as_of[0].deadline_utc
    return season, as_of_gw, deadline


def _curated_tables(data_dir: Path, build_id: str | None) -> dict[str, pl.DataFrame]:
    names = ("players", "teams", "fixtures", "player_status")
    if not build_id:
        return {name: pl.DataFrame() for name in names}
    try:
        source = CuratedBuildSource.load(data_dir, build_id)
    except FileNotFoundError:
        logger.warning("build %s not local; players labels empty", build_id)
        return {name: pl.DataFrame() for name in names}
    out: dict[str, pl.DataFrame] = {}
    for name in names:
        try:
            out[name] = source.table(name).collect()
        except FileNotFoundError:
            out[name] = pl.DataFrame()
    return out


def _applied_line(
    data_dir: Path, *, season: str, gw: int, pointers: pl.DataFrame
) -> str | None:
    at_gw = pointers.filter((pl.col("season") == season) & (pl.col("gw") == gw))
    if at_gw.is_empty():
        return None
    checkpoints = sorted({str(c) for c in at_gw["checkpoint"].to_list()})
    preferred = "T-90m" if "T-90m" in checkpoints else checkpoints[0]
    path = (
        official_checkpoint_dir(data_dir, season=season, gw=gw, checkpoint=preferred)
        / "applied.json"
    )
    if not path.is_file():
        return None
    try:
        return AppliedRecord.model_validate_json(path.read_text(encoding="utf-8")).line
    except (OSError, ValueError):
        return None


def _plan_run_for_predict(data_dir: Path, predict_run_id: str) -> str | None:
    pointers = scan_official_pointers(data_dir)
    if pointers.is_empty():
        return None
    hit = pointers.filter(pl.col("predict_run_id") == predict_run_id)
    if hit.is_empty():
        return None
    return str(hit.sort("gw", descending=True)["plan_run_id"][0])


__all__ = [
    "PlayersExport",
    "PlayersFormat",
    "default_predict_selection",
    "format_players_frame",
    "run_players",
    "scan_official_pointers",
]
