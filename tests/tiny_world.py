"""Tiny-world scenario builder for end-to-end tests (fail-loud plan, D1).

One synthetic 2024-25 season of five gameweeks on the six e2e clubs, with the
awkward calendar cases that keep breaking workflows:

- GW1: normal, finished and ``data_checked``.
- GW2: finished but **not** ``data_checked`` at the GW3 tick (results hidden).
- GW3: fixture ``302`` (team ids 4 v 6) is postponed in the pre-GW3 capture
  and moved to GW5, so teams 4 and 6 blank in GW3.
- GW4: **blank**. No event in any bootstrap, so no staged ``gameweeks`` row
  and no fixtures (design §4.4).
- GW5: **double** for teams 4 and 6 (their own GW5 fixture plus ``302``).

One player (``TRANSFER_PLAYER_KEY``) moves from Arsenal to Fulham after GW1:
same ``player_key`` and ``element_id``, new ``team_key`` from the post-GW2
capture on.

The world is defined as raw FPL API captures (what the ops pipeline ingests).
``TinyWorld.staged`` stages those captures with the library's own staging
functions and validates each table against ``fplt.schemas.staged``. Variants
(``omit_table``, ``null_column``) are applied after validation, so they can
model a corrupt or partial build. Prior vaastav seasons for the history guard
come from ``tests.builders_e2e`` and are only written by
``seed_tiny_world_bucket``.

The ``gw3_checked`` variant adds one later capture (``GW3_RESULTS_AT``) in
which GW3 is finished and ``data_checked``, plus GW3 ``event_live``, so a
chain test can curate again after the GW3 tick and score GW3 in post_gw.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fplt.data.staging import stage_bootstrap, stage_event_live
from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS, STAGED_SCHEMAS
from tests.builders_e2e import (
    _TEAMS,
    _bootstrap,
    _event,
    _event_live,
    _players_for_teams,
    _seed_vaastav,
    _write_capture,
    _write_json_gz,
)

TINY_SEASON = "2024-25"

# Deadlines (UTC). GW4 is blank: it has no deadline.
DEADLINES: dict[int, datetime] = {
    1: datetime(2024, 8, 16, 17, 0, tzinfo=UTC),
    2: datetime(2024, 8, 23, 17, 0, tzinfo=UTC),
    3: datetime(2024, 8, 30, 17, 0, tzinfo=UTC),
    5: datetime(2024, 9, 13, 17, 0, tzinfo=UTC),
}
BLANK_GW = 4
DOUBLE_GW = 5
UNCHECKED_GW = 2
POSTPONED_FIXTURE_ID = 302
POSTPONED_FROM_GW = 3
POSTPONED_TO_GW = DOUBLE_GW
# FPL team codes (``team_key``) of team ids 4 (Brighton) and 6 (Man City).
DOUBLE_GW_TEAM_KEYS: tuple[int, int] = (14, 43)

# Arsenal MID (slot 3) moves to Fulham (team id 5) after GW1.
TRANSFER_PLAYER_KEY = 3 * 100 + 4
TRANSFER_FROM_TEAM_KEY = 3
TRANSFER_TO_TEAM_KEY = 21
_TRANSFER_TO_TEAM_ID = 5

# Tick: T-90m before GW3; horizon 3 covers GW3, blank GW4 and double GW5.
TINY_TICK_GW = 3
TINY_NOW_T90M = DEADLINES[TINY_TICK_GW] - timedelta(minutes=90)
TINY_HORIZON = 3

# Capture stamps (UTC), oldest first.
_CAPTURE_PRE = datetime(2024, 8, 10, 12, 0, tzinfo=UTC)
_CAPTURE_POST_GW1 = datetime(2024, 8, 17, 18, 0, tzinfo=UTC)
_CAPTURE_POST_GW2 = datetime(2024, 8, 24, 18, 0, tzinfo=UTC)
_CAPTURE_PRE_GW3 = datetime(2024, 8, 30, 10, 0, tzinfo=UTC)
# ``gw3_checked`` variant only: GW3 results published and checked.
GW3_RESULTS_AT = datetime(2024, 8, 31, 18, 0, tzinfo=UTC)
# Vaastav priors are captured before the season's first FPL capture, so the
# curated ``raw_cutoff`` (latest stamp under raw/) follows the FPL captures
# and an incremental curate picks up a later capture drop.
_VAASTAV_CAPTURE = datetime(2024, 8, 1, 0, 0, tzinfo=UTC)

# (fixture_id, gw, home team id, away team id, home score, away score).
_SCHEDULE: list[tuple[int, int, int, int, int, int]] = [
    (100, 1, 1, 2, 2, 0),
    (101, 1, 3, 4, 1, 1),
    (102, 1, 5, 6, 0, 3),
    (200, 2, 2, 3, 1, 0),
    (201, 2, 4, 5, 2, 2),
    (202, 2, 6, 1, 1, 2),
    (300, 3, 1, 3, 2, 0),
    (301, 3, 2, 5, 2, 0),
    (POSTPONED_FIXTURE_ID, POSTPONED_FROM_GW, 4, 6, 0, 0),
    (500, 5, 5, 1, 0, 0),
    (501, 5, 3, 6, 0, 0),
    (502, 5, 2, 4, 0, 0),
]


@dataclass(frozen=True)
class TinyCapture:
    """One bootstrap-static + fixtures capture of the tiny world."""

    captured_at: datetime
    bootstrap: dict[str, Any]
    fixtures: list[dict[str, Any]]


@dataclass(frozen=True)
class TinyLiveCapture:
    """One ``event/{gw}/live`` capture of the tiny world."""

    gw: int
    captured_at: datetime
    payload: dict[str, Any]


@dataclass(frozen=True)
class TinyWorld:
    """Raw captures plus staged tables (after variants) of the tiny world."""

    season: str
    captures: tuple[TinyCapture, ...]
    event_live: tuple[TinyLiveCapture, ...]
    staged: dict[str, pl.DataFrame]


def build_tiny_world(
    *,
    omit_table: str | None = None,
    null_column: tuple[str, str] | None = None,
    gw3_checked: bool = False,
) -> TinyWorld:
    """Build the deterministic tiny world (see module docstring).

    Args:
        omit_table: Staged table name to drop from ``staged`` (a missing input).
        null_column: ``(table, column)`` to set all-null in ``staged``. The
            column keeps its dtype; a non-nullable column then fails its
            schema on purpose.
        gw3_checked: Add the ``GW3_RESULTS_AT`` capture (GW3 finished and
            ``data_checked``) and GW3 ``event_live``.

    Returns:
        The world. Base staged tables are validated before variants apply.

    Raises:
        KeyError: If ``omit_table`` or ``null_column`` names an unknown staged
            table or column.
    """
    captures = _captures(gw3_checked=gw3_checked)
    live = [_live(1, _CAPTURE_POST_GW1)]
    if gw3_checked:
        live.append(_live(POSTPONED_FROM_GW, GW3_RESULTS_AT))
    staged = _stage(captures, tuple(live))
    if omit_table is not None:
        if omit_table not in staged:
            raise KeyError(f"unknown staged table {omit_table!r}")
        del staged[omit_table]
    if null_column is not None:
        table, column = null_column
        if table not in staged or column not in staged[table].columns:
            raise KeyError(f"unknown staged column {table}.{column}")
        frame = staged[table]
        staged[table] = frame.with_columns(
            pl.lit(None, dtype=frame.schema[column]).alias(column)
        )
    return TinyWorld(
        season=TINY_SEASON,
        captures=captures,
        event_live=tuple(live),
        staged=staged,
    )


def seed_tiny_world_bucket(
    bucket: Path, world: TinyWorld, *, after: datetime | None = None
) -> Path:
    """Write vaastav priors and the world's FPL API captures under ``raw/``.

    Same layout as ``tests.builders_e2e.seed_e2e_bucket``, so
    ``seed_e2e_curated`` and the ops tick consume it unchanged. Staged
    variants do not affect the raw captures.

    Args:
        bucket: Local directory standing in for the data bucket root.
        world: World from ``build_tiny_world``.
        after: When set, write only captures stamped after it and skip the
            vaastav priors: a later capture drop into an already seeded
            bucket (raw stays write-once).

    Returns:
        The ``bucket`` path.
    """
    raw = bucket / "raw"
    if after is None:
        _seed_vaastav(raw, stamp=_stamp(_VAASTAV_CAPTURE))
    season_root = raw / "fpl_api" / f"season={world.season}"
    for capture in world.captures:
        if after is not None and capture.captured_at <= after:
            continue
        _write_capture(
            season_root / f"captured_at={_stamp(capture.captured_at)}",
            bootstrap=capture.bootstrap,
            fixtures=capture.fixtures,
        )
    for live in world.event_live:
        if after is not None and live.captured_at <= after:
            continue
        live_dir = (
            season_root
            / "event_live"
            / f"gw={live.gw}"
            / f"captured_at={_stamp(live.captured_at)}"
        )
        live_dir.mkdir(parents=True)
        _write_json_gz(live_dir / "event_live.json.gz", live.payload)
    return bucket


def write_tiny_world_staged(store: DataStore, world: TinyWorld) -> None:
    """Write ``world.staged`` to ``store`` as parquet, without validation.

    Bypasses ``DataStore.write`` on purpose so a ``null_column`` variant lands
    on disk the way a corrupt build would. Omitted tables are not written.

    Args:
        store: Destination staged store.
        world: World from ``build_tiny_world``.
    """
    for name, frame in world.staged.items():
        path = store.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)


def _stamp(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H-%M-%SZ")


def _iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def _kickoff(gw: int) -> datetime:
    """Saturday 14:00 after the deadline; GW5 for the rescheduled fixture."""
    return DEADLINES[gw] + timedelta(hours=21)


def _players(*, transferred: bool) -> list[dict[str, Any]]:
    players = _players_for_teams(_TEAMS, element_base=10)
    if not transferred:
        return players
    out: list[dict[str, Any]] = []
    for player in players:
        if player["player_key"] == TRANSFER_PLAYER_KEY:
            player = {
                **player,
                "team_id": _TRANSFER_TO_TEAM_ID,
                "team_code": TRANSFER_TO_TEAM_KEY,
            }
        out.append(player)
    return out


def _live(gw: int, captured_at: datetime) -> TinyLiveCapture:
    """``event/{gw}/live`` at ``captured_at`` for the players whose club played."""
    fixtures = _fixtures(captured_at, gw=gw)
    playing = {fx["team_h"] for fx in fixtures} | {fx["team_a"] for fx in fixtures}
    players = [
        p
        for p in _players(transferred=captured_at >= _CAPTURE_POST_GW2)
        if p["team_id"] in playing
    ]
    return TinyLiveCapture(
        gw=gw, captured_at=captured_at, payload=_event_live(players, fixtures)
    )


def _elements(players: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "id": p["element_id"],
            "code": p["player_key"],
            "team": p["team_id"],
            "element_type": p["element_type"],
            "web_name": p["web_name"],
            "status": "a",
            "news": "",
            "now_cost": p["now_cost"],
            "ep_next": "4.0",
            "chance_of_playing_next_round": 100,
        }
        for p in players
    ]


def _teams_payload() -> list[dict[str, Any]]:
    return [
        {"id": tid, "code": code, "name": name, "short_name": short}
        for tid, code, name, short in _TEAMS
    ]


def _fixtures(captured_at: datetime, *, gw: int | None = None) -> list[dict[str, Any]]:
    """Fixture list as FPL served it at ``captured_at`` (optionally one GW)."""
    rows: list[dict[str, Any]] = []
    postponed = captured_at >= _CAPTURE_PRE_GW3
    for fixture_id, fixture_gw, home, away, home_score, away_score in _SCHEDULE:
        event = fixture_gw
        if fixture_id == POSTPONED_FIXTURE_ID and postponed:
            event = POSTPONED_TO_GW
        kickoff = _kickoff(event)
        played = kickoff + timedelta(hours=3) <= captured_at
        if gw is not None and event != gw:
            continue
        rows.append(
            {
                "id": fixture_id,
                "event": event,
                "team_h": home,
                "team_a": away,
                "kickoff_time": _iso(kickoff),
                "finished": played,
                "team_h_score": home_score if played else None,
                "team_a_score": away_score if played else None,
            }
        )
    return rows


def _events(captured_at: datetime) -> list[dict[str, Any]]:
    """Events at ``captured_at``. GW4 is never listed (blank); GW2 never checked."""
    events: list[dict[str, Any]] = []
    for gw, deadline in DEADLINES.items():
        finished = _kickoff(gw) + timedelta(hours=3) <= captured_at
        checked = finished and gw != UNCHECKED_GW
        events.append(_event(gw, deadline, finished=finished, data_checked=checked))
    return events


def _captures(*, gw3_checked: bool) -> tuple[TinyCapture, ...]:
    stamps = [_CAPTURE_PRE, _CAPTURE_POST_GW1, _CAPTURE_POST_GW2, _CAPTURE_PRE_GW3]
    if gw3_checked:
        stamps.append(GW3_RESULTS_AT)
    captures: list[TinyCapture] = []
    for stamp in stamps:
        players = _players(transferred=stamp >= _CAPTURE_POST_GW2)
        captures.append(
            TinyCapture(
                captured_at=stamp,
                bootstrap=_bootstrap(
                    _teams_payload(), _elements(players), events=_events(stamp)
                ),
                fixtures=_fixtures(stamp),
            )
        )
    return tuple(captures)


def _stage(
    captures: tuple[TinyCapture, ...], live: tuple[TinyLiveCapture, ...]
) -> dict[str, pl.DataFrame]:
    """Stage every capture like ``ingest_raw`` and validate each table."""
    parts: dict[str, list[pl.DataFrame]] = {}
    for capture in captures:
        frames = stage_bootstrap(
            capture.bootstrap, capture.fixtures, capture.captured_at, TINY_SEASON
        )
        for name, frame in frames.items():
            if frame.is_empty():  # ingest_raw writes no empty frame either
                continue
            parts.setdefault(name, []).append(frame)
    element_to_player = {
        p["element_id"]: p["player_key"] for p in _players(transferred=False)
    }
    for capture in live:
        parts.setdefault("player_fixture_stats", []).append(
            stage_event_live(
                capture.payload,
                TINY_SEASON,
                capture.gw,
                capture.captured_at,
                element_to_player,
            )
        )
    staged: dict[str, pl.DataFrame] = {}
    for name, frames in parts.items():
        order = list(POLARS_SCHEMAS[name])
        frame = pl.concat(
            [f.select(order) for f in frames], how="vertical_relaxed"
        ).cast(POLARS_SCHEMAS[name])  # type: ignore[arg-type]
        STAGED_SCHEMAS[name].validate(frame)
        staged[name] = frame
    return staged
