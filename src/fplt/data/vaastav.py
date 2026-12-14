"""Import vaastav historical seasons into the staged parquet tables.

Availability is not observed per deadline in this source, so every row is
flagged ``source = "vaastav"``. Fixture **schedule** rows use
``season_start`` (1 July) as the earliest-known proxy so mid-season
deadlines can see the rest of the season (honest H=8–10 planning). Vaastav
ships only the final ``fixtures.csv``, so late rearrangements present only
in that file can appear earlier than they were published — prefer FPL API
snapshot fixtures when they exist for the season. Result rows become
visible at kickoff + 3h. Status still lacks news, chance-of-playing, and
``penalties_order``, but per-gameweek ``value`` from ``merged_gw.csv`` is
staged as ``player_status.price`` at that GW's deadline so historical
transfer budgets bind. Opta ``expected_goals`` / ``expected_assists`` /
``expected_goal_involvements`` / ``expected_goals_conceded`` are staged when
present (2022-23 onwards); earlier seasons leave them null.

Results-only seasons (2016-17..2020-21) stage ``fixtures``, ``teams`` and
``gameweeks`` for score-slot screening; player-level tables still start at
2021-22 (design §13.1). The 2019-20 COVID restart is remapped from vaastav
GW39–47 onto FPL GW30–38 so staged schemas stay within 1..38.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl

from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS
from fplt.schemas.vaastav_source import VaastavSourceManifest

_RESULT_LAG = timedelta(hours=3)
# Results-only tables (fixtures / teams / gameweeks) for score-slot levers.
_RESULTS_MIN_SEASON = "2016-17"
# Player-level tables still need snapshot-era history (design §13.1).
_PLAYER_MIN_SEASON = "2021-22"
_MIN_SEASON = _PLAYER_MIN_SEASON  # backwards-compatible alias
_RESTART_SEASON = "2019-20"
# Vaastav numbers the post-COVID restart as GW39–47; FPL used 30–38.
_RESTART_GW_OFFSET = 9
_POSITIONS = {"GK", "DEF", "MID", "FWD"}
_UTC = pl.Datetime("us", "UTC")
_CAP_RE = re.compile(r"^captured_at=(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z)$")
_SEASON_RE = re.compile(r"^\d{4}-\d{2}$")
_SOURCE = "_source.json"
_log = logging.getLogger(__name__)


def season_start(season: str) -> datetime:
    """1 July of the first year in ``season``, used as the schedule timestamp."""
    year = int(season.split("-")[0])
    return datetime(year, 7, 1, tzinfo=UTC)


def remap_gameweek(season: str, gw: int) -> int:
    """Map a vaastav gameweek onto the staged 1..38 schema.

    For ``2019-20``, vaastav numbers the post-COVID restart as GW39–47 while
    FPL used GW30–38. Subtract 9 so those rows validate and line up with the
    official calendar. Other seasons (and 2019-20 GW1–29) are unchanged.

    Args:
        season: Season label such as ``"2019-20"``.
        gw: Raw vaastav ``event`` / ``GW`` value.

    Returns:
        Gameweek in 1..38 for staging schemas.
    """
    if season == _RESTART_SEASON and gw >= 39:
        return gw - _RESTART_GW_OFFSET
    return gw


def sha256_file(path: Path) -> str:
    """Return the lowercase hex sha256 digest of ``path``."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def is_complete_vaastav_capture(capture_dir: Path) -> bool:
    """True when ``_source.json`` exists and every listed file matches sha256.

    Partial R2 uploads can leave a write-once capture with a manifest but
    missing payload files. Readers and prior-hash loading must skip those
    (#353); ``_source.json`` is uploaded last as the completion marker.

    Args:
        capture_dir: One ``raw/vaastav/captured_at=…`` directory.

    Returns:
        ``True`` only for a fully verified capture; otherwise logs a WARNING
        and returns ``False``.
    """
    manifest_path = capture_dir / _SOURCE
    if not manifest_path.is_file():
        _log.warning(
            "skipping incomplete vaastav capture %s: missing %s",
            capture_dir.name,
            _SOURCE,
        )
        return False
    try:
        manifest = VaastavSourceManifest.model_validate(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        _log.warning(
            "skipping incomplete vaastav capture %s: invalid %s (%s)",
            capture_dir.name,
            _SOURCE,
            exc,
        )
        return False
    for entry in manifest.files:
        path = capture_dir / entry.path
        if not path.is_file():
            _log.warning(
                "skipping incomplete vaastav capture %s: missing %s",
                capture_dir.name,
                entry.path,
            )
            return False
        digest = sha256_file(path)
        if digest != entry.sha256:
            _log.warning(
                "skipping incomplete vaastav capture %s: sha256 mismatch for %s",
                capture_dir.name,
                entry.path,
            )
            return False
    return True


def iter_vaastav_captures(
    raw_root: Path, *, until: datetime | None = None
) -> list[Path]:
    """Return complete ``raw_root/vaastav/captured_at=*`` dirs sorted by stamp.

    Incomplete captures (missing ``_source.json`` or a listed file / digest
    mismatch) are skipped with a WARNING (#353). Captures stamped after
    ``until`` (inclusive bound) are ignored when it is set.
    """
    base = raw_root / "vaastav"
    if not base.is_dir():
        return []
    found: list[tuple[datetime, Path]] = []
    for path in base.iterdir():
        match = _CAP_RE.match(path.name)
        if match is None or not path.is_dir():
            continue
        stamp = datetime.strptime(match.group(1), "%Y-%m-%dT%H-%M-%SZ").replace(
            tzinfo=UTC
        )
        if until is not None and stamp > until:
            continue
        found.append((stamp, path))
    return [path for _, path in sorted(found) if is_complete_vaastav_capture(path)]


def latest_season_dirs(
    data_dir: Path, *, until: datetime | None = None
) -> dict[str, Path]:
    """Map season label → latest ``…/data/<season>`` under ``raw/vaastav/``.

    ``captured_at`` is provenance only: a 2026 capture of 2022-23 is still the
    source for a 2022-23 backtest. Callers apply row-level ``available_at`` via
    ``PITView``; do not filter seasons by capture stamp. Only complete captures
    (verified ``_source.json``) count (#353).

    Args:
        data_dir: ``$FPLT_DATA_DIR`` (contains ``raw/``).
        until: Ignore captures stamped after this (inclusive bound).

    Returns:
        Season folders from the newest complete capture that includes each season.
    """
    by_season: dict[str, Path] = {}
    for capture in iter_vaastav_captures(data_dir / "raw", until=until):
        data = capture / "data"
        if not data.is_dir():
            continue
        for path in data.iterdir():
            if not path.is_dir() or not _SEASON_RE.match(path.name):
                continue
            # Player seasons need merged_gw; results-only seasons need fixtures.
            has_players = (path / "gws" / "merged_gw.csv").is_file()
            has_results = (path / "fixtures.csv").is_file()
            if has_players or has_results:
                by_season[path.name] = path
    return by_season


def import_season(store: DataStore, season_dir: Path, season: str) -> None:
    """Stage one vaastav season directory from 2016-17 onward.

    Seasons ``2016-17``..``2020-21`` are results-only: ``fixtures``, ``teams``
    and ``gameweeks``. Player-level tables (``players``, ``player_status``,
    ``player_fixture_stats``, ``player_transfers``) start at ``2021-22``.

    Args:
        store: Destination for the staged parquet tables.
        season_dir: Directory containing ``teams.csv``, ``fixtures.csv``, and
            (from 2021-22) ``players_raw.csv`` / ``gws/merged_gw.csv``.
        season: Season label such as ``"2021-22"``. Before 2016-17 is ignored.
    """
    if season < _RESULTS_MIN_SEASON:
        return
    teams = _read_optional(season_dir / "teams.csv")
    fixtures = _read_optional(season_dir / "fixtures.csv")
    team_code = _team_codes(teams)
    start = season_start(season)
    if teams is not None:
        store.write("teams", _teams(teams, season, start))
    deadlines: dict[int, datetime] = {}
    staged_fixtures = pl.DataFrame(schema=POLARS_SCHEMAS["fixtures"])
    if fixtures is not None:
        staged_fixtures = _fixtures(fixtures, team_code, season, start)
        store.write("fixtures", staged_fixtures)
        gw_meta = _gameweeks(fixtures, season, start)
        store.write("gameweeks", gw_meta)
        deadlines = {
            int(row["gw"]): row["deadline_time"]
            for row in gw_meta.iter_rows(named=True)
        }
    if season < _PLAYER_MIN_SEASON:
        return
    gw_path = season_dir / "gws" / "merged_gw.csv"
    if not gw_path.exists():
        return
    players = _read_optional(season_dir / "players_raw.csv")
    gameweeks = _drop_exact_duplicates(_read_gw(gw_path), season)
    code_by_element = _element_codes(players)
    index = _fixture_index(fixtures, season)
    lookup = _team_lookup(teams)
    clubs = [
        _row_club(row, index, team_code, lookup)
        for row in gameweeks.iter_rows(named=True)
    ]
    staged_players = _players(
        gameweeks, code_by_element, clubs, season, start, deadlines
    )
    stats = _stats(gameweeks, code_by_element, fixtures, season)
    check_clubs_in_fixtures(staged_players, stats, staged_fixtures, deadlines)
    check_players_not_before_debut(staged_players, stats, deadlines)
    store.write("players", staged_players)
    store.write(
        "player_status",
        _status(gameweeks, code_by_element, season, start, deadlines),
    )
    store.write("player_fixture_stats", stats)
    store.write(
        "player_transfers",
        _transfers(gameweeks, code_by_element, season, deadlines),
    )


def import_available(
    store: DataStore, data_dir: Path, *, until: datetime | None = None
) -> list[str]:
    """Import vaastav seasons from the latest ``raw/vaastav/captured_at=…`` trees.

    Reads ``data_dir/raw/vaastav/`` only (not ``data_dir/<season>/``). For each
    season, uses the newest capture that contains it. Results-only seasons
    (fixtures / teams / gameweeks) import from 2016-17; player-level tables
    still start at 2021-22. Raw may hold every published season forever.

    Args:
        store: Destination for staged parquet tables.
        data_dir: ``$FPLT_DATA_DIR`` root containing ``raw/``.
        until: Ignore captures stamped after this (inclusive bound).

    Returns:
        Season labels that were imported, sorted.
    """
    imported: list[str] = []
    for season, path in sorted(latest_season_dirs(data_dir, until=until).items()):
        if season < _RESULTS_MIN_SEASON:
            continue
        import_season(store, path, season)
        imported.append(season)
    return imported


def _read_optional(path: Path) -> pl.DataFrame | None:
    if not path.exists():
        return None
    return pl.read_csv(path, infer_schema_length=1000)


def _read_gw(path: Path) -> pl.DataFrame:
    try:
        return pl.read_csv(path, infer_schema_length=5000)
    except pl.exceptions.PolarsError:
        return pl.read_csv(path, infer_schema_length=5000, encoding="latin1")


def _drop_exact_duplicates(gameweeks: pl.DataFrame, season: str) -> pl.DataFrame:
    """Drop ``merged_gw.csv`` rows identical in every column to an earlier row.

    Upstream vaastav repeats some rows verbatim (2025-26: 10 rows). A verbatim
    copy is unambiguous, so it is dropped with a WARNING. Rows that share a
    player-fixture but differ in any value are kept, so the staged grain
    rejects them at write time.
    """
    deduped = gameweeks.unique(maintain_order=True)
    dropped = gameweeks.height - deduped.height
    if dropped:
        repeated = gameweeks.filter(gameweeks.is_duplicated())
        elements = (
            sorted(repeated["element"].unique().to_list())
            if "element" in repeated.columns
            else []
        )
        _log.warning(
            "vaastav %s merged_gw.csv: dropped %d verbatim duplicate rows "
            "(elements %s)",
            season,
            dropped,
            elements,
        )
    return deduped


def _element_codes(players: pl.DataFrame | None) -> dict[int, int]:
    if players is None or "code" not in players.columns or "id" not in players.columns:
        return {}
    return {
        int(row["id"]): int(row["code"])
        for row in players.select(["id", "code"]).iter_rows(named=True)
    }


def _team_codes(teams: pl.DataFrame | None) -> dict[int, int]:
    if teams is None or "code" not in teams.columns or "id" not in teams.columns:
        return {}
    return {
        int(row["id"]): int(row["code"])
        for row in teams.select(["id", "code"]).iter_rows(named=True)
        if row["id"] is not None and row["code"] is not None
    }


def _team_lookup(teams: pl.DataFrame | None) -> dict[str, int]:
    """Map a team id or name onto the stable team code.

    Merged gameweeks name the club (``Arsenal``). Fixture files use the
    numeric team id. Both have to meet the code stored on ``teams``.
    """
    lookup: dict[str, int] = {}
    for team_id, code in _team_codes(teams).items():
        lookup[str(team_id)] = code
    if teams is None:
        return lookup
    for row in teams.iter_rows(named=True):
        raw_code = row.get("code")
        if raw_code is None:
            continue
        code = int(raw_code)
        for key in ("name", "short_name"):
            label = row.get(key)
            if label:
                lookup[str(label)] = code
    return lookup


def _team_key(value: object, lookup: dict[str, int]) -> int:
    label = "" if value is None else str(value)
    if label in lookup:
        return lookup[label]
    return _as_int(value)


def _kickoff(value: object) -> datetime:
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _as_int(value: object, default: int = 0) -> int:
    try:
        return int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _as_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _optional_float(row: dict[str, Any], key: str) -> float | None:
    """Parse an optional float column, or ``None`` when the field is absent.

    Vaastav shipped Opta ``expected_*`` on merged gameweeks from 2022-23
    onwards; earlier seasons omit the columns entirely.
    """
    if key not in row:
        return None
    value = row[key]
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class ClubChangeDeadlineError(ValueError):
    """A player joins or changes club in a gameweek with no deadline to stamp."""


class PlayerBeforeDebutError(ValueError):
    """A staged player is visible before the first gameweek the source has him."""


class ClubNotInFixtureError(ValueError):
    """A staged player's club at a gameweek is not a side of his fixture."""


class MissingElementCodeError(ValueError):
    """A vaastav element id has no ``code`` to use as ``player_key``."""


def _player_key(
    codes: dict[int, int], element: int, *, season: str, table: str, gw: int
) -> int:
    """Map ``element`` onto ``player_key`` via ``players_raw``.

    Raises:
        MissingElementCodeError: Naming the table, season, GW and element.
            The element id is not stored as ``player_key``.
    """
    try:
        return codes[element]
    except KeyError as exc:
        raise MissingElementCodeError(
            f"vaastav {table} {season} GW{gw}: element={element} has no code in "
            "players_raw (refusing to use the element id as player_key)"
        ) from exc


def _row_club(
    row: dict[str, Any],
    index: _FixtureIndex,
    team_code: dict[int, int],
    teams: dict[str, int],
) -> int:
    """Club of one ``merged_gw`` row: the side of its fixture it played on.

    The fixture and ``was_home`` say which club the player turned out for in
    that gameweek. A row whose fixture is not in ``fixtures.csv`` falls back
    to its ``team`` label.
    """
    found = index.lookup(row)
    if found is None:
        return _team_key(row.get("team"), teams)
    home, away = index.sides[found[0]]
    side = home if bool(row.get("was_home")) else away
    return team_code.get(side, side)


def _players(
    gw: pl.DataFrame,
    codes: dict[int, int],
    clubs: list[int],
    season: str,
    start: datetime,
    deadlines: dict[int, datetime],
) -> pl.DataFrame:
    """Stage one ``players`` row per club spell (design §4.5).

    ``clubs`` holds each ``gw`` row's club, in row order. A mid-season move
    is stamped at the deadline of the first gameweek at the new club, so a
    view at deadline w sees the club the player plays for in gameweek w, and
    earlier views keep the old club. Stamping every row at ``start`` with the
    end-of-season club mapped a mover's early gameweeks onto his future
    club's fixtures (grain bug).

    The first spell follows the same rule. ``merged_gw`` has a row for every
    player in the game in a gameweek, played or not, so a player's first row
    is the first gameweek he was in the game. A player in the season's
    opening gameweek (the lowest ``GW`` in the file) is stamped at ``start``:
    he was listed pre-season, zero minutes or not. Anyone whose first row is
    later (a late-August or January signing, an academy call-up) is stamped
    at that gameweek's deadline, the earliest point the source shows him.
    Stamping him at ``start`` put him in forecasts for gameweeks before he
    was in the game (grain / PIT leak).

    Raises:
        ClubChangeDeadlineError: A debut or move falls in a gameweek with
            neither a staged deadline nor a row kickoff.
    """
    if gw.is_empty():
        return pl.DataFrame(schema=POLARS_SCHEMAS["players"])
    order = ["element", "GW", *(["kickoff_time"] if "kickoff_time" in gw else [])]
    frame = gw.with_columns(pl.Series("_club", clubs, dtype=pl.Int64))
    latest = frame.sort("GW").unique(subset=["element"], keep="last")
    meta = {_as_int(row["element"]): row for row in latest.iter_rows(named=True)}
    opening = _as_int(frame["GW"].min())
    rows: list[dict[str, Any]] = []
    current: dict[int, int] = {}
    for row in frame.sort(order, maintain_order=True).iter_rows(named=True):
        element = _as_int(row["element"])
        club = int(row["_club"])
        if current.get(element) == club:
            continue
        listed = element not in current and _as_int(row["GW"]) == opening
        what = "changes club" if element in current else "joins the game"
        stamp = start if listed else _move_stamp(row, deadlines, what)
        current[element] = club
        last = meta[element]
        position = str(last.get("position") or "MID")
        rows.append(
            {
                "season": season,
                "player_key": _player_key(
                    codes,
                    element,
                    season=season,
                    table="players",
                    gw=_as_int(row["GW"]),
                ),
                "element_id": element,
                "team_key": club,
                "position": position if position in _POSITIONS else "MID",
                "web_name": str(last.get("name") or ""),
                "available_at": stamp,
                "source": "vaastav",
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("available_at").cast(_UTC))


def _move_stamp(
    row: dict[str, Any], deadlines: dict[int, datetime], what: str
) -> datetime:
    """Deadline of the gameweek a player is first at a club (debut or move)."""
    gameweek = _as_int(row.get("GW"), 0)
    deadline = deadlines.get(gameweek)
    if deadline is not None:
        return deadline
    raw_kick = row.get("kickoff_time")
    if raw_kick:
        return _kickoff(raw_kick) - timedelta(hours=2)
    raise ClubChangeDeadlineError(
        f"vaastav player {row.get('element')} {what} in GW{gameweek}, "
        "which has no staged deadline and no row kickoff"
    )


def check_clubs_in_fixtures(
    players: pl.DataFrame,
    stats: pl.DataFrame,
    fixtures: pl.DataFrame,
    deadlines: dict[int, datetime],
) -> None:
    """Raise unless each player's club at a gameweek is a side of his fixture.

    Kind guard for the club-as-of-gameweek grain: the club a view at deadline
    w serves (latest ``players`` row at or before it) must be home or away in
    every fixture the player has stats for in gameweek w. Rows whose fixture
    or gameweek deadline is not staged cannot be checked and are skipped.

    Args:
        players: Staged ``players`` rows (``PlayersSchema``) for one season.
        stats: Staged ``player_fixture_stats`` rows for the same season.
        fixtures: Staged ``fixtures`` rows (``FixturesSchema``).
        deadlines: Gameweek → deadline for the season.

    Raises:
        ClubNotInFixtureError: Naming the season, GW, player and fixture.
    """
    if players.is_empty() or stats.is_empty() or not deadlines:
        return
    known = pl.DataFrame(
        {"gw": list(deadlines), "_deadline": list(deadlines.values())},
        schema={"gw": pl.Int64(), "_deadline": _UTC},
    )
    sides = fixtures.unique(subset=["season", "fixture_id"], keep="last").select(
        "season", "fixture_id", "team_h_key", "team_a_key"
    )
    rows = (
        stats.select("season", "gw", "player_key", "fixture_id")
        .join(known, on="gw", how="inner", validate="m:1")
        .join(sides, on=["season", "fixture_id"], how="inner", validate="m:1")
        .sort("_deadline")
        .join_asof(
            players.select("season", "player_key", "team_key", "available_at").sort(
                "available_at"
            ),
            left_on="_deadline",
            right_on="available_at",
            by=["season", "player_key"],
            strategy="backward",
            check_sortedness=False,  # both sides sorted on the time key above
        )
    )
    bad = rows.filter(
        (pl.col("team_key") != pl.col("team_h_key"))
        & (pl.col("team_key") != pl.col("team_a_key"))
    ).sort("gw", "player_key")
    if bad.is_empty():
        return
    first = bad.row(0, named=True)
    raise ClubNotInFixtureError(
        f"{bad.height} staged player-fixture rows put the player at a club that "
        f"is not in the fixture; first: season {first['season']} GW{first['gw']} "
        f"player_key {first['player_key']} club {first['team_key']} fixture "
        f"{first['fixture_id']} ({first['team_h_key']} v {first['team_a_key']})"
    )


def check_players_not_before_debut(
    players: pl.DataFrame, stats: pl.DataFrame, deadlines: dict[int, datetime]
) -> None:
    """Raise if a player is visible before the first gameweek he has a row in.

    Kind guard for the player-debut grain: a player whose first
    ``player_fixture_stats`` gameweek is after the season's first may have no
    ``players`` row available before that gameweek's deadline. Players in the
    season's first gameweek are listed pre-season and are not checked, nor is
    a debut gameweek with no staged deadline.

    Args:
        players: Staged ``players`` rows (``PlayersSchema``) for one season.
        stats: Staged ``player_fixture_stats`` rows for the same season.
        deadlines: Gameweek → deadline for the season.

    Raises:
        PlayerBeforeDebutError: Naming the season, player and debut GW.
    """
    if players.is_empty() or stats.is_empty() or not deadlines:
        return
    known = pl.DataFrame(
        {"_debut": list(deadlines), "_deadline": list(deadlines.values())},
        schema={"_debut": pl.Int64(), "_deadline": _UTC},
    )
    debut = stats.group_by("season", "player_key").agg(
        pl.col("gw").min().alias("_debut")
    )
    first = players.group_by("season", "player_key").agg(
        pl.col("available_at").min().alias("_first")
    )
    bad = (
        debut.filter(pl.col("_debut") > stats["gw"].min())
        .join(known, on="_debut", how="inner", validate="m:1")
        .join(first, on=["season", "player_key"], how="inner", validate="1:1")
        .filter(pl.col("_first") < pl.col("_deadline"))
        .sort("_debut", "player_key")
    )
    if bad.is_empty():
        return
    row = bad.row(0, named=True)
    raise PlayerBeforeDebutError(
        f"{bad.height} staged players are available before the deadline of the "
        f"first gameweek the source has them in; first: season {row['season']} "
        f"player_key {row['player_key']} first in GW{row['_debut']} (deadline "
        f"{row['_deadline']:%Y-%m-%dT%H:%MZ}) but available at "
        f"{row['_first']:%Y-%m-%dT%H:%MZ}"
    )


def _teams(teams: pl.DataFrame, season: str, start: datetime) -> pl.DataFrame:
    rows: list[dict[str, Any]] = [
        {
            "season": season,
            "team_key": int(row["code"]),
            "team_id": int(row["id"]),
            "name": str(row["name"]),
            "short_name": str(row.get("short_name") or ""),
            "available_at": start,
            "source": "vaastav",
        }
        for row in teams.iter_rows(named=True)
        if row.get("code") is not None and row.get("id") is not None
    ]
    if not rows:
        return pl.DataFrame(schema=POLARS_SCHEMAS["teams"])
    return pl.DataFrame(rows).with_columns(pl.col("available_at").cast(_UTC))


def _fixtures(
    fixtures: pl.DataFrame,
    team_code: dict[int, int],
    season: str,
    start: datetime,
) -> pl.DataFrame:
    """Stage schedule at ``start`` and results at kickoff + 3h.

    Args:
        fixtures: Vaastav ``fixtures.csv`` frame.
        team_code: FPL team id → ``team_key``.
        season: Season label.
        start: Earliest-known schedule stamp (``season_start``).
    """
    rows: list[dict[str, Any]] = []
    for row in fixtures.iter_rows(named=True):
        if row.get("event") is None:
            continue
        kickoff = _kickoff(row["kickoff_time"])
        home_id = _as_int(row["team_h"])
        away_id = _as_int(row["team_a"])
        base = {
            "season": season,
            "fixture_id": _as_int(row["id"]),
            "gw": remap_gameweek(season, _as_int(row["event"])),
            "team_h_key": team_code.get(home_id, home_id),
            "team_a_key": team_code.get(away_id, away_id),
            "kickoff_time": kickoff,
            "source": "vaastav",
        }
        rows.append(
            {
                **base,
                "team_h_score": None,
                "team_a_score": None,
                "finished": False,
                "available_at": start,
            }
        )
        if row.get("finished") and row.get("team_h_score") is not None:
            rows.append(
                {
                    **base,
                    "team_h_score": _as_int(row["team_h_score"]),
                    "team_a_score": _as_int(row["team_a_score"]),
                    "finished": True,
                    "available_at": kickoff + _RESULT_LAG,
                }
            )
    empty = pl.DataFrame(schema=POLARS_SCHEMAS["fixtures"])
    frame = pl.DataFrame(rows) if rows else empty
    return frame.with_columns(
        pl.col("kickoff_time").cast(pl.Datetime("us", "UTC")),
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        pl.col("team_h_score").cast(pl.Int64),
        pl.col("team_a_score").cast(pl.Int64),
    )


def _gameweeks(fixtures: pl.DataFrame, season: str, start: datetime) -> pl.DataFrame:
    if "event" not in fixtures.columns:
        return pl.DataFrame(schema=POLARS_SCHEMAS["gameweeks"])
    played = fixtures.filter(pl.col("event").is_not_null())
    if played.is_empty():
        return pl.DataFrame(schema=POLARS_SCHEMAS["gameweeks"])
    grouped = played.group_by("event").agg(
        pl.col("kickoff_time").min().alias("kickoff"),
        pl.col("finished").cast(pl.Boolean).all().alias("checked"),
    )
    rows: list[dict[str, Any]] = []
    for row in grouped.iter_rows(named=True):
        kickoff = _kickoff(row["kickoff"])
        checked = bool(row["checked"])
        rows.append(
            {
                "season": season,
                "gw": remap_gameweek(season, _as_int(row["event"])),
                "deadline_time": kickoff - timedelta(hours=2),
                "finished": checked,
                "data_checked": checked,
                "available_at": start,
                "source": "vaastav",
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("deadline_time").cast(pl.Datetime("us", "UTC")),
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
    )


def _status(
    gw: pl.DataFrame,
    codes: dict[int, int],
    season: str,
    start: datetime,
    deadlines: dict[int, datetime],
) -> pl.DataFrame:
    """Stage per-GW prices from vaastav ``value``; news/chance/pens stay unknown."""
    if gw.is_empty() or "element" not in gw.columns:
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_status"])
    has_value = "value" in gw.columns
    has_gw = "GW" in gw.columns
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in gw.iter_rows(named=True):
        element = _as_int(row["element"])
        gameweek = _as_int(row.get("GW"), 0) if has_gw else 0
        if gameweek < 1:
            key = (element, 0)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                _status_row(
                    season,
                    _player_key(
                        codes,
                        element,
                        season=season,
                        table="player_status",
                        gw=gameweek,
                    ),
                    price=0,
                    available_at=start,
                )
            )
            continue
        key = (element, gameweek)
        if key in seen:
            continue
        seen.add(key)
        price = _as_int(row.get("value"), 0) if has_value else 0
        available = deadlines.get(gameweek)
        if available is None:
            raw_kick = row.get("kickoff_time")
            available = _kickoff(raw_kick) - timedelta(hours=2) if raw_kick else start
        rows.append(
            _status_row(
                season,
                _player_key(
                    codes,
                    element,
                    season=season,
                    table="player_status",
                    gw=gameweek,
                ),
                price=price,
                available_at=available,
            )
        )
    if not rows:
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_status"])
    return pl.DataFrame(rows).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        pl.col("news_added").cast(pl.Datetime("us", "UTC")),
        pl.col("ep_next").cast(pl.Float64),
        pl.col("chance_of_playing").cast(pl.Float64),
        pl.col("chance_of_playing_this_round").cast(pl.Float64),
        pl.col("penalties_order").cast(pl.Int64),
        pl.col("corners_and_indirect_freekicks_order").cast(pl.Int64),
        pl.col("direct_freekicks_order").cast(pl.Int64),
    )


_TRANSFER_COLUMNS = ("transfers_in", "transfers_out", "transfers_balance", "selected")


def _transfers(
    gw: pl.DataFrame,
    codes: dict[int, int],
    season: str,
    deadlines: dict[int, datetime],
) -> pl.DataFrame:
    """Stage per-GW crowd transfers and ownership at that GW's deadline.

    A double gameweek repeats the same counts on each fixture row, so one row
    per player and GW is kept. GWs without a known deadline are skipped:
    without it the counts have no point-in-time stamp. Sources without the
    transfer columns stage an empty table.
    """
    if gw.is_empty() or not {"element", "GW", *_TRANSFER_COLUMNS} <= set(gw.columns):
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_transfers"])
    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for row in gw.iter_rows(named=True):
        element = _as_int(row["element"])
        gameweek = _as_int(row.get("GW"), 0)
        deadline = deadlines.get(gameweek)
        if deadline is None or (element, gameweek) in seen:
            continue
        seen.add((element, gameweek))
        rows.append(
            {
                "season": season,
                "gw": gameweek,
                "player_key": _player_key(
                    codes,
                    element,
                    season=season,
                    table="player_transfers",
                    gw=gameweek,
                ),
                "transfers_in": _as_int(row.get("transfers_in")),
                "transfers_out": _as_int(row.get("transfers_out")),
                "transfers_balance": _as_int(row.get("transfers_balance")),
                "selected": _as_int(row.get("selected")),
                "available_at": deadline,
                "source": "vaastav",
            }
        )
    if not rows:
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_transfers"])
    return pl.DataFrame(rows, schema=POLARS_SCHEMAS["player_transfers"])


def _status_row(
    season: str, player_key: int, *, price: int, available_at: datetime
) -> dict[str, Any]:
    return {
        "season": season,
        "player_key": player_key,
        "status": "a",
        "news": "",
        "news_added": None,
        "price": price,
        "ep_next": None,
        "chance_of_playing": None,
        "chance_of_playing_this_round": None,
        "penalties_order": None,
        "corners_and_indirect_freekicks_order": None,
        "direct_freekicks_order": None,
        "available_at": available_at,
        "source": "vaastav",
    }


def _stats(
    gw: pl.DataFrame,
    codes: dict[int, int],
    fixtures: pl.DataFrame | None,
    season: str,
) -> pl.DataFrame:
    index = _fixture_index(fixtures, season)
    rows: list[dict[str, Any]] = []
    for row in gw.iter_rows(named=True):
        found = index.lookup(row)
        if found is None:
            fixture_id = _as_int(row.get("fixture"))
            raw_kick = row.get("kickoff_time")
            kickoff = _kickoff(raw_kick) if raw_kick else season_start(season)
        else:
            fixture_id, kickoff = found
        minutes = _as_int(row.get("minutes"))
        raw_starts = row.get("starts")
        starts = _as_int(raw_starts) if raw_starts is not None else int(minutes >= 60)
        element = _as_int(row.get("element"))
        rows.append(
            {
                "season": season,
                "gw": _as_int(row.get("GW")),
                "player_key": _player_key(
                    codes,
                    element,
                    season=season,
                    table="player_fixture_stats",
                    gw=_as_int(row.get("GW")),
                ),
                "fixture_id": fixture_id,
                "minutes": minutes,
                "total_points": _as_int(row.get("total_points")),
                "goals_scored": _as_int(row.get("goals_scored")),
                "assists": _as_int(row.get("assists")),
                "clean_sheets": _as_int(row.get("clean_sheets")),
                "goals_conceded": _as_int(row.get("goals_conceded")),
                "saves": _as_int(row.get("saves")),
                "bonus": _as_int(row.get("bonus")),
                "yellow_cards": _as_int(row.get("yellow_cards")),
                "red_cards": _as_int(row.get("red_cards")),
                "own_goals": _as_int(row.get("own_goals")),
                "penalties_saved": _as_int(row.get("penalties_saved")),
                "penalties_missed": _as_int(row.get("penalties_missed")),
                "starts": starts,
                "influence": _as_float(row.get("influence")),
                "creativity": _as_float(row.get("creativity")),
                "threat": _as_float(row.get("threat")),
                "bps": _as_int(row.get("bps")),
                "clearances_blocks_interceptions": _as_int(
                    row.get("clearances_blocks_interceptions")
                ),
                "tackles": _as_int(row.get("tackles")),
                "recoveries": _as_int(row.get("recoveries")),
                "defensive_contribution": _as_int(row.get("defensive_contribution")),
                "expected_goals": _optional_float(row, "expected_goals"),
                "expected_assists": _optional_float(row, "expected_assists"),
                "expected_goal_involvements": _optional_float(
                    row, "expected_goal_involvements"
                ),
                "expected_goals_conceded": _optional_float(
                    row, "expected_goals_conceded"
                ),
                "available_at": kickoff + _RESULT_LAG,
                "source": "vaastav",
            }
        )
    if not rows:
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_fixture_stats"])
    return pl.DataFrame(rows).with_columns(pl.col("available_at").cast(_UTC))


class AmbiguousFixtureError(ValueError):
    """A vaastav ``merged_gw`` row matches several fixtures of ``fixtures.csv``."""


@dataclass(frozen=True)
class _FixtureIndex:
    """``fixtures.csv`` lookups: by fixture id, then by (team, GW, was_home).

    The team key is not unique: a team with two home fixtures in one GW (a
    double gameweek) has two. Looking rows up by it alone gave both rows the
    later fixture's id, so a player-fixture row was silently lost (A2 grain).
    Rows are therefore matched on their own ``fixture`` id first, and the team
    key serves only rows whose id is not in ``fixtures.csv``.
    """

    season: str
    by_id: dict[int, tuple[int, datetime]]
    by_team: dict[tuple[int, int, bool], list[tuple[int, datetime]]]
    sides: dict[int, tuple[int, int]]

    def lookup(self, row: dict[str, Any]) -> tuple[int, datetime] | None:
        """Return ``(fixture_id, kickoff)`` for a ``merged_gw`` row, or ``None``.

        Raises:
            AmbiguousFixtureError: The row's id is not in ``fixtures.csv`` and
                its (team, GW, was_home) key matches several fixtures.
        """
        found = self.by_id.get(_as_int(row.get("fixture"), -1))
        if found is not None:
            return found
        gw = _as_int(row.get("GW"))
        key = (_as_int(row.get("team")), gw, bool(row.get("was_home")))
        candidates = self.by_team.get(key, [])
        if len(candidates) > 1:
            ids = sorted(fixture_id for fixture_id, _ in candidates)
            raise AmbiguousFixtureError(
                f"vaastav {self.season} GW{gw}: merged_gw row for team {key[0]} "
                f"(was_home={key[2]}) has fixture {row.get('fixture')!r}, not in "
                f"fixtures.csv, and its team key matches fixtures {ids}"
            )
        return candidates[0] if candidates else None


def _fixture_index(fixtures: pl.DataFrame | None, season: str) -> _FixtureIndex:
    index = _FixtureIndex(season=season, by_id={}, by_team={}, sides={})
    if fixtures is None:
        return index
    for row in fixtures.iter_rows(named=True):
        if row.get("event") is None or row.get("kickoff_time") is None:
            continue
        kickoff = _kickoff(row["kickoff_time"])
        gw_id = _as_int(row["event"])
        fixture_id = _as_int(row["id"])
        found = (fixture_id, kickoff)
        index.by_id[fixture_id] = found
        index.sides[fixture_id] = (int(row["team_h"]), int(row["team_a"]))
        index.by_team.setdefault((int(row["team_h"]), gw_id, True), []).append(found)
        index.by_team.setdefault((int(row["team_a"]), gw_id, False), []).append(found)
    return index
