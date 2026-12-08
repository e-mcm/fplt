"""Stage API-Football injuries and cup/Europe fixtures. Caller supplies id maps."""

from __future__ import annotations

import gzip
import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
import yaml

from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS

_ID_MAPS = (
    Path(__file__).resolve().parents[3] / "configs" / "api_football" / "id_maps.yaml"
)
_COMPETITIONS = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "api_football"
    / "competitions.yaml"
)
_LOG = logging.getLogger(__name__)
_CAPTURED_RE = re.compile(r"captured_at=(\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z)")
_SOURCE = "api_football"


def default_id_maps_path() -> Path:
    """Repo-root path to ``configs/api_football/id_maps.yaml``."""
    return _ID_MAPS


def default_competitions_path() -> Path:
    """Repo-root path to ``configs/api_football/competitions.yaml``."""
    return _COMPETITIONS


def load_competitions(path: Path | None = None) -> list[tuple[int, str]]:
    """Load cup / Europe ``(league_id, competition_name)`` pairs from YAML.

    Args:
        path: Competitions YAML. Defaults to the repo config.

    Returns:
        Ordered ``(id, name)`` pairs used by fetch + stage.

    Raises:
        ValueError: The file is not a mapping or an entry is malformed.
    """
    target = path if path is not None else default_competitions_path()
    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"competitions at {target} must be a mapping")
    raw = cast(dict[str, Any], loaded).get("competitions", [])
    if not isinstance(raw, list):
        raise ValueError("competitions must be a list")
    out: list[tuple[int, str]] = []
    for entry in cast(list[Any], raw):
        if not isinstance(entry, dict):
            raise ValueError("each competition entry must be a mapping")
        item = cast(dict[str, Any], entry)
        if "id" not in item or "name" not in item:
            raise ValueError("competition entries need id and name")
        out.append((int(item["id"]), str(item["name"])))
    return out


def load_id_maps(path: Path) -> tuple[dict[int, int], dict[int, int]]:
    """Load API-Football→FPL player and team code maps from YAML.

    Args:
        path: YAML file with ``players`` and ``teams`` integer maps.

    Returns:
        ``(player_keys, team_keys)`` dictionaries. Missing sections become
        empty maps.

    Raises:
        ValueError: The file is not a mapping or a value is not an int.
    """
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        raise ValueError(f"id maps at {path} must be a mapping")
    raw = cast(dict[str, Any], loaded)
    return (
        _int_map(raw.get("players"), "players"),
        _int_map(raw.get("teams"), "teams"),
    )


def season_label_from_api_year(year: int | str) -> str:
    """Convert API-Football season start year (e.g. ``2024``) to ``2024-25``."""
    start = int(year)
    return f"{start}-{(start + 1) % 100:02d}"


def api_year_from_season(season: str) -> int:
    """Convert ``2024-25`` to API-Football's ``2024`` season year."""
    return int(season.split("-", 1)[0])


def injuries_raw_path(root: Path, season: str, captured_at: datetime) -> Path:
    """Write-once path for one API-Football injuries snapshot."""
    stamp = captured_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return (
        root
        / "api_football"
        / f"season={season}"
        / "injuries"
        / f"captured_at={stamp}"
        / "injuries.json.gz"
    )


def fixtures_raw_path(
    root: Path, season: str, league_id: int, captured_at: datetime
) -> Path:
    """Write-once path for one cup/Europe fixtures snapshot."""
    stamp = captured_at.astimezone(UTC).strftime("%Y-%m-%dT%H-%M-%SZ")
    return (
        root
        / "api_football"
        / f"season={season}"
        / "fixtures"
        / f"league={league_id}"
        / f"captured_at={stamp}"
        / "fixtures.json.gz"
    )


def read_json_gz(path: Path) -> Any:
    """Read one gzipped JSON file."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def available_at_from_path(path: Path) -> datetime:
    """Parse ``available_at`` from a write-once injuries path.

    Args:
        path: ``.../captured_at=YYYY-MM-DDTHH-MM-SSZ/injuries.json.gz``.

    Returns:
        UTC capture timestamp used as PIT ``available_at``.

    Raises:
        ValueError: The path has no parseable ``captured_at`` stamp.
    """
    match = _CAPTURED_RE.search(path.as_posix())
    if match is None:
        raise ValueError(f"no captured_at stamp in {path}")
    parts = match.group(1)
    iso = f"{parts[0:10]}T{parts[11:13]}:{parts[14:16]}:{parts[17:19]}+00:00"
    return datetime.fromisoformat(iso).astimezone(UTC)


def categorize_injury(injury_type: str, reason: str) -> str:
    """Map API type/reason text onto a gate category.

    ``out`` forces a zero minutes gate (suspensions / missing fixture).
    ``doubtful`` soft-downgrades toward the minutes ``doubtful_chance`` when
    FPL tags still look available.
    """
    combined = f"{injury_type} {reason}".strip().lower()
    if not combined:
        return "doubtful"
    hard = (
        "suspen",
        "missing",
        "red card",
        "banned",
        "ineligible",
    )
    if any(token in combined for token in hard):
        return "out"
    return "doubtful"


def iter_raw_injuries(
    raw_root: Path, seasons: list[str] | None = None
) -> list[tuple[Path, str]]:
    """List write-once injuries snapshots under ``raw_root/api_football``.

    Args:
        raw_root: Directory that corresponds to ``$FPLT_DATA_DIR/raw``.
        seasons: Optional season labels to include; ``None`` means all.

    Returns:
        ``(path, season)`` pairs sorted by season then capture stamp.
    """
    base = raw_root / "api_football"
    if not base.exists():
        return []
    found: list[tuple[Path, str]] = []
    for path in sorted(base.glob("season=*/injuries/captured_at=*/injuries.json.gz")):
        season = path.parents[2].name.removeprefix("season=")
        if seasons is not None and season not in seasons:
            continue
        found.append((path, season))
    return found


def iter_raw_fixtures(
    raw_root: Path, seasons: list[str] | None = None
) -> list[tuple[Path, str, int]]:
    """List write-once cup/Europe fixtures snapshots.

    Args:
        raw_root: Directory that corresponds to ``$FPLT_DATA_DIR/raw``.
        seasons: Optional season labels to include; ``None`` means all.

    Returns:
        ``(path, season, league_id)`` triples sorted by path.
    """
    base = raw_root / "api_football"
    if not base.exists():
        return []
    found: list[tuple[Path, str, int]] = []
    pattern = "season=*/fixtures/league=*/captured_at=*/fixtures.json.gz"
    for path in sorted(base.glob(pattern)):
        # .../season=S/fixtures/league=L/captured_at=T/fixtures.json.gz
        season = path.parents[3].name.removeprefix("season=")
        league_part = path.parents[1].name
        if not league_part.startswith("league="):
            continue
        if seasons is not None and season not in seasons:
            continue
        found.append((path, season, int(league_part.removeprefix("league="))))
    return found


def ingest_api_football(
    store: DataStore,
    raw_root: Path,
    player_keys: dict[int, int],
    team_keys: dict[int, int],
    *,
    seasons: list[str] | None = None,
    competitions: list[tuple[int, str]] | None = None,
) -> int:
    """Stage injuries and cup/Europe fixtures from write-once raw JSON.

    Args:
        store: Destination ``DataStore``.
        raw_root: ``$FPLT_DATA_DIR/raw``.
        player_keys: API-Football player id → ``player_key``.
        team_keys: API-Football team id → ``team_key``.
        seasons: Optional season filter.
        competitions: Optional ``(league_id, name)`` list; defaults to the
            repo competitions config.

    Returns:
        Number of snapshot files consumed (injuries + fixtures).
    """
    count = 0
    unmapped_players: set[int] = set()
    unmapped_teams: set[int] = set()
    unmapped_fixtures: set[int] = set()
    for path, season in iter_raw_injuries(raw_root, seasons):
        payload = cast(dict[str, Any], read_json_gz(path))
        available_at = available_at_from_path(path)
        _, players, teams, games = stage_player_injuries(
            store,
            payload,
            season,
            available_at,
            player_keys,
            team_keys,
        )
        unmapped_players.update(players)
        unmapped_teams.update(teams)
        unmapped_fixtures.update(games)
        count += 1
    names = {
        league_id: name
        for league_id, name in (
            competitions if competitions is not None else load_competitions()
        )
    }
    for path, season, league_id in iter_raw_fixtures(raw_root, seasons):
        payload = cast(dict[str, Any], read_json_gz(path))
        available_at = available_at_from_path(path)
        competition = names.get(league_id, f"league_{league_id}")
        _, teams = stage_competition_fixtures(
            store,
            payload,
            season,
            available_at,
            team_keys,
            competition=competition,
            league_id=league_id,
        )
        unmapped_teams.update(teams)
        count += 1
    if unmapped_players:
        sample = sorted(unmapped_players)[:20]
        _LOG.warning(
            "api_football: %d unmapped player id(s); sample=%s "
            "(see configs/api_football/id_maps.yaml)",
            len(unmapped_players),
            sample,
        )
    if unmapped_teams:
        sample = sorted(unmapped_teams)[:20]
        _LOG.warning(
            "api_football: %d unmapped team id(s); sample=%s "
            "(see configs/api_football/id_maps.yaml)",
            len(unmapped_teams),
            sample,
        )
    if unmapped_fixtures:
        sample = sorted(unmapped_fixtures)[:20]
        _LOG.warning(
            "api_football: %d injury fixture id(s) with no FPL fixture on "
            "season + team + date; sample=%s (player_injuries.fixture_id null, "
            "counted missing by the coverage check)",
            len(unmapped_fixtures),
            sample,
        )
    return count


def stage_player_injuries(
    store: DataStore,
    payload: dict[str, Any],
    season: str,
    available_at: datetime,
    player_keys: dict[int, int],
    team_keys: dict[int, int],
) -> tuple[pl.DataFrame, set[int], set[int], set[int]]:
    """Append one injuries snapshot to ``player_injuries``.

    Each row's FPL ``fixture_id`` is mapped from the staged ``fixtures`` in
    ``store`` on season + ``team_key`` + UTC match date (see
    ``_attach_fixture_ids``), so FPL fixtures must be staged first.

    Args:
        store: Source of staged ``fixtures``; destination for
            ``player_injuries`` (``PlayerInjuriesSchema``).
        payload: Raw ``/injuries`` JSON (``response`` list) or a bare list.
        season: Season label stored on every row.
        available_at: Capture time — PIT visibility stamp.
        player_keys: API player id → ``player_key``. Missing ids stage with
            a null ``player_key``.
        team_keys: API team id → ``team_key``. Missing ids stage with a null
            ``team_key`` (unlike Understat teams, which reject).

    Returns:
        ``(staged_frame, unmapped_player_ids, unmapped_team_ids,
        unmapped_api_fixture_ids)``. A row whose fixture does not map keeps a
        null ``fixture_id``: null is missing there (design §5.2), so the F4
        coverage check counts it against a spec that declares the column.
    """
    rows, unmapped_players, unmapped_teams = rows_from_injuries_payload(
        payload,
        season=season,
        available_at=available_at,
        player_keys=player_keys,
        team_keys=team_keys,
    )
    if not rows:
        empty = store.write("player_injuries", _empty())
        return empty, unmapped_players, unmapped_teams, set()
    typed = pl.DataFrame(rows).with_columns(
        pl.col("player_key").cast(pl.Int64()),
        pl.col("team_key").cast(pl.Int64()),
        pl.col("match_date").cast(pl.Date()),
    )
    mapped, unmapped_fixtures = _attach_fixture_ids(typed, store.read("fixtures"))
    staged = store.write("player_injuries", mapped)
    return staged, unmapped_players, unmapped_teams, unmapped_fixtures


def _attach_fixture_ids(
    injuries: pl.DataFrame, fixtures: pl.DataFrame
) -> tuple[pl.DataFrame, set[int]]:
    """Map each injury row's API fixture to its FPL ``fixture_id``.

    An API-Football injury row names one team and its fixture's kickoff. A
    club plays at most once on a match day, so ``(season, team_key, UTC
    kickoff date)`` picks one FPL fixture, double gameweeks included. Every
    staged capture of a fixture contributes its date (a rescheduled game maps
    on its old and new day); a key that matches more than one FPL fixture is
    ambiguous and left unmapped rather than guessed.

    Args:
        injuries: Injury rows with ``match_date`` and no ``fixture_id``.
        fixtures: Staged ``fixtures`` (``FixturesSchema``), all captures.

    Returns:
        ``PlayerInjuriesSchema`` columns, and the ``api_fixture_id`` of each
        row left with a null ``fixture_id``.
    """
    keys = ["season", "team_key", "match_date"]
    sides = [
        fixtures.select(
            "season",
            "fixture_id",
            pl.col(side).cast(pl.Int64()).alias("team_key"),
            pl.col("kickoff_time").dt.date().alias("match_date"),
        )
        for side in ("team_h_key", "team_a_key")
    ]
    lookup = (
        pl.concat(sides)
        .unique()
        .filter(pl.col("fixture_id").n_unique().over(keys) == 1)
        .with_columns(pl.col("fixture_id").cast(pl.Int64()))
    )
    mapped = injuries.join(lookup, on=keys, how="left", validate="m:1")
    missing = mapped.filter(pl.col("fixture_id").is_null())["api_fixture_id"]
    return mapped.select(list(POLARS_SCHEMAS["player_injuries"])), set(missing)


def rows_from_injuries_payload(
    payload: dict[str, Any] | list[Any],
    *,
    season: str,
    available_at: datetime,
    player_keys: dict[int, int],
    team_keys: dict[int, int],
) -> tuple[list[dict[str, object]], set[int], set[int]]:
    """Normalise an ``/injuries`` payload into row dicts.

    Rows carry the ``PlayerInjuriesSchema`` columns except ``fixture_id``,
    plus ``match_date`` (the fixture's UTC kickoff date, ``None`` when the
    payload gives none). ``stage_player_injuries`` maps ``fixture_id`` from
    those and drops ``match_date``.

    Args:
        payload: Full API envelope or a bare ``response`` list.
        season: FPL season label.
        available_at: Capture UTC timestamp.
        player_keys: API→FPL player map.
        team_keys: API→FPL team map.

    Returns:
        Row dicts plus the sets of unmapped API player and team ids.
    """
    entries = _response_entries(payload)
    rows: list[dict[str, object]] = []
    unmapped_players: set[int] = set()
    unmapped_teams: set[int] = set()
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        entry = cast(dict[str, Any], raw_entry)
        player = cast(dict[str, Any], entry.get("player") or {})
        team = cast(dict[str, Any], entry.get("team") or {})
        fixture = cast(dict[str, Any], entry.get("fixture") or {})
        if "id" not in player:
            continue
        api_player_id = int(player["id"])
        api_team_id = int(team["id"]) if team.get("id") is not None else None
        api_fixture_id = int(fixture["id"]) if fixture.get("id") is not None else 0
        kickoff = fixture.get("date")
        match_date = None if kickoff is None else _parse_kickoff(kickoff).date()
        player_key = player_keys.get(api_player_id)
        if player_key is None:
            unmapped_players.add(api_player_id)
        team_key: int | None = None
        if api_team_id is not None:
            team_key = team_keys.get(api_team_id)
            if team_key is None:
                unmapped_teams.add(api_team_id)
        injury_type = str(cast(object, entry.get("type") or ""))
        reason = str(cast(object, entry.get("reason") or ""))
        rows.append(
            {
                "season": season,
                "player_key": player_key,
                "api_player_id": api_player_id,
                "team_key": team_key,
                "api_team_id": 0 if api_team_id is None else api_team_id,
                "api_fixture_id": api_fixture_id,
                "match_date": match_date,
                "injury_type": injury_type,
                "reason": reason,
                "category": categorize_injury(injury_type, reason),
                "available_at": available_at,
                "source": _SOURCE,
            }
        )
    return rows, unmapped_players, unmapped_teams


def stage_competition_fixtures(
    store: DataStore,
    payload: dict[str, Any],
    season: str,
    available_at: datetime,
    team_keys: dict[int, int],
    *,
    competition: str,
    league_id: int,
) -> tuple[pl.DataFrame, set[int]]:
    """Append one cup/Europe fixtures snapshot to ``competition_fixtures``.

    Only fixtures with at least one mapped EPL ``team_key`` are kept — pure
    non-EPL ties are dropped so the table stays minutes-relevant.

    Args:
        store: Destination for ``competition_fixtures``.
        payload: Raw ``/fixtures`` JSON (``response`` list) or a bare list.
        season: Season label stored on every row.
        available_at: Capture time — PIT visibility stamp.
        team_keys: API team id → ``team_key``.
        competition: Stable competition label (e.g. ``ucl``).
        league_id: API-Football league id.

    Returns:
        ``(staged_frame, unmapped_team_ids)``.
    """
    rows, unmapped_teams = rows_from_fixtures_payload(
        payload,
        season=season,
        available_at=available_at,
        team_keys=team_keys,
        competition=competition,
        league_id=league_id,
    )
    frame = pl.DataFrame(rows) if rows else _empty_competition_fixtures()
    if not rows:
        return store.write("competition_fixtures", frame), unmapped_teams
    typed = frame.with_columns(
        pl.col("team_h_key").cast(pl.Int64()),
        pl.col("team_a_key").cast(pl.Int64()),
    )
    return store.write("competition_fixtures", typed), unmapped_teams


def rows_from_fixtures_payload(
    payload: dict[str, Any] | list[Any],
    *,
    season: str,
    available_at: datetime,
    team_keys: dict[int, int],
    competition: str,
    league_id: int,
) -> tuple[list[dict[str, object]], set[int]]:
    """Normalise an ``/fixtures`` payload into staged row dicts.

    Args:
        payload: Full API envelope or a bare ``response`` list.
        season: FPL season label.
        available_at: Capture UTC timestamp.
        team_keys: API→FPL team map.
        competition: Stable competition label.
        league_id: API-Football league id stored on each row.

    Returns:
        Row dicts (EPL-involved only) plus unmapped API team ids seen.
    """
    entries = _response_entries(payload)
    rows: list[dict[str, object]] = []
    unmapped_teams: set[int] = set()
    for raw_entry in entries:
        if not isinstance(raw_entry, dict):
            continue
        entry = cast(dict[str, Any], raw_entry)
        fixture = cast(dict[str, Any], entry.get("fixture") or {})
        teams = cast(dict[str, Any], entry.get("teams") or {})
        home = cast(dict[str, Any], teams.get("home") or {})
        away = cast(dict[str, Any], teams.get("away") or {})
        if fixture.get("id") is None:
            continue
        api_fixture_id = int(fixture["id"])
        kickoff_raw = fixture.get("date")
        if kickoff_raw is None:
            continue
        kickoff = _parse_kickoff(kickoff_raw)
        api_team_h_id = int(home["id"]) if home.get("id") is not None else 0
        api_team_a_id = int(away["id"]) if away.get("id") is not None else 0
        team_h_key = team_keys.get(api_team_h_id) if api_team_h_id else None
        team_a_key = team_keys.get(api_team_a_id) if api_team_a_id else None
        if api_team_h_id and team_h_key is None:
            unmapped_teams.add(api_team_h_id)
        if api_team_a_id and team_a_key is None:
            unmapped_teams.add(api_team_a_id)
        if team_h_key is None and team_a_key is None:
            continue
        rows.append(
            {
                "season": season,
                "api_fixture_id": api_fixture_id,
                "competition": competition,
                "league_id": league_id,
                "team_h_key": team_h_key,
                "team_a_key": team_a_key,
                "api_team_h_id": api_team_h_id,
                "api_team_a_id": api_team_a_id,
                "kickoff_time": kickoff,
                "available_at": available_at,
                "source": _SOURCE,
            }
        )
    return rows, unmapped_teams


def _parse_kickoff(value: object) -> datetime:
    """Parse an API-Football fixture ``date`` string as UTC."""
    text = str(value)
    parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _response_entries(payload: dict[str, Any] | list[Any]) -> list[object]:
    if isinstance(payload, list):
        return cast(list[object], payload)
    response = payload.get("response", [])
    if isinstance(response, list):
        return cast(list[object], response)
    raise ValueError("API-Football payload response must be a list")


def _int_map(value: object, label: str) -> dict[int, int]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{label} map must be a mapping")
    mapping = cast(dict[object, object], value)
    out: dict[int, int] = {}
    for key, mapped in mapping.items():
        out[int(cast(Any, key))] = int(cast(Any, mapped))
    return out


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=POLARS_SCHEMAS["player_injuries"])


def _empty_competition_fixtures() -> pl.DataFrame:
    return pl.DataFrame(schema=POLARS_SCHEMAS["competition_fixtures"])
