"""Stage The Odds API EPL captures into ``match_odds``.

Each raw capture (``scripts/fetch_the_odds_api.py``) is the verbatim body of
one ``/v4/sports/soccer_epl/odds`` call: a JSON list of upcoming events, each
with per-bookmaker ``h2h`` (1X2) and ``totals`` markets. Staging writes one
``odds_kind=prematch_captured`` row per event that kicks off after the capture,
with ``available_at`` = the capture's ``captured_at`` and
``source=the_odds_api``.

Prices are the mean across bookmakers, like football-data's ``Avg*`` columns.
1X2 averages only bookmakers that price all three outcomes; O/U 2.5 averages
only bookmakers whose totals line is exactly 2.5 (null when none is). These
rows share ``match_odds`` with football-data ``fixtures.csv`` rows of the same
kind, so ``PITView.latest`` returns the newest line seen from either source.
"""

from __future__ import annotations

import gzip
import json
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl

from fplt.data.football_data import attach_fixture_ids, load_team_names
from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS

_LOG = logging.getLogger(__name__)
SOURCE = "the_odds_api"
_KIND = "prematch_captured"
_STAMP = "%Y-%m-%dT%H-%M-%SZ"
_TOTALS_POINT = 2.5
_TEAM_MAP = (
    Path(__file__).resolve().parents[3] / "configs" / "the_odds_api" / "team_names.yaml"
)


class OddsApiUnknownTeamError(KeyError):
    """A The Odds API team name has no ``team_key`` in the name map."""

    def __init__(self, team: str) -> None:
        """Record ``team`` and the message naming it."""
        super().__init__(
            f"the_odds_api team {team!r} has no team_key "
            "(add it to configs/the_odds_api/team_names.yaml)"
        )
        self.team = team


def default_team_map_path() -> Path:
    """Repo-root path to ``configs/the_odds_api/team_names.yaml``."""
    return _TEAM_MAP


def load_odds_api_team_names(path: Path | None = None) -> dict[str, int]:
    """Load the The Odds API team name → ``team_key`` map (same YAML shape)."""
    return load_team_names(path if path is not None else _TEAM_MAP)


def iter_raw_captures(raw_root: Path) -> list[tuple[Path, str, datetime]]:
    """List captures ``(path, season, captured_at)`` under ``raw/the_odds_api``.

    Returns:
        Captures sorted oldest first.

    Raises:
        ValueError: A ``captured_at=`` folder is not a full UTC stamp.
    """
    base = raw_root / SOURCE
    if not base.exists():
        return []
    found: list[tuple[Path, str, datetime]] = []
    for path in base.glob("season=*/captured_at=*/odds.json.gz"):
        season = path.parents[1].name.removeprefix("season=")
        stamp = path.parent.name.removeprefix("captured_at=")
        captured = datetime.strptime(stamp, _STAMP).replace(tzinfo=UTC)
        found.append((path, season, captured))
    found.sort(key=lambda item: (item[2], item[0].as_posix()))
    return found


def _mean(values: list[float]) -> float | None:
    """Mean rounded to 4 dp (stable values for unchanged-recapture collapse)."""
    return None if not values else round(sum(values) / len(values), 4)


def _book_prices(
    bookmaker: Mapping[str, Any], home: str, away: str
) -> tuple[tuple[float, float, float] | None, tuple[float, float] | None]:
    """One bookmaker's ``(home, draw, away)`` and O/U 2.5 ``(over, under)``."""
    triple: tuple[float, float, float] | None = None
    totals: tuple[float, float] | None = None
    for market in cast(list[dict[str, Any]], bookmaker.get("markets") or []):
        outcomes = cast(list[dict[str, Any]], market.get("outcomes") or [])
        if market.get("key") == "h2h":
            by_name = {str(o.get("name")): o.get("price") for o in outcomes}
            prices = (by_name.get(home), by_name.get("Draw"), by_name.get(away))
            if all(isinstance(p, int | float) and p > 1.0 for p in prices):
                h, d, a = (float(cast(float, p)) for p in prices)
                triple = (h, d, a)
        elif market.get("key") == "totals":
            line = {
                str(o.get("name")): o.get("price")
                for o in outcomes
                if o.get("point") == _TOTALS_POINT
            }
            over, under = line.get("Over"), line.get("Under")
            if all(isinstance(p, int | float) and p > 1.0 for p in (over, under)):
                totals = (float(cast(float, over)), float(cast(float, under)))
    return triple, totals


def parse_capture(
    events: list[dict[str, Any]],
    season: str,
    team_keys: Mapping[str, int],
    captured_at: datetime,
) -> pl.DataFrame:
    """Turn one capture's events into ``MatchOddsSchema`` rows.

    Keeps events that kick off after ``captured_at`` (the endpoint also lists
    live matches, whose in-play prices are not pre-match) and that at least
    one bookmaker prices on all three 1X2 outcomes.

    Args:
        events: The capture's decoded JSON list.
        season: FPL season label from the capture path.
        team_keys: The Odds API team name → ``team_key``.
        captured_at: Aware UTC capture time (becomes ``available_at``).

    Returns:
        ``MatchOddsSchema`` frame (possibly empty), ``fixture_id`` null.

    Raises:
        OddsApiUnknownTeamError: An event names a team missing from the map.
        ValueError: An event has no team names or no ``commence_time``.
    """
    rows: list[dict[str, Any]] = []
    for event in events:
        home, away = event.get("home_team"), event.get("away_team")
        if not isinstance(home, str) or not isinstance(away, str):
            raise ValueError(f"the_odds_api event {event.get('id')!r} has no teams")
        for name in (home, away):
            if name not in team_keys:
                raise OddsApiUnknownTeamError(name)
        raw_kickoff = event.get("commence_time")
        if not isinstance(raw_kickoff, str):
            raise ValueError(f"the_odds_api event {event.get('id')!r} has no kickoff")
        kickoff = datetime.fromisoformat(raw_kickoff).astimezone(UTC)
        if kickoff <= captured_at:
            continue
        triples: list[tuple[float, float, float]] = []
        totals: list[tuple[float, float]] = []
        for book in cast(list[dict[str, Any]], event.get("bookmakers") or []):
            triple, total = _book_prices(book, home, away)
            if triple is not None:
                triples.append(triple)
            if total is not None:
                totals.append(total)
        if not triples:
            continue
        rows.append(
            {
                "season": season,
                "fixture_id": None,
                "team_h_key": team_keys[home],
                "team_a_key": team_keys[away],
                "kickoff_time": kickoff,
                "home_odds": _mean([t[0] for t in triples]),
                "draw_odds": _mean([t[1] for t in triples]),
                "away_odds": _mean([t[2] for t in triples]),
                "over_25_odds": _mean([t[0] for t in totals]),
                "under_25_odds": _mean([t[1] for t in totals]),
                "odds_kind": _KIND,
                "available_at": captured_at,
                "source": SOURCE,
            }
        )
    return pl.DataFrame(rows, schema=POLARS_SCHEMAS["match_odds"])


def read_capture(path: Path) -> list[dict[str, Any]]:
    """Decode one ``odds.json.gz`` capture.

    Raises:
        ValueError: The body is not a JSON list.
    """
    body: object = json.loads(gzip.decompress(path.read_bytes()))
    if not isinstance(body, list):
        raise ValueError(f"{path} is not a JSON list of events")
    return cast(list[dict[str, Any]], body)


def ingest_the_odds_api(
    store: DataStore,
    raw_root: Path,
    team_keys: Mapping[str, int],
    *,
    until: datetime | None = None,
    skipped: list[tuple[Path, str]] | None = None,
) -> int:
    """Stage every raw The Odds API capture into ``match_odds``.

    Args:
        store: Destination ``DataStore`` (its ``fixtures`` fill ``fixture_id``).
        raw_root: ``$FPLT_DATA_DIR/raw``.
        team_keys: The Odds API team name → ``team_key``.
        until: Optional capture bound (curate's full rebuild): captures stamped
            after it are left out.
        skipped: When given, a capture naming an unmapped team is skipped and
            ``(path, team)`` appended instead of raising (curate degrades).

    Returns:
        Number of captures consumed (skipped excluded).

    Raises:
        OddsApiUnknownTeamError: An unmapped team and ``skipped`` is ``None``.
    """
    count = 0
    for path, season, captured in iter_raw_captures(raw_root):
        if until is not None and captured > until:
            continue
        try:
            frame = parse_capture(read_capture(path), season, team_keys, captured)
        except OddsApiUnknownTeamError as exc:
            if skipped is None:
                raise
            skipped.append((path, exc.team))
            continue
        if not frame.is_empty():
            frame = attach_fixture_ids(frame, store.read("fixtures"))
            store.write("match_odds", frame)
        count += 1
    _LOG.info("the_odds_api: staged %d capture(s) into match_odds", count)
    return count
