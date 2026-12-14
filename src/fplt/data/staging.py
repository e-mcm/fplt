"""Turn raw FPL API payloads into staged frames.

Schedule rows are published at ``captured_at`` for that snapshot. A later
snapshot that rearranges kickoff/gw keeps a new row with its own
``available_at``, so earlier deadlines still see the pre-rearrangement
schedule. Result rows are published at the capture where ``data_checked``
is true. Opta ``expected_goals`` / ``expected_assists`` /
``expected_goal_involvements`` / ``expected_goals_conceded`` stage onto
``player_fixture_stats`` with that same ``available_at``. Crowd transfers
for the next gameweek (``transfers_in_event`` / ``transfers_out_event`` /
``selected_by_percent``) stage onto ``player_transfers`` at ``captured_at``.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, cast

import polars as pl

from fplt.data.invariants import (
    StagingInvariantError,
    check_fixture_minutes,
    check_rows_sum_to_total,
)

_POSITION = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


class BootstrapTransfersError(ValueError):
    """A bootstrap snapshot with a next gameweek lacks crowd-transfer fields."""


class EventLiveExplainError(StagingInvariantError):
    """An ``explain`` breakdown does not add up to the gameweek ``stats``."""


class MissingPlayerCodeError(ValueError):
    """A live element has no staged ``code`` to use as ``player_key``."""


def _utc(value: str | datetime) -> datetime:
    if isinstance(value, datetime):
        return value.astimezone(UTC)
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


def _team_code(teams: list[dict[str, Any]]) -> dict[int, int]:
    return {int(team["id"]): int(team["code"]) for team in teams}


def stage_bootstrap(
    bootstrap: dict[str, Any],
    fixtures: list[dict[str, Any]],
    captured_at: datetime,
    season: str,
    source: str = "fpl_api",
) -> dict[str, pl.DataFrame]:
    """Stage one bootstrap snapshot and its fixture list."""
    moment = captured_at.astimezone(UTC)
    codes = _team_code(bootstrap.get("teams", []))
    players = _players(bootstrap, codes, moment, season, source)
    teams = _teams(bootstrap, moment, season, source)
    gameweeks = _gameweeks(bootstrap, moment, season, source)
    status = _status(bootstrap, moment, season, source)
    fixture_frame = _fixtures(fixtures, codes, moment, season, source, bootstrap)
    return {
        "players": players,
        "teams": teams,
        "gameweeks": gameweeks,
        "player_status": status,
        "fixtures": fixture_frame,
        "player_transfers": _transfers(bootstrap, moment, season, source),
    }


def stage_event_live(
    payload: dict[str, Any],
    season: str,
    gw: int,
    available_at: datetime,
    element_to_player: dict[int, int],
    source: str = "fpl_api",
) -> pl.DataFrame:
    """Stage per-player fixture stats from ``event/{gw}/live``.

    ``stats`` is the player's whole-gameweek total and ``explain`` has one
    entry per fixture. With one fixture the row is ``stats``. In a double
    gameweek each fixture row carries that fixture's share, and the rows sum
    to ``stats``: ``minutes`` and ``total_points`` come from the fixture's
    ``explain`` entry, and so does every stat it lists. ``explain`` lists a
    stat only where it scored points, so whatever a stat has left over
    (always the case for ``bps``, ICT, ``expected_*``, ``starts`` and the
    defensive counts) is exact when the player played one of the fixtures and
    is otherwise split by minutes share (see ``_split_by_minutes``).

    Returns:
        ``PlayerFixtureStatsSchema`` rows.

    Raises:
        MissingPlayerCodeError: ``element_id`` is not in ``element_to_player``.
            The element id is not stored as ``player_key``.
        EventLiveExplainError: ``explain`` does not add up to ``stats``. A
            double gameweek lacks minutes, or its minutes, points or a listed
            stat disagree. A one-fixture breakdown's minutes or points disagree.
        StagingInvariantError: The fixture rows do not sum to ``stats``, or a
            row has more than ``MAX_FIXTURE_MINUTES`` minutes.
    """
    rows: list[dict[str, Any]] = []
    for element in payload.get("elements", []):
        element_id = int(element["id"])
        try:
            player_key = element_to_player[element_id]
        except KeyError as exc:
            raise MissingPlayerCodeError(
                f"player_fixture_stats {season} GW{gw}: element={element_id} has no "
                "player_key in staged players (refusing to use the element id)"
            ) from exc
        total = _live_row(element.get("stats", {}))
        explains = cast(list[dict[str, Any]], element.get("explain") or [])
        where = f"player_fixture_stats {season} gw={gw} element={element_id}"
        if len(explains) > 1:
            shares = _split_fixtures(total, explains, where)
        else:
            _check_explain(total, explains, where)
            shares = {int(item["fixture"]): total for item in explains} or {0: total}
        check_rows_sum_to_total(shares, total, where)
        for fixture_id, share in shares.items():
            rows.append(
                {
                    "season": season,
                    "gw": gw,
                    "player_key": player_key,
                    "fixture_id": fixture_id,
                    **share,
                    "available_at": available_at.astimezone(UTC),
                    "source": source,
                }
            )
    if not rows:
        from fplt.schemas.staged import POLARS_SCHEMAS

        return pl.DataFrame(schema=POLARS_SCHEMAS["player_fixture_stats"])
    frame = pl.DataFrame(rows).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )
    check_fixture_minutes(frame, "player_fixture_stats")
    return frame


def _players(
    bootstrap: dict[str, Any],
    codes: dict[int, int],
    moment: datetime,
    season: str,
    source: str,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for element in bootstrap.get("elements", []):
        rows.append(
            {
                "season": season,
                "player_key": int(element["code"]),
                "element_id": int(element["id"]),
                "team_key": codes[int(element["team"])],
                "position": _POSITION[int(element["element_type"])],
                "web_name": str(element.get("web_name", "")),
                "available_at": moment,
                "source": source,
            }
        )
    return pl.DataFrame(rows).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def _teams(
    bootstrap: dict[str, Any], moment: datetime, season: str, source: str
) -> pl.DataFrame:
    rows = [
        {
            "season": season,
            "team_key": int(team["code"]),
            "team_id": int(team["id"]),
            "name": str(team["name"]),
            "short_name": str(team.get("short_name", "")),
            "available_at": moment,
            "source": source,
        }
        for team in bootstrap.get("teams", [])
    ]
    return pl.DataFrame(rows).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC"))
    )


def _gameweeks(
    bootstrap: dict[str, Any], moment: datetime, season: str, source: str
) -> pl.DataFrame:
    rows = [
        {
            "season": season,
            "gw": int(event["id"]),
            "deadline_time": _utc(str(event["deadline_time"])),
            "finished": bool(event.get("finished", False)),
            "data_checked": bool(event.get("data_checked", False)),
            "available_at": moment,
            "source": source,
        }
        for event in bootstrap.get("events", [])
    ]
    return pl.DataFrame(rows).with_columns(
        pl.col("deadline_time").cast(pl.Datetime("us", "UTC")),
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
    )


def _status(
    bootstrap: dict[str, Any], moment: datetime, season: str, source: str
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for element in bootstrap.get("elements", []):
        chance_next = element.get("chance_of_playing_next_round")
        chance_this = element.get("chance_of_playing_this_round")
        ep = element.get("ep_next")
        order = element.get("penalties_order")
        corners_order = element.get("corners_and_indirect_freekicks_order")
        freekick_order = element.get("direct_freekicks_order")
        news_added = element.get("news_added")
        rows.append(
            {
                "season": season,
                "player_key": int(element["code"]),
                "status": str(element.get("status", "a")),
                "news": str(element.get("news") or ""),
                "news_added": (
                    _utc(str(news_added)) if news_added not in (None, "") else None
                ),
                "price": int(element.get("now_cost", 0)),
                "ep_next": float(ep) if ep not in (None, "") else None,
                "chance_of_playing": (
                    float(chance_next) if chance_next is not None else None
                ),
                "chance_of_playing_this_round": (
                    float(chance_this) if chance_this is not None else None
                ),
                "penalties_order": (int(order) if order not in (None, "") else None),
                "corners_and_indirect_freekicks_order": (
                    int(corners_order) if corners_order not in (None, "") else None
                ),
                "direct_freekicks_order": (
                    int(freekick_order) if freekick_order not in (None, "") else None
                ),
                "available_at": moment,
                "source": source,
            }
        )
    if not rows:
        from fplt.schemas.staged import POLARS_SCHEMAS

        return pl.DataFrame(schema=POLARS_SCHEMAS["player_status"])
    return pl.DataFrame(rows).with_columns(
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        pl.col("news_added").cast(pl.Datetime("us", "UTC")),
        pl.col("penalties_order").cast(pl.Int64),
    )


def _next_event(bootstrap: dict[str, Any]) -> int | None:
    """Id of the event flagged ``is_next``, or ``None`` (season over)."""
    for event in bootstrap.get("events", []):
        if event.get("is_next"):
            return int(event["id"])
    return None


def _transfers(
    bootstrap: dict[str, Any], moment: datetime, season: str, source: str
) -> pl.DataFrame:
    """Stage crowd transfers into the next gameweek, as seen at ``moment``.

    ``transfers_in_event`` / ``transfers_out_event`` count moves made since the
    last deadline, which FPL credits to the ``is_next`` event, so ``gw`` is
    that event and the row is visible from ``captured_at`` (the counts so far,
    never the final ones). ``selected`` rebuilds a manager count from the
    one-decimal ``selected_by_percent`` share of ``total_players``. A snapshot
    with no next event (season over) stages nothing.

    Raises:
        BootstrapTransfersError: A next event exists but ``total_players`` is
            not positive or an element lacks a transfer field.
    """
    from fplt.schemas.staged import POLARS_SCHEMAS

    gw = _next_event(bootstrap)
    if gw is None:
        return pl.DataFrame(schema=POLARS_SCHEMAS["player_transfers"])
    where = f"bootstrap {season} captured_at={moment.isoformat()} gw={gw}"
    try:
        total = int(bootstrap["total_players"])
    except (KeyError, TypeError, ValueError) as exc:
        raise BootstrapTransfersError(f"{where}: no total_players") from exc
    if total <= 0:
        raise BootstrapTransfersError(f"{where}: total_players={total}")
    rows: list[dict[str, Any]] = []
    for element in bootstrap.get("elements", []):
        try:
            moved_in = int(element["transfers_in_event"])
            moved_out = int(element["transfers_out_event"])
            share = float(element["selected_by_percent"])
        except (KeyError, TypeError, ValueError) as exc:
            raise BootstrapTransfersError(
                f"{where}: element code={element.get('code')} lacks a transfer field"
            ) from exc
        rows.append(
            {
                "season": season,
                "gw": gw,
                "player_key": int(element["code"]),
                "transfers_in": moved_in,
                "transfers_out": moved_out,
                "transfers_balance": moved_in - moved_out,
                "selected": round(share / 100 * total),
                "available_at": moment,
                "source": source,
            }
        )
    return pl.DataFrame(rows, schema=POLARS_SCHEMAS["player_transfers"])


def _fixtures(
    fixtures: list[dict[str, Any]],
    codes: dict[int, int],
    moment: datetime,
    season: str,
    source: str,
    bootstrap: dict[str, Any],
) -> pl.DataFrame:
    checked = {
        int(event["id"]): bool(event.get("data_checked", False))
        for event in bootstrap.get("events", [])
    }
    rows: list[dict[str, Any]] = []
    for fixture in fixtures:
        gw = fixture.get("event")
        if gw is None:
            continue
        kickoff = _utc(str(fixture["kickoff_time"]))
        finished = bool(fixture.get("finished", False))
        # Scores stay null until the gameweek is data-checked, so a view taken
        # at the deadline cannot see the result from this same snapshot.
        scores_visible = checked.get(int(gw), False)
        home = fixture.get("team_h_score")
        away = fixture.get("team_a_score")
        home_score = int(home) if scores_visible and home is not None else None
        away_score = int(away) if scores_visible and away is not None else None
        rows.append(
            {
                "season": season,
                "fixture_id": int(fixture["id"]),
                "gw": int(gw),
                "team_h_key": codes[int(fixture["team_h"])],
                "team_a_key": codes[int(fixture["team_a"])],
                "kickoff_time": kickoff,
                "team_h_score": home_score,
                "team_a_score": away_score,
                "finished": finished and scores_visible,
                "available_at": moment,
                "source": source,
            }
        )
    frame = pl.DataFrame(rows)
    return frame.with_columns(
        pl.col("kickoff_time").cast(pl.Datetime("us", "UTC")),
        pl.col("available_at").cast(pl.Datetime("us", "UTC")),
        pl.col("team_h_score").cast(pl.Int64),
        pl.col("team_a_score").cast(pl.Int64),
    )


_LIVE_FLOATS = ("influence", "creativity", "threat")
_LIVE_OPTIONAL = (
    "expected_goals",
    "expected_assists",
    "expected_goal_involvements",
    "expected_goals_conceded",
)
# At most one per fixture, so a leftover goes to the fixtures played longest.
_LIVE_FLAGS = ("clean_sheets", "starts")


def _live_row(stats: dict[str, Any]) -> dict[str, Any]:
    """Parse one FPL live ``stats`` dict into the staged stat columns."""
    return {
        "minutes": int(stats.get("minutes", 0)),
        "total_points": int(stats.get("total_points", 0)),
        "goals_scored": int(stats.get("goals_scored", 0)),
        "assists": int(stats.get("assists", 0)),
        "clean_sheets": int(stats.get("clean_sheets", 0)),
        "goals_conceded": int(stats.get("goals_conceded", 0)),
        "saves": int(stats.get("saves", 0)),
        "bonus": int(stats.get("bonus", 0)),
        "yellow_cards": int(stats.get("yellow_cards", 0)),
        "red_cards": int(stats.get("red_cards", 0)),
        "own_goals": int(stats.get("own_goals", 0)),
        "penalties_saved": int(stats.get("penalties_saved", 0)),
        "penalties_missed": int(stats.get("penalties_missed", 0)),
        "starts": int(stats.get("starts", 0)),
        "influence": _stat_float(stats, "influence"),
        "creativity": _stat_float(stats, "creativity"),
        "threat": _stat_float(stats, "threat"),
        "bps": int(float(stats.get("bps") or 0)),
        "clearances_blocks_interceptions": int(
            stats.get("clearances_blocks_interceptions") or 0
        ),
        "tackles": int(stats.get("tackles") or 0),
        "recoveries": int(stats.get("recoveries") or 0),
        "defensive_contribution": int(stats.get("defensive_contribution") or 0),
        "expected_goals": _optional_stat_float(stats, "expected_goals"),
        "expected_assists": _optional_stat_float(stats, "expected_assists"),
        "expected_goal_involvements": _optional_stat_float(
            stats, "expected_goal_involvements"
        ),
        "expected_goals_conceded": _optional_stat_float(
            stats, "expected_goals_conceded"
        ),
    }


def _check_explain(
    total: dict[str, Any], explains: list[dict[str, Any]], where: str
) -> None:
    """Raise unless a one-fixture ``explain`` agrees with ``stats``.

    ``explain`` is FPL's own points breakdown, so it is an independent check
    on the row: its points sum to ``total_points`` and its minutes equal
    ``minutes``. An entry without a ``stats`` list has nothing to compare.

    Raises:
        EventLiveExplainError: Naming table, season, GW, element and values.
    """
    for item in explains:
        entries = cast(list[dict[str, Any]], item.get("stats") or [])
        if not entries:
            continue
        found = {
            "total_points": sum(int(e["points"]) for e in entries),
            "minutes": sum(
                int(e["value"]) for e in entries if e["identifier"] == "minutes"
            ),
        }
        for name, value in found.items():
            if value != total[name]:
                raise EventLiveExplainError(
                    f"{where}: explain {name} {value} for fixture "
                    f"{int(item['fixture'])} is not the stats {name} {total[name]}"
                )


def _split_fixtures(
    total: dict[str, Any], explains: list[dict[str, Any]], where: str
) -> dict[int, dict[str, Any]]:
    """Split a double-gameweek ``stats`` total into one row per fixture.

    Raises:
        EventLiveExplainError: See ``stage_event_live``.
    """
    listed: dict[int, dict[str, int]] = {}
    points: dict[int, int] = {}
    for item in explains:
        fixture_id = int(item["fixture"])
        entries = cast(list[dict[str, Any]], item.get("stats") or [])
        listed[fixture_id] = {str(e["identifier"]): int(e["value"]) for e in entries}
        points[fixture_id] = sum(int(e["points"]) for e in entries)
        if "minutes" not in listed[fixture_id]:
            raise EventLiveExplainError(
                f"{where}: explain for fixture {fixture_id} has no minutes"
            )
    minutes = {fixture_id: stats["minutes"] for fixture_id, stats in listed.items()}
    for name, parts in (("minutes", minutes), ("total_points", points)):
        if sum(parts.values()) != total[name]:
            raise EventLiveExplainError(
                f"{where}: explain {name} {parts} do not sum to {total[name]}"
            )
    rows: dict[int, dict[str, Any]] = {
        fixture_id: {"minutes": minutes[fixture_id], "total_points": points[fixture_id]}
        for fixture_id in listed
    }
    for name, value in total.items():
        if name in ("minutes", "total_points"):
            continue
        if value is None or name in _LIVE_FLOATS or name in _LIVE_OPTIONAL:
            # No minutes to weigh by: the lowest fixture id holds the value.
            played = sum(minutes.values())
            weight = minutes if played else {min(listed): 1}
            for fixture_id in listed:
                rows[fixture_id][name] = (
                    None
                    if value is None
                    else value * weight.get(fixture_id, 0) / (played or 1)
                )
            continue
        known = {fixture_id: listed[fixture_id].get(name, 0) for fixture_id in listed}
        left = value - sum(known.values())
        if name != "bps" and left < 0:
            raise EventLiveExplainError(
                f"{where}: explain {name} {known} exceed the total {value}"
            )
        extra = _split_by_minutes(left, minutes, known, flag=name in _LIVE_FLAGS)
        for fixture_id in listed:
            rows[fixture_id][name] = known[fixture_id] + extra[fixture_id]
    return rows


def _split_by_minutes(
    left: int, minutes: dict[int, int], known: dict[int, int], *, flag: bool
) -> dict[int, int]:
    """Share an integer leftover across fixtures by minutes played.

    The live payload does not say which fixture a leftover belongs to, so this
    is exact only when one fixture has all the minutes. Otherwise it is an
    approximation that keeps the gameweek total: a flag stat gives one to each
    fixture not already holding it, longest played first; a count goes by
    minutes share, largest remainder first. Ties go to the lower fixture id.
    """
    order = sorted(minutes, key=lambda fixture_id: (-minutes[fixture_id], fixture_id))
    extra = dict.fromkeys(minutes, 0)
    played = sum(minutes.values())
    if flag or not played:
        free = [f for f in order if not (flag and known[f])] or order
        for index in range(abs(left)):
            extra[free[index % len(free)]] += 1 if left > 0 else -1
        return extra
    sign = 1 if left >= 0 else -1
    exact = {f: abs(left) * minutes[f] / played for f in minutes}
    for fixture_id in minutes:
        extra[fixture_id] = sign * int(exact[fixture_id])
    short = abs(left) - sum(abs(v) for v in extra.values())
    by_fraction = sorted(order, key=lambda f: -(exact[f] - int(exact[f])))
    for fixture_id in by_fraction[:short]:
        extra[fixture_id] += sign
    return extra


def _stat_float(stats: dict[str, Any], key: str) -> float:
    """Parse an FPL live ``stats`` field that may be a string or number."""
    value = stats.get(key, 0)
    if value is None or value == "":
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _optional_stat_float(stats: dict[str, Any], key: str) -> float | None:
    """Parse an optional FPL live float, or ``None`` when the key is absent."""
    if key not in stats:
        return None
    value = stats[key]
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None
