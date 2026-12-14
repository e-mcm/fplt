"""Synthetic staged seasons for contract tests. No network and no real FPL dumps."""

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import polars as pl

from fplt.data.store import DataStore
from fplt.schemas.staged import POLARS_SCHEMAS
from fplt.types import GWKey

_START = datetime(2024, 8, 1, tzinfo=UTC)
_DEADLINE_GW1 = datetime(2024, 8, 16, 17, tzinfo=UTC)
_KICKOFF_GW1 = datetime(2024, 8, 17, 14, tzinfo=UTC)
_DEADLINE_GW2 = datetime(2024, 8, 23, 17, tzinfo=UTC)
_KICKOFF_GW2 = datetime(2024, 8, 24, 14, tzinfo=UTC)


@contextmanager
def uncollapsed_writes() -> Iterator[None]:
    """Write staged tables as pre-D2 staging did (no collapse of unchanged copies).

    Curated builds before ``STAGING_VERSION`` 3 still hold restaged
    ``player_fixture_stats`` copies (#609), and readers plus the store audit
    must keep handling them; tests that model that history write inside this.
    """
    with patch.dict("fplt.data.store.COLLAPSE_UNCHANGED_KEYS", {}, clear=True):
        yield


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    exprs = [
        pl.col(name).cast(pl.Datetime("us", "UTC"))
        for name, dtype in frame.schema.items()
        if isinstance(dtype, pl.Datetime)
    ]
    return frame.with_columns(exprs) if exprs else frame


def build_league(root: DataStore) -> DataStore:
    """Two clubs, one gameweek of results, and one future gameweek."""
    season = "2024-25"
    root.write(
        "teams",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season],
                    "team_key": [3, 7],
                    "team_id": [1, 2],
                    "name": ["Arsenal", "Spurs"],
                    "short_name": ["ARS", "TOT"],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    root.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season],
                    "player_key": [100, 200],
                    "element_id": [10, 20],
                    "team_key": [3, 7],
                    "position": ["MID", "FWD"],
                    "web_name": ["A", "B"],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    result_at = _KICKOFF_GW1 + timedelta(hours=3)
    # GW1 is checked only once its results land, so the GW1 deadline does not
    # see it as finished (F4 coverage scopes follow data_checked).
    root.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season, season],
                    "gw": [1, 1, 2],
                    "deadline_time": [_DEADLINE_GW1, _DEADLINE_GW1, _DEADLINE_GW2],
                    "finished": [False, True, False],
                    "data_checked": [False, True, False],
                    "available_at": [_START, result_at, _START],
                    "source": ["fpl_api", "fpl_api", "fpl_api"],
                }
            )
        ),
    )
    root.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season, season],
                    "fixture_id": [1, 1, 2],
                    "gw": [1, 1, 2],
                    "team_h_key": [3, 3, 7],
                    "team_a_key": [7, 7, 3],
                    "kickoff_time": [_KICKOFF_GW1, _KICKOFF_GW1, _KICKOFF_GW2],
                    "team_h_score": [None, 2, None],
                    "team_a_score": [None, 0, None],
                    "finished": [False, True, False],
                    "available_at": [_START, result_at, _START],
                    "source": ["fpl_api", "fpl_api", "fpl_api"],
                }
            )
        ),
    )
    root.write(
        "player_status",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season],
                    "player_key": [100, 200],
                    "status": ["a", "a"],
                    "news": ["", ""],
                    "price": [100, 80],
                    "ep_next": [6.5, 4.0],
                    "chance_of_playing": [100.0, 75.0],
                    "penalties_order": [1, None],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    root.write(
        "player_fixture_stats",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season, season],
                    "gw": [1, 1, 1],
                    "player_key": [100, 200, 100],
                    "fixture_id": [1, 1, 1],
                    "minutes": [90, 90, 90],
                    "total_points": [8, 2, 40],
                    "goals_scored": [1, 0, 5],
                    "assists": [0, 0, 0],
                    "clean_sheets": [1, 0, 1],
                    "goals_conceded": [0, 2, 0],
                    "saves": [0, 0, 0],
                    "bonus": [2, 0, 3],
                    "yellow_cards": [0, 0, 0],
                    "red_cards": [0, 0, 0],
                    "own_goals": [0, 0, 0],
                    "penalties_saved": [0, 0, 0],
                    "penalties_missed": [0, 0, 0],
                    "starts": [1, 1, 1],
                    "influence": [20.0, 5.0, 80.0],
                    "creativity": [10.0, 2.0, 40.0],
                    "threat": [15.0, 1.0, 60.0],
                    "bps": [25, 5, 90],
                    "available_at": [
                        result_at,
                        result_at,
                        _DEADLINE_GW2 + timedelta(days=1),
                    ],
                    "source": ["fpl_api", "fpl_api", "fpl_api"],
                }
            )
        ),
    )
    return root


def write_test_plan_run(
    data_dir: Path,
    frame: pl.DataFrame,
    *,
    report: str | None = None,
    code_sha: str = "stub",
    deadline: datetime | None = None,
) -> str:
    """Write a plan run the way ``run_plan`` does (``runs/`` only).

    Readers resolve plans from ``runs/`` (data-model cut-over), so tests that
    need "a plan exists" must create the run. The spec is found by ``model_id``
    among ``configs/models``.

    Args:
        data_dir: Local data root.
        frame: ``PlanSchema`` rows for one model and deadline.
        report: Optional ``report.md`` body inside the plan run.
        code_sha: Unused; kept for call-site compatibility.
        deadline: Manifest deadline; defaults to a fixed 2024-08-16 UTC.

    Returns:
        The plan ``run_id``.
    """
    from fplt.models.spec import load_model_specs
    from fplt.store.runs import write_plan_run
    from fplt.types import GWKey

    _ = code_sha
    model_id = str(frame["model_id"][0])
    spec = next(s for s in load_model_specs().values() if s.model_id == model_id)
    plan_run = write_plan_run(
        data_dir,
        spec=spec,
        as_of=GWKey(str(frame["as_of_season"][0]), int(frame["as_of_gw"][0])),
        deadline_utc=deadline or datetime(2024, 8, 16, 17, 30, tzinfo=UTC),
        horizon=int(frame["step"].n_unique()),
        frame=frame,
        report_md=report,
    )
    return plan_run.run_id


def write_test_post_gw_run(
    data_dir: Path,
    *,
    run_id: str,
    season: str,
    gw: int,
    tables: Mapping[str, pl.DataFrame],
    status: str = "succeeded",
    purpose: str = "post_gw",
    model_id: str = "m",
    tags: Mapping[str, str] | None = None,
) -> Path:
    """Write a ``purpose=post_gw`` run holding ``tables`` (``<name>.parquet``).

    Season-to-date readers only count succeeded post_gw runs (newest per
    season / GW / model), so tests that seed "an earlier post_gw run" need a
    real manifest and ``_SUCCESS``, not a bare parquet under ``runs/``.

    Args:
        data_dir: Local data root.
        run_id: Run id; use ``r_<YYYYMMDDTHHMMSSZ>_...`` so newer sorts later.
        season: Season of the analysed GW.
        gw: Analysed gameweek.
        tables: File name (``.parquet`` appended when missing) to frame.
        status: ``succeeded``, ``failed`` (no ``_SUCCESS``) or ``running``
            (manifest left running, no ``_SUCCESS``: an unfinished run).
        purpose: Manifest purpose.
        model_id: Manifest model id.
        tags: Manifest tags (e.g. ``source=replay`` for a post-GW replay run).

    Returns:
        The run folder.
    """
    from fplt.schemas.manifests import AsOfDeadline
    from fplt.store.runs import RunWriter

    deadline = datetime(2024, 8, 16, 17, 30, tzinfo=UTC) + timedelta(weeks=gw - 1)
    with RunWriter(
        data_dir,
        kind="official",
        mode="live",
        run_type="eval",
        spec_hash="a" * 64,
        spec_label="test",
        model_id=model_id,
        as_of=[AsOfDeadline(season=season, gw=gw, deadline_utc=deadline)],
        horizon=1,
        purpose=purpose,
        run_id=run_id,
        code_sha="stub",
        lockfile_hash="b" * 64,
        host="test",
        auto_build_id=False,
        tags=dict(tags or {}),
    ) as writer:
        for name, frame in tables.items():
            suffix = "" if name.endswith(".parquet") else ".parquet"
            writer.write_parquet(f"{name}{suffix}", frame)
        if status == "failed":
            writer.fail()
    if status == "running":
        manifest = writer.manifest.model_copy(
            update={"status": "running", "finished_at": None}
        )
        (writer.path / "manifest.json").write_text(
            manifest.model_dump_json(), encoding="utf-8"
        )
        (writer.path / "_SUCCESS").unlink()
    return writer.path


def build_promoted_league(
    root: DataStore,
    *,
    promoted_attack: float = 0.5,
    promoted_defence: float = 1.6,
    seed: int = 7,
    played_weeks: int = 12,
    blank_weeks: int = 0,
    fixture_ids_per_season: bool = True,
) -> DataStore:
    """Two seasons of a 10-team league with one weak promoted club (team 11).

    2023-24 has teams 1..10, all of equal strength. In 2024-25 team 10 is
    replaced by team 11, whose true attack and defence multipliers are
    ``promoted_attack`` and ``promoted_defence`` (defence > 1 concedes more).
    Goals are Poisson draws from a seeded generator with home advantage 1.3.
    Only the first ``played_weeks`` gameweeks of 2024-25 are finished, and the
    promoted club has no fixtures in the first ``blank_weeks`` of them.

    Fixture ids restart at 1 each season, as FPL's do, so a join or group-by
    on ``fixture_id`` without ``season`` cross-matches seasons and shows up
    in tests. ``fixture_ids_per_season=False`` keeps counting across seasons.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    fixtures: list[dict[str, object]] = []
    gameweeks: list[dict[str, object]] = []
    fid = 0
    for season, start, teams, weak in (
        ("2023-24", datetime(2023, 8, 12, 14, tzinfo=UTC), list(range(1, 11)), None),
        ("2024-25", datetime(2024, 8, 17, 14, tzinfo=UTC), [*range(1, 10), 11], 11),
    ):
        if fixture_ids_per_season:
            fid = 0
        rounds = _round_robin(teams)
        rounds = rounds + [[(a, h) for h, a in r] for r in rounds]
        for gw, pairs in enumerate(rounds, start=1):
            kickoff = start + timedelta(days=7 * (gw - 1))
            deadline = kickoff - timedelta(hours=21)
            finished = season == "2023-24" or gw <= played_weeks
            gameweeks.append(
                {
                    "season": season,
                    "gw": gw,
                    "deadline_time": deadline,
                    "finished": finished,
                    "data_checked": finished,
                    "available_at": start - timedelta(days=30),
                    "source": "fpl_api",
                }
            )
            for home, away in pairs:
                if weak in (home, away) and gw <= blank_weeks:
                    continue
                fid += 1
                att = {h: 1.0 for h in teams}
                dfn = {h: 1.0 for h in teams}
                if weak is not None:
                    att[weak], dfn[weak] = promoted_attack, promoted_defence
                lam_h = att[home] * dfn[away] * 1.3
                lam_a = att[away] * dfn[home]
                # The schedule is visible from the start; the result lands later.
                fixtures.append(
                    {
                        "season": season,
                        "fixture_id": fid,
                        "gw": gw,
                        "team_h_key": home,
                        "team_a_key": away,
                        "kickoff_time": kickoff,
                        "team_h_score": None,
                        "team_a_score": None,
                        "finished": False,
                        "available_at": start - timedelta(days=30),
                        "source": "fpl_api",
                    }
                )
                if not finished:
                    continue
                fixtures.append(
                    {
                        "season": season,
                        "fixture_id": fid,
                        "gw": gw,
                        "team_h_key": home,
                        "team_a_key": away,
                        "kickoff_time": kickoff,
                        "team_h_score": int(rng.poisson(lam_h)) if finished else None,
                        "team_a_score": int(rng.poisson(lam_a)) if finished else None,
                        "finished": finished,
                        "available_at": kickoff + timedelta(hours=3),
                        "source": "fpl_api",
                    }
                )
    root.write("gameweeks", _utc(pl.DataFrame(gameweeks)))
    root.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                fixtures,
                schema_overrides={
                    "team_h_score": pl.Int64,
                    "team_a_score": pl.Int64,
                },
            )
        ),
    )
    return root


SQUAD_SEASON = "2024-25"
SQUAD_TEAMS = (3, 7, 11, 14)
SQUAD_PLAYED_GWS = 6
SQUAD_AS_OF = GWKey(SQUAD_SEASON, SQUAD_PLAYED_GWS + 1)
SQUAD_HORIZON = [GWKey(SQUAD_SEASON, SQUAD_PLAYED_GWS + 1), GWKey(SQUAD_SEASON, 8)]
# Slot → (position, minutes per played GW). Slots 1..11 are the usual XI,
# 12..15 the bench: one rotating sub, cameos, and a third keeper who sits.
_SQUAD_SLOTS: dict[int, tuple[str, tuple[int, ...]]] = {
    1: ("GK", (90, 90, 90, 90, 90, 90)),
    2: ("DEF", (90, 90, 90, 90, 90, 90)),
    3: ("DEF", (90, 90, 90, 90, 90, 90)),
    4: ("DEF", (90, 90, 0, 90, 90, 90)),
    5: ("DEF", (90, 75, 90, 90, 60, 90)),
    6: ("MID", (90, 90, 90, 90, 90, 90)),
    7: ("MID", (90, 90, 90, 90, 90, 90)),
    8: ("MID", (70, 90, 65, 90, 90, 80)),
    9: ("MID", (90, 0, 90, 90, 0, 90)),
    10: ("FWD", (90, 90, 90, 85, 90, 90)),
    11: ("FWD", (60, 90, 90, 90, 90, 60)),
    12: ("DEF", (0, 15, 90, 0, 30, 0)),
    13: ("MID", (20, 90, 25, 0, 90, 10)),
    14: ("FWD", (30, 0, 0, 5, 0, 30)),
    15: ("GK", (0, 0, 0, 0, 0, 0)),
}
_SQUAD_START = datetime(2024, 7, 20, tzinfo=UTC)
_SQUAD_KICKOFF_GW1 = datetime(2024, 8, 17, 14, tzinfo=UTC)


def squad_player_key(team_key: int, slot: int) -> int:
    """``player_key`` of ``slot`` (1..15) at ``team_key`` in ``build_squad_league``."""
    return team_key * 100 + slot


def _squad_kickoff(gw: int) -> datetime:
    return _SQUAD_KICKOFF_GW1 + timedelta(days=7 * (gw - 1))


def _squad_schedule() -> list[tuple[int, int, int, int]]:
    """``(fixture_id, gw, home, away)`` for GW1..9: a round robin three times."""
    rounds = _round_robin(list(SQUAD_TEAMS))
    rounds = rounds + [[(a, h) for h, a in r] for r in rounds] + rounds
    schedule: list[tuple[int, int, int, int]] = []
    for gw, pairs in enumerate(rounds, start=1):
        for index, (home, away) in enumerate(pairs):
            schedule.append((gw * 10 + index, gw, home, away))
    return schedule


def build_squad_league(root: DataStore, *, seed: int = 11) -> DataStore:
    """Four clubs with full 15-man squads, six played GWs and two to predict.

    Unlike ``build_league`` every club can field a real XI (so the hard
    eleven-starter step does not force bench players on), minutes vary by
    slot (``_SQUAD_SLOTS``: rotation, cameos, an unused keeper), and the
    optional inputs the production stack reads are present: FPL-native xG /
    xA, penalty orders, a flagged player and deadline-legal prematch odds
    for the predicted GWs. Results, goals and assists are seeded draws.

    Args:
        root: Destination store.
        seed: Seed for the goal / assist / xG draws.

    Returns:
        ``root``, for chaining. Predict at ``SQUAD_AS_OF`` over
        ``SQUAD_HORIZON``.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    season = SQUAD_SEASON
    schedule = _squad_schedule()
    last_gw = max(gw for _, gw, _, _ in schedule)
    root.write(
        "teams",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * len(SQUAD_TEAMS),
                    "team_key": list(SQUAD_TEAMS),
                    "team_id": list(range(1, len(SQUAD_TEAMS) + 1)),
                    "name": [f"Club {key}" for key in SQUAD_TEAMS],
                    "short_name": [f"C{key:02d}" for key in SQUAD_TEAMS],
                    "available_at": [_SQUAD_START] * len(SQUAD_TEAMS),
                    "source": ["fpl_api"] * len(SQUAD_TEAMS),
                }
            )
        ),
    )
    roster = [
        (squad_player_key(team, slot), team, position, minutes)
        for team in SQUAD_TEAMS
        for slot, (position, minutes) in _SQUAD_SLOTS.items()
    ]
    root.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * len(roster),
                    "player_key": [key for key, _, _, _ in roster],
                    "element_id": list(range(1, len(roster) + 1)),
                    "team_key": [team for _, team, _, _ in roster],
                    "position": [position for _, _, position, _ in roster],
                    "web_name": [f"P{key}" for key, _, _, _ in roster],
                    "available_at": [_SQUAD_START] * len(roster),
                    "source": ["fpl_api"] * len(roster),
                }
            )
        ),
    )
    gws = list(range(1, last_gw + 1))
    root.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * len(gws),
                    "gw": gws,
                    "deadline_time": [
                        _squad_kickoff(gw) - timedelta(hours=21) for gw in gws
                    ],
                    "finished": [gw <= SQUAD_PLAYED_GWS for gw in gws],
                    "data_checked": [gw <= SQUAD_PLAYED_GWS for gw in gws],
                    "available_at": [_SQUAD_START] * len(gws),
                    "source": ["fpl_api"] * len(gws),
                }
            )
        ),
    )
    fixtures: list[dict[str, object]] = []
    stats: list[dict[str, object]] = []
    own_goal_key = squad_player_key(SQUAD_TEAMS[1], 2)
    for fixture_id, gw, home, away in schedule:
        kickoff = _squad_kickoff(gw)
        base = {
            "season": season,
            "fixture_id": fixture_id,
            "gw": gw,
            "team_h_key": home,
            "team_a_key": away,
            "kickoff_time": kickoff,
            "source": "fpl_api",
        }
        fixtures.append(
            {
                **base,
                "team_h_score": None,
                "team_a_score": None,
                "finished": False,
                "available_at": _SQUAD_START,
            }
        )
        if gw > SQUAD_PLAYED_GWS:
            continue
        score = {home: int(rng.poisson(1.5)), away: int(rng.poisson(1.1))}
        result_at = kickoff + timedelta(hours=3)
        fixtures.append(
            {
                **base,
                "team_h_score": score[home],
                "team_a_score": score[away],
                "finished": True,
                "available_at": result_at,
            }
        )
        for key, team, position, minutes_by_gw in roster:
            if team not in (home, away):
                continue
            minutes = minutes_by_gw[gw - 1]
            attacking = position in ("MID", "FWD") and minutes > 0
            conceded = score[away if team == home else home]
            stats.append(
                {
                    "season": season,
                    "gw": gw,
                    "player_key": key,
                    "fixture_id": fixture_id,
                    "minutes": minutes,
                    "total_points": 2 if minutes >= 60 else int(minutes > 0),
                    "goals_scored": int(rng.poisson(0.25)) if attacking else 0,
                    "assists": int(rng.poisson(0.2)) if attacking else 0,
                    "clean_sheets": int(minutes >= 60 and conceded == 0),
                    "goals_conceded": conceded if minutes > 0 else 0,
                    "saves": int(rng.poisson(3.0)) if position == "GK" else 0,
                    "bonus": int(rng.integers(0, 2)) if minutes >= 60 else 0,
                    "yellow_cards": int(rng.random() < 0.1) if minutes > 0 else 0,
                    # One own goal, so the calibrated own-goal weight is > 0.
                    "own_goals": int(key == own_goal_key and gw == 3),
                    "starts": int(minutes >= 60),
                    "bps": int(minutes / 4),
                    "expected_goals": round(float(rng.gamma(1.0, 0.2)), 2)
                    if attacking
                    else 0.0,
                    "expected_assists": round(float(rng.gamma(1.0, 0.15)), 2)
                    if attacking
                    else 0.0,
                    "available_at": result_at,
                    "source": "fpl_api",
                }
            )
    root.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                fixtures,
                schema_overrides={
                    "team_h_score": pl.Int64,
                    "team_a_score": pl.Int64,
                },
            )
        ),
    )
    root.write("player_fixture_stats", _utc(pl.DataFrame(stats)))
    takers = {squad_player_key(team, 10) for team in SQUAD_TEAMS}
    flagged = squad_player_key(SQUAD_TEAMS[0], 4)
    keys = [key for key, _, _, _ in roster]
    root.write(
        "player_status",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * (len(keys) + 1),
                    "player_key": [*keys, flagged],
                    "status": ["a"] * len(keys) + ["d"],
                    "news": [""] * len(keys) + ["Knock - 50% chance of playing"],
                    "price": [50 + key % 100 for key in keys] + [53],
                    "ep_next": [3.0] * (len(keys) + 1),
                    "chance_of_playing": [100.0] * len(keys) + [50.0],
                    "penalties_order": [1 if key in takers else None for key in keys]
                    + [None],
                    "available_at": [_SQUAD_START] * len(keys)
                    + [_squad_kickoff(SQUAD_PLAYED_GWS) + timedelta(days=2)],
                    "source": ["fpl_api"] * (len(keys) + 1),
                }
            ),
        ),
    )
    upcoming = [row for row in schedule if row[1] > SQUAD_PLAYED_GWS]
    root.write(
        "match_odds",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * len(upcoming),
                    "fixture_id": [fid for fid, _, _, _ in upcoming],
                    "team_h_key": [home for _, _, home, _ in upcoming],
                    "team_a_key": [away for _, _, _, away in upcoming],
                    "kickoff_time": [_squad_kickoff(gw) for _, gw, _, _ in upcoming],
                    "home_odds": [2.0 + 0.3 * i for i in range(len(upcoming))],
                    "draw_odds": [3.4] * len(upcoming),
                    "away_odds": [3.8 - 0.3 * i for i in range(len(upcoming))],
                    "over_25_odds": [1.9] * len(upcoming),
                    "under_25_odds": [1.95] * len(upcoming),
                    "odds_kind": ["prematch_scheduled"] * len(upcoming),
                    "available_at": [_SQUAD_START] * len(upcoming),
                    "source": ["football_data"] * len(upcoming),
                }
            )
        ),
    )
    return root


def add_zero_minutes_player(
    root: DataStore, *, player_key: int, team_key: int, position: str = "MID"
) -> DataStore:
    """Add a squad member who never plays to a ``build_squad_league`` store.

    He has a zero-minute ``player_fixture_stats`` row for every finished
    fixture of ``team_key`` (FPL lists unused squad members that way) and is
    flagged unavailable (``status="u"``, 0% chance) from the start, so a
    minutes model must give him a point mass at zero minutes.

    Args:
        root: A store built by ``build_squad_league``.
        player_key: New ``player_key``; must not collide with the squad.
        team_key: His club.
        position: His FPL position.

    Returns:
        ``root``, for chaining.
    """
    season = SQUAD_SEASON
    root.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [season],
                    "player_key": [player_key],
                    "element_id": [player_key],
                    "team_key": [team_key],
                    "position": [position],
                    "web_name": ["Unused"],
                    "available_at": [_SQUAD_START],
                    "source": ["fpl_api"],
                }
            )
        ),
    )
    root.write(
        "player_status",
        _utc(
            pl.DataFrame(
                {
                    "season": [season],
                    "player_key": [player_key],
                    "status": ["u"],
                    "news": ["Has left the club"],
                    "price": [45],
                    "ep_next": [0.0],
                    "chance_of_playing": [0.0],
                    "available_at": [_SQUAD_START],
                    "source": ["fpl_api"],
                }
            )
        ),
    )
    played = [
        (fixture_id, gw)
        for fixture_id, gw, home, away in _squad_schedule()
        if gw <= SQUAD_PLAYED_GWS and team_key in (home, away)
    ]
    root.write(
        "player_fixture_stats",
        _utc(
            pl.DataFrame(
                {
                    "season": [season] * len(played),
                    "gw": [gw for _, gw in played],
                    "player_key": [player_key] * len(played),
                    "fixture_id": [fixture_id for fixture_id, _ in played],
                    "minutes": [0] * len(played),
                    "total_points": [0] * len(played),
                    "starts": [0] * len(played),
                    "expected_goals": [0.0] * len(played),
                    "expected_assists": [0.0] * len(played),
                    "available_at": [
                        _squad_kickoff(gw) + timedelta(hours=3) for _, gw in played
                    ],
                    "source": ["fpl_api"] * len(played),
                }
            )
        ),
    )
    return root


def add_club_move(
    root: DataStore, *, player_key: int, team_key: int, gw: int
) -> DataStore:
    """Move a ``build_squad_league`` player to ``team_key`` from gameweek ``gw``.

    Stages a second ``players`` club spell stamped at ``gw``'s deadline, the
    way vaastav staging stamps a mid-season move (design §4.5), and moves his
    stats rows from ``gw`` on to the new club's fixtures. Matches before
    ``gw`` stay with his old club.

    Args:
        root: A store built by ``build_squad_league``.
        player_key: The mover.
        team_key: His new club.
        gw: First gameweek at the new club.

    Returns:
        ``root``, for chaining.
    """
    spell = root.read("players").filter(pl.col("player_key") == player_key).head(1)
    root.write(
        "players",
        spell.with_columns(
            pl.lit(team_key, dtype=pl.Int64).alias("team_key"),
            pl.lit(root.deadline(GWKey(SQUAD_SEASON, gw))).alias("available_at"),
        ),
    )
    fixture_of = {
        week: fixture_id
        for fixture_id, week, home, away in _squad_schedule()
        if team_key in (home, away)
    }
    moved = (pl.col("player_key") == player_key) & (pl.col("gw") >= gw)
    stats = root.read("player_fixture_stats").with_columns(
        pl.when(moved)
        .then(pl.col("gw").replace_strict(fixture_of, return_dtype=pl.Int64))
        .otherwise(pl.col("fixture_id"))
        .alias("fixture_id")
    )
    # A rewrite of builder rows, not an append: the store has no update path.
    stats.write_parquet(root.path("player_fixture_stats"))
    return root


def write_staged_unvalidated(
    root: DataStore, tables: Mapping[str, pl.DataFrame]
) -> DataStore:
    """Write staged tables as parquet without ``DataStore.write``.

    ``DataStore.write`` drops exact key duplicates and collapses restaged
    copies, so metamorphic tests use this to put duplicated or reordered rows
    in front of readers the way a corrupt or pre-D2 build would.

    Args:
        root: Destination store.
        tables: Staged table name → rows, written as given.

    Returns:
        ``root``, for chaining.
    """
    for name, frame in tables.items():
        path = root.path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)
    return root


def with_duplicated_rows(frame: pl.DataFrame) -> pl.DataFrame:
    """Every row twice: an exact copy and a restaged copy one second later.

    The restaged copy has the same values and a later ``available_at`` (the
    #609 shape), so it stays visible wherever the original is, except at a
    cutoff inside that second.
    """
    later = frame.with_columns(pl.col("available_at") + timedelta(seconds=1))
    return pl.concat([frame, frame, later])


def staged_fixtures(
    rows: pl.DataFrame | Sequence[Mapping[str, object]],
    *,
    available_at: datetime = _START,
) -> pl.DataFrame:
    """Synthetic schedule rows as one staged capture each.

    Adds ``fixture_id`` (1..n in row order) and a shared ``available_at`` so
    tests that only care about ``season`` / ``gw`` / teams match the staged
    fixtures grain that ``team_fixture_counts`` dedupes on.
    """
    frame = rows if isinstance(rows, pl.DataFrame) else pl.DataFrame(rows)
    return frame.with_columns(
        pl.int_range(1, frame.height + 1, dtype=pl.Int64).alias("fixture_id"),
        pl.lit(available_at).alias("available_at"),
    )


def with_shuffled_rows(frame: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Rows in a seeded random order (``numpy.random.default_rng(seed)``)."""
    import numpy as np

    return frame[np.random.default_rng(seed).permutation(frame.height)]


def _round_robin(teams: list[int]) -> list[list[tuple[int, int]]]:
    """Single round robin by the circle method (even number of teams)."""
    ring = list(teams)
    rounds: list[list[tuple[int, int]]] = []
    for _ in range(len(ring) - 1):
        half = len(ring) // 2
        rounds.append(list(zip(ring[:half], reversed(ring[half:]), strict=True)))
        ring = [ring[0], ring[-1], *ring[1:-1]]
    return rounds


def add_recaptured_history(
    root: DataStore, *, player_key: int = 300, season: str = "2023-24"
) -> DataStore:
    """Six appearances worth 1..6 points, then recaptured like live FPL (#609).

    Appearance ``gw`` (fixture ``500 + gw``) is first seen a day after its GW.
    Every appearance is copied again at one later stamp (a full-season
    recapture), and the GW6 match five more times after that. Rolling readers
    that skip ``fplt.data.appearances.unique_appearances`` see mostly GW6.
    """
    start = datetime(2023, 8, 1, tzinfo=UTC)
    rows = [(gw, start + timedelta(days=7 * gw + 1)) for gw in range(1, 7)]
    rows += [(gw, start + timedelta(days=60)) for gw in range(1, 7)]
    rows += [(6, start + timedelta(days=61, minutes=15 * i)) for i in range(5)]
    frame = pl.DataFrame(
        {
            "season": [season] * len(rows),
            "gw": [gw for gw, _ in rows],
            "player_key": [player_key] * len(rows),
            "fixture_id": [500 + gw for gw, _ in rows],
            "minutes": [90] * len(rows),
            "total_points": [gw for gw, _ in rows],
            "available_at": [at for _, at in rows],
            "source": ["fpl_api"] * len(rows),
        }
    )
    # Pre-D2 history: staging now collapses these copies at write.
    with uncollapsed_writes():
        root.write("player_fixture_stats", _utc(frame))
    return root


def nominal_window(seasons: str | list[str], from_gw: int, to_gw: int) -> list[GWKey]:
    """Unfiltered GW keys, for fakes standing in for ``PITData.window``."""
    labels = [seasons] if isinstance(seasons, str) else seasons
    return [GWKey(season, gw) for season in labels for gw in range(from_gw, to_gw + 1)]


CHIP_WORLD_SEASON = "2024-25"
_CHIP_WORLD_WHEN = datetime(2024, 8, 1, tzinfo=UTC)
_CHIP_WORLD_GWS = range(1, 10)
_CHIP_WORLD_PAIRS = [(1, 2), (3, 4), (5, 6)]


def _chip_world_pool() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for club in range(1, 7):
        for slot, position in enumerate(("GK", "DEF", "DEF", "MID", "FWD")):
            rows.append(
                {
                    "player_key": club * 10 + slot,
                    "position": position,
                    "team_key": club,
                    "price": 40 + club,
                    "xpts": float(club + (1 if position == "DEF" else 0)),
                }
            )
    return rows


def _chip_world_deadline(gw: int) -> datetime:
    return datetime(2024, 8, 16, 18, tzinfo=UTC) + timedelta(days=7 * (gw - 1))


def stage_chip_world(root: Path) -> None:
    """Stage a chip-timing world: six 5-man clubs (FPL-legal squads), GW1-9.

    Season ``CHIP_WORLDCHIP_WORLD_SEASON``. Fixtures: a GW4 double (teams 1, 3), a GW7
    blank (teams 5, 6), and a GW8 double published only after its deadline.
    Pair with ``write_chip_world_predictions``.
    """
    store = DataStore(root)
    pool = _chip_world_pool()
    store.write(
        "players",
        pl.DataFrame(
            [
                {
                    "season": CHIP_WORLD_SEASON,
                    "player_key": row["player_key"],
                    "element_id": row["player_key"],
                    "team_key": row["team_key"],
                    "position": row["position"],
                    "web_name": f"p{row['player_key']}",
                    "available_at": _CHIP_WORLD_WHEN,
                    "source": "fpl_api",
                }
                for row in pool
            ]
        ),
    )
    store.write(
        "player_status",
        pl.DataFrame(
            [
                {
                    "season": CHIP_WORLD_SEASON,
                    "player_key": row["player_key"],
                    "status": "a",
                    "news": "",
                    "price": row["price"],
                    "ep_next": None,
                    "chance_of_playing": None,
                    "available_at": _CHIP_WORLD_WHEN,
                    "source": "test",
                }
                for row in pool
            ]
        ).with_columns(
            pl.col("ep_next").cast(pl.Float64()),
            pl.col("chance_of_playing").cast(pl.Float64()),
        ),
    )
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [CHIP_WORLD_SEASON] * len(_CHIP_WORLD_GWS),
                "gw": list(_CHIP_WORLD_GWS),
                "deadline_time": [_chip_world_deadline(gw) for gw in _CHIP_WORLD_GWS],
                "finished": [False] * len(_CHIP_WORLD_GWS),
                "data_checked": [False] * len(_CHIP_WORLD_GWS),
                "available_at": [_CHIP_WORLD_WHEN] * len(_CHIP_WORLD_GWS),
                "source": ["test"] * len(_CHIP_WORLD_GWS),
            }
        ),
    )
    games = [
        (gw, home, away, _CHIP_WORLD_WHEN)
        for gw in _CHIP_WORLD_GWS
        for home, away in _CHIP_WORLD_PAIRS
    ]
    games = [g for g in games if not (g[0] == 7 and g[1] == 5)]
    games.append((4, 1, 3, _CHIP_WORLD_WHEN))
    games.append((8, 2, 4, _chip_world_deadline(8) + timedelta(days=1)))
    store.write(
        "fixtures",
        pl.DataFrame(
            [
                {
                    "season": CHIP_WORLD_SEASON,
                    "fixture_id": index,
                    "gw": gw,
                    "team_h_key": home,
                    "team_a_key": away,
                    "kickoff_time": _chip_world_deadline(gw) + timedelta(days=1),
                    "team_h_score": None,
                    "team_a_score": None,
                    "finished": False,
                    "available_at": seen,
                    "source": "test",
                }
                for index, (gw, home, away, seen) in enumerate(games, start=1)
            ]
        ).with_columns(
            pl.col("team_h_score").cast(pl.Int64()),
            pl.col("team_a_score").cast(pl.Int64()),
        ),
    )


def write_chip_world_predictions(root: Path, model_name: str) -> None:
    """Write a legacy prediction ledger for ``stage_chip_world``.

    One-week-lead forecasts at every deadline plus a noisier two-week lead;
    actuals stay null.
    """
    from fplt.backtest.ledger import align_ledger_columns, ledger_path
    from fplt.models.spec import load_model_specs
    from fplt.schemas.ledger import LedgerSchema

    spec = load_model_specs()[model_name]
    records = [
        {
            "model_id": spec.model_id,
            "run_kind": "live",
            "as_of_season": CHIP_WORLD_SEASON,
            "as_of_gw": gw - lead,
            "target_season": CHIP_WORLD_SEASON,
            "target_gw": gw,
            "horizon": lead + 1,
            "player_key": row["player_key"],
            "position": row["position"],
            "fixture_id": int(row["player_key"]) * 100 + gw,  # type: ignore[call-overload]
            "xpts": float(row["xpts"]) * (1.0 + 0.1 * gw) + 5.0 * lead,  # type: ignore[arg-type]
            "xpts_sd": None,
            "p_haul": None,
            "p_60": None,
            "actual_pts": None,
            "actual_minutes": None,
        }
        for row in _chip_world_pool()
        for gw in _CHIP_WORLD_GWS
        for lead in (0, 1)
        if gw - lead >= 1
    ]
    frame = pl.DataFrame(records).with_columns(
        pl.col("xpts_sd").cast(pl.Float64()),
        pl.col("p_haul").cast(pl.Float64()),
        pl.col("p_60").cast(pl.Float64()),
        pl.col("actual_pts").cast(pl.Int64()),
        pl.col("actual_minutes").cast(pl.Int64()),
    )
    checked = LedgerSchema.validate(align_ledger_columns(frame))
    if not isinstance(checked, pl.DataFrame):  # pragma: no cover - pandera polars
        raise TypeError("expected a polars frame")
    path = ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    checked.write_parquet(path)


# Tables add_declared_sources completes per entity when they already exist
# (a world that adds clubs or fixtures after a first call stays covered).
_DECLARED_SOURCE_ENTITY = {
    "match_odds": "fixture_id",
    "understat_team_matches": "team_key",
    "understat_player_matches": "team_key",
    "predicted_lineups": "team_key",
}


def add_declared_sources(store: DataStore) -> DataStore:
    """Stage every side source a spec may declare, so F4 coverage holds.

    The F4 check (design §5.2) raises when a declared source is below its
    floor, so a world that exercises every registered spec needs each side
    table. For each season in ``fixtures`` this writes a small honest version
    of each source at the season's first fixture stamp (before any deadline):

    - ``competition_fixtures``: one cup tie between two non-Premier-League
      clubs (both team keys null), so the source is present but moves no
      club's rest days;
    - ``understat_team_matches`` / ``understat_player_matches``: one match row
      per club, the player row for its first player;
    - ``match_odds``: ``prematch_scheduled`` 1X2 + O/U for every fixture;
    - ``player_injuries``: one ``doubtful`` tag on the first player's club's
      first fixture, with ``fixture_id`` mapped as API-Football staging maps
      it;
    - ``predicted_lineups``: one ``start`` row per club's first fixture;
    - ``player_transfers``: one row per player for the season's first GW.

    ``match_odds``, the understat tables and ``predicted_lineups`` are
    completed when already staged: only a fixture (odds) or club (the rest)
    with no row gets one. So a test's own rows are kept, and a second call
    after adding clubs or fixtures covers them too.

    Null FPL xG in ``player_fixture_stats`` (columns a builder left out) is
    filled with 0.0, as FPL reports for a player without chances.

    Args:
        store: A staged store that already has ``fixtures`` and ``players``.

    Returns:
        ``store``.
    """
    fixtures = (
        store.read("fixtures")
        .sort("available_at")
        .unique(subset=["season", "fixture_id"], keep="last")
    )
    players = (
        store.read("players")
        .sort("available_at")
        .unique(subset=["season", "player_key"], keep="last")
    )
    first_seen = (
        store.read("fixtures")
        .group_by("season")
        .agg(pl.col("available_at").min().alias("stamp"))
    )
    stamps = {row["season"]: row["stamp"] for row in first_seen.iter_rows(named=True)}
    rows: dict[str, list[dict[str, object]]] = {}
    for index, (season, stamp) in enumerate(sorted(stamps.items())):
        games = fixtures.filter(pl.col("season") == season).sort("fixture_id")
        squad = players.filter(pl.col("season") == season).sort("player_key")
        seen = {"season": season, "available_at": stamp}
        rows.setdefault("competition_fixtures", []).append(
            {
                **seen,
                "api_fixture_id": 900_000 + index,
                "competition": "fa_cup",
                "league_id": 45,
                "team_h_key": None,
                "team_a_key": None,
                "api_team_h_id": 9001,
                "api_team_a_id": 9002,
                "kickoff_time": stamp,
                "source": "api_football",
            }
        )
        clubs = sorted(set(games["team_h_key"]) | set(games["team_a_key"]))
        for club in clubs:
            match = 800_000 + 1000 * index + club  # one per (season, club)
            rows.setdefault("understat_team_matches", []).append(
                {
                    **seen,
                    "match_id": match,
                    "team_key": club,
                    **dict.fromkeys(
                        [
                            "deep",
                            "deep_allowed",
                            "ppda_att",
                            "ppda_def",
                            "ppda_allowed_att",
                            "ppda_allowed_def",
                            "xg",
                            "xga",
                        ],
                        1.0,
                    ),
                    "source": "understat",
                }
            )
            members = squad.filter(pl.col("team_key") == club)
            if members.is_empty():
                continue
            first = members.row(0, named=True)
            rows.setdefault("understat_player_matches", []).append(
                {
                    **seen,
                    "match_id": match,
                    "understat_player_id": 700_000 + first["player_key"],
                    "player_key": first["player_key"],
                    "team_key": club,
                    "xg": 0.1,
                    "xa": 0.1,
                    "shots": 1,
                    "key_passes": 1,
                    "xg_chain": 0.1,
                    "xg_buildup": 0.1,
                    "minutes": 90,
                    "source": "understat",
                }
            )
            fixture = games.filter(
                (pl.col("team_h_key") == club) | (pl.col("team_a_key") == club)
            ).row(0, named=True)
            rows.setdefault("predicted_lineups", []).append(
                {
                    **seen,
                    "team_key": club,
                    "fixture_id": fixture["fixture_id"],
                    "player_key": first["player_key"],
                    "element_id": first["element_id"],
                    "role": "start",
                    "confidence": 0.8,
                    "source": "test",
                }
            )
        rows.setdefault("match_odds", []).extend(
            {
                **seen,
                "fixture_id": game["fixture_id"],
                "team_h_key": game["team_h_key"],
                "team_a_key": game["team_a_key"],
                "kickoff_time": game["kickoff_time"],
                "home_odds": 2.5,
                "draw_odds": 3.4,
                "away_odds": 2.9,
                "over_25_odds": 1.9,
                "under_25_odds": 1.95,
                "odds_kind": "prematch_scheduled",
                "source": "football_data",
            }
            for game in games.iter_rows(named=True)
        )
        if not squad.is_empty():
            injured_club = squad["team_key"][0]
            injured_game = games.filter(
                (pl.col("team_h_key") == injured_club)
                | (pl.col("team_a_key") == injured_club)
            )
            rows.setdefault("player_injuries", []).append(
                {
                    **seen,
                    "player_key": squad["player_key"][0],
                    "api_player_id": 600_000,
                    "team_key": injured_club,
                    "api_team_id": 600,
                    "api_fixture_id": 500_000,
                    "fixture_id": injured_game["fixture_id"][0],
                    "injury_type": "Injury",
                    "reason": "Knock",
                    "category": "doubtful",
                    "source": "api_football",
                }
            )
            first_gw = int(games["gw"].min())  # type: ignore[arg-type]
            rows.setdefault("player_transfers", []).extend(
                {
                    **seen,
                    "gw": first_gw,
                    "player_key": key,
                    "transfers_in": 10,
                    "transfers_out": 5,
                    "transfers_balance": 5,
                    "selected": 1000,
                    "source": "fpl_api",
                }
                for key in squad["player_key"]
            )
    for name, table_rows in rows.items():
        frame = pl.DataFrame(table_rows, schema=POLARS_SCHEMAS[name], strict=False)
        entity = _DECLARED_SOURCE_ENTITY.get(name)
        if entity and store.path(name).exists():
            # Complete the table: only entities without any row get one.
            key = pl.concat_str(["season", pl.col(entity).cast(pl.Utf8)], separator="|")
            have = store.read(name).select(key.alias("key"))["key"].implode()
            frame = frame.filter(~key.is_in(have))
        elif store.path(name).exists():
            continue
        if not frame.is_empty():
            store.write(name, frame)
    if store.path("player_fixture_stats").exists():
        stats = store.read("player_fixture_stats")
        xg = [
            "expected_goals",
            "expected_assists",
            "expected_goal_involvements",
            "expected_goals_conceded",
        ]
        filled = stats.with_columns(pl.col(c).fill_null(0.0) for c in xg)
        filled.write_parquet(store.path("player_fixture_stats"))
    return store
