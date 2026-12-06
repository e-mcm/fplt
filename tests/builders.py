"""Synthetic staged seasons for contract tests. No network and no real FPL dumps."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import polars as pl

from fplt.data.store import DataStore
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
    root.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [season, season],
                    "gw": [1, 2],
                    "deadline_time": [_DEADLINE_GW1, _DEADLINE_GW2],
                    "finished": [True, False],
                    "data_checked": [True, False],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    result_at = _KICKOFF_GW1 + timedelta(hours=3)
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
) -> DataStore:
    """Two seasons of a 10-team league with one weak promoted club (team 11).

    2023-24 has teams 1..10, all of equal strength. In 2024-25 team 10 is
    replaced by team 11, whose true attack and defence multipliers are
    ``promoted_attack`` and ``promoted_defence`` (defence > 1 concedes more).
    Goals are Poisson draws from a seeded generator with home advantage 1.3.
    Only the first ``played_weeks`` gameweeks of 2024-25 are finished, and the
    promoted club has no fixtures in the first ``blank_weeks`` of them.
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
