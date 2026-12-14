"""Catch-up predicts a skipped week. Pre-deadline fires inside three hours."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from fplt.automation.cycle import (
    PRODUCTION_MODELS,
    CatchUpSeasonError,
    catch_up,
    current_season,
    due_gameweek,
    pending_checked,
    plans_exist,
    pre_deadline,
    predicts_exist,
    reports,
)
from fplt.automation.production import (
    ProductionOps,
    load_production_ops,
)
from fplt.backtest.ledger import align_ledger_columns, ledger_path
from fplt.data.coverage import MissingDataError
from fplt.data.fpl_client import CurrentTeam
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.optimise.plan import DEFAULT_PLAN_HORIZON, covered_horizon
from fplt.optimise.state import SquadState
from fplt.schemas.ledger import LedgerSchema
from fplt.settings import get_settings
from fplt.store.official import pointer_path, write_slate_failed_markers
from fplt.types import GWKey
from tests.builders import write_test_plan_run

_WHEN = datetime(2024, 8, 1, tzinfo=UTC)
_GW3 = datetime(2024, 9, 1, 17, tzinfo=UTC)
_MODEL = "rolling_mean_v1"


@pytest.fixture(scope="module")
def _league_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the synthetic league once per worker; tests copy into tmp_path."""
    root = tmp_path_factory.mktemp("cycle_league")
    _league(root)
    return root


@pytest.fixture
def league_dir(tmp_path: Path, _league_template: Path) -> Path:
    """Fresh data dir with the shared synthetic league copied in."""
    dest = tmp_path / "data"
    shutil.copytree(_league_template, dest)
    return dest


@pytest.fixture(autouse=True)
def _catch_up_from_first_gw(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests use small GW1-3 leagues; the committed ``catch_up_from_gw``
    (first live-planned GW) is a production choice, not what they exercise.
    Tests that need another value still override ``load_production_ops``."""
    monkeypatch.setattr(
        "fplt.automation.cycle.load_production_ops",
        lambda: load_production_ops().model_copy(update={"catch_up_from_gw": 1}),
    )


def test_production_models_are_defcon_minutes_at_default_horizon() -> None:
    """Unattended plans use native MC production at the live planner horizon."""
    ops = load_production_ops()
    assert ops.models == ["dc_layered_lgbm_minutes_v3"]
    assert ops.plan_horizon == 3
    assert PRODUCTION_MODELS == ["dc_layered_lgbm_minutes_v3"]
    assert DEFAULT_PLAN_HORIZON == 3
    assert catch_up.__defaults__ is not None
    assert catch_up.__defaults__[-1] is None
    assert pre_deadline.__defaults__ is not None
    assert pre_deadline.__defaults__[-1] is None
    assert pending_checked.__defaults__ is not None
    assert pending_checked.__defaults__[-1] is None
    assert plans_exist.__defaults__ is not None
    assert plans_exist.__defaults__[-1] is None
    assert predicts_exist.__defaults__ is not None
    assert predicts_exist.__defaults__[-1] is None


def test_production_models_is_lazy_not_import_time() -> None:
    """``PRODUCTION_MODELS`` must not be evaluated at cycle import (#362)."""
    import fplt.automation.cycle as cycle

    assert "PRODUCTION_MODELS" not in cycle.__dict__
    assert cycle.PRODUCTION_MODELS == ["dc_layered_lgbm_minutes_v3"]


def test_automation_import_tolerates_empty_and_bad_overrides() -> None:
    """Empty/bad production env must not crash ``import fplt.automation`` (#362)."""
    import os
    import subprocess
    import sys

    for environ in (
        {
            "FPLT_PRODUCTION_MODELS": "",
            "FPLT_PLAN_HORIZON": "",
            "PYTEST_CURRENT_TEST": "1",
        },
        {
            "FPLT_PLAN_HORIZON": "nope",
            "PYTEST_CURRENT_TEST": "1",
        },
    ):
        completed = subprocess.run(  # noqa: S603 — controlled interpreter + const argv
            [sys.executable, "-c", "import fplt.automation"],
            check=False,
            capture_output=True,
            text=True,
            env={**os.environ, **environ},
        )
        assert completed.returncode == 0, completed.stderr


def test_a_deadline_is_due_only_inside_three_hours(league_dir: Path) -> None:
    store = DataStore(league_dir)
    assert due_gameweek(store, _GW3 - timedelta(hours=4)) is None
    assert due_gameweek(store, _GW3 + timedelta(minutes=1)) is None
    due = due_gameweek(store, _GW3 - timedelta(hours=1))
    assert due is not None
    assert due.gw == 3
    waiting = pending_checked(store, league_dir, [_MODEL], horizon=1)
    assert [key.gw for key in waiting] == [1, 2]
    assert plans_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 0) is False


def test_catch_up_predicts_a_skipped_checked_week(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#381: catch-up is predict-only; pre_deadline still plans the upcoming GW."""
    monkeypatch.setattr("fplt.automation.cycle.resolve_squad_state", _boom_squad)
    monkeypatch.setattr("fplt.automation.cycle.run_plan", _boom_plan)
    _stub_predict_only(monkeypatch)
    done = catch_up(league_dir, [_MODEL], horizon=1)
    assert [key.gw for key in done] == [1, 2]
    assert catch_up(league_dir, [_MODEL], horizon=1) == []
    assert predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1)
    assert predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 2), 1)
    # Catch-up must not write plans for past GWs.
    assert plans_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1) is False
    assert reports(league_dir) == ""
    moment = _GW3 - timedelta(hours=1)
    # Upcoming deadline still plans (stub resolve/plan; predict already stubbed).
    _stub_predict_and_plan(monkeypatch)
    assert pre_deadline(league_dir, moment, [_MODEL], horizon=1) is not None
    assert pre_deadline(league_dir, moment, [_MODEL], horizon=1) is None


def test_pre_deadline_refreshes_when_availability_signal_is_newer(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refresh wiring only: stub predict/plan; assert stale signal triggers rebuild."""
    _stub_predict_and_plan(monkeypatch)
    moment = _GW3 - timedelta(hours=1)
    assert pre_deadline(league_dir, moment, [_MODEL], horizon=1) is not None
    assert pre_deadline(league_dir, moment, [_MODEL], horizon=1) is None

    store = DataStore(league_dir)
    store.write(
        "player_status",
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "player_key": [100],
                "status": ["d"],
                "news": ["late knock"],
                "price": [100],
                "ep_next": [2.0],
                "chance_of_playing": [25.0],
                "penalties_order": [None],
                "available_at": [moment + timedelta(minutes=5)],
                "source": ["fpl_api"],
            }
        ),
    )
    # Plan run finished "now"; force it older than the new status signal.
    monkeypatch.setattr(
        "fplt.automation.late_refresh.latest_plan_finished_at",
        lambda *_a, **_k: moment - timedelta(hours=2),
    )
    later = moment + timedelta(minutes=10)
    assert pre_deadline(league_dir, later, [_MODEL], horizon=1) is not None
    assert (
        pre_deadline(
            league_dir,
            later,
            [_MODEL],
            horizon=1,
            refresh_if_stale=False,
        )
        is None
    )


def test_catch_up_never_resolves_live_squad_for_past_gw(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#381 regression: catch-up must not call live/public squad for last_finished."""
    monkeypatch.setenv("FPLT_ENTRY_ID", "42")
    monkeypatch.setenv("FPLT_FPL_API_TOKEN", "eyJcookie")
    get_settings.cache_clear()

    def boom_team(**_: object) -> CurrentTeam:
        raise AssertionError("catch-up must not load my-team for past GWs")

    def boom_public(*_: object, **__: object):
        raise AssertionError("catch-up must not call public_squad_state for past GWs")

    monkeypatch.setattr("fplt.optimise.decisions.load_current_team", boom_team)
    monkeypatch.setattr("fplt.optimise.decisions.public_squad_state", boom_public)
    monkeypatch.setattr("fplt.automation.cycle.resolve_squad_state", _boom_squad)
    monkeypatch.setattr("fplt.automation.cycle.run_plan", _boom_plan)
    _stub_predict_only(monkeypatch)
    try:
        done = catch_up(league_dir, [_MODEL], horizon=1)
        assert [key.gw for key in done] == [1, 2]
        assert predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1)
        assert predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 2), 1)
        assert plans_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1) is False
    finally:
        get_settings.cache_clear()


def test_catch_up_without_entry_id_still_predict_only(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#381: without entry id, catch-up still skips plan / squad resolve."""
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    monkeypatch.delenv("FPLT_FPL_API_TOKEN", raising=False)
    get_settings.cache_clear()
    monkeypatch.setattr("fplt.automation.cycle.resolve_squad_state", _boom_squad)
    monkeypatch.setattr("fplt.automation.cycle.run_plan", _boom_plan)
    _stub_predict_only(monkeypatch)
    try:
        catch_up(league_dir, [_MODEL], horizon=1)
        assert predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1)
        assert plans_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1) is False
    finally:
        get_settings.cache_clear()


def _gameweeks_only(root: Path, rows: list[tuple[str, int, bool]]) -> DataStore:
    """Data dir whose only staged table is ``gameweeks`` (season, gw, checked)."""
    store = DataStore(root)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season for season, _, _ in rows],
                "gw": [gw for _, gw, _ in rows],
                "deadline_time": [
                    datetime(int(season[:4]), 8, 1, tzinfo=UTC) + timedelta(weeks=gw)
                    for season, gw, _ in rows
                ],
                "finished": [checked for _, _, checked in rows],
                "data_checked": [checked for _, _, checked in rows],
                "available_at": [_WHEN] * len(rows),
                "source": ["test"] * len(rows),
            }
        ),
    )
    return store


def _ops_with(**update: object) -> ProductionOps:
    return load_production_ops().model_copy(update=update)


def test_pending_checked_ignores_past_seasons(tmp_path: Path) -> None:
    """Regression #369: staged history (e.g. vaastav 2021-22) is never pending.

    Before the fix, every checked GW since 2021-22 counted as a missed live
    week, and catch-up tried to plan 2021-22 GW1 with the 2026-27 squad.
    """
    rows = [("2021-22", gw, True) for gw in range(1, 39)]
    rows += [("2025-26", gw, True) for gw in range(1, 39)]
    rows += [("2026-27", gw, gw <= 12) for gw in range(1, 39)]
    store = _gameweeks_only(tmp_path, rows)
    assert current_season(store) == "2026-27"
    waiting = pending_checked(store, tmp_path, [_MODEL], horizon=1)
    assert waiting == [GWKey("2026-27", gw) for gw in range(1, 13)]


def test_pending_checked_respects_catch_up_from_gw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _gameweeks_only(tmp_path, [("2026-27", gw, True) for gw in range(1, 6)])
    monkeypatch.setattr(
        "fplt.automation.cycle.load_production_ops",
        lambda: _ops_with(catch_up_from_gw=4),
    )
    waiting = pending_checked(store, tmp_path, [_MODEL], horizon=1)
    assert waiting == [GWKey("2026-27", 4), GWKey("2026-27", 5)]


def test_pending_checked_empty_gameweeks(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    assert current_season(store) is None
    assert pending_checked(store, tmp_path, [_MODEL], horizon=1) == []


def test_catch_up_is_bounded_per_tick(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#369: at most max_catch_up_per_tick GWs per call; the rest next tick."""
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    get_settings.cache_clear()
    _stub_predict_only(monkeypatch)
    monkeypatch.setattr(
        "fplt.automation.cycle.load_production_ops",
        lambda: _ops_with(max_catch_up_per_tick=1, catch_up_from_gw=1),
    )
    try:
        assert catch_up(league_dir, [_MODEL], horizon=1) == [GWKey("2024-25", 1)]
        assert catch_up(league_dir, [_MODEL], horizon=1) == [GWKey("2024-25", 2)]
        assert catch_up(league_dir, [_MODEL], horizon=1) == []
    finally:
        get_settings.cache_clear()


def test_play_refuses_a_past_season(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression #369: never resolve the live squad against a past season."""
    import fplt.automation.cycle as cycle

    def boom(*_: object, **__: object) -> None:
        raise AssertionError("must refuse before predicting or resolving a squad")

    monkeypatch.setattr("fplt.automation.cycle.run_backtest", boom)
    monkeypatch.setattr("fplt.automation.cycle.resolve_squad_state", boom)
    with pytest.raises(CatchUpSeasonError, match="2023-24"):
        cycle._play(league_dir, [_MODEL], GWKey("2023-24", 1), 1)
    with pytest.raises(CatchUpSeasonError, match="2023-24"):
        cycle._predict_checked(league_dir, [_MODEL], GWKey("2023-24", 1), 1)


def test_stub_plan_writer_marks_plans_exist(league_dir: Path) -> None:
    """Stub helper writes a plan parquet that ``plans_exist`` recognises.

    Guards against a stub that records squad kwargs but forgets to satisfy
    the catch-up / pre-deadline completion check (assertion weakening).
    """
    report_path, _run_id = _write_stub_plan(league_dir, _MODEL, "2024-25", 1, 1)
    assert report_path.exists()
    text = report_path.read_text(encoding="utf-8")
    assert "GW 1" in text
    assert plans_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1) is True


def _use(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    get_settings.cache_clear()


def _boom_squad(*_: object, **__: object) -> None:
    raise AssertionError("catch-up must not resolve a squad (#381)")


def _boom_plan(*_: object, **__: object) -> None:
    raise AssertionError("catch-up must not plan past GWs (#381)")


def _stub_predict_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip real backtest; write a tiny predict run so ``predicts_exist`` succeeds."""
    monkeypatch.setattr(
        "fplt.automation.cycle.archive_if_missing", lambda *a, **k: None
    )

    def fake_backtest(
        data_dir: Path,
        season: str,
        from_gw: int,
        to_gw: int,
        models: list[str],
        *,
        steps: int = 1,
        **_: object,
    ) -> list[object]:
        assert from_gw == to_gw
        for name in models:
            _write_stub_predict(data_dir, name, season, from_gw, steps)
        return []

    monkeypatch.setattr("fplt.automation.cycle.run_backtest", fake_backtest)


def _stub_predict_and_plan(
    monkeypatch: pytest.MonkeyPatch,
    *,
    seen: list[SquadState | None] | None = None,
) -> None:
    """Skip real backtest/MILP; write a tiny plan so ``plans_exist`` succeeds."""
    monkeypatch.setattr(
        "fplt.automation.cycle.archive_if_missing", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.cycle.run_backtest", lambda *a, **k: None)

    def fake_resolve(view: object, **_: object):
        from fplt.optimise.public_squad import ResolvedSquad
        from fplt.optimise.state import load_squad_state

        return ResolvedSquad(state=load_squad_state(), source="yaml")

    monkeypatch.setattr("fplt.automation.cycle.resolve_squad_state", fake_resolve)

    def fake_run_plan(
        data_dir: Path,
        model_name: str,
        season: str,
        gameweek: int,
        horizon: int,
        entry_json: Path | None = None,
        squad: SquadState | None = None,
        **_: object,
    ) -> tuple[None, Path, str, str]:
        if seen is not None:
            seen.append(squad)
        path, run_id = _write_stub_plan(data_dir, model_name, season, gameweek, horizon)
        report = path.read_text(encoding="utf-8")
        return None, path, report, run_id

    monkeypatch.setattr("fplt.automation.cycle.run_plan", fake_run_plan)


def _write_stub_predict(
    data_dir: Path,
    model_name: str,
    season: str,
    gameweek: int,
    horizon: int,
) -> None:
    """Write a minimal predict run so ``predicts_exist`` recognises the deadline."""
    from fplt.store.runs import write_backtest_run

    spec = load_model_specs()[model_name]
    store = DataStore(data_dir)
    key = GWKey(season, gameweek)
    frame = LedgerSchema.validate(
        align_ledger_columns(
            pl.DataFrame(
                [
                    {
                        "model_id": spec.model_id,
                        "run_kind": "backtest",
                        "as_of_season": season,
                        "as_of_gw": gameweek,
                        "target_season": season,
                        "target_gw": gameweek,
                        "horizon": 1,
                        "player_key": 1,
                        "position": "MID",
                        "fixture_id": 1,
                        "xpts": 1.0,
                        "xpts_sd": None,
                        "p_haul": None,
                        "p_60": None,
                        "actual_pts": None,
                        "actual_minutes": None,
                    }
                ]
            )
        )
    )
    assert isinstance(frame, pl.DataFrame)
    write_backtest_run(
        data_dir,
        spec=spec,
        as_ofs=[(key, store.deadline(key))],
        horizon=horizon,
        frame=frame,
        purpose=f"stub predict {season} gw{gameweek}",
    )


def _write_stub_plan(
    data_dir: Path,
    model_name: str,
    season: str,
    gameweek: int,
    horizon: int,
) -> tuple[Path, str]:
    """Write a minimal plan run (+ report) for one deadline/horizon."""
    from fplt.store.runs import run_dir

    model_id = load_model_specs()[model_name].model_id
    weeks = covered_horizon(gameweek, horizon)
    rows = [
        {
            "model_id": model_id,
            "as_of_season": season,
            "as_of_gw": gameweek,
            "target_gw": gameweek + step,
            "step": step,
            "player_key": 1,
            "position": "MID",
            "team_key": 1,
            "in_xi": True,
            "captain": True,
            "vice": False,
            "bought": False,
            "sold": False,
            "xpts": 1.0,
            "hit": 0.0,
        }
        for step in range(weeks)
    ]
    run_id = write_test_plan_run(
        data_dir, pl.DataFrame(rows), report=f"# {season}\n\nGW {gameweek}\n"
    )
    return run_dir(data_dir, run_id) / "report.md", run_id


def _live_payload() -> dict[str, object]:
    # Valid 2/5/5/3 with ≤3 per club among the synthetic league keys.
    elements = [1, 16, 7, 12, 17, 22, 27, 4, 9, 14, 19, 24, 5, 10, 15]
    picks = [
        {
            "element": element,
            "position": index,
            "selling_price": 45 + index,
            "multiplier": 1 if index <= 11 else 0,
            "purchase_price": 45 + index,
            "is_captain": index == 9,
            "is_vice_captain": index == 6,
        }
        for index, element in enumerate(elements, start=1)
    ]
    return {
        "picks": picks,
        "chips": [],
        "transfers": {
            "cost": 4,
            "status": "cost",
            "limit": 1,
            "made": 0,
            "bank": 21,
            "value": 1022,
        },
    }


def _league(root: Path) -> DataStore:
    store = DataStore(root)
    players: list[dict[str, object]] = []
    status: list[dict[str, object]] = []
    player = 1
    for club in range(1, 7):
        for position in ("GK", "DEF", "DEF", "MID", "FWD"):
            players.append(
                {
                    "season": "2024-25",
                    "player_key": player,
                    "element_id": player,
                    "team_key": club,
                    "position": position,
                    "web_name": f"p{player}",
                    "available_at": _WHEN,
                    "source": "fpl_api",
                }
            )
            status.append(
                {
                    "season": "2024-25",
                    "player_key": player,
                    "status": "a",
                    "news": "",
                    "price": 40 + club,
                    "ep_next": None,
                    "chance_of_playing": None,
                    "available_at": _WHEN,
                    "source": "test",
                }
            )
            player += 1
    store.write("players", pl.DataFrame(players))
    store.write(
        "player_status",
        pl.DataFrame(status).with_columns(
            pl.col("ep_next").cast(pl.Float64()),
            pl.col("chance_of_playing").cast(pl.Float64()),
        ),
    )
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": ["2024-25", "2024-25", "2024-25"],
                "gw": [1, 2, 3],
                "deadline_time": [
                    datetime(2024, 8, 16, 18, tzinfo=UTC),
                    datetime(2024, 8, 23, 18, tzinfo=UTC),
                    _GW3,
                ],
                "finished": [True, True, False],
                "data_checked": [True, True, False],
                "available_at": [_WHEN, _WHEN, _WHEN],
                "source": ["test", "test", "test"],
            }
        ),
    )
    pairs = [(1, 2), (3, 4), (5, 6)]
    fixture_rows: list[dict[str, object]] = []
    fixture_id = 1
    for gw in (1, 2, 3):
        kickoff = datetime(2024, 8, 16 + 7 * (gw - 1), 14, tzinfo=UTC)
        for home, away in pairs:
            fixture_rows.append(
                {
                    "season": "2024-25",
                    "fixture_id": fixture_id,
                    "gw": gw,
                    "team_h_key": home,
                    "team_a_key": away,
                    "kickoff_time": kickoff,
                    "team_h_score": None,
                    "team_a_score": None,
                    "finished": False,
                    "available_at": _WHEN,
                    "source": "test",
                }
            )
            fixture_id += 1
    store.write(
        "fixtures",
        pl.DataFrame(fixture_rows).with_columns(
            pl.col("team_h_score").cast(pl.Int64()),
            pl.col("team_a_score").cast(pl.Int64()),
        ),
    )
    _predictions(root, players)
    return store


def _predictions(root: Path, players: list[dict[str, object]]) -> None:
    """Seed non-zero scores via the legacy ledger so pre_deadline can plan.

    Written under ``ledger/predictions/`` (not ``runs/``) so catch-up's
    ``predicts_exist`` / ``pending_checked`` still see GW1–2 as missing (#381).
    The synthetic league has no ``player_fixture_stats``, so walk-forward
    rolling-mean xPts are zero; this archive supplies usable rows for
    ``run_plan`` when stubs are not used.
    """
    spec = load_model_specs()[_MODEL]
    records: list[dict[str, object]] = []
    for gameweek in (1, 2, 3):
        for row in players:
            records.append(
                {
                    "model_id": spec.model_id,
                    "run_kind": "live",
                    "as_of_season": "2024-25",
                    "as_of_gw": gameweek,
                    "target_season": "2024-25",
                    "target_gw": gameweek,
                    "horizon": 1,
                    "player_key": row["player_key"],
                    "position": row["position"],
                    "fixture_id": row["player_key"],
                    "xpts": float(row["player_key"]),
                    "xpts_sd": None,
                    "p_haul": None,
                    "p_60": None,
                    "actual_pts": None,
                    "actual_minutes": None,
                }
            )
    frame = pl.DataFrame(records).with_columns(
        pl.col("xpts_sd").cast(pl.Float64()),
        pl.col("p_haul").cast(pl.Float64()),
        pl.col("p_60").cast(pl.Float64()),
        pl.col("actual_pts").cast(pl.Int64()),
        pl.col("actual_minutes").cast(pl.Int64()),
    )
    checked = LedgerSchema.validate(align_ledger_columns(frame))
    assert isinstance(checked, pl.DataFrame)
    path = ledger_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    checked.write_parquet(path)


@pytest.mark.parametrize("passes", [True, False])
def test_plan_deadline_and_pre_deadline_ask_ready_before_planning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passes: bool
) -> None:
    """F6 (step 30): an unscheduled plan is skipped when the gate fails."""
    played: list[GWKey] = []
    asked: list[GWKey] = []
    key = GWKey("2024-25", 3)
    monkeypatch.setattr(
        "fplt.automation.cycle.archive_if_missing", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.cycle.plans_exist", lambda *a, **k: False)
    monkeypatch.setattr("fplt.automation.cycle.due_gameweek", lambda *a: key)
    monkeypatch.setattr(
        "fplt.automation.cycle._play", lambda _d, _m, gw, _h: played.append(gw)
    )

    def ready(gw: GWKey) -> bool:
        asked.append(gw)
        return passes

    got = pre_deadline(tmp_path, _GW3, ["rolling_mean_v1"], horizon=1, ready=ready)
    assert asked == [key]
    assert played == ([key] if passes else [])
    assert got == (key if passes else None)


def _mark_primary_failed(root: Path, gw: int, *, pointed: bool = False) -> None:
    line = load_production_ops().primary_line().line
    write_slate_failed_markers(
        root, season="2024-25", gw=gw, lines=[line], reason="match_odds missing"
    )
    if pointed:
        path = pointer_path(root, season="2024-25", gw=gw, line=line)
        path.write_text("{}", encoding="utf-8")


def _raise_missing(*_args: object, **_kwargs: object) -> list[object]:
    raise MissingDataError("match_odds", "(rows)", "2024-25", 1, 0.0, 0.9)


def test_catch_up_skips_a_gw_whose_primary_slate_failed(
    league_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression (step 30, bug kind workflow): a T-90m primary marker meant
    catch_up re-predicted that GW on every tick and raised MissingDataError
    forever. The marker records "no decision"; catch_up skips the GW."""
    _stub_predict_only(monkeypatch)
    _mark_primary_failed(league_dir, 1)
    with caplog.at_level("WARNING", logger="fplt.automation.cycle"):
        done = catch_up(league_dir, [_MODEL], horizon=1)
    assert [key.gw for key in done] == [2]
    assert not predicts_exist(league_dir, [_MODEL], GWKey("2024-25", 1), 1)
    assert "T-90m slate failed for primary" in caplog.text
    # Still skipped next tick, with no predict and no error.
    monkeypatch.setattr("fplt.automation.cycle.run_backtest", _raise_missing)
    assert catch_up(league_dir, [_MODEL], horizon=1) == []


def test_catch_up_plays_a_marked_gw_once_it_has_a_pointer(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later retry's pointer supersedes the marker, so the GW is not skipped."""
    _stub_predict_only(monkeypatch)
    _mark_primary_failed(league_dir, 1, pointed=True)
    assert [key.gw for key in catch_up(league_dir, [_MODEL], horizon=1)] == [1, 2]


def test_catch_up_without_a_marker_still_raises(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fail loud: a GW with neither a marker nor a predict is played and raises."""
    monkeypatch.setattr("fplt.automation.cycle.run_backtest", _raise_missing)
    with pytest.raises(MissingDataError, match="match_odds"):
        catch_up(league_dir, [_MODEL], horizon=1)


def test_catch_up_ignores_a_candidate_only_marker(
    league_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the primary's marker means "no decision this GW" for catch_up."""
    _stub_predict_only(monkeypatch)
    write_slate_failed_markers(
        league_dir, season="2024-25", gw=1, lines=["challenger_h3"], reason="gap"
    )
    assert [key.gw for key in catch_up(league_dir, [_MODEL], horizon=1)] == [1, 2]
