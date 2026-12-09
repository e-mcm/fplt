"""ops-tick wires post_gw and skips idle when a checked GW is pending (#393)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.auth import AuthCheckResult
from fplt.automation.ops_tick import (
    OpsTickResult,
    format_ops_tick_status,
    run_ops_tick,
)
from fplt.automation.post_gw import PostGwFailedError, PostGwResult
from fplt.automation.post_gw_inputs import GwContext
from fplt.automation.post_gw_lines import PostGwInputError
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.fpl_client import FPLClient
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.schemas.manifests import BuildManifest, BuildTableEntry, CuratedLatestPointer
from fplt.settings import Settings
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_decision_scoring import _decision_gw


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_TS = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)
_SEASON = "2024-25"


def _ops() -> ProductionOps:
    pipeline = live_pipeline_defaults(model="rolling_mean_v1", horizon=3)
    return ProductionOps(
        models=["rolling_mean_v1"],
        plan_horizon=3,
        pipeline=pipeline,
        lines=[
            OfficialLine(
                line="primary",
                spec="rolling_mean_v1",
                horizon=3,
                role="primary",
                squad_mode="real",
            )
        ],
        min_prior_seasons=1,
        background_quiet_minutes=45,
    )


def _ctx(build: BuildManifest) -> Any:
    pointer = CuratedLatestPointer(
        build_id=build.build_id,
        created_at=_TS,
        raw_cutoff=_TS,
        code_sha="abc1234",
    )
    return type(
        "Ctx",
        (),
        {"pointer": pointer, "build": build, "remote_by_fp": frozenset()},
    )()


def _build() -> BuildManifest:
    return BuildManifest(
        build_id="b" * 64,
        created_at=_TS,
        staging_version=1,
        code_sha="abc1234",
        raw_manifest_hash="r" * 64,
        raw_cutoff=_TS,
        tables={
            "gameweeks": BuildTableEntry(sha="g" * 64, rows=1, schema_hash="s" * 64),
            "player_fixture_outcomes": BuildTableEntry(
                sha="o" * 64, rows=1, schema_hash="s" * 64
            ),
            "fixture_outcomes": BuildTableEntry(
                sha="f" * 64, rows=1, schema_hash="s" * 64
            ),
        },
    )


def _auth_ok() -> AuthCheckResult:
    return AuthCheckResult(
        level="ok",
        reason="ok",
        message="ok",
        expires_at=None,
        next_deadline=None,
        manual_apply=False,
    )


def test_format_includes_post_gw_runs() -> None:
    text = format_ops_tick_status(
        OpsTickResult(
            snapshots_fetched=0,
            staged_snapshots=0,
            understat_matches=0,
            api_football_captures=0,
            catch_up_planned=[],
            pre_deadline_planned=None,
            still_pending=[],
            models=["rolling_mean_v1"],
            horizon=3,
            post_gw_runs=[GWKey(_SEASON, 1)],
        )
    )
    assert "post_gw runs:      2024-25 gw1" in text


def test_ops_tick_runs_post_gw_and_skips_second_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    store = DataStore(root)
    deadline = datetime.now(UTC) + timedelta(days=3)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON, _SEASON],
                "gw": [1, 2],
                "deadline_time": [_TS, deadline],
                "finished": [True, False],
                "data_checked": [True, False],
                "available_at": [_TS, _TS],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    decisions = _decision_gw(
        xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8],
        captain_index=10,
    ).with_columns(pl.lit(_SEASON).alias("season"))

    build = _build()
    monkeypatch.setattr(
        "fplt.automation.ops_tick.load_ops_build_context",
        lambda *a, **k: _ctx(build),
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.pull_required_tables", lambda *a, **k: []
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.decisions_for_slate",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.tables_for_slate",
        lambda *a, **k: {"gameweeks"},
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.load_production_ops",
        lambda: _ops(),
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.check_token",
        lambda **k: _auth_ok(),
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.enforce_training_history",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.catch_up",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.pre_deadline",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.pending_checked",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.publish_ops_status",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw.read_decisions",
        lambda _root: decisions,
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw.load_latest_overall_rank",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw.maybe_push_run",
        lambda *a, **k: None,
    )
    context_calls: list[tuple[object, int | None]] = []

    def fake_context(
        fpl: object, *, entry_id: int | None, through_gw: int | None = None
    ) -> GwContext:
        context_calls.append((fpl, through_gw))
        return GwContext()

    monkeypatch.setattr("fplt.automation.post_gw.fetch_gw_context", fake_context)
    health_calls: list[list[GWKey]] = []
    monkeypatch.setattr(
        "fplt.automation.ops_tick._post_gw_model_health",
        lambda _root, keys, **_k: health_calls.append(list(keys)),
    )
    # Force non-idle via pending post_gw even when fingerprint decisions empty.
    settings = Settings(data_dir=root)

    first = run_ops_tick(
        root,
        now=deadline - timedelta(days=2),
        settings=settings,
        notify=False,
    )
    assert first.post_gw_runs == [GWKey(_SEASON, 1)]
    # The tick hands post_gw a live FPL client for the scorecard context.
    assert len(context_calls) == 1
    client, through_gw = context_calls[0]
    assert isinstance(client, FPLClient)
    assert through_gw == 1  # picks fetched through the newest pending GW
    # B7: the model-health step runs once for the newly written post_gw GW.
    assert health_calls == [[GWKey(_SEASON, 1)]]

    second = run_ops_tick(
        root,
        now=deadline - timedelta(days=2),
        settings=settings,
        notify=False,
    )
    assert second.post_gw_runs == []
    assert health_calls == [[GWKey(_SEASON, 1)]]


def test_ops_tick_post_gw_failure_is_non_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    store = DataStore(root)
    deadline = datetime.now(UTC) + timedelta(days=3)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON, _SEASON],
                "gw": [1, 2],
                "deadline_time": [_TS, deadline],
                "finished": [True, False],
                "data_checked": [True, False],
                "available_at": [_TS, _TS],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    build = _build()
    monkeypatch.setattr(
        "fplt.automation.ops_tick.load_ops_build_context",
        lambda *a, **k: _ctx(build),
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.pull_required_tables", lambda *a, **k: []
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.decisions_for_slate", lambda *a, **k: []
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.tables_for_slate", lambda *a, **k: {"gameweeks"}
    )
    monkeypatch.setattr("fplt.automation.ops_tick.load_production_ops", lambda: _ops())
    monkeypatch.setattr("fplt.automation.ops_tick.check_token", lambda **k: _auth_ok())
    monkeypatch.setattr(
        "fplt.automation.ops_tick.enforce_training_history", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.ops_tick.catch_up", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.ops_tick.pre_deadline", lambda *a, **k: None)
    monkeypatch.setattr("fplt.automation.ops_tick.pending_checked", lambda *a, **k: [])
    monkeypatch.setattr(
        "fplt.automation.ops_tick.publish_ops_status", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.run_pending_post_gw",
        lambda *a, **k: (_ for _ in ()).throw(ValueError("post_gw boom")),
    )
    result = run_ops_tick(
        root,
        now=deadline - timedelta(days=2),
        settings=Settings(data_dir=root),
        notify=False,
    )
    assert result.post_gw_runs == []


def test_ops_tick_result_defaults_empty_post_gw() -> None:
    result = OpsTickResult(
        snapshots_fetched=0,
        staged_snapshots=0,
        understat_matches=0,
        api_football_captures=0,
        catch_up_planned=[],
        pre_deadline_planned=None,
        still_pending=[],
        models=["rolling_mean_v1"],
        horizon=3,
    )
    assert result.post_gw_runs == []


def test_ops_tick_model_health_failure_is_non_fatal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "data"
    root.mkdir()
    deadline = datetime.now(UTC) + timedelta(days=3)
    DataStore(root).write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON, _SEASON],
                "gw": [1, 2],
                "deadline_time": [_TS, deadline],
                "finished": [True, False],
                "data_checked": [True, False],
                "available_at": [_TS, _TS],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    build = _build()
    patches: dict[str, Any] = {
        "load_ops_build_context": lambda *a, **k: _ctx(build),
        "pull_required_tables": lambda *a, **k: [],
        "decisions_for_slate": lambda *a, **k: [],
        "tables_for_slate": lambda *a, **k: {"gameweeks"},
        "load_production_ops": lambda: _ops(),
        "check_token": lambda **k: _auth_ok(),
        "enforce_training_history": lambda *a, **k: None,
        "catch_up": lambda *a, **k: [],
        "pre_deadline": lambda *a, **k: None,
        "pending_checked": lambda *a, **k: [],
        "publish_ops_status": lambda *a, **k: None,
        "run_pending_post_gw": lambda *a, **k: [
            PostGwResult(
                key=GWKey(_SEASON, 1), run_id="r", fp="f", skipped=False, notified=False
            )
        ],
        "_post_gw_model_health": lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("lgbm boom")
        ),
    }
    for name, value in patches.items():
        monkeypatch.setattr(f"fplt.automation.ops_tick.{name}", value)
    result = run_ops_tick(
        root,
        now=deadline - timedelta(days=2),
        settings=Settings(data_dir=root),
        notify=False,
    )
    assert result.post_gw_runs == [GWKey(_SEASON, 1)]


def test_post_gw_model_health_pulls_challenger_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation import ops_tick
    from fplt.automation.model_health import ModelHealthConfig

    pulled: list[set[str]] = []
    boarded: list[list[GWKey]] = []
    cfgs = iter(
        [
            ModelHealthConfig(
                challengers=("x",),
                run_kinds=("live",),
                post_gw_predict=("rolling_mean_v1",),
            ),
            ModelHealthConfig(challengers=("x",), run_kinds=("live",)),
        ]
    )
    monkeypatch.setattr(ops_tick, "load_model_health_config", lambda: next(cfgs))
    monkeypatch.setattr(
        ops_tick,
        "pull_required_tables",
        lambda _root, _build, tables, **_k: pulled.append(set(tables)),
    )
    monkeypatch.setattr(
        ops_tick,
        "post_gw_model_health",
        lambda _root, keys, **_k: boarded.append(list(keys)),
    )
    keys = [GWKey(_SEASON, 1)]
    for _ in range(2):
        ops_tick._post_gw_model_health(
            tmp_path,
            keys,
            build_id="b",
            settings=Settings(data_dir=tmp_path),
            notify=False,
        )
    assert len(pulled) == 1
    assert "player_fixture_stats" in pulled[0]
    assert boarded == [keys, keys]


def test_ops_tick_fails_after_the_tick_when_post_gw_input_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (F7): post_gw input failures used to leave the job green."""
    root = tmp_path / "data"
    root.mkdir()
    deadline = datetime.now(UTC) + timedelta(days=3)
    DataStore(root).write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON, _SEASON],
                "gw": [1, 2],
                "deadline_time": [_TS, deadline],
                "finished": [True, False],
                "data_checked": [True, False],
                "available_at": [_TS, _TS],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    build = _build()
    line_err = PostGwInputError(
        line="cand", key=GWKey(_SEASON, 1), source="plan", detail="gone"
    )
    primary_err = PostGwInputError(
        line="primary", key=GWKey(_SEASON, 2), source="pointer", detail="gap"
    )
    ran: list[str] = []
    published: list[bool] = []
    health: list[list[GWKey]] = []

    def pending(*_a: object, **_k: object) -> list[GWKey]:
        ran.append("pending_checked")  # after post_gw and the checkpoints
        return []

    patches: dict[str, Any] = {
        "load_ops_build_context": lambda *a, **k: _ctx(build),
        "pull_required_tables": lambda *a, **k: [],
        "decisions_for_slate": lambda *a, **k: [],
        "tables_for_slate": lambda *a, **k: {"gameweeks"},
        "load_production_ops": lambda: _ops(),
        "check_token": lambda **k: _auth_ok(),
        "enforce_training_history": lambda *a, **k: None,
        "catch_up": lambda *a, **k: [],
        "pre_deadline": lambda *a, **k: None,
        "pending_checked": pending,
        "publish_ops_status": lambda *a, **k: published.append(k["clear_error"]),
        "run_pending_post_gw": lambda *a, **k: [
            PostGwResult(
                key=GWKey(_SEASON, 1),
                run_id="r",
                fp="f",
                skipped=False,
                notified=False,
                failures=(line_err,),
            ),
            PostGwResult(
                key=GWKey(_SEASON, 2),
                run_id=None,
                fp="g",
                skipped=False,
                notified=False,
                failures=(primary_err,),
            ),
        ],
        "_post_gw_model_health": lambda _root, keys, **_k: health.append(list(keys)),
    }
    for name, value in patches.items():
        monkeypatch.setattr(f"fplt.automation.ops_tick.{name}", value)
    with pytest.raises(PostGwFailedError) as exc:
        run_ops_tick(
            root,
            now=deadline - timedelta(days=2),
            settings=Settings(data_dir=root),
            notify=False,
        )
    assert exc.value.failures == (line_err, primary_err)
    assert str(exc.value).startswith("post_gw failed (2): post_gw input failed:")
    assert "line=primary season=2024-25 gw=2 source=pointer: gap" in str(exc.value)
    assert ran == ["pending_checked"]
    assert health == [[GWKey(_SEASON, 1)]]  # the GW with no run is not boarded
    assert published == [False]  # the status board keeps the error


def test_cli_ops_tick_exits_non_zero_on_post_gw_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.settings import get_settings

    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    err = PostGwInputError(
        line="cand", key=GWKey(_SEASON, 1), source="plan", detail="gone"
    )

    def boom(**_k: object) -> OpsTickResult:
        raise PostGwFailedError([err])

    monkeypatch.setattr("fplt.automation.ops_tick.run_ops_tick", boom)
    with pytest.raises(SystemExit) as exc:
        main(["ops-tick"])
    assert exc.value.code == 2
    assert "line=cand season=2024-25 gw=1 source=plan" in capsys.readouterr().err
    get_settings.cache_clear()
