"""Unit tests for T−90m official slate wiring (#307 product gaps)."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.automation.official_slate import (
    OfficialCheckpointResult,
    run_official_checkpoint,
)
from fplt.automation.ops_tick import run_ops_tick
from fplt.automation.production import OfficialLine, ProductionOps, load_production_ops
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import (
    PolicyChips,
    live_pipeline_defaults,
    live_policy_chips,
)
from fplt.optimise.chip_gate import chip_hold_gate_config_path
from fplt.optimise.decisions import DEFAULT_LIVE_CHIP_HOLD_GATE
from fplt.settings import Settings, get_settings
from fplt.store.official import official_checkpoint_dir
from fplt.store.push import maybe_push_official, push_official
from fplt.types import GWKey
from fplt.utils.timing import ops_timing_path as timing_ops_path
from tests.unit._ops_tick_curated import patch_curated_ops_path

_DEADLINE = datetime(2024, 9, 1, 17, 0, tzinfo=UTC)
_HAS_RCLONE = shutil.which("rclone") is not None


def _tiny_ops(*, model: str = "rolling_mean_v1", horizon: int = 1) -> ProductionOps:
    pipeline = live_pipeline_defaults(model=model, horizon=horizon)
    return ProductionOps(
        models=[model],
        plan_horizon=horizon,
        pipeline=pipeline,
        lines=[
            OfficialLine(
                line="e2e_primary",
                spec=model,
                horizon=horizon,
                role="primary",
                squad_mode="real",
            )
        ],
    )


def test_ops_tick_t90m_calls_official_slate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("JOB_STARTED_AT", "1700000000")
    get_settings.cache_clear()
    store = DataStore(tmp_path)
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "gw": [3],
                "deadline_time": [_DEADLINE],
                "finished": [False],
                "data_checked": [False],
                "available_at": [_DEADLINE - timedelta(days=20)],
            }
        ),
    )
    calls: list[str] = []
    cp_dir = tmp_path / "official" / "season=2024-25" / "gw=3" / "checkpoint=T-90m"
    cp_dir.mkdir(parents=True)

    def fake_official(
        data_dir: Path,
        ops: ProductionOps,
        key: GWKey,
        *,
        settings: Settings | None = None,
        chip_arm: str = "optimised",
        build_id: str | None = None,
        prod_tag: str | None = None,
        decisions: object = None,
        now: object = None,
        notify: bool = True,
    ) -> OfficialCheckpointResult:
        calls.append(f"{key.season} gw{key.gw}:{ops.primary_line().line}:{chip_arm}")
        return OfficialCheckpointResult(
            season=key.season,
            gw=key.gw,
            checkpoint="T-90m",
            pairs=(),
            checkpoint_dir=cp_dir,
            build_id=build_id or "abc",
        )

    patch_curated_ops_path(monkeypatch)
    monkeypatch.setattr("fplt.automation.ops_tick.catch_up", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.ops_tick.pre_deadline", lambda *a, **k: None)
    monkeypatch.setattr("fplt.automation.ops_tick.pending_checked", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.ops_tick.plans_exist", lambda *a, **k: True)
    monkeypatch.setattr(
        "fplt.automation.ops_tick.run_official_checkpoint", fake_official
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.load_production_ops",
        _tiny_ops,
    )
    monkeypatch.setattr(
        "fplt.automation.ops_tick.enforce_training_history",
        lambda *a, **k: None,
    )
    from fplt.automation.checkpoints import (
        write_notified_marker,
        write_plan_checkpoint_marker,
    )

    key = GWKey("2024-25", 3)
    primary = _tiny_ops().primary_line().line
    write_plan_checkpoint_marker(tmp_path, key, "T-24h", primary_line=primary)
    write_plan_checkpoint_marker(tmp_path, key, "T-6h", primary_line=primary)
    write_notified_marker(tmp_path, key)

    result = run_ops_tick(
        tmp_path,
        now=_DEADLINE - timedelta(minutes=80),
        models=["rolling_mean_v1"],
        horizon=1,
        notify=False,
    )
    assert "T-90m" in result.checkpoints_run
    assert calls == ["2024-25 gw3:e2e_primary:optimised"]
    # Official ops_timing.json written when checkpoint_dir is passed through.
    assert timing_ops_path(cp_dir).is_file()
    get_settings.cache_clear()


def test_maybe_push_official_skips_without_bucket(tmp_path: Path) -> None:
    cp = official_checkpoint_dir(tmp_path, season="2024-25", gw=3, checkpoint="T-90m")
    cp.mkdir(parents=True)
    (cp / "applied.json").write_text("{}", encoding="utf-8")
    assert (
        maybe_push_official(tmp_path, season="2024-25", gw=3, settings=Settings())
        is None
    )


@pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")
def test_push_official_to_local_remote(tmp_path: Path) -> None:
    from fplt.data.remote import Remote

    data = tmp_path / "data"
    bucket = tmp_path / "bucket"
    cp = official_checkpoint_dir(data, season="2024-25", gw=3, checkpoint="T-90m")
    cp.mkdir(parents=True)
    (cp / "line=e2e_primary.json").write_text('{"ok": true}\n', encoding="utf-8")
    remote = Remote(target=str(bucket), kind="data", env={})
    push_official(data, season="2024-25", gw=3, checkpoint="T-90m", remote=remote)
    dest = (
        bucket
        / "official"
        / "season=2024-25"
        / "gw=3"
        / "checkpoint=T-90m"
        / "line=e2e_primary.json"
    )
    assert dest.is_file()


def test_run_official_checkpoint_requires_sampled_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Opaque models cannot write points_pmf; fail with a clear message."""
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables", lambda *a, **k: []
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.ensure_slate_runs",
        lambda *a, **k: (_ for _ in ()).throw(
            ValueError(
                "official predict requires SampledPointsPredictor.sample() "
                "for points PMFs; got RollingMeanPredictor"
            )
        ),
    )
    ops = _tiny_ops()
    with pytest.raises(ValueError, match="SampledPointsPredictor"):
        run_official_checkpoint(tmp_path, ops, GWKey("2024-25", 2), build_id="deadbeef")


def test_committed_production_slate_still_loads() -> None:
    ops = load_production_ops()
    horizons, lines, checkpoint = ops.official_slate()
    assert checkpoint == "T-90m"
    assert "dc_layered_lgbm_minutes_v3" in horizons
    assert any(line.role == "primary" for line in lines)


def test_write_predict_run_persists_points_pmf(tmp_path: Path) -> None:
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from fplt.store.api import Store
    from fplt.store.points_pmf import points_pmf_from_draws
    from fplt.store.runs import write_predict_run
    from tests.builders import build_league

    store = build_league(DataStore(tmp_path))
    as_of = GWKey("2024-25", 2)
    deadline = store.deadline(as_of)
    spec = load_model_specs()["rolling_mean_v1"]
    draws = pl.DataFrame(
        {
            "player_key": [100, 100],
            "team_key": [3, 3],
            "fixture_id": [2, 2],
            "target_season": ["2024-25", "2024-25"],
            "target_gw": [2, 2],
            "horizon": [0, 0],
            "draw_id": [0, 1],
            "points": [4.0, 6.0],
        }
    )

    def _pmf(run_id: str) -> tuple[pl.DataFrame, pl.DataFrame]:
        fx = points_pmf_from_draws(
            draws,
            run_id=run_id,
            as_of_season=as_of.season,
            as_of_gw=as_of.gw,
            deadline_utc=deadline,
            grain="fixture",
        )
        gw = points_pmf_from_draws(
            draws,
            run_id=run_id,
            as_of_season=as_of.season,
            as_of_gw=as_of.gw,
            deadline_utc=deadline,
            grain="gameweek",
        )
        return fx, gw

    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=deadline,
        horizon=1,
        frame=empty_predictions(),
        kind="official",
        checkpoint="T-90m",
        points_pmf_for_run_id=_pmf,
    )
    analytic = Store(tmp_path)
    assert not analytic.load("points_pmf", run=manifest).collect().is_empty()
    assert not analytic.load("points_pmf_gw", run=manifest).collect().is_empty()


def test_run_official_checkpoint_happy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wire predict → plan → finalize → push with stubs for heavy work."""
    from fplt.store.official import LineRunPair
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables", lambda *a, **k: []
    )

    pairs = (
        LineRunPair(
            line="e2e_primary",
            role="primary",
            squad_mode="real",
            predict_run_id="predict-run",
            plan_run_id="plan-run",
        ),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.ensure_slate_runs",
        lambda *a, **k: ("build1", pairs),
    )
    finalized: list[object] = []

    def fake_finalize(*_a: Any, **kwargs: Any) -> list[Path]:
        finalized.append(kwargs.get("pairs"))
        cp = official_checkpoint_dir(
            tmp_path, season="2024-25", gw=2, checkpoint="T-90m"
        )
        cp.mkdir(parents=True, exist_ok=True)
        return [cp / "applied.json"]

    monkeypatch.setattr(
        "fplt.automation.official_slate.finalize_official_checkpoint", fake_finalize
    )
    pushed: list[tuple[str, int]] = []

    def fake_push(
        data_dir: Path,
        *,
        season: str,
        gw: int,
        checkpoint: str = "T-90m",
        settings: Settings | None = None,
    ) -> None:
        pushed.append((season, gw))

    monkeypatch.setattr("fplt.automation.official_slate.maybe_push_official", fake_push)

    result = run_official_checkpoint(
        tmp_path, _tiny_ops(), GWKey("2024-25", 2), build_id="build1"
    )
    assert result.build_id == "build1"
    assert result.checkpoint == "T-90m"
    assert result.pairs == (
        LineRunPair(
            line="e2e_primary",
            role="primary",
            squad_mode="real",
            predict_run_id="predict-run",
            plan_run_id="plan-run",
        ),
    )
    assert finalized
    assert pushed == [("2024-25", 2)]


def test_official_predict_writes_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``slate_predict`` fits, scores, and writes an official run id."""
    from fplt.automation.official_slate import slate_predict
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    key = GWKey("2024-25", 2)
    spec = load_model_specs()["rolling_mean_v1"]

    class _Model:
        def predict(self, view: object, horizon: object) -> pl.DataFrame:
            return empty_predictions()

    monkeypatch.setattr(
        "fplt.automation.official_slate.fit_or_load_predictor",
        lambda *a, **k: _Model(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.ledger_rows",
        lambda *a, **k: empty_predictions(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.n_sims_of",
        lambda *_a, **_k: 2,
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.component_builder_for",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate._pmf_builder",
        lambda *a, **k: None,
    )

    def fake_write(*_a: Any, **kwargs: Any) -> Any:
        assert kwargs["kind"] == "official"
        assert kwargs["checkpoint"] == "T-90m"
        assert kwargs["points_pmf_for_run_id"] is None or callable(
            kwargs.get("points_pmf_for_run_id")
        )
        return type("M", (), {"run_id": "pred-1"})()

    monkeypatch.setattr("fplt.automation.official_slate.write_predict_run", fake_write)
    assert (
        slate_predict(
            tmp_path,
            spec.name,
            key=key,
            horizon=1,
            checkpoint="T-90m",
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            build=_stub_build(),
            kind="official",
            purpose=None,
            write_pmf=True,
        )
        == "pred-1"
    )


def test_official_predict_skips_pmf_for_non_sampled_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#391: ep_next / rolling_mean decision lines skip points_pmf."""
    from fplt.automation.official_slate import slate_predict
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    key = GWKey("2024-25", 2)
    spec = load_model_specs()["ep_next_v1"]

    class _Baseline:
        """PointsPredictor without sample() — not SampledPointsPredictor."""

        def predict(self, view: object, horizon: object) -> pl.DataFrame:
            return empty_predictions()

    monkeypatch.setattr(
        "fplt.automation.official_slate.fit_or_load_predictor",
        lambda *a, **k: _Baseline(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.ledger_rows",
        lambda *a, **k: empty_predictions(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.component_builder_for",
        lambda *a, **k: None,
    )

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("_pmf_builder must not run for non-sampled models")

    monkeypatch.setattr("fplt.automation.official_slate._pmf_builder", boom)

    def fake_write(*_a: Any, **kwargs: Any) -> Any:
        assert kwargs["points_pmf_for_run_id"] is None
        return type("M", (), {"run_id": "pred-ep"})()

    monkeypatch.setattr("fplt.automation.official_slate.write_predict_run", fake_write)
    assert (
        slate_predict(
            tmp_path,
            spec.name,
            key=key,
            horizon=3,
            checkpoint="T-90m",
            build_id="build1",
            fp="e" * 64,
            prod_tag=None,
            build=_stub_build_for("ep_next_v1"),
            kind="official",
            purpose=None,
            write_pmf=True,
        )
        == "pred-ep"
    )


def _stub_build() -> Any:
    return _stub_build_for("rolling_mean_v1")


def _stub_build_for(spec_name: str) -> Any:
    from fplt.models.spec import load_model_specs
    from fplt.schemas.manifests import BuildManifest, BuildTableEntry
    from fplt.store.fingerprint import required_tables

    needed = required_tables(load_model_specs()[spec_name])
    return BuildManifest(
        build_id="b" * 64,
        created_at=_DEADLINE,
        staging_version=1,
        code_sha="abc",
        raw_manifest_hash="r" * 64,
        raw_cutoff=_DEADLINE,
        tables={
            name: BuildTableEntry(sha=f"{i:064d}", rows=1, schema_hash="s" * 64)
            for i, name in enumerate(sorted(needed))
        },
    )


def test_official_predict_unknown_model(tmp_path: Path) -> None:
    from fplt.automation.official_slate import slate_predict

    with pytest.raises(ValueError, match="unknown model spec"):
        slate_predict(
            tmp_path,
            "no_such_model",
            key=GWKey("2024-25", 1),
            horizon=1,
            checkpoint="T-90m",
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            build=_stub_build(),
            kind="official",
            purpose=None,
            write_pmf=True,
        )


def test_official_predict_adhoc_fingerprint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.official_slate import slate_predict
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    key = GWKey("2024-25", 2)
    spec = load_model_specs()["rolling_mean_v1"]

    class _Model:
        def predict(self, view: object, horizon: object) -> pl.DataFrame:
            return empty_predictions()

    monkeypatch.setattr(
        "fplt.automation.official_slate.fit_or_load_predictor",
        lambda *a, **k: _Model(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.ledger_rows",
        lambda *a, **k: empty_predictions(),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.n_sims_of", lambda *_a, **_k: None
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.component_builder_for",
        lambda *a, **k: None,
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate._pmf_builder",
        lambda *a, **k: None,
    )

    def fake_fp_write(*_a: Any, **kwargs: Any) -> Any:
        assert kwargs["kind"] == "adhoc"
        assert kwargs["purpose"] == "fingerprint"
        assert kwargs["points_pmf_for_run_id"] is None
        return type("M", (), {"run_id": "pred-fp"})()

    monkeypatch.setattr(
        "fplt.automation.official_slate.write_predict_run", fake_fp_write
    )
    assert (
        slate_predict(
            tmp_path,
            spec.name,
            key=key,
            horizon=1,
            checkpoint=None,
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            build=_stub_build(),
            kind="adhoc",
            purpose="fingerprint",
            write_pmf=False,
        )
        == "pred-fp"
    )


def test_official_plan_success_and_bad_squad(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.official_slate import _slate_plan
    from fplt.optimise.state import SquadState
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    line = OfficialLine(
        line="e2e_primary",
        spec="rolling_mean_v1",
        horizon=1,
        role="primary",
        squad_mode="real",
    )
    squad = SquadState(bank=1000, free_transfers=1, ft_bank_cap=5, owned=[])
    key = GWKey("2024-25", 2)

    monkeypatch.setattr(
        "fplt.automation.official_slate.run_plan",
        lambda *a, **k: (None, None, None, "plan-ok"),
    )
    assert (
        _slate_plan(
            tmp_path,
            line,
            key=key,
            parent_run_id="p",
            checkpoint="T-90m",
            squad=squad,
            chips=PolicyChips(arm="off"),
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            kind="official",
            purpose=None,
        )
        == "plan-ok"
    )

    with pytest.raises(TypeError, match="SquadState"):
        _slate_plan(
            tmp_path,
            line,
            key=key,
            parent_run_id="p",
            checkpoint="T-90m",
            squad="nope",
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            chips=PolicyChips(arm="off"),
            kind="official",
            purpose=None,
        )

    def fake_fp_plan(*_a: Any, **kwargs: Any) -> tuple[object, object, object, str]:
        assert kwargs["run_kind"] == "adhoc"
        assert kwargs["purpose"] == "fingerprint"
        return None, None, None, "plan-fp"

    monkeypatch.setattr("fplt.automation.official_slate.run_plan", fake_fp_plan)
    assert (
        _slate_plan(
            tmp_path,
            line,
            key=key,
            parent_run_id="p",
            checkpoint=None,
            squad=squad,
            chips=PolicyChips(arm="off"),
            build_id="build1",
            fp="f" * 64,
            prod_tag=None,
            kind="adhoc",
            purpose="fingerprint",
        )
        == "plan-fp"
    )


def test_pmf_builder_paths(tmp_path: Path) -> None:
    """``_pmf_builder`` validates sample() output and joins team_key."""
    from fplt.automation.official_slate import _pmf_builder
    from fplt.data.pit import PITData
    from fplt.models.spec import load_model_specs
    from tests.builders import build_league

    store = build_league(DataStore(tmp_path))
    key = GWKey("2024-25", 2)
    view = PITData(store).view(key)
    deadline = store.deadline(key)

    class _Opaque:
        pass

    with pytest.raises(TypeError, match="SampledPointsPredictor"):
        _pmf_builder(
            _Opaque(), view, as_of=key, deadline_utc=deadline, horizon=1, n_sims=2
        )

    class _Empty:
        spec = load_model_specs()["rolling_mean_v1"]

        def sample(self, view: object, horizon: object, n: int) -> pl.DataFrame:
            return pl.DataFrame(
                schema={
                    "player_key": pl.Int64,
                    "fixture_id": pl.Int64,
                    "target_season": pl.Utf8,
                    "target_gw": pl.Int64,
                    "sim": pl.Int64,
                    "points": pl.Float64,
                }
            )

    empty_builder = _pmf_builder(
        _Empty(), view, as_of=key, deadline_utc=deadline, horizon=1, n_sims=2
    )
    with pytest.raises(ValueError, match="returned no rows"):
        empty_builder("run-x")

    class _MissingTeam:
        spec = load_model_specs()["rolling_mean_v1"]

        def sample(self, view: object, horizon: object, n: int) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "player_key": [999],
                    "fixture_id": [2],
                    "target_season": ["2024-25"],
                    "target_gw": [2],
                    "sim": [0],
                    "points": [1.0],
                }
            )

    missing = _pmf_builder(
        _MissingTeam(), view, as_of=key, deadline_utc=deadline, horizon=1, n_sims=1
    )
    with pytest.raises(ValueError, match="missing team_key"):
        missing("run-x")

    class _Ok:
        spec = load_model_specs()["rolling_mean_v1"]

        def sample(self, view: object, horizon: object, n: int) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "player_key": [100, 100],
                    "fixture_id": [2, 2],
                    "target_season": ["2024-25", "2024-25"],
                    "target_gw": [2, 2],
                    "sim": [0, 1],
                    "points": [4.0, 6.0],
                }
            )

    ok = _pmf_builder(
        _Ok(), view, as_of=key, deadline_utc=deadline, horizon=1, n_sims=2
    )
    fx, gw = ok("run-ok")
    assert not fx.is_empty()
    assert not gw.is_empty()


def test_push_official_error_paths(tmp_path: Path) -> None:
    from fplt.data.remote import Remote

    with pytest.raises(FileNotFoundError):
        push_official(
            tmp_path,
            season="2024-25",
            gw=1,
            remote=Remote(target=str(tmp_path / "b"), kind="data", env={}),
        )
    cp = official_checkpoint_dir(tmp_path, season="2024-25", gw=1, checkpoint="T-90m")
    cp.mkdir(parents=True)
    (cp / "applied.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="data bucket"):
        push_official(
            tmp_path,
            season="2024-25",
            gw=1,
            remote=Remote(target=str(tmp_path / "b"), kind="lab", env={}),
        )


@pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")
def test_maybe_push_official_with_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.data.remote import Remote

    cp = official_checkpoint_dir(tmp_path, season="2024-25", gw=3, checkpoint="T-90m")
    cp.mkdir(parents=True)
    (cp / "applied.json").write_text("{}", encoding="utf-8")
    bucket = tmp_path / "bucket"
    settings = Settings(data_bucket=str(bucket))
    remote = Remote(target=str(bucket), kind="data", env={})
    monkeypatch.setattr(
        "fplt.store.push._remote_for",
        lambda wanted, settings: remote,
    )
    assert (
        maybe_push_official(tmp_path, season="2024-25", gw=3, settings=settings)
        is remote
    )


def test_write_points_pmf_tables_ignores_bad_builders(tmp_path: Path) -> None:
    from fplt.models.predictions import empty_predictions
    from fplt.models.spec import load_model_specs
    from fplt.store.runs import write_predict_run
    from tests.builders import build_league

    store = build_league(DataStore(tmp_path))
    as_of = GWKey("2024-25", 2)
    deadline = store.deadline(as_of)
    spec = load_model_specs()["rolling_mean_v1"]

    for builder in (
        lambda _rid: "not-a-tuple",
        lambda _rid: (pl.DataFrame({"a": [1]}),),
        lambda _rid: ("x", "y"),
    ):
        write_predict_run(
            tmp_path,
            spec=spec,
            as_of=as_of,
            deadline_utc=deadline,
            horizon=1,
            frame=empty_predictions(),
            kind="official",
            checkpoint="T-90m",
            purpose=f"bad-{id(builder)}",
            points_pmf_for_run_id=builder,
        )


def test_ensure_slate_runs_skip_and_execute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``ensure_slate_runs`` reuses skip decisions and runs when needed."""
    from fplt.automation.official_slate import ensure_slate_runs
    from fplt.automation.ops_data import LineFpDecision
    from fplt.store.official import LineRunPair
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    ops = _tiny_ops()
    key = GWKey("2024-25", 2)
    build = _stub_build()
    from fplt.store.builds import build_manifest_path

    path = build_manifest_path(tmp_path, build.build_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build.model_dump_json(indent=2) + "\n", encoding="utf-8")

    skip_decision = LineFpDecision(
        line="e2e_primary",
        spec_name="rolling_mean_v1",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=True,
        predict_run_id="pred-skip",
        plan_run_id="plan-skip",
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.push_fp_index", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.record_line_run", lambda *a, **k: None
    )
    from fplt.optimise.public_squad import ResolvedSquad
    from fplt.optimise.state import SquadState

    monkeypatch.setattr(
        "fplt.automation.official_slate.resolve_squad_state",
        lambda *a, **k: ResolvedSquad(
            state=SquadState(bank=0, free_transfers=1, ft_bank_cap=5, owned=[]),
            source="yaml",
        ),
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.decisions_for_slate",
        lambda *a, **k: [skip_decision],
    )
    bid, pairs = ensure_slate_runs(
        tmp_path,
        ops,
        key,
        build_id=build.build_id,
        decisions=[skip_decision],
        checkpoint=None,
    )
    assert bid == build.build_id
    assert pairs == (
        LineRunPair(
            line="e2e_primary",
            role="primary",
            squad_mode="real",
            predict_run_id="pred-skip",
            plan_run_id="plan-skip",
        ),
    )

    run_decision = LineFpDecision(
        line="e2e_primary",
        spec_name="rolling_mean_v1",
        predict_fp="r" * 64,
        plan_fp="s" * 64,
        skip=False,
        predict_run_id=None,
        plan_run_id=None,
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.slate_predict",
        lambda *a, **k: "pred-new",
    )
    planned_chips: list[PolicyChips] = []

    def fake_slate_plan(*_a: Any, **kwargs: Any) -> str:
        planned_chips.append(kwargs["chips"])
        return "plan-new"

    monkeypatch.setattr("fplt.automation.official_slate._slate_plan", fake_slate_plan)
    bid2, pairs2 = ensure_slate_runs(
        tmp_path,
        ops,
        key,
        build_id=build.build_id,
        decisions=[run_decision],
        checkpoint="T-90m",
        now=_DEADLINE,
    )
    assert bid2 == build.build_id
    assert pairs2[0].predict_run_id == "pred-new"
    # The plan uses the config's chip policy, not a hardcoded arm.
    assert planned_chips == [ops.pipeline.policy.chips]
    assert pairs2[0].plan_run_id == "plan-new"


def test_resolve_build_id_from_curated_and_missing(tmp_path: Path) -> None:
    from fplt.automation.official_slate import resolve_build_id
    from fplt.schemas.manifests import CuratedLatestPointer

    assert resolve_build_id(tmp_path, "explicit") == "explicit"
    with pytest.raises(ValueError, match="requires build_id"):
        resolve_build_id(tmp_path, None)
    (tmp_path / "status" / "curated").mkdir(parents=True)
    pointer = CuratedLatestPointer(
        build_id="c" * 64,
        created_at=_DEADLINE,
        raw_cutoff=_DEADLINE,
        code_sha="abc",
    )
    (tmp_path / "status" / "curated" / "latest.json").write_text(
        pointer.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    assert resolve_build_id(tmp_path, None) == "c" * 64


def test_reuse_predict_id_helpers() -> None:
    from fplt.automation.official_slate import _reuse_predict_id
    from fplt.automation.ops_data import LineFpDecision

    assert _reuse_predict_id("x", []) is None
    skip = LineFpDecision(
        line="a",
        spec_name="x",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=True,
        predict_run_id="rid",
        plan_run_id="pid",
    )
    assert _reuse_predict_id("x", [skip]) == "rid"
    noskip = LineFpDecision(
        line="a",
        spec_name="x",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=False,
        predict_run_id="rid",
        plan_run_id="pid",
    )
    assert _reuse_predict_id("x", [noskip]) is None


def _ops_with_shadow(
    *, model: str = "rolling_mean_v1", shadow_spec: str = "ep_next_v1"
) -> ProductionOps:
    pipeline = live_pipeline_defaults(model=model, horizon=1)
    return ProductionOps(
        models=[model],
        plan_horizon=1,
        pipeline=pipeline,
        lines=[
            OfficialLine(
                line="e2e_primary",
                spec=model,
                horizon=1,
                role="primary",
                squad_mode="real",
            ),
            OfficialLine(
                line="shadow_ep",
                spec=shadow_spec,
                horizon=1,
                role="shadow_predict",
            ),
        ],
    )


def test_run_shadow_predicts_runs_predict_only_no_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#389: one shadow_predict → predict run, never plan / pointer."""
    from fplt.automation.official_slate import run_shadow_predicts
    from fplt.automation.ops_data import LineFpDecision
    from fplt.store.builds import build_manifest_path
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    build = _stub_build()
    path = build_manifest_path(tmp_path, build.build_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build.model_dump_json(indent=2) + "\n", encoding="utf-8")

    plan_calls: list[str] = []
    predict_calls: list[dict[str, object]] = []

    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.push_fp_index", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.record_line_run", lambda *a, **k: None
    )

    def fake_predict(*_a: Any, **kwargs: Any) -> str:
        predict_calls.append(kwargs)
        return "shadow-pred"

    monkeypatch.setattr("fplt.automation.official_slate.slate_predict", fake_predict)
    monkeypatch.setattr(
        "fplt.automation.official_slate._slate_plan",
        lambda *a, **k: plan_calls.append("plan") or "plan-id",
    )

    decision = LineFpDecision(
        line="shadow_ep",
        spec_name="ep_next_v1",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=False,
        predict_run_id=None,
        plan_run_id=None,
    )
    result = run_shadow_predicts(
        tmp_path,
        _ops_with_shadow(),
        GWKey("2024-25", 2),
        build_id=build.build_id,
        decisions=[decision],
        notify=False,
    )
    assert result.run_ids == (("shadow_ep", "shadow-pred"),)
    assert result.failures == ()
    assert plan_calls == []
    assert len(predict_calls) == 1
    assert predict_calls[0]["write_pmf"] is False
    assert predict_calls[0]["kind"] == "official"
    assert "shadow_predict" in str(predict_calls[0]["purpose"])


def test_run_shadow_predicts_fingerprint_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#389: predict fp already done → reuse, no new predict."""
    from fplt.automation.official_slate import run_shadow_predicts
    from fplt.automation.ops_data import LineFpDecision
    from fplt.store.builds import build_manifest_path
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    build = _stub_build()
    path = build_manifest_path(tmp_path, build.build_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build.model_dump_json(indent=2) + "\n", encoding="utf-8")

    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.record_line_run", lambda *a, **k: None
    )
    predict_calls: list[object] = []
    monkeypatch.setattr(
        "fplt.automation.official_slate.slate_predict",
        lambda *a, **k: predict_calls.append("x") or "new",
    )
    decision = LineFpDecision(
        line="shadow_ep",
        spec_name="ep_next_v1",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=True,
        predict_run_id="pred-existing",
        plan_run_id=None,
    )
    result = run_shadow_predicts(
        tmp_path,
        _ops_with_shadow(),
        GWKey("2024-25", 2),
        build_id=build.build_id,
        decisions=[decision],
        notify=False,
    )
    assert result.run_ids == (("shadow_ep", "pred-existing"),)
    assert predict_calls == []


def test_shadow_predict_failure_does_not_fail_official_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#389: failing shadow_predict leaves pointers intact / checkpoint ok."""
    from fplt.store.official import LineRunPair
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables", lambda *a, **k: []
    )
    pairs = (
        LineRunPair(
            line="e2e_primary",
            role="primary",
            squad_mode="real",
            predict_run_id="predict-run",
            plan_run_id="plan-run",
        ),
    )
    order: list[str] = []

    monkeypatch.setattr(
        "fplt.automation.official_slate.ensure_slate_runs",
        lambda *a, **k: order.append("ensure") or ("build1", pairs),
    )

    def fake_finalize(*_a: Any, **kwargs: Any) -> list[Path]:
        order.append("finalize")
        cp = official_checkpoint_dir(
            tmp_path, season="2024-25", gw=2, checkpoint="T-90m"
        )
        cp.mkdir(parents=True, exist_ok=True)
        return [cp / "applied.json"]

    monkeypatch.setattr(
        "fplt.automation.official_slate.finalize_official_checkpoint", fake_finalize
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.maybe_push_official",
        lambda *a, **k: order.append("push"),
    )
    from fplt.automation.official_slate import ShadowPredictResult

    def failing_shadow(*_a: Any, **_k: Any) -> ShadowPredictResult:
        order.append("shadow")
        return ShadowPredictResult(
            build_id="build1",
            run_ids=(),
            failures=(("shadow_ep", "RuntimeError: boom"),),
        )

    monkeypatch.setattr(
        "fplt.automation.official_slate.run_shadow_predicts", failing_shadow
    )

    result = run_official_checkpoint(
        tmp_path, _ops_with_shadow(), GWKey("2024-25", 2), build_id="build1"
    )
    assert order == ["ensure", "finalize", "push", "shadow"]
    assert result.pairs == pairs
    assert result.shadow_predict_failures == (("shadow_ep", "RuntimeError: boom"),)
    assert result.checkpoint_dir.is_dir()


def test_run_shadow_predicts_isolates_per_line_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raising predict is recorded as failure; does not propagate."""
    from fplt.automation.official_slate import run_shadow_predicts
    from fplt.automation.ops_data import LineFpDecision
    from fplt.store.builds import build_manifest_path
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    build = _stub_build()
    path = build_manifest_path(tmp_path, build.build_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build.model_dump_json(indent=2) + "\n", encoding="utf-8")
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables",
        lambda *a, **k: [],
    )

    def _raise(*_a: Any, **_k: Any) -> str:
        raise ValueError("nope")

    monkeypatch.setattr("fplt.automation.official_slate.slate_predict", _raise)
    notified: list[str] = []
    monkeypatch.setattr(
        "fplt.automation.official_slate.notify_recommendation",
        lambda *_a, **_k: notified.append("ntfy") or True,
    )
    decision = LineFpDecision(
        line="shadow_ep",
        spec_name="ep_next_v1",
        predict_fp="p" * 64,
        plan_fp="q" * 64,
        skip=False,
        predict_run_id=None,
        plan_run_id=None,
    )
    result = run_shadow_predicts(
        tmp_path,
        _ops_with_shadow(),
        GWKey("2024-25", 2),
        build_id=build.build_id,
        decisions=[decision],
        notify=True,
    )
    assert result.run_ids == ()
    assert len(result.failures) == 1
    assert result.failures[0][0] == "shadow_ep"
    assert "ValueError" in result.failures[0][1]
    assert notified == ["ntfy"]


def test_run_shadow_predicts_empty_lines_resolves_or_misses_build(
    tmp_path: Path,
) -> None:
    """No shadow lines: resolve curated build when present, else empty id."""
    from fplt.automation.official_slate import run_shadow_predicts
    from fplt.schemas.manifests import CuratedLatestPointer

    empty = run_shadow_predicts(
        tmp_path, _tiny_ops(), GWKey("2024-25", 2), build_id=None, notify=False
    )
    assert empty.build_id == ""
    assert empty.run_ids == ()

    (tmp_path / "status" / "curated").mkdir(parents=True)
    pointer = CuratedLatestPointer(
        build_id="e" * 64,
        created_at=_DEADLINE,
        raw_cutoff=_DEADLINE,
        code_sha="abc",
    )
    (tmp_path / "status" / "curated" / "latest.json").write_text(
        pointer.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    resolved = run_shadow_predicts(
        tmp_path, _tiny_ops(), GWKey("2024-25", 2), build_id=None, notify=False
    )
    assert resolved.build_id == "e" * 64
    with_id = run_shadow_predicts(
        tmp_path, _tiny_ops(), GWKey("2024-25", 2), build_id="f" * 64, notify=False
    )
    assert with_id.build_id == "f" * 64


def test_run_shadow_predicts_computes_decisions_and_reuses_shared_spec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """decisions=None computes fps; two lines sharing a spec predict once."""
    from fplt.automation.official_slate import run_shadow_predicts
    from fplt.automation.ops_data import LineFpDecision
    from fplt.store.builds import build_manifest_path
    from tests.builders import build_league

    build_league(DataStore(tmp_path))
    build = _stub_build()
    path = build_manifest_path(tmp_path, build.build_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build.model_dump_json(indent=2) + "\n", encoding="utf-8")

    pipeline = live_pipeline_defaults(model="rolling_mean_v1", horizon=1)
    ops = ProductionOps(
        models=["rolling_mean_v1"],
        plan_horizon=1,
        pipeline=pipeline,
        lines=[
            OfficialLine(
                line="e2e_primary",
                spec="rolling_mean_v1",
                horizon=1,
                role="primary",
                squad_mode="real",
            ),
            OfficialLine(
                line="shadow_a",
                spec="ep_next_v1",
                horizon=1,
                role="shadow_predict",
            ),
            OfficialLine(
                line="shadow_b",
                spec="ep_next_v1",
                horizon=1,
                role="shadow_predict",
            ),
        ],
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.pull_required_tables",
        lambda *a, **k: [],
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.push_fp_index", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "fplt.automation.official_slate.record_line_run", lambda *a, **k: None
    )
    predict_calls: list[str] = []

    def fake_predict(*_a: Any, **_k: Any) -> str:
        predict_calls.append("pred")
        return "shared-pred"

    monkeypatch.setattr("fplt.automation.official_slate.slate_predict", fake_predict)
    monkeypatch.setattr(
        "fplt.automation.official_slate.decisions_for_slate",
        lambda *_a, **_k: [
            LineFpDecision(
                line="shadow_a",
                spec_name="ep_next_v1",
                predict_fp="a" * 64,
                plan_fp="b" * 64,
                skip=False,
                predict_run_id=None,
                plan_run_id=None,
            ),
            LineFpDecision(
                line="shadow_b",
                spec_name="ep_next_v1",
                predict_fp="a" * 64,
                plan_fp="c" * 64,
                skip=False,
                predict_run_id=None,
                plan_run_id=None,
            ),
        ],
    )
    result = run_shadow_predicts(
        tmp_path,
        ops,
        GWKey("2024-25", 2),
        build_id=build.build_id,
        decisions=None,
        notify=False,
    )
    assert result.run_ids == (
        ("shadow_a", "shared-pred"),
        ("shadow_b", "shared-pred"),
    )
    assert predict_calls == ["pred"]


def _gated_ops(hold_gate: str | None = "squad.yaml") -> ProductionOps:
    ops = _tiny_ops()
    chips = PolicyChips(arm="gated", force_play=False, hold_gate=hold_gate)
    policy = ops.pipeline.policy.model_copy(update={"chips": chips})
    return ops.model_copy(
        update={"pipeline": ops.pipeline.model_copy(update={"policy": policy})}
    )


def test_resolved_chips_uses_config_unless_overridden() -> None:
    """Regression (bug:workflow): the slate hardcoded ``optimised`` and never
    read ``pipeline.policy.chips``, so a config change could not take effect."""
    from pydantic import ValidationError

    from fplt.automation.official_slate import _resolved_chips

    plain = _tiny_ops()
    gated = _gated_ops()
    assert _resolved_chips(plain, None) == plain.pipeline.policy.chips
    assert _resolved_chips(gated, None) == gated.pipeline.policy.chips
    assert _resolved_chips(gated, "gated") == gated.pipeline.policy.chips
    # An override keeps force-play; only ``gated`` keeps the hold-gate file.
    assert _resolved_chips(gated, "off") == PolicyChips(arm="off", force_play=False)
    # The live default carries its hold-gate file; a gate arm keeps it.
    assert plain.pipeline.policy.chips == live_policy_chips()
    assert _resolved_chips(plain, "gated") == PolicyChips(
        arm="gated", hold_gate=DEFAULT_LIVE_CHIP_HOLD_GATE
    )
    assert _resolved_chips(plain, "optimised") == PolicyChips(arm="optimised")
    # ``valued`` reads the same hold gate, so it keeps the file too.
    assert _resolved_chips(gated, "valued") == PolicyChips(
        arm="valued", force_play=False, hold_gate="squad.yaml"
    )
    with pytest.raises(ValidationError, match="arm"):
        _resolved_chips(plain, "nope")


@pytest.mark.parametrize(
    ("chips", "gate_name"),
    [
        (PolicyChips(arm="optimised"), None),
        (PolicyChips(arm="off", force_play=False), None),
        (PolicyChips(arm="gated"), "chip_hold_gate.yaml"),
        (
            PolicyChips(arm="gated", force_play=False, hold_gate="squad.yaml"),
            "squad.yaml",
        ),
        (PolicyChips(arm="valued"), "chip_hold_gate.yaml"),
        (PolicyChips(arm="valued", hold_gate="squad.yaml"), "squad.yaml"),
    ],
)
def test_slate_plan_passes_chip_policy_to_run_plan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    chips: PolicyChips,
    gate_name: str | None,
) -> None:
    from fplt.automation.official_slate import _slate_plan
    from fplt.optimise.state import SquadState

    seen: dict[str, Any] = {}

    def fake_plan(*_a: Any, **kwargs: Any) -> tuple[object, object, object, str]:
        seen.update(kwargs)
        return None, None, None, "plan-id"

    monkeypatch.setattr("fplt.automation.official_slate.run_plan", fake_plan)
    line = OfficialLine(
        line="e2e_primary",
        spec="rolling_mean_v1",
        horizon=1,
        role="primary",
        squad_mode="real",
    )
    _slate_plan(
        tmp_path,
        line,
        key=GWKey("2024-25", 2),
        parent_run_id="p",
        checkpoint="T-90m",
        squad=SquadState(bank=1000, free_transfers=1, ft_bank_cap=5, owned=[]),
        chips=chips,
        build_id="build1",
        fp="f" * 64,
        prod_tag=None,
        kind="official",
        purpose=None,
    )
    assert seen["chip_arm"] == chips.arm
    assert seen["force_play"] is chips.force_play
    expected = None if gate_name is None else chip_hold_gate_config_path(gate_name)
    assert seen["chip_hold_gate_path"] == expected
