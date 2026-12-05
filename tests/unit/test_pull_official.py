"""Local-Remote tests for ``fplt data pull --official`` (#280)."""

from __future__ import annotations

import shutil
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from pydantic import SecretStr

from fplt.cli import main
from fplt.data.remote import Remote, RemoteError
from fplt.models.predictions import empty_predictions
from fplt.schemas.manifests import (
    AsOfDeadline,
    BuildManifest,
    BuildTableEntry,
    OfficialPointer,
)
from fplt.settings import Settings, get_settings
from fplt.store.api import Store
from fplt.store.builds import STAGING_VERSION, write_build_manifest, write_table
from fplt.store.official import write_official_pointer
from fplt.store.pull_official import (
    OfficialPullError,
    infer_official_season,
    mirror_official_index,
    pull_official,
    require_data_remote,
    resolve_checkpoint_target,
    resolve_latest_gw,
)
from fplt.store.runs import RunWriter, run_dir

_TS = datetime(2026, 11, 27, 12, 0, tzinfo=UTC)
_SEASON = "2026-27"
_HAS_RCLONE = shutil.which("rclone") is not None


pytestmark = pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")


def _succeed(
    data_dir: Path,
    run_id: str,
    *,
    run_type: str = "predict",
    build_id: str | None = None,
    plan_horizon: int | None = None,
    line: str | None = None,
) -> str:
    kwargs: dict[str, object] = {
        "kind": "official",
        "mode": "live",
        "run_type": run_type,
        "spec_hash": "a" * 64,
        "spec_label": "dc_layered_v4_native",
        "model_id": "deadbeef",
        "as_of": [AsOfDeadline(season=_SEASON, gw=13, deadline_utc=_TS)],
        "horizon": plan_horizon or 3,
        "code_sha": "abc1234",
        "code_dirty": False,
        "lockfile_hash": "b" * 64,
        "host": "test",
        "raw_manifest_hash": "c" * 64,
        "staged_digests": {},
        "started_at": _TS,
        "run_id": run_id,
        "checkpoint": "T-90m",
        "build_id": build_id,
    }
    if plan_horizon is not None:
        kwargs["plan_horizon"] = plan_horizon
    if line is not None:
        kwargs["line"] = line
        kwargs["squad_mode"] = "real" if line == "v4_h3" else "virtual"
    with RunWriter(data_dir, **kwargs) as writer:  # type: ignore[arg-type]
        if run_type == "predict":
            writer.write_parquet(
                "predictions/player_fixture.parquet",
                empty_predictions(),
            )
        else:
            writer.write_parquet(
                "plans/plan.parquet",
                pl.DataFrame({"player_key": [1], "action": ["start"]}),
            )
    return writer.run_id


def _pointer(
    data_dir: Path,
    *,
    gw: int,
    line: str,
    predict: str,
    plan: str,
    checkpoint: str = "T-90m",
    role: str = "primary",
) -> None:
    write_official_pointer(
        data_dir,
        season=_SEASON,
        gw=gw,
        line=line,
        checkpoint=checkpoint,
        pointer=OfficialPointer(
            predict_run_id=predict,
            plan_run_id=plan,
            role=role,  # type: ignore[arg-type]
            squad_mode="real" if role == "primary" else "virtual",
            written_at=_TS,
        ),
    )


def _seed_bucket(bucket: Path) -> tuple[str, str, str, str]:
    """Seed a local bucket stand-in; return predict/plan ids and build id."""
    players = pl.DataFrame(
        {
            "season": [_SEASON],
            "player_key": [100],
            "element_id": [10],
            "team_key": [3],
            "position": ["MID"],
            "web_name": ["Saka"],
            "available_at": [_TS],
            "source": ["test"],
        }
    )
    entry = write_table(bucket, "players", players)
    build_id = "cafe" * 8
    write_build_manifest(
        bucket,
        BuildManifest(
            build_id=build_id,
            created_at=_TS,
            staging_version=STAGING_VERSION,
            code_sha="abc",
            raw_manifest_hash="d" * 64,
            raw_cutoff=_TS,
            tables={
                "players": BuildTableEntry(
                    sha=entry.sha, rows=entry.rows, schema_hash=entry.schema_hash
                )
            },
        ),
    )
    predict = _succeed(bucket, "r_20261127T120000Z_pred01", build_id=build_id)
    plan13 = _succeed(
        bucket,
        "r_20261127T120000Z_plan13",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    plan12 = _succeed(
        bucket,
        "r_20261127T120000Z_plan12",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    plan_h5 = _succeed(
        bucket,
        "r_20261127T120000Z_planh5",
        run_type="plan",
        plan_horizon=5,
        line="v4_h5",
    )
    _pointer(bucket, gw=12, line="v4_h3", predict=predict, plan=plan12)
    _pointer(bucket, gw=13, line="v4_h3", predict=predict, plan=plan13)
    _pointer(
        bucket,
        gw=13,
        line="v4_h5",
        predict=predict,
        plan=plan_h5,
        role="candidate",
    )
    _pointer(
        bucket,
        gw=13,
        line="v4_h3",
        predict=predict,
        plan=plan13,
        checkpoint="T-24h",
    )
    return predict, plan13, plan_h5, build_id


@pytest.fixture
def bucket_local(tmp_path: Path) -> tuple[Path, Path, Remote]:
    bucket = tmp_path / "bucket"
    local = tmp_path / "data"
    local.mkdir()
    _seed_bucket(bucket)
    remote = Remote(target=str(bucket), kind="data", env={})
    return bucket, local, remote


def test_require_data_remote_names_fplt_r2_settings() -> None:
    with pytest.raises(RemoteError, match="FPLT_R2_ACCOUNT_ID"):
        require_data_remote(Settings())
    with pytest.raises(RemoteError, match="FPLT_R2_"):
        require_data_remote(Settings(data_bucket="fplt-data"))


def test_require_data_remote_builds_when_complete() -> None:
    remote = require_data_remote(
        Settings(
            data_bucket="fplt-data",
            r2_account_id="acct",
            r2_access_key_id="key",
            r2_secret_access_key=SecretStr("secret"),
        )
    )
    assert remote.target == "fplt:fplt-data"


def test_latest_resolves_highest_primary_gw(
    bucket_local: tuple[Path, Path, Remote],
) -> None:
    _bucket, local, remote = bucket_local
    root = mirror_official_index(local, remote)
    assert infer_official_season(root, None) == _SEASON
    assert resolve_latest_gw(root, season=_SEASON) == 13
    assert resolve_latest_gw(root, season=_SEASON, checkpoint="T-24h") == 13


def test_checkpoint_manual_and_latest_aliases(
    tmp_path: Path,
) -> None:
    """``--checkpoint manual|latest`` pick newest manual-* / any pointer (#364)."""
    bucket = tmp_path / "bucket"
    local = tmp_path / "data"
    local.mkdir()
    predict = _succeed(bucket, "r_20261127T120000Z_pred_m")
    plan_t90 = _succeed(
        bucket,
        "r_20261127T120000Z_plan_t90",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    plan_manual_old = _succeed(
        bucket,
        "r_20261127T120000Z_plan_m1",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    plan_manual_new = _succeed(
        bucket,
        "r_20261127T120000Z_plan_m2",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    _pointer(
        bucket,
        gw=13,
        line="v4_h3",
        predict=predict,
        plan=plan_t90,
        checkpoint="T-90m",
    )
    # Older manual on gw13, newer manual stamp on gw13; T-90m also present.
    write_official_pointer(
        bucket,
        season=_SEASON,
        gw=13,
        line="v4_h3",
        checkpoint="manual-20261127T100000Z",
        pointer=OfficialPointer(
            predict_run_id=predict,
            plan_run_id=plan_manual_old,
            role="primary",
            squad_mode="real",
            written_at=datetime(2026, 11, 27, 10, 0, tzinfo=UTC),
        ),
    )
    write_official_pointer(
        bucket,
        season=_SEASON,
        gw=13,
        line="v4_h3",
        checkpoint="manual-20261128T073015Z",
        pointer=OfficialPointer(
            predict_run_id=predict,
            plan_run_id=plan_manual_new,
            role="primary",
            squad_mode="real",
            written_at=datetime(2026, 11, 28, 7, 30, 15, tzinfo=UTC),
        ),
    )
    # Older GW manual must not win over gw13.
    write_official_pointer(
        bucket,
        season=_SEASON,
        gw=12,
        line="v4_h3",
        checkpoint="manual-20261120T120000Z",
        pointer=OfficialPointer(
            predict_run_id=predict,
            plan_run_id=plan_manual_old,
            role="primary",
            squad_mode="real",
            written_at=datetime(2026, 11, 20, 12, 0, tzinfo=UTC),
        ),
    )
    remote = Remote(target=str(bucket), kind="data", env={})
    root = mirror_official_index(local, remote)

    gw_m, cp_m = resolve_checkpoint_target(root, season=_SEASON, checkpoint="manual")
    assert gw_m == 13
    assert cp_m == "manual-20261128T073015Z"
    assert resolve_latest_gw(root, season=_SEASON, checkpoint="manual") == 13

    gw_l, cp_l = resolve_checkpoint_target(root, season=_SEASON, checkpoint="latest")
    assert gw_l == 13
    assert cp_l == "manual-20261128T073015Z"

    # When T-* is newer than manuals, latest prefers it.
    write_official_pointer(
        bucket,
        season=_SEASON,
        gw=13,
        line="v4_h3",
        checkpoint="T-30m",
        pointer=OfficialPointer(
            predict_run_id=predict,
            plan_run_id=plan_t90,
            role="primary",
            squad_mode="real",
            written_at=datetime(2026, 11, 28, 8, 0, tzinfo=UTC),
        ),
    )
    root2 = mirror_official_index(local, remote)
    gw2, cp2 = resolve_checkpoint_target(root2, season=_SEASON, checkpoint="latest")
    assert (gw2, cp2) == (13, "T-30m")
    # manual alias still ignores T-*.
    assert resolve_checkpoint_target(root2, season=_SEASON, checkpoint="manual") == (
        13,
        "manual-20261128T073015Z",
    )


def test_resolve_checkpoint_target_concrete_and_errors(tmp_path: Path) -> None:
    """Concrete checkpoint with/without gw, plus empty-alias errors (#364)."""
    bucket = tmp_path / "bucket"
    local = tmp_path / "data"
    local.mkdir()
    predict = _succeed(bucket, "r_20261127T120000Z_pred_c")
    plan = _succeed(
        bucket,
        "r_20261127T120000Z_plan_c",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    _pointer(
        bucket,
        gw=13,
        line="v4_h3",
        predict=predict,
        plan=plan,
        checkpoint="T-90m",
    )
    remote = Remote(target=str(bucket), kind="data", env={})
    root = mirror_official_index(local, remote)

    assert resolve_checkpoint_target(
        root, season=_SEASON, checkpoint="T-90m", gw=13
    ) == (13, "T-90m")
    assert resolve_checkpoint_target(root, season=_SEASON, checkpoint="T-90m") == (
        13,
        "T-90m",
    )
    with pytest.raises(OfficialPullError, match="gw=12"):
        resolve_checkpoint_target(root, season=_SEASON, checkpoint="T-90m", gw=12)
    with pytest.raises(OfficialPullError, match="no manual"):
        resolve_checkpoint_target(root, season=_SEASON, checkpoint="manual")
    with pytest.raises(OfficialPullError, match="no official pointer"):
        resolve_checkpoint_target(root, season=_SEASON, checkpoint="latest", gw=99)

    # Empty / junk paths under official/ are skipped by the candidate scanner.
    empty = tmp_path / "empty_official"
    empty.mkdir()
    (empty / "season=2099-00").mkdir()
    (empty / "season=2099-00" / "gw=notint").mkdir()
    (empty / "season=2099-00" / "gw=1").mkdir()
    (empty / "season=2099-00" / "gw=1" / "checkpoint=T-90m").mkdir()
    junk = empty / "season=2099-00" / "gw=1" / "checkpoint=T-90m" / "line=v4_h3.json"
    junk.write_text("{not-json", encoding="utf-8")
    (empty / "season=2099-00" / "gw=1" / "checkpoint=file.txt").write_text(
        "x", encoding="utf-8"
    )
    with pytest.raises(OfficialPullError, match="available:"):
        resolve_checkpoint_target(empty, season="2099-00", checkpoint="latest")
    with pytest.raises(OfficialPullError, match="available: \\(none\\)"):
        resolve_checkpoint_target(
            empty / "missing", season="2099-00", checkpoint="latest"
        )


def test_cli_data_pull_checkpoint_aliases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI accepts ``--checkpoint manual|latest`` without xor latest/--gw."""
    from fplt.cli import main
    from fplt.store.pull_official import OfficialPullResult

    monkeypatch.setattr(
        "fplt.store.pull_official.require_data_remote",
        lambda settings=None: Remote(target=str(tmp_path / "b"), kind="data", env={}),
    )
    monkeypatch.setattr(
        "fplt.store.pull_official.mirror_official_index",
        lambda data_dir, remote: data_dir / "official",
    )
    monkeypatch.setattr(
        "fplt.store.pull_official.infer_official_season",
        lambda root, season: season or _SEASON,
    )
    monkeypatch.setattr(
        "fplt.store.pull_official.resolve_checkpoint_target",
        lambda *a, **k: (13, "manual-20261128T073015Z"),
    )
    monkeypatch.setattr(
        "fplt.store.pull_official.pull_official",
        lambda *a, **k: OfficialPullResult(
            season=_SEASON,
            gw=13,
            checkpoint="manual-20261128T073015Z",
            line=None,
            predict_run_ids=("p",),
            plan_run_ids=("q",),
            build_ids=("b",),
            n_written=1,
        ),
    )
    assert (
        main(
            [
                "data",
                "pull",
                "--official",
                "--checkpoint",
                "manual",
                "--data-dir",
                str(tmp_path),
            ]
        )
        is None
    )
    out = capsys.readouterr().out
    assert "manual-20261128T073015Z" in out

    with pytest.raises(SystemExit) as exc:
        main(
            [
                "data",
                "pull",
                "--official",
                "--checkpoint",
                "manual",
                "latest",
                "--gw",
                "13",
            ]
        )
    assert exc.value.code == 2

    # Concrete checkpoint + --gw skips alias resolve (else branch).
    monkeypatch.setattr(
        "fplt.store.pull_official.pull_official",
        lambda *a, **k: OfficialPullResult(
            season=_SEASON,
            gw=13,
            checkpoint="T-90m",
            line=None,
            predict_run_ids=("p",),
            plan_run_ids=("q",),
            build_ids=("b",),
            n_written=0,
        ),
    )
    assert (
        main(
            [
                "data",
                "pull",
                "--official",
                "--gw",
                "13",
                "--checkpoint",
                "T-90m",
                "--data-dir",
                str(tmp_path),
            ]
        )
        is None
    )


def test_latest_lists_availability_when_missing(
    tmp_path: Path,
) -> None:
    bucket = tmp_path / "bucket"
    local = tmp_path / "data"
    local.mkdir()
    predict = _succeed(bucket, "r_20261127T120000Z_pred02")
    plan = _succeed(
        bucket,
        "r_20261127T120000Z_plan02",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    _pointer(
        bucket,
        gw=10,
        line="v4_h3",
        predict=predict,
        plan=plan,
        checkpoint="T-24h",
    )
    remote = Remote(target=str(bucket), kind="data", env={})
    root = mirror_official_index(local, remote)
    with pytest.raises(OfficialPullError, match="available:.*gw=10 checkpoint=T-24h"):
        resolve_latest_gw(root, season=_SEASON, checkpoint="T-90m")


def test_line_and_checkpoint_selection(
    bucket_local: tuple[Path, Path, Remote],
) -> None:
    _bucket, local, remote = bucket_local
    result = pull_official(local, remote, season=_SEASON, gw=13, line="v4_h5")
    assert result.plan_run_ids == ("r_20261127T120000Z_planh5",)
    again = pull_official(
        local, remote, season=_SEASON, gw=13, checkpoint="T-24h", line="v4_h3"
    )
    assert again.plan_run_ids == ("r_20261127T120000Z_plan13",)


def test_missing_run_errors_clearly(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    local = tmp_path / "data"
    local.mkdir()
    plan = _succeed(
        bucket,
        "r_20261127T120000Z_plan03",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
    )
    # Pointer references a predict run that was never written to the bucket.
    base = bucket / "official" / f"season={_SEASON}" / "gw=14" / "checkpoint=T-90m"
    base.mkdir(parents=True)
    (base / "line=v4_h3.json").write_text(
        OfficialPointer(
            predict_run_id="r_20261127T120000Z_missing",
            plan_run_id=plan,
            role="primary",
            squad_mode="real",
            written_at=_TS,
        ).model_dump_json()
        + "\n",
        encoding="utf-8",
    )
    # Plan exists so require_run_succeeded isn't needed (wrote pointer by hand).
    remote = Remote(target=str(bucket), kind="data", env={})
    with pytest.raises(OfficialPullError, match="r_20261127T120000Z_missing"):
        pull_official(local, remote, season=_SEASON, gw=14)


def test_idempotent_second_pull_and_store_load(
    bucket_local: tuple[Path, Path, Remote],
) -> None:
    _bucket, local, remote = bucket_local
    first = pull_official(local, remote, season=_SEASON, gw=13, line="v4_h3")
    assert first.n_written > 0
    second = pull_official(local, remote, season=_SEASON, gw=13, line="v4_h3")
    assert second.n_written == 0
    store = Store(local)
    plan = store.official(season=_SEASON, gw=13, line="v4_h3")
    assert plan is not None
    assert plan.run_id == first.plan_run_ids[0]
    frame = store.load("player_fixture", run=first.predict_run_ids[0]).collect()
    assert isinstance(frame, pl.DataFrame)
    assert (local / "curated" / "builds" / f"build={first.build_ids[0]}.json").is_file()


def test_official_pull_includes_run_and_ops_logs(
    bucket_local: tuple[Path, Path, Remote],
) -> None:
    """``fplt data pull --official`` brings down run.log.jsonl and ops_log.jsonl."""
    from fplt.utils.logging import RUN_LOG_RELATIVE, ops_log_path, write_ops_log_once

    bucket, local, remote = bucket_local
    predict = "r_20261127T120000Z_pred01"
    assert (run_dir(bucket, predict) / RUN_LOG_RELATIVE).is_file()
    cp_dir = bucket / "official" / f"season={_SEASON}" / "gw=13" / "checkpoint=T-90m"
    write_ops_log_once(
        cp_dir,
        [
            '{"ts":"2026-11-28T03:04:09.123Z","level":"INFO",'
            '"logger":"fplt.test","message":"ops","checkpoint":"T-90m"}'
        ],
    )
    pull_official(local, remote, season=_SEASON, gw=13, line="v4_h3")
    assert (run_dir(local, predict) / RUN_LOG_RELATIVE).is_file()
    assert ops_log_path(
        local / "official" / f"season={_SEASON}" / "gw=13" / "checkpoint=T-90m"
    ).is_file()


def test_immutable_local_conflict_errors(
    bucket_local: tuple[Path, Path, Remote],
) -> None:
    _bucket, local, remote = bucket_local
    pull_official(local, remote, season=_SEASON, gw=13, line="v4_h3")
    predict = "r_20261127T120000Z_pred01"
    target = run_dir(local, predict) / "manifest.json"
    target.write_text("tampered", encoding="utf-8")
    with pytest.raises(RemoteError, match="immutable"):
        pull_official(local, remote, season=_SEASON, gw=13, line="v4_h3")


def test_cli_official_latest(
    bucket_local: tuple[Path, Path, Remote],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _bucket, local, remote = bucket_local
    monkeypatch.setenv("FPLT_DATA_DIR", str(local))
    get_settings.cache_clear()
    monkeypatch.setattr(
        "fplt.store.pull_official.require_data_remote", lambda settings=None: remote
    )
    try:
        main(
            [
                "data",
                "pull",
                "--official",
                "latest",
                "--season",
                _SEASON,
                "--data-dir",
                str(local),
            ]
        )
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert "gw=13" in out
    assert "r_20261127T120000Z_plan13" in out


# --- Plan-checkpoint markers (T-24h / T-6h): resolved from the run catalog ---


def _catalog(rows: list[dict[str, object]]) -> pl.DataFrame:
    base: dict[str, object] = {
        "run_type": "plan",
        "status": "succeeded",
        "spec_label": "dc_layered_lgbm_minutes_v2",
        "line": "v4_h3",
        "as_of_season": _SEASON,
        "as_of_gw": 14,
        "plan_horizon": 3,
        "horizon": 3,
    }
    return pl.DataFrame([{**base, **row} for row in rows])


def _marker(written_at: datetime, line: str = "v4_h3"):
    from fplt.schemas.manifests import PlanCheckpointMarker

    return PlanCheckpointMarker(
        checkpoint="T-6h", line=line, kind="plan_checkpoint", written_at=written_at
    )


def _resolve(catalog: pl.DataFrame, written_at: datetime) -> OfficialPointer:
    from fplt.store.pull_official import resolve_marker_pointer

    return resolve_marker_pointer(
        catalog,
        _marker(written_at),
        season=_SEASON,
        gw=14,
        spec="dc_layered_lgbm_minutes_v2",
        horizon=3,
        role="primary",
        squad_mode="real",
    )


def test_resolve_marker_picks_newest_plan_before_marker_across_flip() -> None:
    """Regression: T-6h markers name no run, so the pull crashed on them.

    The marker stands for the newest plan of its line before it was written,
    even when production later flipped the line to another spec.
    """
    t = datetime(2026, 12, 5, 3, 9)
    catalog = _catalog(
        [
            {
                "run_id": "old",
                "finished_at": t.replace(hour=2),
                "parent_run_id": "p0",
                "spec_label": "dc_layered_defcon_minutes_v1",
            },
            {
                "run_id": "chosen",
                "finished_at": t,
                "parent_run_id": "p1",
                "spec_label": "dc_layered_defcon_minutes_v1",
            },
            {
                "run_id": "after",
                "finished_at": t.replace(hour=8),
                "parent_run_id": "p2",
            },
            {
                "run_id": "no_parent",
                "finished_at": t.replace(minute=30),
                "parent_run_id": None,
            },
            {
                "run_id": "h5",
                "finished_at": t.replace(minute=40),
                "parent_run_id": "p3",
                "line": "v4_h5",
                "plan_horizon": 5,
            },
            {
                "run_id": "gw13",
                "finished_at": t.replace(minute=50),
                "parent_run_id": "p4",
                "as_of_gw": 13,
            },
            {
                "run_id": "failed",
                "finished_at": t.replace(minute=55),
                "parent_run_id": "p5",
                "status": "failed",
            },
        ]
    )
    pointer = _resolve(catalog, datetime(2026, 12, 5, 5, 8, tzinfo=UTC))
    assert (pointer.plan_run_id, pointer.predict_run_id) == ("chosen", "p1")
    assert pointer.role == "primary"
    assert pointer.squad_mode == "real"
    assert pointer.written_at == datetime(2026, 12, 5, 5, 8, tzinfo=UTC)


def test_resolve_marker_spec_fallback_and_aware_catalog() -> None:
    """Rows with no line match on spec; a tz-aware finished_at column works."""
    t = datetime(2026, 12, 5, 3, 0, tzinfo=UTC)
    catalog = _catalog(
        [
            {
                "run_id": "by_spec",
                "finished_at": t,
                "parent_run_id": "p1",
                "line": None,
            },
            {
                "run_id": "other_spec",
                "finished_at": t.replace(minute=5),
                "parent_run_id": "p2",
                "line": None,
                "spec_label": "ep_next_v1",
            },
        ]
    )
    assert _resolve(catalog, t.replace(hour=4)).plan_run_id == "by_spec"


def test_resolve_marker_errors_when_nothing_matches() -> None:
    late = datetime(2026, 12, 5, 9, 0)
    catalog = _catalog([{"run_id": "late", "finished_at": late, "parent_run_id": "p"}])
    with pytest.raises(OfficialPullError, match="no succeeded h3 plan"):
        _resolve(catalog, datetime(2026, 12, 5, 5, 0, tzinfo=UTC))
    with pytest.raises(OfficialPullError, match="T-6h marker"):
        _resolve(pl.DataFrame(), datetime(2026, 12, 5, 5, 0, tzinfo=UTC))


def test_pull_official_resolves_marker_and_pulls_lab_runs(tmp_path: Path) -> None:
    """End to end: marker in the data bucket, runs only in the lab bucket."""
    from fplt.automation.checkpoints import write_plan_checkpoint_marker
    from fplt.store.pull_official import resolved_pointer_path
    from fplt.types import GWKey
    from fplt.ui.data import _scan_official_pointers

    data_bucket = tmp_path / "data_bucket"
    lab = tmp_path / "lab"
    local = tmp_path / "local"
    local.mkdir()
    predict = _succeed(lab, "r_20261205T030910Z_pred")
    plan = _succeed(
        lab, "r_20261205T030933Z_plan", run_type="plan", plan_horizon=3, line="v4_h3"
    )
    marker = write_plan_checkpoint_marker(
        data_bucket,
        GWKey(_SEASON, 14),
        "T-6h",
        primary_line="v4_h3",
        written_at=datetime(2026, 12, 5, 5, 8, tzinfo=UTC),
    )
    catalog = _catalog(
        [
            {
                "run_id": plan,
                "finished_at": datetime(2026, 12, 5, 3, 9),
                "parent_run_id": predict,
            }
        ]
    )
    calls: list[int] = []

    def _loader() -> pl.DataFrame:
        calls.append(1)
        return catalog

    result = pull_official(
        local,
        Remote(target=str(data_bucket), kind="data", env={}),
        season=_SEASON,
        gw=14,
        checkpoint="T-6h",
        run_remotes=[Remote(target=str(lab), kind="lab", env={})],
        catalog_loader=_loader,
    )
    assert result.plan_run_ids == (plan,)
    assert result.predict_run_ids == (predict,)
    assert result.build_ids == ()
    assert calls == [1]
    assert (run_dir(local, plan) / "_SUCCESS").is_file()
    local_marker = local / marker.relative_to(data_bucket)
    resolved = OfficialPointer.model_validate_json(
        resolved_pointer_path(local_marker).read_text(encoding="utf-8")
    )
    assert resolved.plan_run_id == plan
    # The UI now lists the checkpoint via the resolved pointer.
    rows = _scan_official_pointers(local)
    assert [(r[2], r[3], r[4].plan_run_id) for r in rows] == [("T-6h", "v4_h3", plan)]


def test_pull_official_marker_unknown_line_and_garbage(tmp_path: Path) -> None:
    def _pull_with(body: str, name: str) -> None:
        bucket = tmp_path / name / "bucket"
        local = tmp_path / name / "local"
        local.mkdir(parents=True)
        cp = bucket / "official" / f"season={_SEASON}" / "gw=14" / "checkpoint=T-6h"
        cp.mkdir(parents=True)
        (cp / "line=nope.json").write_text(body, encoding="utf-8")
        pull_official(
            local,
            Remote(target=str(bucket), kind="data", env={}),
            season=_SEASON,
            gw=14,
            checkpoint="T-6h",
            catalog_loader=pl.DataFrame,
        )

    unknown = _marker(datetime(2026, 12, 5, 5, tzinfo=UTC), line="nope")
    with pytest.raises(OfficialPullError, match="not in configs/ops/production.yaml"):
        _pull_with(unknown.model_dump_json(), "unknown")
    with pytest.raises(OfficialPullError, match="neither an official pointer"):
        _pull_with('{"hello": 1}', "garbage")


def test_ui_skips_unresolved_marker(tmp_path: Path) -> None:
    from fplt.automation.checkpoints import write_plan_checkpoint_marker
    from fplt.types import GWKey
    from fplt.ui.data import _scan_official_pointers

    write_plan_checkpoint_marker(
        tmp_path, GWKey(_SEASON, 14), "T-24h", primary_line="v4_h3"
    )
    assert _scan_official_pointers(tmp_path) == []


def test_lab_run_remotes_drops_the_data_remote(monkeypatch: pytest.MonkeyPatch) -> None:
    import fplt.automation.plan_index as plan_index
    from fplt.cli import _lab_run_remotes

    data = Remote(target="fplt:fplt-data", kind="data", env={})
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    monkeypatch.setattr(plan_index, "plan_index_remotes", lambda *a, **k: [lab, data])
    assert _lab_run_remotes(data) == [lab]


def test_default_catalog_loader_uses_pull_remotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import fplt.automation.plan_index as plan_index
    from fplt.store.pull_official import _remote_plan_catalog

    seen: list[object] = []

    def _fake(*, remotes):
        seen.append(remotes)
        return pl.DataFrame({"run_id": ["x"]})

    monkeypatch.setattr(plan_index, "fetch_remote_plan_catalog", _fake)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    assert _remote_plan_catalog([remote])["run_id"].to_list() == ["x"]
    assert seen == [[remote]]
