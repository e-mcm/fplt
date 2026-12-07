"""Local-Remote tests for ``fplt data pull --run`` (#782)."""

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
from fplt.schemas.manifests import AsOfDeadline, BuildManifest, BuildTableEntry
from fplt.settings import Settings, get_settings
from fplt.store.builds import (
    STAGING_VERSION,
    build_manifest_path,
    write_build_manifest,
    write_table,
)
from fplt.store.pull_official import (
    RunPullError,
    pull_run,
    require_run_pull_remotes,
)
from fplt.store.runs import RunWriter, run_dir

_TS = datetime(2026, 12, 7, 0, 54, tzinfo=UTC)
_SEASON = "2026-27"
_HAS_RCLONE = shutil.which("rclone") is not None

pytestmark = pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")


def _succeed(
    data_dir: Path,
    run_id: str,
    *,
    run_type: str = "predict",
    build_id: str | None = None,
    parent_run_id: str | None = None,
    plan_horizon: int | None = None,
    line: str | None = None,
) -> str:
    kwargs: dict[str, object] = {
        "kind": "adhoc",
        "mode": "live",
        "run_type": run_type,
        "spec_hash": "a" * 64,
        "spec_label": "dc_layered_v4_native",
        "model_id": "deadbeef",
        "as_of": [AsOfDeadline(season=_SEASON, gw=15, deadline_utc=_TS)],
        "horizon": plan_horizon or 3,
        "code_sha": "abc1234",
        "code_dirty": False,
        "lockfile_hash": "b" * 64,
        "host": "test",
        "raw_manifest_hash": "c" * 64,
        "staged_digests": {},
        "started_at": _TS,
        "run_id": run_id,
        "build_id": build_id,
        "auto_build_id": False,
        "parent_run_id": parent_run_id,
    }
    if plan_horizon is not None:
        kwargs["plan_horizon"] = plan_horizon
    if line is not None:
        kwargs["line"] = line
        kwargs["squad_mode"] = "real"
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


def _seed_build(bucket: Path) -> str:
    """Write a curated build with a players table; return build_id."""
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
    build_id = "beef" * 8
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
    return build_id


def test_require_run_pull_remotes_names_fplt_r2() -> None:
    with pytest.raises(RemoteError, match="FPLT_R2_ACCOUNT_ID"):
        require_run_pull_remotes(Settings())
    with pytest.raises(RemoteError, match="fplt data pull --run"):
        require_run_pull_remotes(Settings(data_bucket="fplt-data"))


def test_require_run_pull_remotes_data_then_lab() -> None:
    data, remotes = require_run_pull_remotes(
        Settings(
            data_bucket="fplt-data",
            lab_bucket="fplt-lab",
            r2_account_id="acct",
            r2_access_key_id="key",
            r2_secret_access_key=SecretStr("secret"),
        )
    )
    assert data.target == "fplt:fplt-data"
    assert [r.target for r in remotes] == ["fplt:fplt-data", "fplt:fplt-lab"]


def test_pull_run_found_in_data(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    local = tmp_path / "local"
    local.mkdir()
    build_id = _seed_build(data_bucket)
    run_id = _succeed(data_bucket, "r_20261207T005327Z_d313e7", build_id=build_id)
    remotes = [Remote(target=str(data_bucket), kind="data", env={})]

    result = pull_run(local, remotes, run_id, with_parent=False, with_build=True)

    assert result.run_id == run_id
    assert result.parent_run_id is None
    assert result.build_ids == (build_id,)
    assert result.n_written > 0
    assert (run_dir(local, run_id) / "_SUCCESS").is_file()
    assert build_manifest_path(local, build_id).is_file()


def test_pull_run_found_only_in_lab(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    lab_bucket = tmp_path / "lab-bucket"
    local = tmp_path / "local"
    local.mkdir()
    data_bucket.mkdir()
    build_id = _seed_build(data_bucket)
    run_id = _succeed(lab_bucket, "r_20261207T005400Z_eb6456", build_id=build_id)
    remotes = [
        Remote(target=str(data_bucket), kind="data", env={}),
        Remote(target=str(lab_bucket), kind="lab", env={}),
    ]

    result = pull_run(
        local,
        remotes,
        run_id,
        with_parent=False,
        with_build=True,
        build_remote=remotes[0],
    )

    assert result.run_id == run_id
    assert result.build_ids == (build_id,)
    assert (run_dir(local, run_id) / "_SUCCESS").is_file()


def test_pull_run_missing_both_buckets_named_error(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    lab_bucket = tmp_path / "lab-bucket"
    local = tmp_path / "local"
    local.mkdir()
    data_bucket.mkdir()
    lab_bucket.mkdir()
    remotes = [
        Remote(target=str(data_bucket), kind="data", env={}),
        Remote(target=str(lab_bucket), kind="lab", env={}),
    ]

    with pytest.raises(RunPullError, match="missing in data and lab") as excinfo:
        pull_run(local, remotes, "r_missing", with_parent=False, with_build=False)
    assert "official pointer" not in str(excinfo.value)


def test_pull_run_incomplete_without_success(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    local = tmp_path / "local"
    local.mkdir()
    run_id = _succeed(data_bucket, "r_20261207T010000Z_partial")
    (run_dir(data_bucket, run_id) / "_SUCCESS").unlink()
    remotes = [Remote(target=str(data_bucket), kind="data", env={})]

    with pytest.raises(RunPullError, match="incomplete \\(missing _SUCCESS\\)"):
        pull_run(local, remotes, run_id, with_parent=False, with_build=False)


def test_pull_run_parent_and_build(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    lab_bucket = tmp_path / "lab-bucket"
    local = tmp_path / "local"
    local.mkdir()
    build_id = _seed_build(data_bucket)
    predict = _succeed(lab_bucket, "r_20261207T005327Z_d313e7", build_id=build_id)
    plan = _succeed(
        lab_bucket,
        "r_20261207T005400Z_eb6456",
        run_type="plan",
        plan_horizon=5,
        line="v4_h5",
        parent_run_id=predict,
        build_id=build_id,
    )
    remotes = [
        Remote(target=str(data_bucket), kind="data", env={}),
        Remote(target=str(lab_bucket), kind="lab", env={}),
    ]

    result = pull_run(
        local,
        remotes,
        plan,
        with_parent=None,  # default on for plan
        with_build=True,
        build_remote=remotes[0],
    )

    assert result.run_id == plan
    assert result.parent_run_id == predict
    assert result.build_ids == (build_id,)
    assert (run_dir(local, plan) / "_SUCCESS").is_file()
    assert (run_dir(local, predict) / "_SUCCESS").is_file()
    assert list((local / "curated" / "tables" / "players").glob("sha=*.parquet"))


def test_pull_run_idempotent_repull(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    local = tmp_path / "local"
    local.mkdir()
    run_id = _succeed(data_bucket, "r_20261207T005327Z_again")
    remotes = [Remote(target=str(data_bucket), kind="data", env={})]

    first = pull_run(local, remotes, run_id, with_parent=False, with_build=False)
    second = pull_run(local, remotes, run_id, with_parent=False, with_build=False)

    assert first.n_written > 0
    assert second.n_written == 0


def test_pull_run_plan_without_parent_id_fails(tmp_path: Path) -> None:
    data_bucket = tmp_path / "data-bucket"
    local = tmp_path / "local"
    local.mkdir()
    plan = _succeed(
        data_bucket,
        "r_20261207T005400Z_orphan",
        run_type="plan",
        plan_horizon=3,
        line="v4_h3",
        parent_run_id=None,
    )
    remotes = [Remote(target=str(data_bucket), kind="data", env={})]

    with pytest.raises(RunPullError, match="no parent_run_id"):
        pull_run(local, remotes, plan, with_parent=True, with_build=False)


def test_pull_run_with_build_needs_data_remote(tmp_path: Path) -> None:
    lab_bucket = tmp_path / "lab-bucket"
    local = tmp_path / "local"
    local.mkdir()
    run_id = _succeed(lab_bucket, "r_20261207T005327Z_labonly")
    remotes = [Remote(target=str(lab_bucket), kind="lab", env={})]

    with pytest.raises(RunPullError, match="needs a data-bucket remote"):
        pull_run(local, remotes, run_id, with_parent=False, with_build=True)


def test_require_run_pull_remotes_skips_soft_none_lab(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = Settings(
        data_bucket="fplt-data",
        lab_bucket="fplt-lab",
        r2_account_id="acct",
        r2_access_key_id="key",
        r2_secret_access_key=SecretStr("secret"),
    )
    data = Remote(target="fplt:fplt-data", kind="data", env={})

    def _from_settings(s: Settings, bucket: str | None = None) -> Remote | None:
        name = s.data_bucket if bucket is None else bucket
        if name == s.data_bucket:
            return data
        return None

    monkeypatch.setattr("fplt.store.pull_official.Remote.from_settings", _from_settings)
    got, remotes = require_run_pull_remotes(cfg)
    assert got is data
    assert remotes == [data]


def test_cli_data_pull_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    data_bucket = tmp_path / "data-bucket"
    lab_bucket = tmp_path / "lab-bucket"
    local = tmp_path / "local"
    local.mkdir()
    build_id = _seed_build(data_bucket)
    predict = _succeed(lab_bucket, "r_cli_pred", build_id=build_id)
    plan = _succeed(
        lab_bucket,
        "r_cli_plan",
        run_type="plan",
        plan_horizon=5,
        line="v4_h5",
        parent_run_id=predict,
        build_id=build_id,
    )
    monkeypatch.setattr(
        "fplt.store.pull_official.require_run_pull_remotes",
        lambda settings=None: (
            Remote(target=str(data_bucket), kind="data", env={}),
            [
                Remote(target=str(data_bucket), kind="data", env={}),
                Remote(target=str(lab_bucket), kind="lab", env={}),
            ],
        ),
    )
    get_settings.cache_clear()
    try:
        assert main(["data", "pull", "--run", plan, "--data-dir", str(local)]) is None
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert f"run pull: run={plan}" in out
    assert (run_dir(local, plan) / "_SUCCESS").is_file()
    assert (run_dir(local, predict) / "_SUCCESS").is_file()
    assert build_manifest_path(local, build_id).is_file()


def test_cli_with_parent_requires_run(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data", "pull", "--official", "latest", "--no-with-parent"])
    assert exc.value.code == 2
    assert "--with-parent / --with-build need --run" in capsys.readouterr().err


def test_cli_run_pull_error_exits_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local = tmp_path / "local"
    local.mkdir()
    monkeypatch.setattr(
        "fplt.store.pull_official.require_run_pull_remotes",
        lambda settings=None: (_ for _ in ()).throw(
            RemoteError("fplt data pull --run requires FPLT_R2_ACCOUNT_ID")
        ),
    )
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main(["data", "pull", "--run", "r_x", "--data-dir", str(local)])
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 1
    assert "FPLT_R2_ACCOUNT_ID" in capsys.readouterr().err
