"""Tests for ``fplt data pull --experiments`` / ``--build latest`` (#449).

rclone is emulated against local directories (same approach as test_remote's
monkeypatched calls), so these tests need no binary and no network.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from pydantic import SecretStr

from fplt.automation.curate import curated_latest_path, write_curated_latest
from fplt.cli import main
from fplt.data import remote as remote_mod
from fplt.data.remote import Remote, RemoteError
from fplt.data.store import DataStore
from fplt.loop.runner import REGISTER_UPDATES_KEY
from fplt.schemas.manifests import (
    AsOfDeadline,
    BuildManifest,
    BuildTableEntry,
    CuratedLatestPointer,
    ExperimentArm,
    ExperimentManifest,
    ExperimentWindow,
)
from fplt.settings import Settings, get_settings
from fplt.store.builds import STAGING_VERSION, write_build_manifest, write_table
from fplt.store.experiments import experiment_dir, write_experiment_manifest
from fplt.store.pull_experiments import (
    pull_build_latest,
    pull_experiments,
    pull_register_updates,
    require_lab_remote,
)
from fplt.store.pull_official import OfficialPullError
from fplt.store.runs import RunWriter, run_dir
from fplt.types import GWKey

_NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)
_SINCE = _NOW - timedelta(days=14)


def _fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
    """Emulate ``rclone copy SRC DEST --immutable`` on local paths."""
    assert args[0] == "copy"
    src, dest = Path(args[1]), Path(args[2])
    if not src.exists():
        raise RemoteError("directory not found")
    files = [src] if src.is_file() else sorted(p for p in src.rglob("*") if p.is_file())
    for path in files:
        rel = Path(path.name) if src.is_file() else path.relative_to(src)
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != path.read_bytes():
                raise RemoteError(f"immutable: {target} differs")
            continue
        shutil.copy2(path, target)


def _fake_stdout(args: list[str], *, env: dict[str, str]) -> str:
    """Emulate ``rclone lsf SRC -R`` on a local directory."""
    assert args[0] == "lsf"
    src = Path(args[1])
    if not src.is_dir():
        raise RemoteError("directory not found")
    return "\n".join(
        p.relative_to(src).as_posix() for p in sorted(src.rglob("*")) if p.is_file()
    )


@pytest.fixture(autouse=True)
def _local_rclone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", _fake_rclone)
    monkeypatch.setattr(remote_mod, "_rclone_stdout", _fake_stdout)


def _experiment(root: Path, exp_id: str, submitted_at: datetime) -> None:
    write_experiment_manifest(
        root,
        ExperimentManifest(
            experiment_id=exp_id,
            flavour="comparison",
            question="Does x help?",
            arms=[
                ExperimentArm(
                    arm="control", role="control", spec_hash="a" * 64, spec_label="c"
                )
            ],
            windows=[
                ExperimentWindow(
                    role="primary", seasons=["2024-25"], from_gw=1, to_gw=10
                )
            ],
            horizon=1,
            code_sha="abc",
            lockfile_hash="b" * 64,
            submitted_by="test",
            host="test",
            submitted_at=submitted_at,
        ),
    )
    results = experiment_dir(root, exp_id) / "results"
    results.mkdir(exist_ok=True)
    (results / "verdict.json").write_text("{}", encoding="utf-8")
    (experiment_dir(root, exp_id) / "summary.md").write_text("# s", encoding="utf-8")


def _post_gw_run(root: Path, *, gw: int, purpose: str = "post_gw") -> str:
    with RunWriter(
        root,
        kind="official",
        mode="live",
        run_type="eval",
        purpose=purpose,
        spec_hash="a" * 64,
        spec_label="post_gw",
        model_id="m",
        as_of=[AsOfDeadline(season="2026-27", gw=gw, deadline_utc=_NOW)],
        horizon=1,
        code_sha="abc",
        code_dirty=False,
        lockfile_hash="b" * 64,
        host="test",
        raw_manifest_hash="c" * 64,
        staged_digests={},
        started_at=datetime.now(UTC),
    ) as writer:
        writer.write_json("brief.json", {"gw": gw})
        writer.write_text("brief.md", f"# gw {gw}")
        writer.write_json("context.json", {"gw": gw})
        writer.write_text("context.md", f"# ctx {gw}")
        writer.write_text("scorecard.txt", "big")
    return writer.run_id


@pytest.fixture
def buckets(tmp_path: Path) -> tuple[Path, Path, Remote, Remote, Path]:
    lab_dir, data_dir, local = tmp_path / "lab", tmp_path / "data", tmp_path / "local"
    for path in (lab_dir, data_dir, local):
        path.mkdir()
    lab = Remote(target=str(lab_dir), kind="lab", env={})
    data = Remote(target=str(data_dir), kind="data", env={})
    return lab_dir, data_dir, lab, data, local


def test_pull_experiments_filters_by_since_and_pulls_briefs(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    lab_dir, data_dir, lab, data, local = buckets
    _experiment(lab_dir, "exp_new", _NOW - timedelta(days=1))
    _experiment(lab_dir, "exp_old", _NOW - timedelta(days=60))
    # stray key without a manifest and a nested non-manifest are ignored
    (lab_dir / "experiments" / "exp=exp_new" / "results" / "manifest.json").write_text(
        "{}", encoding="utf-8"
    )
    (lab_dir / "experiments" / "README").write_text("x", encoding="utf-8")
    run_id = _post_gw_run(data_dir, gw=13)
    _post_gw_run(data_dir, gw=12, purpose="other")

    result = pull_experiments(local, lab, data, since=_SINCE)

    assert result.experiment_ids == ("exp_new",)
    assert result.run_ids == (run_id,)
    exp = experiment_dir(local, "exp_new")
    assert (exp / "manifest.json").is_file()
    assert (exp / "results" / "verdict.json").is_file()
    assert (exp / "summary.md").is_file()
    assert not experiment_dir(local, "exp_old").exists()
    assert (run_dir(local, run_id) / "brief.json").is_file()
    assert (run_dir(local, run_id) / "brief.md").is_file()
    assert (run_dir(local, run_id) / "context.json").is_file()
    assert (run_dir(local, run_id) / "context.md").is_file()
    assert not (run_dir(local, run_id) / "scorecard.txt").exists()
    assert not (local / "catalog").exists()
    assert result.n_written == 4 + 4  # 4 experiment files + brief and context files


def test_pull_experiments_is_idempotent(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    lab_dir, data_dir, lab, data, local = buckets
    _experiment(lab_dir, "exp_a", _NOW)
    _post_gw_run(data_dir, gw=13)
    first = pull_experiments(local, lab, data, since=_SINCE)
    second = pull_experiments(local, lab, data, since=_SINCE)
    assert first.n_written > 0
    assert second.n_written == 0
    assert second.experiment_ids == first.experiment_ids


def test_pull_experiments_empty_buckets(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, _data_dir, lab, data, local = buckets
    result = pull_experiments(local, lab, data, since=_SINCE)
    assert result == result.__class__((), (), 0)


def test_pull_experiments_skips_unreadable_manifest(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    lab_dir, _data_dir, lab, data, local = buckets
    bad = lab_dir / "experiments" / "exp=bad"
    bad.mkdir(parents=True)
    (bad / "manifest.json").write_text("not json", encoding="utf-8")
    result = pull_experiments(local, lab, data, since=_SINCE)
    assert result.experiment_ids == ()
    assert "unreadable manifest" in caplog.text


def test_pull_briefs_old_runs_excluded_and_missing_brief_file_tolerated(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, data_dir, lab, data, local = buckets
    run_id = _post_gw_run(data_dir, gw=13)
    (run_dir(data_dir, run_id) / "brief.md").unlink()
    late = _NOW + timedelta(days=400)
    assert pull_experiments(local, lab, data, since=late).run_ids == ()
    result = pull_experiments(local, lab, data, since=_SINCE)
    assert result.run_ids == (run_id,)
    assert not (run_dir(local, run_id) / "brief.md").exists()


def test_pull_briefs_propagates_other_remote_errors(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, data_dir, lab, data, local = buckets
    _post_gw_run(data_dir, gw=13)
    real = remote_mod._rclone

    def flaky(args: list[str], *, env: dict[str, str]) -> None:
        if args[1].endswith("brief.json"):
            raise RemoteError("boom")
        real(args, env=env)

    monkeypatch.setattr(remote_mod, "_rclone", flaky)
    with pytest.raises(RemoteError, match="boom"):
        pull_experiments(local, lab, data, since=_SINCE)


def test_pull_briefs_catalog_error_propagates(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, _data_dir, lab, data, local = buckets

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        raise RemoteError("denied")

    monkeypatch.setattr(remote_mod, "_rclone", boom)
    with pytest.raises(RemoteError, match="denied"):
        pull_experiments(local, lab, data, since=_SINCE)


def _seed_build(bucket: Path) -> str:
    players = pl.DataFrame(
        {
            "season": ["2026-27"],
            "player_key": [100],
            "element_id": [10],
            "team_key": [3],
            "position": ["MID"],
            "web_name": ["Saka"],
            "available_at": [_NOW],
            "source": ["test"],
        }
    )
    entry = write_table(bucket, "players", players)
    build_id = "cafe" * 8
    manifest = BuildManifest(
        build_id=build_id,
        created_at=_NOW,
        staging_version=STAGING_VERSION,
        code_sha="abc",
        raw_manifest_hash="d" * 64,
        raw_cutoff=_NOW,
        tables={
            "players": BuildTableEntry(
                sha=entry.sha, rows=entry.rows, schema_hash=entry.schema_hash
            )
        },
    )
    write_build_manifest(bucket, manifest)
    write_curated_latest(
        bucket,
        CuratedLatestPointer(
            build_id=build_id, created_at=_NOW, raw_cutoff=_NOW, code_sha="abc"
        ),
    )
    return build_id


def test_pull_build_latest_pulls_then_skips_when_complete(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, data_dir, _lab, data, local = buckets
    build_id = _seed_build(data_dir)
    assert pull_build_latest(local, data) == build_id
    assert (local / "curated" / "builds" / f"build={build_id}.json").is_file()
    assert (local / "curated" / "tables" / "players").is_dir()
    calls: list[list[str]] = []
    real = remote_mod._rclone
    monkeypatch.setattr(
        remote_mod,
        "_rclone",
        lambda args, *, env: (calls.append(args), real(args, env=env))[1],
    )
    assert pull_build_latest(local, data) == build_id
    # only the mutable pointer is re-read; the complete build is not re-pulled
    assert [c[1].endswith("latest.json") for c in calls] == [True]


def test_pull_build_latest_replaces_changed_pointer(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, data_dir, _lab, data, local = buckets
    _seed_build(data_dir)
    pull_build_latest(local, data)
    write_curated_latest(
        data_dir,
        CuratedLatestPointer(
            build_id="cafe" * 8,
            created_at=_NOW,
            raw_cutoff=_NOW + timedelta(hours=1),
            code_sha="def",
        ),
    )
    pull_build_latest(local, data)
    assert "def" in curated_latest_path(local).read_text(encoding="utf-8")


def test_pull_build_latest_repulls_when_table_missing(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, data_dir, _lab, data, local = buckets
    build_id = _seed_build(data_dir)
    pull_build_latest(local, data)
    for parquet in (local / "curated" / "tables").rglob("*.parquet"):
        parquet.unlink()
    assert pull_build_latest(local, data) == build_id
    assert list((local / "curated" / "tables").rglob("*.parquet"))


def test_pull_build_latest_errors(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, data_dir, _lab, data, local = buckets
    with pytest.raises(OfficialPullError, match="no status/curated/latest.json"):
        pull_build_latest(local, data)
    pointer = data_dir / "status" / "curated"
    pointer.mkdir(parents=True)
    (pointer / "latest.json").write_text("{bad", encoding="utf-8")
    with pytest.raises(OfficialPullError, match="invalid curated latest"):
        pull_build_latest(local, data)


def test_pull_build_latest_pointer_dir_without_file_and_remote_error(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, data_dir, _lab, data, local = buckets
    monkeypatch.setattr(remote_mod, "_rclone", lambda args, *, env: None)
    with pytest.raises(OfficialPullError, match="no status/curated/latest.json"):
        pull_build_latest(local, data)

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        raise RemoteError("denied")

    monkeypatch.setattr(remote_mod, "_rclone", boom)
    with pytest.raises(RemoteError, match="denied"):
        pull_build_latest(local, data)


def test_require_lab_remote() -> None:
    with pytest.raises(RemoteError, match="FPLT_LAB_BUCKET"):
        require_lab_remote(Settings(data_bucket="fplt-data"))
    cfg = Settings(
        data_bucket="fplt-data",
        lab_bucket="fplt-lab",
        r2_account_id="a",
        r2_access_key_id=SecretStr("k"),
        r2_secret_access_key=SecretStr("s"),
    )
    remote = require_lab_remote(cfg)
    assert remote.kind == "lab"
    assert remote.target == "fplt:fplt-lab"


def _cli_env(
    monkeypatch: pytest.MonkeyPatch, local: Path, lab: Remote, data: Remote
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(local))
    get_settings.cache_clear()
    monkeypatch.setattr(
        "fplt.store.pull_official.require_data_remote", lambda settings=None: data
    )
    monkeypatch.setattr(
        "fplt.store.pull_experiments.require_lab_remote", lambda settings=None: lab
    )


def test_cli_experiments_and_build(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lab_dir, data_dir, lab, data, local = buckets
    build_id = _seed_build(data_dir)
    _experiment(lab_dir, "exp_cli", datetime.now(UTC) - timedelta(days=1))
    _cli_env(monkeypatch, local, lab, data)
    try:
        main(
            ["data", "pull", "--experiments", "--build", "latest"]
            + ["--data-dir", str(local)]
        )
    finally:
        get_settings.cache_clear()
    out = capsys.readouterr().out
    assert f"build pull: build_id={build_id}" in out
    assert "experiments=['exp_cli']" in out
    assert (experiment_dir(local, "exp_cli") / "manifest.json").is_file()


def test_cli_requires_a_mode(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data", "pull"])
    assert exc.value.code == 2
    assert "--experiments" in capsys.readouterr().err


def test_cli_bad_since_exits_2(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _lab_dir, _data_dir, lab, data, local = buckets
    _cli_env(monkeypatch, local, lab, data)
    try:
        with pytest.raises(SystemExit) as exc:
            main(["data", "pull", "--experiments", "--since", "soon"])
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert "invalid --since" in capsys.readouterr().err


def test_cli_remote_errors_exit_1(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _lab_dir, _data_dir, lab, data, local = buckets
    _cli_env(monkeypatch, local, lab, data)
    try:
        with pytest.raises(SystemExit) as exc:
            main(["data", "pull", "--build", "latest"])
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 1
    assert "no status/curated/latest.json" in capsys.readouterr().err


def test_pull_register_updates_replaces_changed_local_file(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    lab_dir, _data_dir, lab, _data, local = buckets
    key = Path(REGISTER_UPDATES_KEY)
    remote_file = lab_dir / key
    remote_file.parent.mkdir(parents=True)
    remote_file.write_text('{"a": 1}\n', encoding="utf-8")
    assert pull_register_updates(local, lab) is True
    assert (local / key).read_text(encoding="utf-8") == '{"a": 1}\n'
    remote_file.write_text('{"a": 1}\n{"a": 2}\n', encoding="utf-8")
    assert pull_register_updates(local, lab) is True
    assert (local / key).read_text(encoding="utf-8") == '{"a": 1}\n{"a": 2}\n'


def test_pull_register_updates_absent_remote_keeps_local(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    _lab_dir, _data_dir, lab, _data, local = buckets
    assert pull_register_updates(local, lab) is False
    assert not (local / REGISTER_UPDATES_KEY).exists()


def test_pull_register_updates_empty_prefix_dir_is_absent(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    lab_dir, _data_dir, lab, _data, local = buckets
    (lab_dir / REGISTER_UPDATES_KEY).mkdir(parents=True)
    assert pull_register_updates(local, lab) is False


def test_pull_register_updates_reraises_other_errors(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, _data_dir, lab, _data, local = buckets

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        raise RemoteError("auth failed")

    monkeypatch.setattr(remote_mod, "_rclone", boom)
    with pytest.raises(RemoteError, match="auth failed"):
        pull_register_updates(local, lab)


def test_pull_experiments_pulls_register_updates(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    lab_dir, _data_dir, lab, data, local = buckets
    remote_file = lab_dir / REGISTER_UPDATES_KEY
    remote_file.parent.mkdir(parents=True)
    remote_file.write_text("x\n", encoding="utf-8")
    result = pull_experiments(local, lab, data, since=_SINCE)
    assert result.register_updates is True
    assert (local / REGISTER_UPDATES_KEY).read_text(encoding="utf-8") == "x\n"


def _seed_build_with_gameweeks(bucket: Path) -> str:
    """A build whose ``gameweeks`` table has 2023-24 gw1 (vaastav history)."""
    build_id = _seed_build(bucket)
    gameweeks = pl.DataFrame(
        {
            "season": ["2023-24"],
            "gw": [1],
            "deadline_time": [datetime(2023, 8, 11, 17, 30, tzinfo=UTC)],
            "finished": [True],
            "data_checked": [True],
            "available_at": [datetime(2023, 8, 1, tzinfo=UTC)],
            "source": ["vaastav"],
        }
    )
    entry = write_table(bucket, "gameweeks", gameweeks)
    from fplt.store.builds import load_build_manifest

    old = load_build_manifest(bucket, build_id)
    tables = {
        **old.tables,
        "gameweeks": BuildTableEntry(
            sha=entry.sha, rows=entry.rows, schema_hash=entry.schema_hash
        ),
    }
    (bucket / "curated" / "builds" / f"build={build_id}.json").unlink()
    write_build_manifest(bucket, old.model_copy(update={"tables": tables}))
    return build_id


def test_pull_build_latest_hydrates_staged_for_experiments(
    buckets: tuple[Path, Path, Remote, Remote, Path],
) -> None:
    """Regression: the first real experiment run failed with
    ``no gameweek 2023-24 gw1``. The build was pulled into ``curated/`` but the
    harness reads ``staged/``, which a fresh runner never had."""
    _lab_dir, data_dir, _lab, data, local = buckets
    _seed_build_with_gameweeks(data_dir)
    gw = GWKey("2023-24", 1)

    pull_build_latest(local, data)  # default: curated/ only, as before
    with pytest.raises(KeyError, match="no gameweek 2023-24 gw1"):
        DataStore(local).deadline(gw)

    pull_build_latest(local, data, hydrate_staged=True)
    assert DataStore(local).deadline(gw) == datetime(2023, 8, 11, 17, 30, tzinfo=UTC)
    assert DataStore(local).read("players").height == 1


def test_cli_data_pull_build_hydrate_staged(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _lab_dir, data_dir, lab, data, local = buckets
    build_id = _seed_build_with_gameweeks(data_dir)
    _cli_env(monkeypatch, local, lab, data)
    try:
        main(["data", "pull", "--build", "latest", "--hydrate-staged"])
    finally:
        get_settings.cache_clear()
    assert f"build pull: build_id={build_id}" in capsys.readouterr().out
    assert (local / "staged" / "gameweeks" / "part.parquet").is_file()


def test_cli_hydrate_staged_requires_build(
    buckets: tuple[Path, Path, Remote, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _lab_dir, _data_dir, lab, data, local = buckets
    _cli_env(monkeypatch, local, lab, data)
    try:
        with pytest.raises(SystemExit) as exc:
            main(["data", "pull", "--experiments", "--hydrate-staged"])
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 2
    assert "--hydrate-staged needs --build latest" in capsys.readouterr().err
