"""Unit and local-dir integration tests for ``fplt.data.remote``."""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import SecretStr

from fplt.data import remote as remote_mod
from fplt.data.remote import (
    PUSHABLE,
    Remote,
    RemoteError,
    lsf,
    lsjson,
    pull,
    pull_files,
    push,
    push_files,
    push_replace,
)
from fplt.settings import Settings, get_settings
from fplt.utils.timing import (
    TimingSession,
    classify_phase,
    load_timing_records,
    timed_phase,
    timing_artifacts,
    timing_root,
    timing_session,
)

_HAS_RCLONE = shutil.which("rclone") is not None


@pytest.fixture(autouse=True)
def _isolate_timing_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep remote timing artifacts out of the repo ``./data`` tree."""
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "timing-root"))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_rclone_env_maps_settings_without_putting_secret_in_argv() -> None:
    settings = Settings(
        r2_account_id="acct",
        r2_access_key_id="AKIA",
        r2_secret_access_key=SecretStr("sekrit"),
        data_bucket="fplt-data",
    )
    env = remote_mod._rclone_env(settings)
    assert env["RCLONE_CONFIG_FPLT_TYPE"] == "s3"
    assert env["RCLONE_CONFIG_FPLT_PROVIDER"] == "Cloudflare"
    assert env["RCLONE_CONFIG_FPLT_ENDPOINT"] == (
        "https://acct.r2.cloudflarestorage.com"
    )
    assert env["RCLONE_CONFIG_FPLT_ACCESS_KEY_ID"] == "AKIA"
    assert env["RCLONE_CONFIG_FPLT_SECRET_ACCESS_KEY"] == "sekrit"
    assert env["RCLONE_CONFIG_FPLT_NO_CHECK_BUCKET"] == "true"


def test_from_settings_returns_none_when_bucket_unset() -> None:
    assert Remote.from_settings(Settings()) is None
    assert Remote.from_settings(Settings(lab_bucket="fplt-lab")) is None


def test_from_settings_returns_none_when_credentials_incomplete(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Bucket name alone must soft-skip off main; empty account yields ``.r2…``.

    Relies on the autouse host-env strip (#287); do not set ``GITHUB_REF=main``.
    """
    settings = Settings(data_bucket="fplt-data", lab_bucket="fplt-lab")
    with caplog.at_level(logging.INFO, logger="fplt.data.remote"):
        assert Remote.from_settings(settings) is None
        assert Remote.from_settings(settings, bucket="fplt-lab") is None
    assert "soft skip" in caplog.text
    assert "credentials incomplete" in caplog.text

    partial = Settings(
        data_bucket="fplt-data",
        r2_account_id="acct",
        r2_access_key_id="key",
        # secret missing
    )
    assert Remote.from_settings(partial) is None
    assert not remote_mod.r2_credentials_complete(partial)


def test_from_settings_raises_on_main_when_credentials_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GITHUB_REF=main with a configured bucket must not soft-skip (#278/#287)."""
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    settings = Settings(data_bucket="fplt-data")
    with pytest.raises(RemoteError, match="credentials incomplete on main"):
        Remote.from_settings(settings)


def test_from_settings_soft_skips_off_main_and_on_pull_request(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Non-main refs and pull_request keep soft-skip when secrets are empty."""
    settings = Settings(data_bucket="fplt-data")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/cursor/feature")
    monkeypatch.delenv("GITHUB_EVENT_NAME", raising=False)
    with caplog.at_level(logging.INFO, logger="fplt.data.remote"):
        assert Remote.from_settings(settings) is None
    assert "soft skip" in caplog.text

    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "pull_request")
    assert Remote.from_settings(settings) is None
    assert remote_mod.github_requires_r2() is False


def test_from_settings_builds_data_and_lab_remotes() -> None:
    settings = Settings(
        r2_account_id="acct",
        r2_access_key_id="key",
        r2_secret_access_key=SecretStr("secret"),
        data_bucket="fplt-data",
        lab_bucket="fplt-lab",
    )
    data = Remote.from_settings(settings)
    assert data is not None
    assert data.target == "fplt:fplt-data"
    assert data.kind == "data"
    assert "RCLONE_CONFIG_FPLT_ACCESS_KEY_ID" in data.env

    lab = Remote.from_settings(settings, bucket="fplt-lab")
    assert lab is not None
    assert lab.target == "fplt:fplt-lab"
    assert lab.kind == "lab"


def test_from_settings_rejects_unknown_bucket_name() -> None:
    settings = Settings(data_bucket="fplt-data", lab_bucket="fplt-lab")
    with pytest.raises(ValueError, match="unknown bucket"):
        Remote.from_settings(settings, bucket="other")


def test_pull_argv_shape_and_env(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        seen["args"] = args
        seen["env"] = env
        (tmp_path / "dest" / "new.txt").parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "dest" / "new.txt").write_text("x", encoding="utf-8")

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    remote = Remote(target="fplt:fplt-data", kind="data", env={"K": "V"})
    dest = tmp_path / "dest"
    written = pull(remote, "raw", dest)
    assert seen["args"] == [
        "copy",
        "fplt:fplt-data/raw",
        str(dest),
        "--immutable",
        "--fast-list",
        "--transfers",
        "16",
    ]
    assert seen["env"] == {"K": "V"}
    assert [path.name for path in written] == ["new.txt"]
    assert "sekrit" not in " ".join(seen["args"])  # type: ignore[arg-type]


def test_push_argv_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        seen["args"] = args
        seen["env"] = env

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    src = tmp_path / "src"
    src.mkdir()
    remote = Remote(target="fplt:fplt-lab", kind="lab", env={"E": "1"})
    push(remote, src, "runs/adhoc")
    assert seen["args"] == [
        "copy",
        str(src),
        "fplt:fplt-lab/runs/adhoc",
        "--immutable",
        "--fast-list",
    ]


def test_pull_files_and_push_files_use_one_files_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Named objects are one ``rclone copy --files-from``, not one per path."""
    seen: dict[str, object] = {}

    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        del env
        idx = args.index("--files-from")
        seen["args"] = args
        seen["rels"] = Path(args[idx + 1]).read_text(encoding="utf-8").splitlines()
        seen["list_path"] = args[idx + 1]

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    dest = tmp_path / "dest"
    assert pull_files(remote, "curated", dest, []) == []
    assert "args" not in seen
    rels = ["builds/build=ab.json", "tables/players/sha=cd.parquet"]
    assert pull_files(remote, "curated", dest, rels) == []
    args = seen["args"]
    assert isinstance(args, list)
    assert args[:3] == ["copy", "fplt:fplt-data/curated", str(dest)]
    assert "--immutable" in args
    assert "--no-traverse" in args
    assert "--transfers" in args
    assert seen["rels"] == rels
    assert not Path(str(seen["list_path"])).exists()

    src = tmp_path / "src"
    (src / "builds").mkdir(parents=True)
    (src / "builds" / "build=ab.json").write_text("{}", encoding="utf-8")
    push_files(remote, src, "curated", ["builds/build=ab.json"])
    pushed = seen["args"]
    assert isinstance(pushed, list)
    assert pushed[:3] == ["copy", str(src), "fplt:fplt-data/curated"]
    assert "--no-traverse" in pushed
    assert seen["rels"] == ["builds/build=ab.json"]
    with pytest.raises(ValueError, match="at least one"):
        push_files(remote, src, "curated", [])
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    with pytest.raises(ValueError, match="not pushable"):
        push_files(lab, src, "curated", ["builds/build=ab.json"])


def test_push_refuses_non_whitelisted_prefix() -> None:
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(ValueError, match="not pushable"):
        push(remote, Path("/tmp"), "experiments")
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    with pytest.raises(ValueError, match="not pushable"):
        push(lab, Path("/tmp"), "raw")
    assert "raw" in PUSHABLE["data"]
    assert "raw" not in PUSHABLE["lab"]
    assert "bench" in PUSHABLE["lab"]
    assert "bench" not in PUSHABLE["data"]


def test_lsjson_parses_files_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = json.dumps(
        [
            {"Path": "a/b.json.gz", "Size": 12, "IsDir": False},
            {"Path": "a", "Size": 0, "IsDir": True},
            {"Name": "c.json.gz", "Size": 3, "IsDir": False},
        ]
    )

    def fake_stdout(args: list[str], *, env: dict[str, str]) -> str:
        assert args[0] == "lsjson"
        assert "--files-only" in args
        return payload

    monkeypatch.setattr(remote_mod, "_rclone_stdout", fake_stdout)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    objects = lsjson(remote, "raw")
    assert [obj.path for obj in objects] == ["a/b.json.gz", "c.json.gz"]
    assert objects[0].size == 12


def test_lsjson_missing_prefix_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(args: list[str], *, env: dict[str, str]) -> str:
        raise RemoteError("directory not found")

    monkeypatch.setattr(remote_mod, "_rclone_stdout", missing)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    assert lsjson(remote, "raw/missing") == []


def test_lsjson_invalid_json_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_mod, "_rclone_stdout", lambda args, *, env: "not-json{")
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(RemoteError, match="invalid JSON"):
        lsjson(remote, "raw")


def test_lsjson_other_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(args: list[str], *, env: dict[str, str]) -> str:
        raise RemoteError("permission denied")

    monkeypatch.setattr(remote_mod, "_rclone_stdout", boom)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(RemoteError, match="permission"):
        lsjson(remote, "raw")


def test_lsf_missing_prefix_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(args: list[str], *, env: dict[str, str]) -> str:
        raise RemoteError("directory not found")

    monkeypatch.setattr(remote_mod, "_rclone_stdout", missing)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    assert lsf(remote, "official/season=2099-00/gw=1") == []


def test_lsf_other_error_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(args: list[str], *, env: dict[str, str]) -> str:
        raise RemoteError("permission denied")

    monkeypatch.setattr(remote_mod, "_rclone_stdout", boom)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(RemoteError, match="permission"):
        lsf(remote, "official/season=2024-25/gw=1")


def test_push_replace_status_omits_immutable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}

    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        seen["args"] = args

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    src = tmp_path / "status.json"
    src.write_text("{}", encoding="utf-8")
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    push_replace(remote, src, "status/status.json")
    assert seen["args"] == [
        "copyto",
        str(src),
        "fplt:fplt-data/status/status.json",
        "--fast-list",
    ]
    assert "--immutable" not in seen["args"]  # type: ignore[operator]


def test_push_replace_refuses_immutable_prefixes(tmp_path: Path) -> None:
    src = tmp_path / "x.json"
    src.write_text("{}", encoding="utf-8")
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(ValueError, match="mutable rewrite"):
        push_replace(remote, src, "raw/foo.json")
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    with pytest.raises(ValueError, match="mutable rewrite"):
        push_replace(lab, src, "catalog/x.json")
    with pytest.raises(ValueError, match="mutable rewrite"):
        push_replace(lab, src, "experiments/exp=1/manifest.json")


def test_push_replace_lab_status_allowed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        remote_mod, "_rclone", lambda args, *, env: seen.setdefault("args", args)
    )
    src = tmp_path / "budget.json"
    src.write_text("{}", encoding="utf-8")
    lab = Remote(target="fplt:fplt-lab", kind="lab", env={})
    push_replace(lab, src, "status/experiments/budget.json")
    assert seen["args"][2] == "fplt:fplt-lab/status/experiments/budget.json"  # type: ignore[index]


def test_rclone_nonzero_exit_raises_remote_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise subprocess.CalledProcessError(
            6, ["rclone", "copy"], stderr="immutable file modified"
        )

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(RemoteError, match="immutable"):
        remote_mod._rclone(["copy", "a", "b"], env={})


def test_missing_rclone_binary_raises_with_install_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("rclone")

    monkeypatch.setattr(subprocess, "run", missing)
    with pytest.raises(RemoteError, match="rclone is not installed"):
        remote_mod._rclone(["version"], env={})


def test_pull_propagates_rclone_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fail(args: list[str], *, env: dict[str, str]) -> None:
        raise RemoteError("failed")

    monkeypatch.setattr(remote_mod, "_rclone", fail)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with pytest.raises(RemoteError, match="failed"):
        pull(remote, "raw", tmp_path / "dest")


def test_pull_emits_remote_timing_artifact(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        dest = Path(args[2])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "a.bin").write_bytes(b"hello")

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    dest = tmp_path / "dest"
    with caplog.at_level(logging.INFO, logger="fplt.data.remote"):
        written = pull(remote, "raw", dest)
    assert [path.name for path in written] == ["a.bin"]
    records = load_timing_records(get_settings().data_dir, kind="remote")
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "remote"
    assert "remote/pull" in record["phases"]
    assert record["meta"]["op"] == "pull"
    assert record["meta"]["prefix"] == "raw"
    assert record["meta"]["n_objects"] == 1
    assert record["meta"]["bytes"] == 5
    assert "remote pull prefix=raw" in caplog.text
    assert classify_phase("remote/pull") == "io"


def test_pull_records_into_active_timing_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
        return None

    monkeypatch.setattr(remote_mod, "_rclone", fake_rclone)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    bag = TimingSession()
    with timing_artifacts(tmp_path / "run-root"):
        with timing_session(bag):
            with timed_phase("setup"):
                pull(remote, "raw", tmp_path / "empty-dest")
    assert bag.get("remote/pull") > 0
    assert bag.get("setup") >= bag.get("remote/pull")
    nested = list((timing_root(tmp_path / "run-root")).glob("remote_*.json"))
    assert len(nested) == 1


def test_push_emits_remote_timing_with_source_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", lambda args, *, env: None)
    src = tmp_path / "src"
    src.mkdir()
    (src / "x.txt").write_text("abcd", encoding="utf-8")
    remote = Remote(target="fplt:fplt-lab", kind="lab", env={})
    push(remote, src, "runs/adhoc")
    records = load_timing_records(get_settings().data_dir, kind="remote")
    assert len(records) == 1
    assert records[0]["meta"]["op"] == "push"
    assert records[0]["meta"]["bytes"] == 4
    assert records[0]["meta"]["n_objects"] == 1
    assert "remote/push" in records[0]["phases"]


@pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")
def test_local_rclone_files_from_skips_unnamed_and_guards_immutable(
    tmp_path: Path,
) -> None:
    """A named copy transfers only the listed files and still refuses a clash."""
    bucket = tmp_path / "bucket" / "curated"
    (bucket / "builds").mkdir(parents=True)
    (bucket / "tables" / "players").mkdir(parents=True)
    (bucket / "builds" / "build=ab.json").write_text("manifest", encoding="utf-8")
    (bucket / "tables" / "players" / "sha=aa.parquet").write_text("a", encoding="utf-8")
    (bucket / "tables" / "players" / "sha=bb.parquet").write_text("b", encoding="utf-8")
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    dest = tmp_path / "dest" / "curated"
    written = pull_files(
        remote,
        "curated",
        dest,
        ["builds/build=ab.json", "tables/players/sha=aa.parquet"],
    )
    assert sorted(path.name for path in written) == ["build=ab.json", "sha=aa.parquet"]
    assert not (dest / "tables" / "players" / "sha=bb.parquet").exists()
    assert (
        pull_files(
            remote,
            "curated",
            dest,
            ["builds/build=ab.json", "tables/players/sha=aa.parquet"],
        )
        == []
    )
    sha = dest / "tables" / "players" / "sha=aa.parquet"
    sha.write_text("changed", encoding="utf-8")
    with pytest.raises(RemoteError, match="immutable"):
        pull_files(remote, "curated", dest, ["tables/players/sha=aa.parquet"])
    missing = pull_files(
        remote, "curated", dest, ["tables/players/sha=missing.parquet"]
    )
    assert missing == []


@pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed")
def test_local_rclone_pull_push_immutable(tmp_path: Path) -> None:
    bucket = tmp_path / "bucket"
    raw = bucket / "raw"
    raw.mkdir(parents=True)
    (raw / "a.txt").write_text("abc", encoding="utf-8")
    remote = Remote(target=str(bucket), kind="data", env={})
    dest = tmp_path / "dest"

    first = pull(remote, "raw", dest)
    assert [path.name for path in first] == ["a.txt"]
    assert (dest / "a.txt").read_text(encoding="utf-8") == "abc"
    assert pull(remote, "raw", dest) == []

    (dest / "a.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(RemoteError, match="immutable"):
        pull(remote, "raw", dest)

    src = tmp_path / "upload"
    src.mkdir()
    (src / "b.txt").write_text("new", encoding="utf-8")
    push(remote, src, "raw")
    assert (raw / "b.txt").read_text(encoding="utf-8") == "new"
    (src / "b.txt").write_text("other", encoding="utf-8")
    with pytest.raises(RemoteError, match="immutable"):
        push(remote, src, "raw")


def test_lsjson_uses_fast_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: per-directory listing of raw/ (thousands of vaastav player
    dirs) took >60 min and timed out every curate run on 2026-11-28."""
    seen: list[list[str]] = []

    def fake(args: list[str], *, env: dict[str, str]) -> str:
        seen.append(args)
        return "[]"

    monkeypatch.setattr(remote_mod, "_rclone_stdout", fake)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    assert lsjson(remote, "raw") == []
    assert "--fast-list" in seen[0]
    assert seen[0][:2] == ["lsjson", "fplt:fplt-data/raw"]


def test_lsjson_skips_modtime_and_mimetype(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: modtime costs one HEAD per R2 object (7004 s for 25k objects)."""
    seen: list[list[str]] = []

    def fake(args: list[str], *, env: dict[str, str]) -> str:
        seen.append(args)
        return "[]"

    monkeypatch.setattr(remote_mod, "_rclone_stdout", fake)
    lsjson(Remote(target="fplt:fplt-data", kind="data", env={}), "raw")
    assert "--no-modtime" in seen[0]
    assert "--no-mimetype" in seen[0]


def test_lsf_dirs_only_keeps_directories(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def fake(args: list[str], *, env: dict[str, str]) -> str:
        seen.append(args)
        return "season=2024-25/\nseason=2025-26/\n"

    monkeypatch.setattr(remote_mod, "_rclone_stdout", fake)
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    out = remote_mod.lsf(remote, "raw/fpl_api", dirs_only=True)
    assert out == ["season=2024-25", "season=2025-26"]
    assert "--dirs-only" in seen[0]
    assert "-R" not in seen[0]


def _fake_pull_rclone(tmp_path: Path):
    def fake(args: list[str], *, env: dict[str, str]) -> None:
        del env
        dest = Path(args[2])
        (dest / f"f{len(list(dest.iterdir()))}.bin").write_bytes(b"xy")

    return fake


def test_lone_pull_logs_info_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", _fake_pull_rclone(tmp_path))
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with caplog.at_level(logging.DEBUG, logger="fplt.data.remote"):
        pull(remote, "raw", tmp_path / "d")
    rows = [r for r in caplog.records if r.getMessage().startswith("remote pull")]
    assert [r.levelno for r in rows] == [logging.INFO]


def test_transfer_group_collapses_calls_into_one_info_line(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", _fake_pull_rclone(tmp_path))
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    with caplog.at_level(logging.DEBUG, logger="fplt.data.remote"):
        with remote_mod.transfer_group("demo"):
            with remote_mod.transfer_group("nested"):  # folds into the outer one
                pull(remote, "a", tmp_path / "d1")
            pull(remote, "b", tmp_path / "d2")
            pull(remote, "c", tmp_path / "d3")
    calls = [r for r in caplog.records if r.getMessage().startswith("remote pull")]
    assert [r.levelno for r in calls] == [logging.DEBUG] * 3
    info = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(info) == 1
    assert "demo: calls=3 objects=3 bytes=6" in info[0].getMessage()


def test_transfer_group_logs_even_when_block_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="fplt.data.remote"):
        with pytest.raises(RuntimeError):
            with remote_mod.transfer_group("boom"):
                raise RuntimeError("x")
    assert "remote transfer boom: calls=0" in caplog.text


def test_grouped_transfers_decorator_wraps_call(
    caplog: pytest.LogCaptureFixture,
) -> None:
    @remote_mod.grouped_transfers("deco")
    def work(n: int) -> int:
        """Return n."""
        return n

    with caplog.at_level(logging.INFO, logger="fplt.data.remote"):
        assert work(3) == 3
    assert "remote transfer deco" in caplog.text
    assert work.__name__ == "work"
