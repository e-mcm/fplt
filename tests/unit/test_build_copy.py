"""One rclone copy per curated build (pull_build / push_build).

A per-sha fan-out shows up as more than one ``rclone copy`` for a build
that has several tables. These tests fail on that fan-out.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from fplt.data import remote as remote_mod
from fplt.data.remote import Remote, RemoteError
from fplt.store.builds import load_build_manifest, table_sha_path
from fplt.store.pull_official import OfficialPullError, pull_build
from fplt.store.push import push_build
from tests.unit.test_push_build import _make_build


def _rels(args: list[str]) -> list[str]:
    list_path = Path(args[args.index("--files-from") + 1])
    return [line for line in list_path.read_text(encoding="utf-8").splitlines() if line]


def _apply_files_from(args: list[str]) -> None:
    """Copy listed files; skip missing ones; refuse a byte clash."""
    src, dest = Path(args[1]), Path(args[2])
    for rel in _rels(args):
        path = src / rel
        if not path.is_file():
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            if target.read_bytes() != path.read_bytes():
                raise RemoteError(f"immutable file modified: {target}")
            continue
        shutil.copy2(path, target)


def _record(
    monkeypatch: pytest.MonkeyPatch,
    *,
    copy: bool = True,
    rewrite_src: Path | None = None,
) -> tuple[list[list[str]], list[list[str]]]:
    """Count rclone calls and keep the ``--files-from`` lists (unlinked after)."""
    calls: list[list[str]] = []
    rels: list[list[str]] = []

    def fake(args: list[str], *, env: dict[str, str]) -> None:
        del env
        rels.append(_rels(args))
        calls.append(list(args))
        if not copy:
            return
        applied = list(args)
        if rewrite_src is not None:
            applied[1] = str(rewrite_src)
        _apply_files_from(applied)

    monkeypatch.setattr(remote_mod, "_rclone", fake)
    return calls, rels


def test_push_build_is_one_rclone_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Several table shas go up in one copy, and a sibling sha stays local."""
    calls, rels = _record(monkeypatch)
    build_id = _make_build(tmp_path)
    manifest = load_build_manifest(tmp_path, build_id)
    assert len(manifest.tables) >= 2
    name = sorted(manifest.tables)[0]
    extra = table_sha_path(tmp_path, name, "ab" * 32)
    extra.write_bytes(b"not-this-build")
    bucket = tmp_path / "bucket"
    remote = Remote(target=str(bucket), kind="data", env={})
    push_build(tmp_path, build_id, remote=remote)
    assert len(calls) == 1
    listed = rels[0]
    assert listed[-1] == f"builds/build={build_id}.json"
    assert len(listed) == 1 + len(manifest.tables)
    for table, entry in manifest.tables.items():
        rel = f"tables/{table}/sha={entry.sha}.parquet"
        assert rel in listed
        assert (bucket / "curated" / rel).is_file()
    assert not (bucket / "curated" / extra.relative_to(tmp_path / "curated")).exists()
    calls.clear()
    rels.clear()
    push_build(tmp_path, build_id, remote=remote)
    assert len(calls) == 1


def test_pull_build_is_one_rclone_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A local-directory bucket copies one build in one rclone process."""
    calls, rels = _record(monkeypatch)
    src = tmp_path / "src"
    build_id = _make_build(src)
    manifest = load_build_manifest(src, build_id)
    assert len(manifest.tables) >= 2
    name = sorted(manifest.tables)[0]
    extra = table_sha_path(src, name, "ab" * 32)
    extra.write_bytes(b"not-this-build")
    bucket = tmp_path / "bucket"
    shutil.copytree(src / "curated", bucket / "curated")
    remote = Remote(target=str(bucket), kind="data", env={})
    dest = tmp_path / "dest"
    n = pull_build(dest, remote, build_id)
    assert n == 1 + len(manifest.tables)
    assert len(calls) == 1
    listed = rels[0]
    assert len(listed) == 1 + len(manifest.tables)
    for table, entry in manifest.tables.items():
        assert table_sha_path(dest, table, entry.sha).is_file()
    assert not table_sha_path(dest, name, "ab" * 32).exists()
    calls.clear()
    rels.clear()
    assert pull_build(dest, remote, build_id) == 0
    assert len(calls) == 1

    keep = sorted(manifest.tables)[0]
    other = sorted(manifest.tables)[1]
    filtered = tmp_path / "filtered"
    calls.clear()
    rels.clear()
    n_one = pull_build(filtered, remote, build_id, tables=frozenset({keep}))
    assert n_one == 2
    assert len(calls) == 1
    assert rels[0] == [
        f"builds/build={build_id}.json",
        f"tables/{keep}/sha={manifest.tables[keep].sha}.parquet",
    ]
    assert not table_sha_path(filtered, other, manifest.tables[other].sha).exists()


def test_pull_build_object_remote_is_manifest_then_one_copy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An ``fplt:`` bucket cannot be read locally: manifest, then one copy."""
    src = tmp_path / "src"
    build_id = _make_build(src)
    manifest = load_build_manifest(src, build_id)
    assert len(manifest.tables) >= 2
    calls, rels = _record(monkeypatch, rewrite_src=src / "curated")
    remote = Remote(target="fplt:fplt-data", kind="data", env={})
    dest = tmp_path / "dest"
    n = pull_build(dest, remote, build_id)
    assert n == 1 + len(manifest.tables)
    assert len(calls) == 2
    assert rels[0] == [f"builds/build={build_id}.json"]
    assert set(rels[1]) == {
        f"builds/build={build_id}.json",
        *(
            f"tables/{table}/sha={entry.sha}.parquet"
            for table, entry in manifest.tables.items()
        ),
    }
    calls.clear()
    rels.clear()
    only = tmp_path / "manifest-only"
    n_manifest = pull_build(only, remote, build_id, tables=frozenset())
    assert n_manifest == 1
    assert len(calls) == 1
    assert rels[0] == [f"builds/build={build_id}.json"]
    assert not list((only / "curated").rglob("*.parquet"))


def test_pull_build_names_a_missing_object(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A no-op copy of a build that is not on the bucket is one call, then an error."""
    calls: list[list[str]] = []

    def fake(args: list[str], *, env: dict[str, str]) -> None:
        del env
        calls.append(list(args))

    monkeypatch.setattr(remote_mod, "_rclone", fake)
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    remote = Remote(target=str(bucket), kind="data", env={})
    with pytest.raises(OfficialPullError, match="missing in the data bucket"):
        pull_build(tmp_path / "dest", remote, "ab" * 32)
    assert len(calls) == 1

    src = tmp_path / "src"
    build_id = _make_build(src)
    manifest = load_build_manifest(src, build_id)
    shutil.copytree(src / "curated", bucket / "curated")
    name, entry = next(iter(manifest.tables.items()))
    table_sha_path(bucket, name, entry.sha).unlink()

    def copy_manifest_only(args: list[str], *, env: dict[str, str]) -> None:
        del env
        calls.append(list(args))
        source = bucket / "curated"
        for rel in _rels(args):
            if rel.startswith("tables/"):
                continue
            path = source / rel
            if not path.is_file():
                continue
            target = Path(args[2]) / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)

    calls.clear()
    monkeypatch.setattr(remote_mod, "_rclone", copy_manifest_only)
    missing = f"curated table {name} sha={entry.sha}"
    with pytest.raises(OfficialPullError, match=missing):
        pull_build(tmp_path / "partial", remote, build_id)
    assert len(calls) == 1

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        del env
        calls.append(list(args))
        raise RemoteError("connection reset")

    calls.clear()
    monkeypatch.setattr(remote_mod, "_rclone", boom)
    # Manifest is already local from the previous pull; the table file is not.
    with pytest.raises(OfficialPullError, match=missing):
        pull_build(tmp_path / "partial", remote, build_id)
    assert len(calls) == 1


def test_pull_build_reraises_immutable_when_files_exist(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = tmp_path / "src"
    build_id = _make_build(src)
    bucket = tmp_path / "bucket"
    shutil.copytree(src / "curated", bucket / "curated")
    remote = Remote(target=str(bucket), kind="data", env={})
    dest = tmp_path / "dest"

    def copy(args: list[str], *, env: dict[str, str]) -> None:
        del env
        _apply_files_from(args)

    monkeypatch.setattr(remote_mod, "_rclone", copy)
    pull_build(dest, remote, build_id)

    def clash(args: list[str], *, env: dict[str, str]) -> None:
        del env
        raise RemoteError("immutable file modified")

    monkeypatch.setattr(remote_mod, "_rclone", clash)
    with pytest.raises(RemoteError, match="immutable file modified"):
        pull_build(dest, remote, build_id)


def test_pull_build_reports_a_copy_that_did_not_land(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A copy that writes nothing, or errors first, still names the build."""
    src = tmp_path / "src"
    build_id = _make_build(src)
    bucket = tmp_path / "bucket"
    shutil.copytree(src / "curated", bucket / "curated")
    remote = Remote(target=str(bucket), kind="data", env={})
    calls, _rels = _record(monkeypatch, copy=False)
    with pytest.raises(OfficialPullError, match="missing in the data bucket"):
        pull_build(tmp_path / "noop", remote, build_id)
    assert len(calls) == 1

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        del env
        calls.append(list(args))
        raise RemoteError("connection reset")

    calls.clear()
    monkeypatch.setattr(remote_mod, "_rclone", boom)
    with pytest.raises(OfficialPullError, match="missing in the data bucket") as raised:
        pull_build(tmp_path / "boom", remote, build_id)
    assert isinstance(raised.value.__cause__, RemoteError)
    assert len(calls) == 1

    nowhere = tmp_path / "not-a-directory"
    quiet, quiet_rels = _record(monkeypatch, copy=False)
    remote_missing = Remote(target=str(nowhere), kind="data", env={})
    with pytest.raises(OfficialPullError, match="missing in the data bucket"):
        pull_build(tmp_path / "elsewhere", remote_missing, "cd" * 32)
    assert len(quiet) == 1
    assert quiet_rels[0] == [f"builds/build={'cd' * 32}.json"]
