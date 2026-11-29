"""Bucket-only raw fetch; no snapshots-branch fallback (#461)."""

from pathlib import Path
from typing import cast

import pytest

from fplt.data.remote import Remote, RemoteError
from fplt.data.snapshots import (
    RawSource,
    SnapshotFetchError,
    fetch_raw,
    is_football_data_raw,
)
from fplt.settings import Settings


def test_fetch_raw_requires_data_bucket(tmp_path: Path) -> None:
    """No FPLT_DATA_BUCKET → clear SnapshotFetchError (no branch fallback)."""
    with pytest.raises(SnapshotFetchError, match="FPLT_DATA_BUCKET"):
        fetch_raw(tmp_path / "raw", Settings(), source="auto")


def test_fetch_raw_auto_equiv_bucket_pulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "raw"
    expected = [dest / "fpl_api" / "a.json.gz"]
    settings = Settings(data_bucket="fplt-data")
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    pull_calls: list[tuple[Remote, str, Path]] = []

    def fake_from_settings(
        _cls: type[Remote], s: Settings, bucket: str | None = None
    ) -> Remote | None:
        assert s is settings
        assert bucket is None
        return remote

    def fake_pull(r: Remote, prefix: str, d: Path) -> list[Path]:
        pull_calls.append((r, prefix, d))
        return expected

    monkeypatch.setattr(
        Remote,
        "from_settings",
        classmethod(fake_from_settings),
    )
    monkeypatch.setattr("fplt.data.snapshots.pull", fake_pull)
    assert fetch_raw(dest, settings, source="auto") == expected
    assert fetch_raw(dest, settings, source="bucket") == expected
    assert pull_calls == [(remote, "raw", dest), (remote, "raw", dest)]


def test_fetch_raw_incomplete_credentials_raises(tmp_path: Path) -> None:
    """Incomplete R2 credentials off main → SnapshotFetchError (no branch)."""
    with pytest.raises(SnapshotFetchError, match="complete R2 credentials"):
        fetch_raw(
            tmp_path / "raw",
            Settings(data_bucket="fplt-data"),
            source="auto",
        )


def test_fetch_raw_source_bucket_propagates_remote_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(data_bucket="fplt-data")

    def fake_from_settings(
        _cls: type[Remote], _s: Settings, bucket: str | None = None
    ) -> Remote:
        return Remote(target="fplt:fplt-data", kind="data", env={})

    monkeypatch.setattr(Remote, "from_settings", classmethod(fake_from_settings))

    def boom(*_a: object, **_k: object) -> list[Path]:
        raise RemoteError("rclone failed")

    monkeypatch.setattr("fplt.data.snapshots.pull", boom)
    with pytest.raises(RemoteError, match="rclone failed"):
        fetch_raw(tmp_path / "raw", settings, source="bucket")


def test_fetch_raw_rejects_unknown_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="source must be"):
        fetch_raw(
            tmp_path / "raw",
            Settings(data_bucket="fplt-data"),
            source=cast(RawSource, "branch"),
        )


def test_is_football_data_raw() -> None:
    assert is_football_data_raw(Path("raw/football_data/season=2024-25/E0.csv"))
    assert not is_football_data_raw(Path("raw/fpl_api/bootstrap_static.json.gz"))
