"""Tests for the ops e2e world builders (``tests/builders_e2e.py``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from fplt.settings import get_settings
from tests.builders_e2e import seed_e2e_bucket, seed_e2e_curated


def test_seed_e2e_curated_pushes_only_to_the_given_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: the build was also pushed to the settings' data bucket.

    ``build_from_staged`` pushes by default when ``FPLT_DATA_BUCKET`` is set.
    Outside the conftest env strip (a scratch script) that is the real bucket.
    """
    bucket = seed_e2e_bucket(tmp_path / "bucket")
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "test")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "test")
    get_settings.cache_clear()
    pushed: list[object] = []

    def push_build(
        data_dir: Path,
        build_id: str,
        *,
        settings: object = None,
        remote: object = None,
    ) -> object:
        pushed.append(remote)
        return remote

    monkeypatch.setattr("fplt.store.push.push_build", push_build)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    test_remote = object()

    seed_e2e_curated(bucket, data, test_remote)

    assert pushed == [test_remote]
