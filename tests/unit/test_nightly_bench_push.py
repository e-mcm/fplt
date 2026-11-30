"""Regression: bench fixture must not auto-push adhoc runs (nightly bench 30 Nov)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fplt.data.remote import Remote
from fplt.models.predictions import empty_predictions
from fplt.schemas.manifests import AsOfDeadline
from fplt.settings import get_settings
from fplt.store.push import maybe_push_run
from fplt.store.runs import RunWriter
from scripts.nightly_bench import _disable_run_push

_TS = datetime(2026, 11, 30, 12, 0, 1, tzinfo=UTC)


def _adhoc_run(data_dir: Path) -> str:
    with RunWriter(
        data_dir,
        kind="adhoc",
        mode="live",
        run_type="predict",
        spec_hash="a" * 64,
        spec_label="demo",
        model_id="deadbeef",
        as_of=[AsOfDeadline(season="2026-27", gw=12, deadline_utc=_TS)],
        horizon=1,
        code_sha="abc1234",
        code_dirty=False,
        lockfile_hash="b" * 64,
        host="test",
        raw_manifest_hash="c" * 64,
        staged_digests={},
        started_at=_TS,
        run_id="r_20261130T120001Z_bench1",
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", empty_predictions())
    return writer.run_id


def test_disable_run_push_skips_adhoc_push_with_data_kind_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mirror bench.yml env + the fixture's data-kind Remote patch."""
    monkeypatch.setenv("FPLT_LAB_BUCKET", "fplt-lab")
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "acct")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "k")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "s")
    local = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    monkeypatch.setattr(
        "fplt.data.remote.Remote.from_settings",
        classmethod(lambda _cls, _s, bucket=None: local),
    )
    run_id = _adhoc_run(tmp_path)
    get_settings.cache_clear()
    with pytest.raises(ValueError, match="requires the lab bucket"):
        maybe_push_run(tmp_path, run_id)  # the 30 Nov failure, unguarded

    _disable_run_push(monkeypatch)
    get_settings.cache_clear()
    try:
        assert maybe_push_run(tmp_path, run_id) is None
    finally:
        get_settings.cache_clear()
