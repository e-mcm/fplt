"""Weekly ops tick on the tiny world: double, blank and rearranged gameweeks.

Same path as ``test_ops_pipeline_e2e.py`` (real ``run_ops_tick`` at T−90m,
network / R2 replaced by a local bucket), but on ``tests.tiny_world``: the
tick is before GW3 with horizon 3, so the predict covers GW3 (one fixture
postponed out of it), blank GW4 and double GW5.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl
import pytest
from pydantic import SecretStr

from fplt.automation.checkpoints import (
    write_notified_marker,
    write_plan_checkpoint_marker,
)
from fplt.automation.official_slate import run_official_checkpoint
from fplt.automation.ops_tick import run_ops_tick
from fplt.automation.post_gw_inputs import GwContext
from fplt.data.remote import Remote
from fplt.models.spec import load_model_specs
from fplt.settings import Settings, get_settings
from fplt.store.api import Store
from fplt.types import GWKey
from tests.builders import write_test_plan_run
from tests.builders_e2e import (
    E2E_LINE,
    E2E_MODEL,
    PRIOR_SEASONS,
    e2e_production_ops,
    seed_e2e_curated,
)
from tests.tiny_world import (
    BLANK_GW,
    DOUBLE_GW,
    POSTPONED_FIXTURE_ID,
    POSTPONED_FROM_GW,
    TINY_HORIZON,
    TINY_NOW_T90M,
    TINY_SEASON,
    TINY_TICK_GW,
    TRANSFER_PLAYER_KEY,
    build_tiny_world,
    seed_tiny_world_bucket,
)

_HAS_RCLONE = shutil.which("rclone") is not None

pytestmark = [
    pytest.mark.slow,
    # Full ops ticks over several GWs: ~30 s on a CI runner.
    pytest.mark.timeout(300),
    pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed"),
]

# Brighton GK (team id 4, code 14): GW5 fixtures 502 and the rescheduled 302.
_DGW_PLAYER_KEY = 14 * 100 + 1
# Fulham's GW3 fixture (the transferred player's club from the GW2 capture).
_FULHAM_GW3_FIXTURE = 301


def _patch_local_remote(monkeypatch: pytest.MonkeyPatch, remote: Remote) -> None:
    """Point every ``Remote.from_settings`` call at the local test bucket."""
    monkeypatch.setattr(
        "fplt.data.remote.Remote.from_settings",
        classmethod(lambda cls, s, bucket=None: remote),
    )


def _stub_plan(model_id: str, season: str, gw: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": [model_id],
            "as_of_season": [season],
            "as_of_gw": [gw],
            "target_gw": [gw],
            "step": [0],
            "player_key": [100],
            "position": ["MID"],
            "team_key": [1],
            "in_xi": [True],
            "captain": [True],
            "vice": [False],
            "bought": [False],
            "sold": [False],
            "xpts": [1.0],
            "hit": [0.0],
        }
    )


def _configure_tick(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Settings]:
    bucket = tmp_path / "bucket"
    data = tmp_path / "data"
    data.mkdir()
    seed_tiny_world_bucket(bucket, build_tiny_world())
    remote = Remote(target=str(bucket), kind="data", env={})
    _patch_local_remote(monkeypatch, remote)
    seed_e2e_curated(bucket, data, remote, now=TINY_NOW_T90M)
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "test")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "test")
    monkeypatch.delenv("FPLT_ENTRY_ID", raising=False)
    monkeypatch.setenv("FPLT_MC_BACKEND", "python")
    monkeypatch.setenv("JOB_STARTED_AT", "1700000000")
    get_settings.cache_clear()
    ops = e2e_production_ops(horizon=TINY_HORIZON)
    monkeypatch.setattr("fplt.automation.ops_tick.load_production_ops", lambda: ops)
    original = run_official_checkpoint

    def _official(*args: object, **kwargs: object) -> object:
        kwargs.setdefault("chip_arm", "off")
        return original(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("fplt.automation.ops_tick.run_official_checkpoint", _official)
    # plan_deadline plans with run_plan's live default (``valued``), whose hold
    # gate has no quantiles for this world's one-window 2024-25 chip rules.
    # These tests cover the ops plumbing, not the chip policy: plan with the
    # ``optimised`` arm, as they did while it was the default.
    from fplt.optimise.decisions import run_plan as _real_run_plan

    def _plan_optimised(*args: object, **kwargs: object) -> object:
        kwargs.setdefault("chip_arm", "optimised")
        return _real_run_plan(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("fplt.automation.cycle.run_plan", _plan_optimised)
    monkeypatch.setattr(
        "fplt.automation.cycle.archive_if_missing", lambda *a, **k: None
    )
    monkeypatch.setattr(
        "fplt.automation.post_gw.fetch_gw_context", lambda *a, **k: GwContext()
    )
    settings = Settings(
        data_dir=data,
        data_bucket="fplt-data",
        r2_account_id="test",
        r2_access_key_id=SecretStr("test"),
        r2_secret_access_key=SecretStr("test"),
    )
    key = GWKey(TINY_SEASON, TINY_TICK_GW)
    write_plan_checkpoint_marker(data, key, "T-24h", primary_line=E2E_LINE)
    write_plan_checkpoint_marker(data, key, "T-6h", primary_line=E2E_LINE)
    write_notified_marker(data, key)
    # Checked GWs (current GW1, prior-season GW1s) count as planned so
    # catch_up has nothing to do; GW2 is unchecked and never caught up.
    model_id = load_model_specs()[E2E_MODEL].model_id
    for season in (TINY_SEASON, *PRIOR_SEASONS):
        write_test_plan_run(data, _stub_plan(model_id, season, 1), report="# stub")
    return data, settings


def test_tiny_world_t90m_double_and_blank_gameweeks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DGW players get two rows, the blank GW none, rearrangements are honoured."""
    data, settings = _configure_tick(tmp_path, monkeypatch)

    result = run_ops_tick(
        data, now=TINY_NOW_T90M, source="bucket", settings=settings, notify=False
    )
    assert "T-90m" in result.checkpoints_run

    store = Store(data)
    plan_manifest = store.official(
        season=TINY_SEASON, gw=TINY_TICK_GW, line=E2E_LINE, checkpoint="T-90m"
    )
    assert plan_manifest is not None, "official plan pointer missing"
    assert plan_manifest.parent_run_id, "plan missing parent_run_id (predict)"
    pred = store.load("player_fixture", run=plan_manifest.parent_run_id).collect()
    assert not pred.is_empty()
    assert set(pred["target_gw"].unique().to_list()) == {TINY_TICK_GW, DOUBLE_GW}

    # Double GW: two player–fixture rows, one per fixture.
    dgw = pred.filter(
        (pl.col("player_key") == _DGW_PLAYER_KEY) & (pl.col("target_gw") == DOUBLE_GW)
    )
    assert sorted(dgw["fixture_id"].to_list()) == [POSTPONED_FIXTURE_ID, 502]

    # Blank GW: no predictions at all.
    assert pred.filter(pl.col("target_gw") == BLANK_GW).is_empty()

    # The postponed fixture is predicted only in its new GW, not the old one.
    postponed = pred.filter(pl.col("fixture_id") == POSTPONED_FIXTURE_ID)
    assert set(postponed["target_gw"].to_list()) == {DOUBLE_GW}
    assert pred.filter(
        (pl.col("player_key") == _DGW_PLAYER_KEY)
        & (pl.col("target_gw") == POSTPONED_FROM_GW)
    ).is_empty()

    # The transferred player is predicted for his new club's fixture.
    moved = pred.filter(
        (pl.col("player_key") == TRANSFER_PLAYER_KEY)
        & (pl.col("target_gw") == TINY_TICK_GW)
    )
    assert moved["fixture_id"].to_list() == [_FULHAM_GW3_FIXTURE]
