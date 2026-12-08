"""ops-tick with a declared input missing from the build (F6, step 30).

Same CLI chain and tiny world as ``test_cli_ops_chain_e2e.py``, but curate
leaves one declared source out of the build:

* T−90m, primary gap: ``fplt ops-tick`` exits non-zero, writes no predict,
  plan or pointer, writes a slate-failed marker on the bucket, and alerts.
* T−90m, candidate-only gap: the primary pointer is written, the candidate
  gets its marker, and the tick still exits non-zero.
* T−24h gap: alert only; the tick exits 0 and records the checkpoint.
* After a T−90m primary failure, the mid-week tick once the GW is checked:
  catch_up skips the GW (no predict, no error) and post_gw sees
  "no decision" for the line.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.automation import curate as curate_module
from fplt.automation import slate_gate
from fplt.automation.post_gw_lines import slate_failures
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.data.store import DataStore
from fplt.store.api import Store
from fplt.types import GWKey
from tests.builders import add_declared_sources
from tests.builders_e2e import E2E_LINE, e2e_production_ops
from tests.integration.test_cli_ops_chain_e2e import (
    _HAS_RCLONE,  # pyright: ignore[reportPrivateUsage]
    _MIDWEEK_AFTER_GW3,  # pyright: ignore[reportPrivateUsage]
    _cli,  # pyright: ignore[reportPrivateUsage]
    _configure,  # pyright: ignore[reportPrivateUsage]
    _pin_tick_clock,  # pyright: ignore[reportPrivateUsage]
    _seed_tick_state,  # pyright: ignore[reportPrivateUsage]
)
from tests.tiny_world import (
    DEADLINES,
    TINY_HORIZON,
    TINY_NOW_T90M,
    TINY_SEASON,
    TINY_TICK_GW,
    build_tiny_world,
    seed_tiny_world_bucket,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed"),
]

_CANDIDATE = "challenger"
# Declares player_transfers, which the e2e primary does not.
_CANDIDATE_SPEC = "dc_layered_lgbm_crowd_v2"


def _official_dir(root: Path) -> Path:
    return (
        root
        / "official"
        / f"season={TINY_SEASON}"
        / f"gw={TINY_TICK_GW}"
        / "checkpoint=T-90m"
    )


def _thin_in_build(monkeypatch: pytest.MonkeyPatch, table: str, keep: pl.Expr) -> None:
    """Curate stages only the ``keep`` rows of ``table``.

    The table still has rows, so curate's row-count input gate passes, but
    too few cover the tick GW for F4: what late football-data odds look like.
    """
    stage_derived = curate_module._stage_derived  # pyright: ignore[reportPrivateUsage]

    def _stage(store: DataStore) -> None:
        stage_derived(store)
        path = store.path(table)
        if path.exists() and pl.read_parquet(path).is_empty():
            # Tiny-world bootstrap stages an empty table; let the builder fill it.
            path.unlink()
        add_declared_sources(store)
        pl.read_parquet(path).filter(keep).write_parquet(path)

    monkeypatch.setattr(curate_module, "_stage_derived", _stage)


# Odds for prior seasons only; transfers for one player only.
_NO_TICK_ODDS = pl.col("season") != TINY_SEASON
_ONE_PLAYER = pl.col("player_key") == pl.col("player_key").min()


def _with_candidate(ops: ProductionOps) -> ProductionOps:
    line = OfficialLine(
        line=_CANDIDATE, spec=_CANDIDATE_SPEC, horizon=TINY_HORIZON, role="candidate"
    )
    return ops.model_copy(update={"lines": [*ops.lines, line]})


def _use_ops(monkeypatch: pytest.MonkeyPatch, ops: ProductionOps) -> None:
    for target in (
        "fplt.automation.production.load_production_ops",
        "fplt.automation.ops_tick.load_production_ops",
        "fplt.automation.post_gw.load_production_ops",
    ):
        monkeypatch.setattr(target, lambda: ops)


def _capture_alerts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def _notify(_settings: object, title: str, body: str, **kwargs: Any) -> bool:
        sent.append({"title": title, "body": body, **kwargs})
        return True

    monkeypatch.setattr(slate_gate, "notify_recommendation", _notify)
    return sent


@pytest.mark.timeout(300)
def test_t90m_primary_gap_fails_without_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket, data = _configure(tmp_path, monkeypatch)
    _thin_in_build(monkeypatch, "match_odds", _NO_TICK_ODDS)
    alerts = _capture_alerts(monkeypatch)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    _seed_tick_state(data, bucket)
    _pin_tick_clock(monkeypatch, TINY_NOW_T90M)

    assert _cli(["ops-tick", "--source", "auto"]) == 2

    for root in (data, bucket):
        assert not (_official_dir(root) / f"line={E2E_LINE}.json").exists()
        assert (_official_dir(root) / f"slate_failed={E2E_LINE}.json").is_file()
    assert Store(data).runs(kind="official").is_empty()
    [alert] = alerts
    assert "table=match_odds" in alert["body"]
    assert alert["priority"] == "5"


@pytest.mark.timeout(300)
def test_catch_up_skips_a_failed_gw_and_post_gw_sees_no_decision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (step 30, bug kind workflow): after a T-90m primary failure,
    catch_up re-predicted the checked GW on every tick and raised
    MissingDataError, so every later tick went red."""
    bucket, data = _configure(tmp_path, monkeypatch)
    # catch_up reads the ops itself; from GW3, the GW the slate failed for.
    ops = e2e_production_ops(horizon=TINY_HORIZON)
    monkeypatch.setattr(
        "fplt.automation.cycle.load_production_ops",
        lambda: ops.model_copy(update={"catch_up_from_gw": TINY_TICK_GW}),
    )
    _thin_in_build(monkeypatch, "match_odds", _NO_TICK_ODDS)
    _capture_alerts(monkeypatch)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    _seed_tick_state(data, bucket)
    _pin_tick_clock(monkeypatch, TINY_NOW_T90M)
    assert _cli(["ops-tick", "--source", "auto"]) == 2

    pre_gw3 = max(capture.captured_at for capture in build_tiny_world().captures)
    seed_tiny_world_bucket(bucket, build_tiny_world(gw3_checked=True), after=pre_gw3)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    _pin_tick_clock(monkeypatch, _MIDWEEK_AFTER_GW3)
    assert _cli(["ops-tick", "--source", "auto"]) == 0

    assert Store(data).runs(run_type="predict").is_empty()
    # post_gw sees GW3 as "no decision" for the line, not a gap. GW3 is the
    # line's first live GW, so it has no earlier pointer to score and writes
    # no run; test_post_gw_lines covers the no_decision tag on a run.
    [marker] = slate_failures(data, GWKey(TINY_SEASON, TINY_TICK_GW))
    assert (marker.line, marker.gw) == (E2E_LINE, TINY_TICK_GW)


@pytest.mark.timeout(300)
def test_t90m_candidate_gap_points_the_primary_and_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket, data = _configure(tmp_path, monkeypatch)
    _use_ops(monkeypatch, _with_candidate(e2e_production_ops(horizon=TINY_HORIZON)))
    _thin_in_build(monkeypatch, "player_transfers", _ONE_PLAYER)
    alerts = _capture_alerts(monkeypatch)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    _seed_tick_state(data, bucket)
    _pin_tick_clock(monkeypatch, TINY_NOW_T90M)

    assert _cli(["ops-tick", "--source", "auto"]) == 2

    official = _official_dir(bucket)
    assert (official / f"line={E2E_LINE}.json").is_file()
    assert (official / f"slate_failed={_CANDIDATE}.json").is_file()
    assert not (official / f"line={_CANDIDATE}.json").exists()
    assert not (official / f"slate_failed={E2E_LINE}.json").exists()
    [alert] = alerts
    assert f"line={_CANDIDATE}" in alert["body"]
    assert alert["priority"] == "4"


@pytest.mark.timeout(300)
def test_t24h_gap_alerts_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bucket, data = _configure(tmp_path, monkeypatch)
    _thin_in_build(monkeypatch, "match_odds", _NO_TICK_ODDS)
    alerts = _capture_alerts(monkeypatch)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    _pin_tick_clock(
        monkeypatch, DEADLINES[TINY_TICK_GW] - timedelta(hours=23, minutes=50)
    )

    assert _cli(["ops-tick", "--source", "auto"]) == 0

    gw_dir = bucket / "official" / f"season={TINY_SEASON}" / f"gw={TINY_TICK_GW}"
    assert (gw_dir / "checkpoint=T-24h" / f"line={E2E_LINE}.json").is_file()
    assert not list(gw_dir.rglob("slate_failed=*.json"))
    assert Store(data).runs(run_type="plan").is_empty()
    [alert] = alerts
    assert "T-24h" in alert["title"]
    assert "Alert only" in alert["body"]
