"""Curate stages Touchline Wire captures into ``predicted_lineups``.

Regression: ``touchline.yml`` pushed ``raw/touchline/season=…/captured_at=…``
and incremental curate listed and pulled those dirs, but no curate path called
``ingest_predicted_lineups``. Curated builds had no ``predicted_lineups`` table
(0 rows for 2026-27), so the predicted-XI minutes fork, the post-GW
``predictable_at_T90`` check and the XI audit saw no lineup signal.
"""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.automation import curate as curate_mod
from fplt.automation.curate import _side_ingest, run_curate, write_curated_latest
from fplt.data.predicted_lineups import touchline_raw_path, write_json_gz
from fplt.data.raw import ingest_raw
from fplt.data.remote import Remote, RemoteObject
from fplt.data.store import DataStore
from fplt.schemas.manifests import CuratedLatestPointer
from fplt.store.builds import build_from_staged, table_sha_path

# Sparse worlds without the production side sources (step 30 gate).
pytestmark = pytest.mark.usefixtures("degraded_input_gate")

_SEASON = "2024-25"
_BOOTSTRAP = {
    "teams": [
        {"id": 1, "code": 3, "name": "Arsenal", "short_name": "ARS"},
        {"id": 2, "code": 6, "name": "Spurs", "short_name": "TOT"},
    ],
    "elements": [
        {
            "id": 10,
            "code": 100,
            "team": 1,
            "element_type": 3,
            "web_name": "Saka",
            "status": "a",
            "news": "",
            "now_cost": 100,
            "ep_next": "6.0",
            "chance_of_playing_next_round": 100,
        }
    ],
    "events": [
        {
            "id": 1,
            "deadline_time": "2024-08-16T17:30:00Z",
            "finished": False,
            "data_checked": False,
        }
    ],
}
_FIXTURES = [
    {
        "id": 50,
        "event": 1,
        "team_h": 1,
        "team_a": 2,
        "kickoff_time": "2024-08-17T14:00:00Z",
        "finished": False,
        "team_h_score": None,
        "team_a_score": None,
    }
]
#: Touchline Wire ``/api/v1/lineups`` shape (FPL team id + element ids).
_LINEUPS = {
    "meta": {"count": 1},
    "data": [
        {
            "team_id": 1,
            "tactical_confidence_rate": 0.9,
            "starters": [{"id": 10, "likelihood": 80}],
            "bench": [],
        }
    ],
}
_BOOT_AT = datetime(2024, 8, 10, 12, tzinfo=UTC)
_LINEUP_AT = datetime(2024, 8, 16, 12, tzinfo=UTC)


def _write_bootstrap(raw: Path) -> None:
    dest = raw / "fpl_api" / f"season={_SEASON}" / "captured_at=2024-08-10T12-00-00Z"
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest / "bootstrap_static.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(_BOOTSTRAP, fh)
    with gzip.open(dest / "fixtures.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(_FIXTURES, fh)


def _write_lineups(raw: Path, captured_at: datetime = _LINEUP_AT) -> Path:
    path = touchline_raw_path(raw, _SEASON, captured_at)
    assert write_json_gz(path, _LINEUPS)
    return path


def _assert_saka_starts(frame: pl.DataFrame) -> None:
    assert frame.select(
        "season", "team_key", "fixture_id", "player_key", "role", "available_at"
    ).to_dicts() == [
        {
            "season": _SEASON,
            "team_key": 3,
            "fixture_id": 50,
            "player_key": 100,
            "role": "start",
            "available_at": _LINEUP_AT,
        }
    ]
    assert frame["confidence"].to_list() == [pytest.approx(0.8)]


def test_side_ingest_stages_touchline_predicted_lineups(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _write_bootstrap(raw)
    _write_lineups(raw)
    store = DataStore(tmp_path)
    ingest_raw(store, raw)
    assert _side_ingest(store, raw) == ()
    _assert_saka_starts(store.read("predicted_lineups"))
    # A full rebuild bounded before the capture (pointer cutoff) leaves it out.
    bounded = DataStore(tmp_path / "bounded")
    ingest_raw(bounded, raw)
    _side_ingest(bounded, raw, until=_LINEUP_AT.replace(hour=11))
    assert bounded.read("predicted_lineups").is_empty()


def test_side_ingest_degrades_on_unreadable_touchline_file(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    raw = tmp_path / "raw"
    _write_bootstrap(raw)
    _write_lineups(raw)
    bad = touchline_raw_path(raw, _SEASON, datetime(2024, 8, 16, 15, tzinfo=UTC))
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"not gzip")
    store = DataStore(tmp_path)
    ingest_raw(store, raw)
    with caplog.at_level("ERROR", logger="fplt.automation.curate"):
        degraded = _side_ingest(store, raw)
    assert len(degraded) == 1
    assert degraded[0].startswith(
        "touchline: unreadable "
        "touchline/season=2024-25/captured_at=2024-08-16T15-00-00Z/lineups.json.gz"
    )
    assert "predicted_lineups degraded" in caplog.text
    # The good capture still staged.
    _assert_saka_starts(store.read("predicted_lineups"))


def test_full_curate_build_carries_predicted_lineups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: curated builds had no ``predicted_lineups`` table at all."""
    _write_bootstrap(tmp_path / "raw")
    _write_lineups(tmp_path / "raw")
    monkeypatch.setattr(curate_mod, "fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr(curate_mod, "pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(curate_mod, "push_curated_latest", lambda *a, **k: None)
    monkeypatch.setattr("fplt.store.builds._push_if_configured", lambda *a: None)
    result = run_curate(
        tmp_path, full=True, data_remote=None, notify_parity=False, code_sha="c1"
    )
    assert result.manifest is not None
    entry = result.manifest.tables["predicted_lineups"]
    assert entry.rows == 1
    _assert_saka_starts(
        pl.read_parquet(table_sha_path(tmp_path, "predicted_lineups", entry.sha))
    )


def test_incremental_curate_stages_new_touchline_capture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A capture newer than ``raw_cutoff`` reaches the next incremental build."""
    _write_bootstrap(tmp_path / "raw")
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="p1", push=False)
    assert "predicted_lineups" not in first.tables
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id=first.build_id,
            created_at=_BOOT_AT,
            raw_cutoff=_BOOT_AT,
            code_sha="p1",
        ),
    )
    bucket = tmp_path / "bucket" / "raw"
    capture = _write_lineups(bucket)
    rel = capture.parent.relative_to(bucket).as_posix()
    monkeypatch.setattr(
        curate_mod,
        "_list_live_raw",
        lambda *_a, **_k: [RemoteObject(path=f"{rel}/lineups.json.gz", size=1)],
    )

    def fake_pull_dirs(root: Path, _remote: Remote, dirs: list[str]) -> list[str]:
        for item in dirs:
            shutil.copytree(bucket / item, root / "raw" / item)
        return dirs

    monkeypatch.setattr(curate_mod, "pull_capture_dirs", fake_pull_dirs)
    monkeypatch.setattr(curate_mod, "pull_build", lambda *a, **k: 0)
    monkeypatch.setattr(curate_mod, "pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(curate_mod, "push_curated_latest", lambda *a, **k: None)
    monkeypatch.setattr("fplt.store.builds._push_if_configured", lambda *a: None)
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    result = run_curate(
        tmp_path, data_remote=remote, push_remote=remote, notify_parity=False
    )
    assert result.new_capture_dirs == (rel,)
    assert result.manifest is not None
    entry = result.manifest.tables["predicted_lineups"]
    assert entry.rows == 1
    assert result.pointer is not None
    assert result.pointer.raw_cutoff == _LINEUP_AT
