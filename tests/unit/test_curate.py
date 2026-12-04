"""Incremental curate + weekly full-rebuild parity (#345)."""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.automation.curate import (
    CurateParityError,
    _stage_derived,
    capture_dirs_after,
    curated_latest_path,
    load_curated_latest,
    run_curate,
    write_curated_latest,
)
from fplt.data.quarantine import append_quarantine
from fplt.data.raw import ingest_raw, iter_event_live, iter_snapshots
from fplt.data.remote import Remote, RemoteObject
from fplt.data.store import DataStore
from fplt.schemas.manifests import CuratedLatestPointer
from fplt.store.builds import (
    build_from_staged,
    clear_staged,
    hydrate_staged_from_build,
    load_build_manifest,
)
from tests.builders import build_league

_BOOTSTRAP = {
    "teams": [
        {"id": 1, "code": 3, "name": "Arsenal", "short_name": "ARS"},
        {"id": 2, "code": 7, "name": "Spurs", "short_name": "TOT"},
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
_EVENT_LIVE = {
    "elements": [
        {
            "id": 10,
            "stats": {
                "minutes": 90,
                "total_points": 6,
                "goals_scored": 0,
                "assists": 1,
                "clean_sheets": 1,
                "goals_conceded": 0,
                "own_goals": 0,
                "penalties_saved": 0,
                "penalties_missed": 0,
                "yellow_cards": 0,
                "red_cards": 0,
                "saves": 0,
                "bonus": 0,
                "bps": 20,
                "influence": "0.0",
                "creativity": "0.0",
                "threat": "0.0",
                "ict_index": "0.0",
                "expected_goals": "0.10",
                "expected_assists": "0.20",
                "expected_goal_involvements": "0.30",
                "expected_goals_conceded": "0.40",
                "defensive_contribution": 0,
            },
            "explain": [{"fixture": 50}],
        }
    ]
}


def _stamp(i: int) -> str:
    return f"2024-08-{10 + i:02d}T12-00-00Z"


def _write_bootstrap(raw: Path, *, index: int) -> None:
    stamp = _stamp(index)
    dest = raw / "fpl_api" / "season=2024-25" / f"captured_at={stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(_BOOTSTRAP))
    payload["elements"][0]["now_cost"] = 100 + index
    with gzip.open(dest / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    with gzip.open(dest / "fixtures.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(_FIXTURES, handle)


def _write_event_live(raw: Path, *, index: int) -> None:
    stamp = _stamp(index)
    dest = (
        raw
        / "fpl_api"
        / "season=2024-25"
        / "event_live"
        / "gw=1"
        / f"captured_at={stamp}"
    )
    dest.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest / "event_live.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(_EVENT_LIVE, handle)


def _table_shas(data_dir: Path, build_id: str) -> dict[str, str]:
    manifest = load_build_manifest(data_dir, build_id)
    return {name: entry.sha for name, entry in sorted(manifest.tables.items())}


def test_curated_latest_pointer_round_trip(tmp_path: Path) -> None:
    pointer = CuratedLatestPointer(
        build_id="abcd" * 16,
        created_at=datetime(2026, 11, 28, 12, 0, tzinfo=UTC),
        raw_cutoff=datetime(2026, 11, 28, 11, 0, tzinfo=UTC),
        code_sha="deadbeef",
    )
    write_curated_latest(tmp_path, pointer)
    loaded = load_curated_latest(tmp_path)
    assert loaded == pointer
    assert curated_latest_path(tmp_path).is_file()


def test_capture_dirs_after_filters_cutoff_and_dot_paths() -> None:
    after = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    objects = [
        RemoteObject(
            path="fpl_api/season=2024-25/captured_at=2024-08-10T12-00-00Z/b.json.gz",
            size=1,
        ),
        RemoteObject(
            path="fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z/b.json.gz",
            size=1,
        ),
        RemoteObject(
            path=".cache/captured_at=2024-08-13T12-00-00Z/x.json.gz",
            size=1,
        ),
        RemoteObject(
            path=(
                "fpl_api/season=2024-25/event_live/gw=1/"
                "captured_at=2024-08-14T12-00-00Z/event_live.json.gz"
            ),
            size=1,
        ),
    ]
    dirs = capture_dirs_after(objects, after)
    assert dirs == [
        "fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z",
        "fpl_api/season=2024-25/event_live/gw=1/captured_at=2024-08-14T12-00-00Z",
    ]


def test_event_live_staged_once_not_per_bootstrap(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for i in range(3):
        _write_bootstrap(raw, index=i)
    _write_event_live(raw, index=2)
    store = DataStore(tmp_path)
    count = ingest_raw(store, raw)
    # 3 bootstraps + 1 event_live (not 3× event_live).
    assert count == 4
    assert len(iter_snapshots(raw)) == 3
    assert len(iter_event_live(raw)) == 1
    stats = store.read("player_fixture_stats")
    assert stats.height == 1


def _build_prefix(
    root: Path, *, n_bootstraps: int, event_live_indices: list[int]
) -> None:
    raw = root / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    for i in range(n_bootstraps):
        _write_bootstrap(raw, index=i)
    for i in event_live_indices:
        if i < n_bootstraps:
            _write_event_live(raw, index=i)


def test_incremental_vs_full_same_table_shas(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for i in range(4):
        _write_bootstrap(raw, index=i)
    _write_event_live(raw, index=1)
    _write_event_live(raw, index=3)

    full_root = tmp_path / "full"
    shutil.copytree(raw, full_root / "raw")
    ingest_raw(DataStore(full_root), full_root / "raw")
    full = build_from_staged(full_root, code_sha="full")

    # Incremental: first two bootstraps (+ event_live index 1), then remainder.
    inc_root = tmp_path / "inc"
    _build_prefix(inc_root, n_bootstraps=2, event_live_indices=[1])
    ingest_raw(DataStore(inc_root), inc_root / "raw")
    first = build_from_staged(inc_root, code_sha="inc1")

    if (inc_root / "raw").exists():
        shutil.rmtree(inc_root / "raw")
    shutil.copytree(raw, inc_root / "raw")
    clear_staged(inc_root)
    hydrate_staged_from_build(inc_root, first.build_id)
    cutoff = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    snaps = [s for s in iter_snapshots(inc_root / "raw") if s.captured_at > cutoff]
    ingest_raw(
        DataStore(inc_root),
        inc_root / "raw",
        snapshots=snaps,
        event_live_after=cutoff,
    )
    second = build_from_staged(inc_root, code_sha="inc2")

    assert _table_shas(inc_root, second.build_id) == _table_shas(
        full_root, full.build_id
    )
    assert second.build_id == full.build_id


# Hypothesis exhausts ``integers(1, 4)`` after four runs, so lowering
# ``max_examples`` alone does not help. Narrow to early + late splits
# (event_live on/off); mid-sequence parity stays in
# ``test_incremental_vs_full_same_table_shas`` (FDB-419 T8 / profile §3 P3).
_SPLIT_POINT_PARITY_SPLITS = (1, 4)
_SPLIT_POINT_PARITY_EXAMPLES = 2


def test_split_point_parity_example_budget() -> None:
    """Guard against shrinking the split-parity hypothesis coverage."""
    assert set(_SPLIT_POINT_PARITY_SPLITS) >= {1, 4}
    assert _SPLIT_POINT_PARITY_EXAMPLES >= len(_SPLIT_POINT_PARITY_SPLITS)
    assert any(s > 2 for s in _SPLIT_POINT_PARITY_SPLITS)
    assert any(s <= 2 for s in _SPLIT_POINT_PARITY_SPLITS)


@given(st.sampled_from(_SPLIT_POINT_PARITY_SPLITS))
@settings(max_examples=_SPLIT_POINT_PARITY_EXAMPLES, deadline=None)
def test_hypothesis_split_point_parity(split: int) -> None:
    """Incremental vs full at early and late splits of the capture sequence.

    Two sampled splits cover pre- and post-``event_live`` cutoffs; the full
    ``{1..4}`` sweep was a ~2.5s hotspot with no extra asserts (FDB-419 T8).
    """
    import tempfile

    assert split in _SPLIT_POINT_PARITY_SPLITS

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw = root / "raw"
        for i in range(5):
            _write_bootstrap(raw, index=i)
        _write_event_live(raw, index=2)

        full_root = root / "full"
        shutil.copytree(raw, full_root / "raw")
        ingest_raw(DataStore(full_root), full_root / "raw")
        full = build_from_staged(full_root, code_sha="full")

        cutoff = datetime(2024, 8, 10 + split - 1, 12, 0, tzinfo=UTC)
        inc_root = root / "inc"
        live = [2] if split > 2 else []
        _build_prefix(inc_root, n_bootstraps=split, event_live_indices=live)
        ingest_raw(DataStore(inc_root), inc_root / "raw")
        first = build_from_staged(inc_root, code_sha="p1")

        if (inc_root / "raw").exists():
            shutil.rmtree(inc_root / "raw")
        shutil.copytree(raw, inc_root / "raw")
        clear_staged(inc_root)
        hydrate_staged_from_build(inc_root, first.build_id)
        snaps = [s for s in iter_snapshots(inc_root / "raw") if s.captured_at > cutoff]
        ingest_raw(
            DataStore(inc_root),
            inc_root / "raw",
            snapshots=snaps,
            event_live_after=cutoff,
        )
        second = build_from_staged(inc_root, code_sha="p2")
        assert _table_shas(inc_root, second.build_id) == _table_shas(
            full_root, full.build_id
        )


def test_no_new_raw_leaves_pointer_untouched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pointer = CuratedLatestPointer(
        build_id="cafe" * 16,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        raw_cutoff=datetime(2026, 11, 28, 12, 0, tzinfo=UTC),
        code_sha="abc",
    )
    write_curated_latest(tmp_path, pointer)
    # Ensure build manifest exists for hydrate path (not reached when no new).
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    (tmp_path / "bucket" / "raw").mkdir(parents=True)

    def fake_list_live(_remote: Remote) -> list[RemoteObject]:
        return [
            RemoteObject(
                path="fpl_api/season=2024-25/captured_at=2026-11-27T00-00-00Z/b.json.gz",
                size=1,
            )
        ]

    monkeypatch.setattr("fplt.automation.curate._list_live_raw", fake_list_live)
    monkeypatch.setattr("fplt.automation.curate.pull_build", lambda *a, **k: 0)
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)

    result = run_curate(
        tmp_path,
        data_remote=remote,
        push_remote=remote,
        notify_parity=False,
    )
    assert result.skipped_no_new is True
    assert result.pointer_updated is False
    assert load_curated_latest(tmp_path) == pointer


def test_pull_capture_dirs_only_requests_newer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation import curate as curate_mod

    requested: list[str] = []

    def fake_pull(_remote: Remote, prefix: str, dest: Path) -> list[Path]:
        requested.append(prefix)
        dest.mkdir(parents=True, exist_ok=True)
        return []

    monkeypatch.setattr(curate_mod, "pull", fake_pull)
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    dirs = [
        "fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z",
        "fpl_api/season=2024-25/event_live/gw=1/captured_at=2024-08-14T12-00-00Z",
    ]
    curate_mod.pull_capture_dirs(tmp_path, remote, dirs)
    assert requested == [f"raw/{d}" for d in dirs]


def test_quarantined_skipped_in_ingest(tmp_path: Path) -> None:
    import polars as pl

    raw = tmp_path / "raw"
    _write_bootstrap(raw, index=0)
    _write_bootstrap(raw, index=1)
    bad = "fpl_api/season=2024-25/captured_at=2024-08-11T12-00-00Z"
    append_quarantine(
        tmp_path,
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "source": ["fpl_api"],
                "capture_path": [bad],
                "captured_at": [datetime(2024, 8, 11, 12, 0, tzinfo=UTC)],
                "gate": ["player_count"],
                "detail": ["test"],
                "previous_capture_path": [None],
                "available_at": [datetime(2024, 8, 11, 12, 0, tzinfo=UTC)],
                "schema_version": [1],
            }
        ),
    )
    store = DataStore(tmp_path)
    count = ingest_raw(store, raw)
    assert count == 1
    status = store.read("player_status")
    assert status["price"].to_list() == [100]


def test_curate_is_its_own_workflow_not_a_snapshot_job() -> None:
    """Regression: curate inside snapshot.yml held the snapshot concurrency
    group, so queued captures were superseded while curate ran (2026-11-28)."""
    import yaml

    root = Path(__file__).resolve().parents[2] / ".github/workflows"
    snapshot = yaml.safe_load((root / "snapshot.yml").read_text(encoding="utf-8"))
    assert "curate" not in snapshot["jobs"]
    doc = yaml.safe_load((root / "curate.yml").read_text(encoding="utf-8"))
    assert doc["concurrency"]["group"] == "curate"
    assert doc["concurrency"]["cancel-in-progress"] is False
    assert doc["concurrency"]["group"] != snapshot["concurrency"]["group"]
    curate = doc["jobs"]["curate"]
    assert curate["environment"] == "r2"
    run = next(s for s in curate["steps"] if s.get("name") == "Curate")
    assert "fplt data curate" in run["run"]


def test_curate_full_workflow_schedule_and_parity_cli() -> None:
    import yaml

    doc = yaml.safe_load(
        (
            Path(__file__).resolve().parents[2] / ".github/workflows/curate-full.yml"
        ).read_text(encoding="utf-8")
    )
    assert doc["concurrency"]["group"] == "curate"
    job = doc["jobs"]["curate_full"]
    assert job["environment"] == "r2"
    run = next(s for s in job["steps"] if s.get("name") == "Full curate + parity")
    assert "fplt data curate --full" in run["run"]


def test_full_parity_mismatch_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Prior pointer names a different build (different table content).
    prior = tmp_path / "prior"
    _write_bootstrap(prior / "raw", index=0)
    ingest_raw(DataStore(prior), prior / "raw")
    prior_build = build_from_staged(prior, code_sha="prior")

    root = tmp_path / "full"
    # Same capture stamp as the prior build, but GW1 is data-checked here.
    _write_checked_bootstrap(root / "raw", index=0, checked_from=0)
    shutil.copytree(prior / "curated", root / "curated")
    write_curated_latest(
        root,
        CuratedLatestPointer(
            build_id=prior_build.build_id,
            created_at=prior_build.created_at,
            raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
            code_sha="prior",
        ),
    )

    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)

    pushed: list[str] = []
    monkeypatch.setattr(
        "fplt.store.builds._push_if_configured", lambda _d, b: pushed.append(b)
    )
    with pytest.raises(
        CurateParityError, match=r"parity failed.*gameweeks: sha differs"
    ):
        run_curate(
            root,
            full=True,
            source="auto",
            notify_parity=False,
            data_remote=None,
        )
    assert pushed == []  # a failed full build is never published


def test_load_curated_latest_missing(tmp_path: Path) -> None:
    assert load_curated_latest(tmp_path) is None


def test_push_curated_latest_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.curate import push_curated_latest
    from fplt.settings import Settings

    with pytest.raises(FileNotFoundError):
        push_curated_latest(tmp_path)

    pointer = CuratedLatestPointer(
        build_id="cafe" * 16,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        raw_cutoff=datetime(2026, 11, 28, tzinfo=UTC),
        code_sha="abc",
    )
    write_curated_latest(tmp_path, pointer)

    monkeypatch.setattr(
        "fplt.automation.curate.Remote.from_settings", lambda *_a, **_k: None
    )
    assert push_curated_latest(tmp_path, settings=Settings()) is None

    lab = Remote(target=str(tmp_path / "lab"), kind="lab", env={})
    with pytest.raises(ValueError, match="data bucket"):
        push_curated_latest(tmp_path, remote=lab)

    seen: list[str] = []

    def fake_replace(_remote: Remote, src: Path, key: str) -> None:
        seen.append(key)
        assert src.is_file()

    monkeypatch.setattr("fplt.automation.curate.push_replace", fake_replace)
    data = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    assert push_curated_latest(tmp_path, remote=data) is data
    assert seen == ["status/curated/latest.json"]


def test_pull_curated_latest_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.curate import pull_curated_latest
    from fplt.data.remote import RemoteError

    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})

    def missing(_remote: Remote, _prefix: str, _dest: Path) -> list[Path]:
        raise RemoteError("directory not found")

    monkeypatch.setattr("fplt.automation.curate.pull", missing)
    assert pull_curated_latest(tmp_path, remote) is None

    def boom(_remote: Remote, _prefix: str, _dest: Path) -> list[Path]:
        raise RemoteError("permission denied")

    monkeypatch.setattr("fplt.automation.curate.pull", boom)
    with pytest.raises(RemoteError, match="permission"):
        pull_curated_latest(tmp_path, remote)

    pointer = CuratedLatestPointer(
        build_id="cafe" * 16,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        raw_cutoff=datetime(2026, 11, 28, tzinfo=UTC),
        code_sha="abc",
    )

    def ok(_remote: Remote, _prefix: str, dest: Path) -> list[Path]:
        write_curated_latest(dest.parent.parent.parent, pointer)
        # dest is status/curated; write via data_dir
        return []

    # pull writes into dest.parent of curated_latest_path → status/curated
    def ok_write(_remote: Remote, _prefix: str, dest: Path) -> list[Path]:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "latest.json").write_text(
            pointer.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        return [dest / "latest.json"]

    monkeypatch.setattr("fplt.automation.curate.pull", ok_write)
    loaded = pull_curated_latest(tmp_path, remote)
    assert loaded == pointer


def test_publish_pointer_unchanged_and_updated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.automation.curate import _publish_pointer, pointer_for_build
    from fplt.settings import Settings

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    manifest = build_from_staged(tmp_path, code_sha="x")
    cutoff = datetime(2024, 8, 10, 12, 0, tzinfo=UTC)
    first = pointer_for_build(manifest, cutoff=cutoff)
    write_curated_latest(tmp_path, first)

    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest",
        lambda *a, **k: None,
    )
    same, updated = _publish_pointer(
        tmp_path,
        manifest,
        cutoff=cutoff,
        settings=Settings(),
        push_remote=None,
    )
    assert updated is False
    assert same == first

    newer = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    pointer, updated = _publish_pointer(
        tmp_path,
        manifest,
        cutoff=newer,
        settings=Settings(),
        push_remote=None,
    )
    assert updated is True
    assert pointer.raw_cutoff == newer


def test_compare_parity_missing_prior(tmp_path: Path) -> None:
    from fplt.automation.curate import _parity_diff

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    manifest = build_from_staged(tmp_path, code_sha="x")
    fake = CuratedLatestPointer(
        build_id="dead" * 16,
        created_at=manifest.created_at,
        raw_cutoff=datetime(2024, 8, 10, tzinfo=UTC),
        code_sha="x",
    )
    assert _parity_diff(manifest, fake, tmp_path) == [
        f"pointer build {fake.build_id} manifest is missing"
    ]


def test_incremental_requires_data_remote(tmp_path: Path) -> None:
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id="cafe" * 16,
            created_at=datetime(2026, 11, 28, tzinfo=UTC),
            raw_cutoff=datetime(2026, 11, 28, tzinfo=UTC),
            code_sha="abc",
        ),
    )
    with pytest.raises(ValueError, match="data bucket remote"):
        run_curate(tmp_path, data_remote=None, notify_parity=False)


def test_bootstrap_full_when_no_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(tmp_path / "raw", index=0)
    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    derived: list[DataStore] = []
    monkeypatch.setattr("fplt.automation.curate._stage_derived", derived.append)
    result = run_curate(
        tmp_path,
        source="auto",
        data_remote=None,
        notify_parity=False,
        code_sha="boot",
    )
    assert len(derived) == 1  # full path derives outcomes after ingest
    assert result.full is True
    assert result.manifest is not None
    assert result.pointer_updated is True
    assert load_curated_latest(tmp_path) is not None


def test_incremental_with_new_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Prior build from captures 0..1
    _write_bootstrap(tmp_path / "raw", index=0)
    _write_bootstrap(tmp_path / "raw", index=1)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="p1")
    cutoff = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id=first.build_id,
            created_at=first.created_at,
            raw_cutoff=cutoff,
            code_sha="p1",
        ),
    )

    # Add later captures under raw for staging after pull.
    _write_bootstrap(tmp_path / "raw", index=2)
    _write_event_live(tmp_path / "raw", index=2)

    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})

    def fake_list_live(_remote: Remote) -> list[RemoteObject]:
        return [
            RemoteObject(
                path=(
                    "fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z/"
                    "bootstrap_static.json.gz"
                ),
                size=10,
            ),
            RemoteObject(
                path=(
                    "fpl_api/season=2024-25/event_live/gw=1/"
                    "captured_at=2024-08-12T12-00-00Z/event_live.json.gz"
                ),
                size=10,
            ),
        ]

    monkeypatch.setattr("fplt.automation.curate._list_live_raw", fake_list_live)
    monkeypatch.setattr("fplt.automation.curate.pull_build", lambda *a, **k: 0)
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.pull_capture_dirs",
        lambda *_a, **_k: [
            "fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z",
            "fpl_api/season=2024-25/event_live/gw=1/captured_at=2024-08-12T12-00-00Z",
        ],
    )
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    derived: list[DataStore] = []
    monkeypatch.setattr("fplt.automation.curate._stage_derived", derived.append)

    result = run_curate(
        tmp_path,
        data_remote=remote,
        push_remote=remote,
        notify_parity=False,
        code_sha="p2",
    )
    assert len(derived) == 1  # incremental path derives outcomes after ingest
    assert result.skipped_no_new is False
    assert result.full is False
    assert result.manifest is not None
    assert result.pointer_updated is True
    assert len(result.new_capture_dirs) == 2


def test_incremental_pulls_remote_pointer_when_local_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    pointer = CuratedLatestPointer(
        build_id="cafe" * 16,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        raw_cutoff=datetime(2026, 11, 28, 12, 0, tzinfo=UTC),
        code_sha="abc",
    )

    def fake_pull_latest(_data_dir: Path, _remote: Remote) -> CuratedLatestPointer:
        write_curated_latest(tmp_path, pointer)
        return pointer

    monkeypatch.setattr("fplt.automation.curate.pull_curated_latest", fake_pull_latest)
    monkeypatch.setattr("fplt.automation.curate._list_live_raw", lambda *_a, **_k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_build", lambda *a, **k: 0)
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)

    result = run_curate(
        tmp_path, data_remote=remote, push_remote=remote, notify_parity=False
    )
    assert result.skipped_no_new is True


def test_full_with_data_remote_and_parity_ok(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="same")
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id=first.build_id,
            created_at=first.created_at,
            raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
            code_sha="same",
        ),
    )

    bucket = tmp_path / "bucket"
    shutil.copytree(tmp_path / "raw", bucket / "raw")
    remote = Remote(target=str(bucket), kind="data", env={})

    pulled: list[str] = []

    def fake_pull(_remote: Remote, prefix: str, dest: Path) -> list[Path]:
        pulled.append(prefix)
        if prefix == "raw":
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(bucket / "raw", dest)
        return []

    monkeypatch.setattr("fplt.automation.curate.pull", fake_pull)
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)

    result = run_curate(
        tmp_path,
        full=True,
        source="bucket",
        data_remote=remote,
        push_remote=remote,
        notify_parity=False,
        code_sha="same",
    )
    assert result.full is True
    assert result.parity_ok is True
    assert "raw" in pulled


def test_full_parity_notifies(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    prior = tmp_path / "prior"
    _write_bootstrap(prior / "raw", index=0)
    ingest_raw(DataStore(prior), prior / "raw")
    prior_build = build_from_staged(prior, code_sha="prior")

    root = tmp_path / "full"
    # Same capture stamp as the prior build, but GW1 is data-checked here.
    _write_checked_bootstrap(root / "raw", index=0, checked_from=0)
    shutil.copytree(prior / "curated", root / "curated")
    write_curated_latest(
        root,
        CuratedLatestPointer(
            build_id=prior_build.build_id,
            created_at=prior_build.created_at,
            raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
            code_sha="prior",
        ),
    )

    notified: list[str] = []

    def fake_notify(url: str | None, title: str, message: str, **_k: object) -> bool:
        notified.append(title)
        return True

    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr("fplt.automation.curate.notify", fake_notify)
    monkeypatch.setattr(
        "fplt.automation.curate.secret_value", lambda v: "https://ntfy.test/x"
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)

    with pytest.raises(CurateParityError):
        run_curate(
            root,
            full=True,
            source="auto",
            notify_parity=True,
            data_remote=None,
        )
    assert notified == ["fplt curate parity"]


def test_full_skips_parity_when_prior_build_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No local pointer; remote returns one whose build cannot be pulled.
    pointer = CuratedLatestPointer(
        build_id="dead" * 16,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
        code_sha="x",
    )
    _write_bootstrap(tmp_path / "raw", index=0)
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})

    monkeypatch.setattr(
        "fplt.automation.curate.pull_curated_latest",
        lambda *_a, **_k: pointer,
    )

    from fplt.store.pull_official import OfficialPullError

    def boom(*_a: object, **_k: object) -> int:
        raise OfficialPullError("missing")

    monkeypatch.setattr("fplt.automation.curate.pull_build", boom)

    def fake_pull(_remote: object, _prefix: str, dest: Path) -> list[Path]:
        # Full path wipes raw/ then pulls; re-seed bootstrap for staging.
        _write_bootstrap(dest, index=0)
        return []

    monkeypatch.setattr("fplt.automation.curate.pull", fake_pull)
    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)

    result = run_curate(
        tmp_path,
        full=True,
        source="auto",
        data_remote=remote,
        notify_parity=False,
        code_sha="new",
    )
    assert result.full is True
    assert result.parity_ok is None


def test_quarantined_event_live_skipped(tmp_path: Path) -> None:
    import polars as pl

    raw = tmp_path / "raw"
    _write_bootstrap(raw, index=0)
    _write_event_live(raw, index=0)
    bad = "fpl_api/season=2024-25/event_live/gw=1/captured_at=2024-08-10T12-00-00Z"
    append_quarantine(
        tmp_path,
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "source": ["fpl_api"],
                "capture_path": [bad],
                "captured_at": [datetime(2024, 8, 10, 12, 0, tzinfo=UTC)],
                "gate": ["player_count"],
                "detail": ["test"],
                "previous_capture_path": [None],
                "available_at": [datetime(2024, 8, 10, 12, 0, tzinfo=UTC)],
                "schema_version": [1],
            }
        ),
    )
    store = DataStore(tmp_path)
    count = ingest_raw(store, raw)
    assert count == 1  # bootstrap only
    assert store.read("player_fixture_stats").is_empty()


def test_hydrate_missing_table_raises(tmp_path: Path) -> None:
    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    manifest = build_from_staged(tmp_path, code_sha="x")
    name, entry = next(iter(manifest.tables.items()))
    from fplt.store.builds import table_sha_path

    table_sha_path(tmp_path, name, entry.sha).unlink()
    with pytest.raises(FileNotFoundError):
        hydrate_staged_from_build(tmp_path, manifest.build_id)


def test_cli_data_curate_success_and_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from fplt.automation.curate import CurateResult
    from fplt.cli import main

    skipped = CurateResult(
        manifest=None,
        pointer=None,
        pointer_updated=False,
        full=False,
        new_capture_dirs=(),
        skipped_no_new=True,
        parity_ok=None,
    )
    monkeypatch.setattr("fplt.automation.curate.run_curate", lambda *a, **k: skipped)
    main(["data", "curate", "--data-dir", str(tmp_path)])
    assert "pointer unchanged" in capsys.readouterr().out

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    manifest = build_from_staged(tmp_path, code_sha="cli")
    pointer = CuratedLatestPointer(
        build_id=manifest.build_id,
        created_at=manifest.created_at,
        raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
        code_sha="cli",
    )
    ok = CurateResult(
        manifest=manifest,
        pointer=pointer,
        pointer_updated=True,
        full=True,
        new_capture_dirs=(),
        skipped_no_new=False,
        parity_ok=True,
    )
    monkeypatch.setattr("fplt.automation.curate.run_curate", lambda *a, **k: ok)
    main(["data", "curate", "--full", "--data-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "mode=full" in out
    assert "parity_ok=True" in out


def test_cli_data_curate_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from fplt.cli import main

    def boom(*_a: object, **_k: object) -> object:
        raise ValueError("no bucket")

    monkeypatch.setattr("fplt.automation.curate.run_curate", boom)
    with pytest.raises(SystemExit) as exc:
        main(["data", "curate", "--data-dir", str(tmp_path)])
    assert exc.value.code == 1


def test_full_uses_previous_cutoff_when_raw_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When raw_cutoff is epoch, pointer watermark is preserved."""
    _epoch = datetime(1970, 1, 1, tzinfo=UTC)
    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="e")
    prior_cutoff = datetime(2024, 8, 10, 12, 0, tzinfo=UTC)
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id=first.build_id,
            created_at=first.created_at,
            raw_cutoff=prior_cutoff,
            code_sha="e",
        ),
    )

    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    monkeypatch.setattr("fplt.automation.curate.raw_cutoff", lambda _d: _epoch)

    result = run_curate(
        tmp_path,
        full=True,
        source="auto",
        data_remote=None,
        notify_parity=False,
        code_sha="e",
    )
    assert result.pointer is not None
    assert result.pointer.raw_cutoff == prior_cutoff
    assert result.parity_ok is True


def test_pull_build_tables_none_and_filter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``tables=None`` pulls every sha; an allow-list skips the rest."""
    from fplt.store import pull_official as po
    from fplt.store.builds import table_sha_path
    from fplt.store.pull_official import pull_build

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    manifest = build_from_staged(tmp_path, code_sha="all")
    assert len(manifest.tables) >= 2
    bucket = tmp_path / "bucket"
    shutil.copytree(tmp_path / "curated", bucket / "curated")
    remote = Remote(target=str(bucket), kind="data", env={})

    def fake_safe_pull(_remote: Remote, prefix: str, dest: Path) -> int:
        src = bucket / prefix
        if not src.exists():
            return 0
        dest.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            target = dest / src.name
            if target.is_file():
                return 0
            shutil.copy2(src, target)
            return 1
        before = {p for p in dest.rglob("*") if p.is_file()}
        shutil.copytree(src, dest, dirs_exist_ok=True)
        after = {p for p in dest.rglob("*") if p.is_file()}
        return len(after - before)

    monkeypatch.setattr(po, "_safe_pull", fake_safe_pull)

    dest_all = tmp_path / "local_all"
    dest_all.mkdir()
    n_all = pull_build(dest_all, remote, manifest.build_id, tables=None)
    assert n_all >= 1 + len(manifest.tables)
    for table, entry in manifest.tables.items():
        assert table_sha_path(dest_all, table, entry.sha).is_file()

    keep = next(iter(manifest.tables))
    dest_one = tmp_path / "local_one"
    dest_one.mkdir()
    n_one = pull_build(dest_one, remote, manifest.build_id, tables=frozenset({keep}))
    assert table_sha_path(dest_one, keep, manifest.tables[keep].sha).is_file()
    skipped = [t for t in manifest.tables if t != keep]
    assert skipped
    assert not table_sha_path(
        dest_one, skipped[0], manifest.tables[skipped[0]].sha
    ).is_file()
    assert n_one == 2  # manifest + one table


def test_live_raw_prefixes_narrow_to_current_season(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: listing all of raw/ (vaastav history) timed curate out (#curate)."""
    from fplt.automation import curate as curate_mod

    def fake_lsf(_remote: Remote, prefix: str, **kwargs: object) -> list[str]:
        assert prefix == "raw/fpl_api"
        assert kwargs == {"dirs_only": True}
        return ["season=2024-25/", "season=2025-26/", "other/"]

    monkeypatch.setattr(curate_mod, "lsf", fake_lsf)
    remote = Remote(target="x", kind="data", env={})
    prefixes = curate_mod.live_raw_prefixes(remote)
    assert prefixes[:3] == [
        "fpl_api/season=2025-26",
        "football_data/season=2025-26",
        "understat/season=2025-26",
    ]
    assert "api_football" in prefixes
    assert not any("vaastav" in p or p == "" for p in prefixes)


def test_live_raw_prefixes_without_season_dirs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fplt.automation import curate as curate_mod

    monkeypatch.setattr(curate_mod, "lsf", lambda *_a, **_k: [])
    prefixes = curate_mod.live_raw_prefixes(Remote(target="x", kind="data", env={}))
    assert prefixes == ["api_football", "touchline", "fpl_review"]


def test_list_live_raw_reprefixes_paths(monkeypatch: pytest.MonkeyPatch) -> None:
    from fplt.automation import curate as curate_mod

    monkeypatch.setattr(
        curate_mod,
        "live_raw_prefixes",
        lambda _r: ["fpl_api/season=2025-26", "touchline"],
    )
    seen: list[str] = []

    def fake_lsjson(_remote: Remote, prefix: str) -> list[RemoteObject]:
        seen.append(prefix)
        return [RemoteObject(path="captured_at=2026-11-29T00-00-00Z/a.gz", size=3)]

    monkeypatch.setattr(curate_mod, "lsjson", fake_lsjson)
    monkeypatch.setattr(
        curate_mod,
        "lsf",
        lambda _r, prefix, **_k: (
            ["captured_at=2026-11-28T06-00-00Z", "captured_at=2026-11-21T06-00-00Z"]
            if prefix == "raw/vaastav"
            else []
        ),
    )
    objects = curate_mod._list_live_raw(Remote(target="x", kind="data", env={}))
    assert seen == ["raw/fpl_api/season=2025-26", "raw/touchline"]
    assert [o.path for o in objects] == [
        "fpl_api/season=2025-26/captured_at=2026-11-29T00-00-00Z/a.gz",
        "touchline/captured_at=2026-11-29T00-00-00Z/a.gz",
        "vaastav/captured_at=2026-11-28T06-00-00Z",
        "vaastav/captured_at=2026-11-21T06-00-00Z",
    ]
    # Regression (#497): only vaastav capture dirs newer than the cutoff are pulled.
    cutoff = datetime(2026, 11, 25, tzinfo=UTC)
    assert curate_mod.capture_dirs_after(objects, cutoff) == [
        "fpl_api/season=2025-26/captured_at=2026-11-29T00-00-00Z",
        "touchline/captured_at=2026-11-29T00-00-00Z",
        "vaastav/captured_at=2026-11-28T06-00-00Z",
    ]


def test_list_live_raw_missing_vaastav_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    from fplt.automation import curate as curate_mod

    monkeypatch.setattr(curate_mod, "live_raw_prefixes", lambda _r: [])
    monkeypatch.setattr(curate_mod, "lsf", lambda *_a, **_k: [])
    assert curate_mod._list_live_raw(Remote(target="x", kind="data", env={})) == []


def test_incremental_curate_logs_phases_in_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="p1")
    write_curated_latest(
        tmp_path,
        CuratedLatestPointer(
            build_id=first.build_id,
            created_at=first.created_at,
            raw_cutoff=datetime(2024, 8, 10, 12, 0, tzinfo=UTC),
            code_sha="p1",
        ),
    )
    _write_bootstrap(tmp_path / "raw", index=2)
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    cap = "fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z"
    monkeypatch.setattr(
        "fplt.automation.curate._list_live_raw",
        lambda *_a, **_k: [
            RemoteObject(path=f"{cap}/bootstrap_static.json.gz", size=1)
        ],
    )
    monkeypatch.setattr("fplt.automation.curate.pull_build", lambda *a, **k: 0)
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr("fplt.automation.curate.pull_capture_dirs", lambda *a, **k: [])
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)

    caplog.set_level(logging.INFO)
    result = run_curate(
        tmp_path,
        data_remote=remote,
        push_remote=remote,
        notify_parity=False,
        code_sha="p2",
    )
    assert result.pointer_updated is True
    starts = [
        r.getMessage().removeprefix("phase start: ")
        for r in caplog.records
        if r.getMessage().startswith("phase start: ")
    ]
    assert starts == [
        "remote/pull",
        "remote/pull previous build",
        "remote/lsjson",
        "remote/pull capture dirs",
        "curate/hydrate",
        "curate/ingest",
        "curate/build",
        "curate/pointer push",
    ]
    ends = [r.getMessage() for r in caplog.records if "phase end: " in r.getMessage()]
    assert len(ends) == len(starts)
    assert all("elapsed=" in m for m in ends)
    text = caplog.text
    assert "listed 1 live raw objects" in text
    assert "pulling 1 capture dirs" in text
    assert "tables after hydrate n=" in text
    assert "tables after ingest n=" in text
    assert "tables after build n=" in text
    assert "raw source=fpl_api objects=1 captured_at_matches=1 pulled_dirs=1" in text
    assert "missing_tables=" in text


def test_full_curate_logs_phases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    _write_bootstrap(tmp_path / "raw", index=0)
    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    caplog.set_level(logging.INFO)
    run_curate(tmp_path, data_remote=None, notify_parity=False, code_sha="boot")
    starts = [
        r.getMessage().removeprefix("phase start: ")
        for r in caplog.records
        if r.getMessage().startswith("phase start: ")
    ]
    assert starts == [
        "remote/pull",
        "curate/ingest",
        "curate/build",
        "curate/pointer push",
    ]


def test_staged_inventory_lists_rows_sorted(tmp_path: Path) -> None:
    from fplt.automation.curate import staged_inventory

    assert staged_inventory(tmp_path) == {}
    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    inventory = staged_inventory(tmp_path)
    assert list(inventory) == sorted(inventory)
    assert inventory["player_status"] == 1


def test_source_counts_show_unmatched_sources(
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from fplt.automation.curate import _log_source_counts

    objects = [
        RemoteObject(
            path="fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z/b.json",
            size=1,
        ),
        RemoteObject(
            path="football_data/season=2024-25/captured_at=2024-08-12/a.csv", size=1
        ),
        RemoteObject(path="understat/season=2024-25/match_1.json", size=1),
        RemoteObject(path="", size=0),
    ]
    caplog.set_level(logging.INFO)
    counts = _log_source_counts(
        objects, ["fpl_api/season=2024-25/captured_at=2024-08-12T12-00-00Z"]
    )
    assert counts["fpl_api"] == (1, 1, 1)
    # Date-only football_data stamps match since A0 (they never did before).
    assert counts["football_data"] == (1, 1, 0)
    assert counts["understat"] == (1, 0, 0)
    assert counts["touchline"] == (0, 0, 0)
    assert "raw source=football_data objects=1 captured_at_matches=1 pulled_dirs=0" in (
        caplog.text
    )


def _manifest_with(tables: list[str]) -> object:
    from fplt.schemas.manifests import BuildManifest, BuildTableEntry

    return BuildManifest(
        build_id="b" * 8,
        created_at=datetime(2026, 11, 28, tzinfo=UTC),
        staging_version=1,
        code_sha="x",
        raw_manifest_hash="h",
        raw_cutoff=datetime(2026, 11, 28, tzinfo=UTC),
        tables={
            name: BuildTableEntry(sha="s", rows=1, schema_hash="h") for name in tables
        },
    )


def test_missing_required_tables_warns_with_names(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from fplt.automation.curate import missing_required_tables

    monkeypatch.setattr(
        "fplt.automation.ops_data.tables_for_slate",
        lambda _ops: {"gameweeks", "odds", "fixtures"},
    )
    manifest = _manifest_with(["gameweeks"])
    with caplog.at_level("WARNING"):
        missing = missing_required_tables(manifest)  # type: ignore[arg-type]
    assert missing == ["fixtures", "odds"]
    assert "lacks 2 table(s)" in caplog.text
    assert "fixtures, odds" in caplog.text


def test_missing_required_tables_none_missing_is_silent(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from fplt.automation.curate import missing_required_tables

    monkeypatch.setattr(
        "fplt.automation.ops_data.tables_for_slate", lambda _ops: {"gameweeks"}
    )
    with caplog.at_level("WARNING"):
        assert missing_required_tables(_manifest_with(["gameweeks"])) == []  # type: ignore[arg-type]
    assert caplog.text == ""


def test_missing_required_tables_never_raises(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from fplt.automation.curate import missing_required_tables

    def boom(_ops: object) -> set[str]:
        raise KeyError("spec")

    monkeypatch.setattr("fplt.automation.ops_data.tables_for_slate", boom)
    with caplog.at_level("WARNING"):
        assert missing_required_tables(_manifest_with(["gameweeks"])) == []  # type: ignore[arg-type]
    assert "could not compute required tables" in caplog.text


def test_full_curate_summary_counts_missing_tables(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    _write_bootstrap(tmp_path / "raw", index=0)
    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    monkeypatch.setattr(
        "fplt.automation.ops_data.tables_for_slate",
        lambda _ops: {"player_status", "not_built_table"},
    )
    caplog.set_level(logging.INFO)
    run_curate(tmp_path, data_remote=None, notify_parity=False, code_sha="boot")
    assert "tables after ingest n=" in caplog.text
    assert "tables after build n=" in caplog.text
    assert "lacks 1 table(s) required by production lines: not_built_table" in (
        caplog.text
    )
    assert "missing_tables=1" in caplog.text


def test_stage_derived_builds_outcomes_for_data_checked_gws(tmp_path: Path) -> None:
    """Regression (#538): curated builds never carried the outcomes tables."""
    store = build_league(DataStore(tmp_path))
    assert store.read("player_fixture_outcomes").is_empty()

    _stage_derived(store)

    player = store.read("player_fixture_outcomes")
    fixture = store.read("fixture_outcomes")
    assert not player.is_empty()
    assert set(player["gw"].to_list()) == {1}  # gw 2 is not data_checked
    assert set(fixture["gw"].to_list()) == {1}

    _stage_derived(store)  # re-deriving over hydrated tables is idempotent
    assert store.read("player_fixture_outcomes").height == player.height
    assert store.read("fixture_outcomes").height == fixture.height


def test_stage_derived_without_checked_gameweeks_is_a_noop(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _stage_derived(store)
    assert store.read("player_fixture_outcomes").is_empty()
    assert store.read("fixture_outcomes").is_empty()


def test_derived_outcomes_make_it_into_the_build(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    _stage_derived(store)
    manifest = build_from_staged(tmp_path, code_sha="derived")
    assert {"player_fixture_outcomes", "fixture_outcomes"} <= set(manifest.tables)


def test_rederiving_over_a_hydrated_build_keeps_the_build_id(tmp_path: Path) -> None:
    """Incremental curate hydrates the previous build and derives again.

    The weekly full rebuild derives from scratch; the build ids must match or
    parity fails once the outcomes tables are in the chain.
    """
    store = build_league(DataStore(tmp_path))
    _stage_derived(store)
    first = build_from_staged(tmp_path, code_sha="first")

    clear_staged(tmp_path)
    hydrate_staged_from_build(tmp_path, first.build_id)
    _stage_derived(DataStore(tmp_path))
    second = build_from_staged(tmp_path, code_sha="second")

    assert second.build_id == first.build_id
    assert _table_shas(tmp_path, second.build_id) == _table_shas(
        tmp_path, first.build_id
    )


def _write_checked_bootstrap(raw: Path, *, index: int, checked_from: int) -> None:
    """Bootstrap whose GW1 flips to ``data_checked`` at ``checked_from``."""
    stamp = _stamp(index)
    dest = raw / "fpl_api" / "season=2024-25" / f"captured_at={stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(_BOOTSTRAP))
    payload["elements"][0]["now_cost"] = 100 + index
    done = index >= checked_from
    payload["events"][0]["finished"] = done
    payload["events"][0]["data_checked"] = done
    fixtures = json.loads(json.dumps(_FIXTURES))
    fixtures[0]["finished"] = done
    fixtures[0]["team_h_score"] = 2 if done else None
    fixtures[0]["team_a_score"] = 1 if done else None
    with gzip.open(dest / "bootstrap_static.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    with gzip.open(dest / "fixtures.json.gz", "wt", encoding="utf-8") as handle:
        json.dump(fixtures, handle)


def _chain_step(root: Path, previous_build: str | None, cutoff: datetime | None) -> str:
    """One incremental curate step over ``root/raw`` after ``cutoff``."""
    clear_staged(root)
    if previous_build is not None:
        hydrate_staged_from_build(root, previous_build)
    store = DataStore(root)
    snaps = [
        s
        for s in iter_snapshots(root / "raw")
        if cutoff is None or s.captured_at > cutoff
    ]
    ingest_raw(store, root / "raw", snapshots=snaps, event_live_after=cutoff)
    _stage_derived(store)
    return build_from_staged(root, code_sha="inc").build_id


def test_incremental_chain_with_outcomes_matches_full(tmp_path: Path) -> None:
    """Chain of per-capture curates equals one full rebuild, outcomes included.

    ``event_live`` is re-captured every step (as in production) and GW1 flips
    to ``data_checked`` mid-chain, so outcomes are derived at different stats
    ``available_at`` values along the chain.
    """
    full_root = tmp_path / "full"
    inc_root = tmp_path / "inc"
    for i in range(5):
        _write_checked_bootstrap(full_root / "raw", index=i, checked_from=2)
        _write_event_live(full_root / "raw", index=i)
    full_store = DataStore(full_root)
    ingest_raw(full_store, full_root / "raw")
    _stage_derived(full_store)
    full = build_from_staged(full_root, code_sha="full")
    assert "player_fixture_outcomes" in full.tables

    # Replay the chain: one new capture per step, staged on top of the
    # previous build (what ``_run_incremental`` does).
    build: str | None = None
    for i in range(5):
        _write_checked_bootstrap(inc_root / "raw", index=i, checked_from=2)
        _write_event_live(inc_root / "raw", index=i)
        cutoff = datetime(2024, 8, 10 + i - 1, 12, 0, tzinfo=UTC) if i else None
        build = _chain_step(inc_root, build, cutoff)
    assert build is not None
    assert _table_shas(inc_root, build) == _table_shas(full_root, full.build_id)


def test_parity_diff_names_each_differing_table(tmp_path: Path) -> None:
    from fplt.automation.curate import _parity_diff

    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    base = build_from_staged(tmp_path, code_sha="a")
    pointer = CuratedLatestPointer(
        build_id=base.build_id,
        created_at=base.created_at,
        raw_cutoff=datetime(2024, 8, 10, tzinfo=UTC),
        code_sha="a",
    )
    assert _parity_diff(base, pointer, tmp_path) == []

    teams = base.tables["teams"]
    changed = base.model_copy(
        update={
            "tables": {
                **{k: v for k, v in base.tables.items() if k != "players"},
                "teams": teams.model_copy(update={"sha": "0" * 64, "rows": 99}),
                "gameweeks_extra": teams,
            }
        }
    )
    assert _parity_diff(changed, pointer, tmp_path) == [
        "gameweeks_extra: only in full build",
        "players: only in pointer build",
        f"teams: sha differs full_rows=99 pointer_rows={teams.rows}",
    ]


def test_build_from_staged_push_false_skips_push(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed: list[str] = []
    monkeypatch.setattr(
        "fplt.store.builds._push_if_configured", lambda _d, b: pushed.append(b)
    )
    _write_bootstrap(tmp_path / "raw", index=0)
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="a", push=False)
    again = build_from_staged(tmp_path, code_sha="a", push=False)  # existing build
    assert again.build_id == first.build_id
    assert pushed == []
    build_from_staged(tmp_path, code_sha="a")
    assert pushed == [first.build_id]


def test_ingest_raw_event_live_until_is_inclusive_upper_bound(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for i in range(3):
        _write_bootstrap(raw, index=i)
        _write_event_live(raw, index=i)
    until = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    store = DataStore(tmp_path)
    count = ingest_raw(
        store,
        raw,
        snapshots=[s for s in iter_snapshots(raw) if s.captured_at <= until],
        event_live_until=until,
    )
    assert count == 4  # 2 bootstraps + 2 event_live; capture 2 is ignored
    assert store.read("player_fixture_stats").height == 2


def test_vaastav_until_ignores_newer_captures(tmp_path: Path) -> None:
    from fplt.data import vaastav

    base = tmp_path / "raw" / "vaastav"
    for stamp in ("2024-08-10T12-00-00Z", "2024-08-12T12-00-00Z"):
        (base / f"captured_at={stamp}").mkdir(parents=True)
    orig = vaastav.is_complete_vaastav_capture
    vaastav.is_complete_vaastav_capture = lambda _p: True  # type: ignore[assignment]
    try:
        until = datetime(2024, 8, 11, tzinfo=UTC)
        assert [p.name for p in vaastav.iter_vaastav_captures(tmp_path / "raw")] == [
            "captured_at=2024-08-10T12-00-00Z",
            "captured_at=2024-08-12T12-00-00Z",
        ]
        assert [
            p.name for p in vaastav.iter_vaastav_captures(tmp_path / "raw", until=until)
        ] == ["captured_at=2024-08-10T12-00-00Z"]
        assert vaastav.latest_season_dirs(tmp_path, until=until) == {}
    finally:
        vaastav.is_complete_vaastav_capture = orig


def test_full_rebuild_ignores_captures_newer_than_pointer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression (2026-11-30): the first weekly full run failed parity.

    Raw kept growing while the full rebuild copied it, so it ingested a capture
    step the pointer's build did not have and every table sha differed. The
    full rebuild must stop at the pointer's ``raw_cutoff``.
    """
    prior_root = tmp_path / "prior"
    for i in range(2):
        _write_checked_bootstrap(prior_root / "raw", index=i, checked_from=0)
        _write_event_live(prior_root / "raw", index=i)
    prior_store = DataStore(prior_root)
    ingest_raw(prior_store, prior_root / "raw")
    _stage_derived(prior_store)
    prior = build_from_staged(prior_root, code_sha="prior")

    root = tmp_path / "full"
    # Capture 2 landed in raw after the pointer was written.
    for i in range(3):
        _write_checked_bootstrap(root / "raw", index=i, checked_from=0)
        _write_event_live(root / "raw", index=i)
    shutil.copytree(prior_root / "curated", root / "curated")
    before = sorted(p for p in (root / "raw").rglob("*") if p.is_file())
    cutoff = datetime(2024, 8, 11, 12, 0, tzinfo=UTC)
    write_curated_latest(
        root,
        CuratedLatestPointer(
            build_id=prior.build_id,
            created_at=prior.created_at,
            raw_cutoff=cutoff,
            code_sha="prior",
        ),
    )
    monkeypatch.setattr("fplt.automation.curate.fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr("fplt.automation.curate.pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr("fplt.automation.curate._side_ingest", lambda *a, **k: None)
    monkeypatch.setattr(
        "fplt.automation.curate.push_curated_latest", lambda *a, **k: None
    )
    result = run_curate(
        root,
        full=True,
        source="auto",
        notify_parity=False,
        data_remote=None,
        code_sha="prior",
    )
    assert result.parity_ok is True
    assert sorted(p for p in (root / "raw").rglob("*") if p.is_file()) == before
    assert result.manifest is not None
    assert result.manifest.build_id == prior.build_id
    assert result.pointer.raw_cutoff == cutoff
