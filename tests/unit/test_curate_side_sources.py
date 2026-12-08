"""Curate picks up football_data / understat raw and restages on version bumps (A0).

Regression for production builds lacking ``match_odds`` and the Understat
tables: football_data captures are ``captured_at=YYYY-MM-DD`` (date only) and
Understat match rosters have no ``captured_at`` folder, so incremental curate
never selected them, and no curate path ever called ``ingest_football_data``.
"""

from __future__ import annotations

import gzip
import json
import shutil
from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.automation import curate as curate_mod
from fplt.automation.curate import (
    SIDE_INGEST_STATUS_RELATIVE,
    _side_ingest,
    capture_dirs_after,
    capture_stamp,
    check_side_ingest,
    prior_staging_version,
    run_curate,
    staged_understat_matches,
    understat_match_dirs_missing,
    write_curated_latest,
)
from fplt.data.football_data import (
    UnknownTeamError,
    capture_day,
    e0_raw_path,
    fixtures_raw_path,
    ingest_football_data,
)
from fplt.data.raw import ingest_raw
from fplt.data.remote import Remote, RemoteObject
from fplt.data.store import DataStore
from fplt.schemas.manifests import CuratedLatestPointer
from fplt.store.builds import STAGING_VERSION, build_from_staged, load_build_manifest

# Sparse worlds without the production side sources (step 30 gate).
pytestmark = pytest.mark.usefixtures("degraded_input_gate")

_FD_CSV = Path(__file__).resolve().parents[1] / "fixtures" / "football_data" / "E0.csv"
_FD_TEAMS = {
    "Arsenal": 3,
    "Tottenham": 6,
    "Man United": 1,
    "Fulham": 54,
    "Liverpool": 14,
    "Ipswich": 40,
}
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


def _write_bootstrap(raw: Path, stamp: str, cost: int = 100) -> None:
    dest = raw / "fpl_api" / "season=2024-25" / f"captured_at={stamp}"
    dest.mkdir(parents=True, exist_ok=True)
    payload = json.loads(json.dumps(_BOOTSTRAP))
    payload["elements"][0]["now_cost"] = cost
    with gzip.open(dest / "bootstrap_static.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(payload, fh)
    with gzip.open(dest / "fixtures.json.gz", "wt", encoding="utf-8") as fh:
        json.dump(_FIXTURES, fh)


def _pointer(build_id: str, cutoff: datetime) -> CuratedLatestPointer:
    return CuratedLatestPointer(
        build_id=build_id,
        created_at=cutoff,
        raw_cutoff=cutoff,
        code_sha="p1",
    )


# --- capture stamps -------------------------------------------------------


def test_capture_stamp_full_date_only_and_other() -> None:
    assert capture_stamp("captured_at=2026-12-02T06-15-00Z") == datetime(
        2026, 12, 2, 6, 15, tzinfo=UTC
    )
    # Date-only: last second of the UTC day (capture time unknown).
    assert capture_stamp("captured_at=2026-12-02") == datetime(
        2026, 12, 2, 23, 59, 59, tzinfo=UTC
    )
    assert capture_stamp("season=2026-27") is None
    assert capture_stamp("captured_at=2026-12-02T06") is None


def test_date_only_football_data_dir_is_pulled_same_day() -> None:
    """Regression: captured_at=YYYY-MM-DD never matched (captured_at_matches=0)."""
    objects = [
        RemoteObject(
            path="football_data/season=2026-27/captured_at=2026-12-02/E0.csv", size=9
        ),
        RemoteObject(path="football_data/season=2026-27/E0.csv", size=9),
    ]
    # Watermark later that same day (an fpl_api stamp): still pulled.
    same_day = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    assert capture_dirs_after(objects, same_day) == [
        "football_data/season=2026-27/captured_at=2026-12-02"
    ]
    # Once the watermark passes the end of that day it is not pulled again.
    next_day = datetime(2026, 12, 3, 0, 0, tzinfo=UTC)
    assert capture_dirs_after(objects, next_day) == []


# --- understat match dirs -------------------------------------------------


def test_understat_match_dirs_missing_selects_unstaged_matches() -> None:
    objects: list[RemoteObject | str] = [
        "understat/season=2026-27/match_id=101/match.json.gz",
        "understat/season=2026-27/match_id=102/match.json.gz",
        RemoteObject(
            path="understat/season=2026-27/match_id=103/match.json.gz", size=1
        ),
        "understat/season=2026-27/dates/captured_at=2026-12-01T22-30-00Z/d.json.gz",
        "understat/season=2026-27/.tmp/match_id=104/match.json.gz",
        "understat/.cache/match_id=105/match.json.gz",
        "understat/oops/match_id=106/match.json.gz",
        "fpl_api/season=2026-27/match_id=107/x.json.gz",
        "understat/season=2026-27",
    ]
    staged = {("2026-27", 101)}
    assert understat_match_dirs_missing(objects, staged) == [  # type: ignore[arg-type]
        "understat/season=2026-27/match_id=102",
        "understat/season=2026-27/match_id=103",
    ]


def test_staged_understat_matches_reads_previous_build(tmp_path: Path) -> None:
    assert staged_understat_matches(tmp_path, "nope") == set()
    _write_bootstrap(tmp_path / "raw", "2024-08-10T12-00-00Z")
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    no_understat = build_from_staged(tmp_path, code_sha="a", push=False)
    assert staged_understat_matches(tmp_path, no_understat.build_id) == set()

    DataStore(tmp_path).write(
        "understat_player_matches",
        pl.DataFrame(
            {
                "season": ["2024-25", "2024-25"],
                "match_id": [7, 7],
                "understat_player_id": [1, 2],
                "player_key": [100, None],
                "team_key": [3, 3],
                "xg": [0.1, 0.2],
                "xa": [0.0, 0.1],
                "minutes": [90, 45],
                "available_at": [datetime(2024, 8, 17, 18, tzinfo=UTC)] * 2,
                "source": ["understat", "understat"],
            }
        ).with_columns(pl.col("player_key").cast(pl.Int64())),
    )
    with_understat = build_from_staged(tmp_path, code_sha="b", push=False)
    assert staged_understat_matches(tmp_path, with_understat.build_id) == {
        ("2024-25", 7)
    }
    # Manifest present but the table sha file is not local: pull everything.
    manifest = load_build_manifest(tmp_path, with_understat.build_id)
    sha = manifest.tables["understat_player_matches"].sha
    table_dir = tmp_path / "curated" / "tables" / "understat_player_matches"
    (table_dir / f"sha={sha}.parquet").unlink()
    assert staged_understat_matches(tmp_path, with_understat.build_id) == set()


def test_incremental_pulls_unstaged_understat_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(tmp_path / "raw", "2024-08-10T12-00-00Z")
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    first = build_from_staged(tmp_path, code_sha="p1", push=False)
    cutoff = datetime(2024, 8, 10, 12, 0, tzinfo=UTC)
    write_curated_latest(tmp_path, _pointer(first.build_id, cutoff))
    match = "understat/season=2024-25/match_id=55"
    monkeypatch.setattr(
        curate_mod,
        "_list_live_raw",
        lambda *_a, **_k: [RemoteObject(path=f"{match}/match.json.gz", size=1)],
    )
    pulled: list[list[str]] = []
    monkeypatch.setattr(
        curate_mod, "pull_capture_dirs", lambda _r, _rem, dirs: pulled.append(dirs)
    )
    monkeypatch.setattr(curate_mod, "pull_build", lambda *a, **k: 0)
    monkeypatch.setattr(curate_mod, "pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(curate_mod, "push_curated_latest", lambda *a, **k: None)
    monkeypatch.setattr(curate_mod, "_side_ingest", lambda *a, **k: ())
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    result = run_curate(
        tmp_path, data_remote=remote, push_remote=remote, notify_parity=False
    )
    assert result.skipped_no_new is False
    assert result.new_capture_dirs == (match,)
    assert pulled == [[match]]


# --- football_data ingest -------------------------------------------------


def test_capture_day_reads_dated_and_legacy_paths(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    dated = e0_raw_path(raw, "2026-27", captured_at="2026-12-02")
    assert capture_day(dated) == date(2026, 12, 2)
    assert capture_day(e0_raw_path(raw, "2026-27")) is None


def test_ingest_football_data_until_bounds_dated_captures(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    for path in (
        e0_raw_path(raw, "2024-25"),
        e0_raw_path(raw, "2024-25", captured_at="2024-09-01"),
        e0_raw_path(raw, "2024-25", captured_at="2024-10-01"),
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(_FD_CSV, path)
    store = DataStore(tmp_path / "data")
    # Legacy (undated) + the 2024-09-01 day (it starts before the bound).
    until = datetime(2024, 9, 1, 8, 0, tzinfo=UTC)
    staged = ingest_football_data(
        store, raw, _FD_TEAMS, join_fixtures=False, until=until
    )
    assert staged == 2
    assert ingest_football_data(store, raw, _FD_TEAMS, join_fixtures=False) == 3


def test_side_ingest_stages_football_data_match_odds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression: no curate path called ``ingest_football_data`` before A0."""
    raw = tmp_path / "raw"
    dest = e0_raw_path(raw, "2024-25", captured_at="2024-09-01")
    dest.parent.mkdir(parents=True)
    shutil.copyfile(_FD_CSV, dest)
    monkeypatch.setattr(curate_mod, "load_team_names", lambda _p: _FD_TEAMS)
    store = DataStore(tmp_path)
    _side_ingest(store, raw)
    odds = store.read("match_odds")
    assert odds.height == 6
    assert set(odds["source"].unique()) == {"football_data"}
    # A full rebuild bounded before that capture day leaves it out.
    other = DataStore(tmp_path / "bounded")
    _side_ingest(other, raw, until=datetime(2024, 8, 31, tzinfo=UTC))
    assert other.read("match_odds").is_empty()


def _write_unmapped_capture(raw: Path) -> Path:
    """Copy the E0 fixture with Ipswich renamed to an unmapped club."""
    dest = e0_raw_path(raw, "2026-27", captured_at="2026-12-02")
    dest.parent.mkdir(parents=True)
    dest.write_text(
        _FD_CSV.read_text(encoding="utf-8").replace("Ipswich", "Coventry"),
        encoding="utf-8",
    )
    return dest


def test_ingest_football_data_skips_unmapped_file_when_collecting(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    good = e0_raw_path(raw, "2024-25", captured_at="2024-09-01")
    good.parent.mkdir(parents=True)
    shutil.copyfile(_FD_CSV, good)
    bad = _write_unmapped_capture(raw)
    store = DataStore(tmp_path / "data")
    with pytest.raises(UnknownTeamError) as excinfo:
        ingest_football_data(store, raw, _FD_TEAMS, join_fixtures=False)
    assert excinfo.value.team == "Coventry"
    assert isinstance(excinfo.value, KeyError)  # old callers still catch it
    skipped: list[tuple[Path, str]] = []
    other = DataStore(tmp_path / "other")
    staged = ingest_football_data(
        other, raw, _FD_TEAMS, join_fixtures=False, skipped=skipped
    )
    assert staged == 1
    assert skipped == [(bad, "Coventry")]
    assert set(other.read("match_odds")["season"].unique()) == {"2024-25"}


def test_ingest_football_data_skips_unmapped_fixtures_csv(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    dest = fixtures_raw_path(raw, "2026-27", "2026-12-02T09-00-00Z")
    dest.parent.mkdir(parents=True)
    dest.write_text(
        "Div,Date,Time,HomeTeam,AwayTeam,AvgH,AvgD,AvgA\n"
        "E0,05/12/2026,15:00,Arsenal,Hull,1.5,4.0,6.0\n",
        encoding="utf-8",
    )
    store = DataStore(tmp_path / "data")
    with pytest.raises(UnknownTeamError):
        ingest_football_data(store, raw, _FD_TEAMS, join_fixtures=False)
    skipped: list[tuple[Path, str]] = []
    assert (
        ingest_football_data(
            store, raw, _FD_TEAMS, join_fixtures=False, skipped=skipped
        )
        == 0
    )
    assert skipped == [(dest, "Hull")]


def test_side_ingest_degrades_odds_on_unmapped_team(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: an unmapped football-data team raised and crashed curate."""
    raw = tmp_path / "raw"
    good = e0_raw_path(raw, "2024-25", captured_at="2024-09-01")
    good.parent.mkdir(parents=True)
    shutil.copyfile(_FD_CSV, good)
    _write_unmapped_capture(raw)
    monkeypatch.setattr(curate_mod, "load_team_names", lambda _p: _FD_TEAMS)
    store = DataStore(tmp_path)
    with caplog.at_level("ERROR", logger="fplt.automation.curate"):
        degraded = _side_ingest(store, raw)
    assert degraded == (
        "football_data: unmapped team 'Coventry' in "
        "football_data/season=2026-27/captured_at=2026-12-02/E0.csv",
    )
    assert "match_odds degraded" in caplog.text
    # The good capture still staged.
    assert store.read("match_odds").height == 6


def test_check_side_ingest_alerts_once_per_new_set(tmp_path: Path) -> None:
    sent: list[str] = []

    def post(request: object) -> object:
        sent.append(request.data.decode("utf-8"))  # type: ignore[attr-defined]
        return object()

    lines = ["football_data: unmapped team 'Coventry' in x/E0.csv"]
    url = "https://ntfy.invalid/topic"
    assert check_side_ingest(tmp_path, lines, ntfy_url=url, post=post) is True
    assert len(sent) == 1
    assert "Coventry" in sent[0]
    assert "curate-side-ingest-degraded" in sent[0]
    state = json.loads((tmp_path / SIDE_INGEST_STATUS_RELATIVE).read_text())
    assert state == {"degraded": lines}
    # Same set again: no second alert.
    assert check_side_ingest(tmp_path, lines, ntfy_url=url, post=post) is False
    assert len(sent) == 1
    # A clean run clears the state without alerting; a repeat re-alerts.
    assert check_side_ingest(tmp_path, [], ntfy_url=url, post=post) is False
    assert json.loads((tmp_path / SIDE_INGEST_STATUS_RELATIVE).read_text()) == {
        "degraded": []
    }
    assert check_side_ingest(tmp_path, lines, ntfy_url=url, post=post) is True
    assert len(sent) == 2


def test_check_side_ingest_pushes_state_to_data_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pushed: list[tuple[str, str]] = []
    monkeypatch.setattr(
        curate_mod,
        "push_replace",
        lambda remote, path, key: pushed.append((remote.kind, key)),
    )
    data = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    lab = Remote(target=str(tmp_path / "lab"), kind="lab", env={})
    check_side_ingest(tmp_path / "a", ["x"], ntfy_url=None, remote=lab)
    assert pushed == []
    assert check_side_ingest(tmp_path / "b", ["x"], ntfy_url=None, remote=data) is False
    assert pushed == [("data", SIDE_INGEST_STATUS_RELATIVE)]


# --- staging version restage ----------------------------------------------


def test_prior_staging_version_missing_manifest(tmp_path: Path) -> None:
    assert prior_staging_version(tmp_path, "absent") is None


def test_incremental_restages_when_staging_version_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(tmp_path / "raw", "2024-08-10T12-00-00Z")
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    old = build_from_staged(
        tmp_path, code_sha="p1", staging_version=STAGING_VERSION - 1, push=False
    )
    write_curated_latest(
        tmp_path, _pointer(old.build_id, datetime(2024, 8, 10, 12, tzinfo=UTC))
    )
    bucket = tmp_path / "bucket"
    shutil.copytree(tmp_path / "raw", bucket / "raw")
    _write_bootstrap(bucket / "raw", "2024-08-11T12-00-00Z", cost=101)

    def fake_pull(_remote: Remote, prefix: str, dest: Path) -> list[Path]:
        if prefix == "raw":
            shutil.rmtree(dest)
            shutil.copytree(bucket / "raw", dest)
        return []

    listed: list[bool] = []

    def fake_list(_remote: Remote) -> list[RemoteObject]:
        listed.append(True)
        return []

    monkeypatch.setattr(curate_mod, "pull", fake_pull)
    monkeypatch.setattr(curate_mod, "pull_build", lambda *a, **k: 0)
    monkeypatch.setattr(curate_mod, "pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(curate_mod, "push_curated_latest", lambda *a, **k: None)
    monkeypatch.setattr(curate_mod, "_side_ingest", lambda *a, **k: ())
    monkeypatch.setattr(curate_mod, "_list_live_raw", fake_list)
    pushed: list[str] = []
    monkeypatch.setattr(
        "fplt.store.builds._push_if_configured", lambda _d, bid: pushed.append(bid)
    )
    remote = Remote(target=str(bucket), kind="data", env={})
    result = run_curate(
        tmp_path, data_remote=remote, push_remote=remote, notify_parity=False
    )
    assert listed == []  # no incremental listing: straight to a restage
    assert result.full is True
    assert result.parity_ok is None
    assert result.manifest is not None
    assert result.manifest.staging_version == STAGING_VERSION
    assert pushed == [result.manifest.build_id]
    # The restage is not bounded by the old pointer's cutoff.
    assert result.pointer is not None
    assert result.pointer.raw_cutoff == datetime(2024, 8, 11, 12, tzinfo=UTC)
    assert result.manifest.tables["players"].rows == 2


def test_full_skips_parity_when_staging_version_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_bootstrap(tmp_path / "raw", "2024-08-10T12-00-00Z")
    ingest_raw(DataStore(tmp_path), tmp_path / "raw")
    old = build_from_staged(
        tmp_path, code_sha="p1", staging_version=STAGING_VERSION - 1, push=False
    )
    write_curated_latest(
        tmp_path, _pointer(old.build_id, datetime(2024, 8, 10, 12, tzinfo=UTC))
    )
    monkeypatch.setattr(curate_mod, "fetch_raw", lambda *a, **k: [])
    monkeypatch.setattr(curate_mod, "pull_quarantine", lambda *a, **k: False)
    monkeypatch.setattr(curate_mod, "push_curated_latest", lambda *a, **k: None)
    monkeypatch.setattr(curate_mod, "_side_ingest", lambda *a, **k: ())
    notified: list[str] = []
    monkeypatch.setattr(curate_mod, "notify", lambda *a, **k: notified.append("x"))
    result = run_curate(
        tmp_path, full=True, data_remote=None, notify_parity=True, code_sha="p2"
    )
    assert result.parity_ok is None  # would differ on every sha otherwise
    assert notified == []
    assert result.pointer_updated is True
    assert result.manifest is not None
    assert result.manifest.build_id != old.build_id
