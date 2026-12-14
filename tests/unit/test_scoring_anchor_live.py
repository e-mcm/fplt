"""Scoring anchor fetch + CLI on a recorded real fixture (no network).

``scoring_anchor_top3_gw3_4.json.gz`` holds the public picks, transfers and
history of the top three entries of the 2026-27 overall league for GW3-4
(Free Hit, Wildcard and Triple Captain weeks, two of them with a player sold
twice in the transfer log), plus the staged ``players`` /
``player_fixture_outcomes`` rows those squads need.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import polars as pl
import pytest

from fplt.automation.scoring_anchor import ScoringAnchorError
from fplt.automation.scoring_anchor_live import (
    fetch_entry_payloads,
    run_scoring_anchor,
    top_entries,
)
from fplt.cli import main
from fplt.data.fpl_client import FPLAPIError
from fplt.data.store import DataStore

_FIXTURE = (
    Path(__file__).parents[1]
    / "fixtures"
    / "fpl_api"
    / "scoring_anchor_top3_gw3_4.json.gz"
)
_SEASON = "2026-27"
_TS = datetime(2026, 9, 10, tzinfo=UTC)
_ENTRIES = [54837, 5454446, 6487823]


def _recorded() -> dict[str, Any]:
    return json.loads(gzip.decompress(_FIXTURE.read_bytes()))


class _Client:
    """Serve the recorded payloads through the ``FPLClient`` method names."""

    def __init__(self, data: dict[str, Any], *, page_size: int = 50) -> None:
        self.data = data
        self.page_size = page_size
        self.pages: list[int] = []

    def __enter__(self) -> _Client:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def classic_league_standings(
        self, league_id: int, *, page_standings: int = 1
    ) -> dict[str, Any]:
        assert league_id == 314
        self.pages.append(page_standings)
        rows = self.data["standings"]["standings"]["results"]
        start = (page_standings - 1) * self.page_size
        return {"standings": {"results": rows[start : start + self.page_size]}}

    def entry_picks(self, entry_id: int, event: int) -> dict[str, Any]:
        try:
            return self.data["entries"][str(entry_id)]["picks"][str(event)]
        except KeyError as exc:
            raise FPLAPIError(f"FPL API not found: {entry_id}/{event}") from exc

    def entry_transfers(self, entry_id: int) -> list[dict[str, Any]]:
        return self.data["entries"][str(entry_id)]["transfers"]

    def entry_history(self, entry_id: int) -> dict[str, Any]:
        return self.data["entries"][str(entry_id)]["history"]


def _store(root: Path, data: dict[str, Any], *, checked: bool = True) -> DataStore:
    store = DataStore(root)
    store.write(
        "gameweeks",
        pl.DataFrame(
            [
                {
                    "season": _SEASON,
                    "gw": gw,
                    "deadline_time": _TS,
                    "finished": done,
                    "data_checked": done,
                    "available_at": _TS,
                    "source": "fpl_api",
                }
                # GW5 is unchecked: it must not be fetched or reconciled.
                for gw, done in [*((gw, checked) for gw in data["gws"]), (5, False)]
            ]
        ),
    )
    store.write(
        "players",
        pl.DataFrame(data["players"]).with_columns(
            pl.lit(_SEASON).alias("season"),
            pl.lit(1).alias("team_key"),
            pl.format("p{}", pl.col("player_key")).alias("web_name"),
            pl.lit(_TS).alias("available_at"),
            pl.lit("fpl_api").alias("source"),
        ),
    )
    store.write(
        "player_fixture_outcomes",
        pl.DataFrame(data["outcomes"]).with_columns(
            pl.lit(_SEASON).alias("season"),
            pl.lit(_TS).alias("available_at"),
            pl.lit(1).alias("schema_version"),
            pl.lit("test").alias("source"),
        ),
    )
    return store


def test_recorded_real_teams_rescore_to_fpl_points(tmp_path: Path) -> None:
    data = _recorded()
    client = _Client(data)
    table = run_scoring_anchor(
        _store(tmp_path, data),
        client,  # type: ignore[arg-type]
        season=_SEASON,
        teams=3,
    )
    assert table.height == 6
    assert set(table["status"]) == {"match"}
    assert sorted(set(table["gw"])) == [3, 4]
    assert table["entry_id"].unique(maintain_order=True).to_list() == _ENTRIES
    assert set(table["chip"].drop_nulls()) == {"3xc", "freehit", "wildcard"}
    assert table["official_points"].to_list() == table["rescored_points"].to_list()
    assert client.pages == [1]


def test_a_changed_outcome_fails_the_anchor(tmp_path: Path) -> None:
    """One captain's points changed in staged outcomes must surface as a mismatch."""
    data = _recorded()
    picks = data["entries"][str(_ENTRIES[0])]["picks"]["3"]["picks"]
    captain = next(p["element"] for p in picks if p["is_captain"])
    key = next(p["player_key"] for p in data["players"] if p["element_id"] == captain)
    for row in data["outcomes"]:
        if row["gw"] == 3 and row["player_key"] == key:
            row["pts"] += 1
    with pytest.raises(ScoringAnchorError, match=r"gw=3 entry=54837 mismatch") as err:
        run_scoring_anchor(
            _store(tmp_path, data),
            _Client(data),  # type: ignore[arg-type]
            season=_SEASON,
            teams=1,
        )
    assert err.value.table.filter(pl.col("gw") == 3)["diff"].to_list() == [2]


def test_no_checked_gameweek_raises_without_fetching(tmp_path: Path) -> None:
    data = _recorded()
    client = _Client(data)
    with pytest.raises(ScoringAnchorError, match="no entry × gameweek"):
        run_scoring_anchor(
            _store(tmp_path, data, checked=False),
            client,  # type: ignore[arg-type]
            season=_SEASON,
            teams=3,
        )
    assert client.pages == []


def test_top_entries_pages_and_refuses_a_short_league() -> None:
    client = _Client(_recorded(), page_size=2)
    # 50 rows per page on the real API: rank 51 needs page 2.
    assert top_entries(client, league_id=314, teams=2) == _ENTRIES[:2]  # type: ignore[arg-type]
    assert client.pages == [1]
    with pytest.raises(FPLAPIError, match="returned 3 entries, fewer than the 51"):
        top_entries(_Client(_recorded()), league_id=314, teams=51)  # type: ignore[arg-type]
    with pytest.raises(FPLAPIError, match="at least one team"):
        top_entries(client, league_id=314, teams=0)  # type: ignore[arg-type]


def test_fetch_fails_on_a_missing_gameweek_instead_of_skipping() -> None:
    with pytest.raises(FPLAPIError, match="54837/9"):
        fetch_entry_payloads(_Client(_recorded()), [54837], [3, 9])  # type: ignore[arg-type]


def _patch_cli(monkeypatch: pytest.MonkeyPatch, data: dict[str, Any], root: Path):
    monkeypatch.setattr("fplt.data.fpl_client.FPLClient", lambda: _Client(data))
    monkeypatch.setattr(
        "fplt.cli_scoring_anchor.get_settings", lambda: SimpleNamespace(data_dir=root)
    )


def test_cli_reports_matches_and_exits_zero(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _recorded()
    _store(tmp_path, data)
    _patch_cli(monkeypatch, data, tmp_path)
    main(["scoring-anchor", "--teams", "3", "--season", _SEASON])
    assert capsys.readouterr().out == (
        "scoring anchor 2026-27: 6 of 6 team-gameweeks match FPL exactly "
        "(3 entries, 2 gameweeks)\n"
    )


def test_cli_exits_one_on_a_mismatch_and_prints_the_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _recorded()
    data["entries"]["5454446"]["history"]["current"][0]["points"] += 5
    _store(tmp_path, data)
    _patch_cli(monkeypatch, data, tmp_path)
    with pytest.raises(SystemExit) as err:
        main(
            ["scoring-anchor", "--teams", "3", "--season", _SEASON]
            + ["--data-dir", str(tmp_path)]
        )
    assert err.value.code == 1
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("season,gw,entry_id,chip,official_points")
    assert len(lines) == 2
    assert lines[1].startswith("2026-27,3,5454446,")
    assert lines[1].endswith(",-5,mismatch,")


def test_cli_exit_codes_for_nothing_to_check_and_fetch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data = _recorded()
    _store(tmp_path, data)
    _patch_cli(monkeypatch, data, tmp_path)
    # Default season is today's; the fixture store has no checked GW for it.
    monkeypatch.setattr(
        "fplt.data.overall_rank.season_label", lambda _moment: "2031-32"
    )
    with pytest.raises(SystemExit) as nothing:
        main(["scoring-anchor", "--teams", "3"])
    assert nothing.value.code == 1
    assert capsys.readouterr().out == ""
    with pytest.raises(SystemExit) as short:
        main(["scoring-anchor", "--teams", "9", "--season", _SEASON])
    assert short.value.code == 2
