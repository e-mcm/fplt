"""FPL API bootstrap crowd counts stage into ``player_transfers`` (bug: meaning).

vaastav publishes a GW's transfers only after it is played, stamped at that
GW's deadline. A backtest at deadline N therefore read GW N's crowd row, which
a live run at deadline N never had (it fell back to the last GW vaastav had
published). Bootstrap snapshots carry the live counts into the next GW, so
staging them gives live and backtest the same row at the same deadline.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.data.pit import PITData
from fplt.data.staging import BootstrapTransfersError, stage_bootstrap
from fplt.data.store import DataStore, prefer_sources
from fplt.features.crowd import attach_crowd, crowd_shares
from fplt.types import GWKey

_SEASON = "2026-27"
_DEADLINE_10 = datetime(2026, 11, 8, 11, 0, tzinfo=UTC)
_DEADLINE_12 = datetime(2026, 11, 29, 11, 0, tzinfo=UTC)


def _bootstrap(
    elements: list[tuple[int, int, int, str]], *, next_gw: int | None = 12
) -> dict[str, Any]:
    """``elements`` are ``(code, transfers_in_event, transfers_out_event, pct)``."""
    events = [
        {
            "id": gw,
            "deadline_time": deadline.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "finished": False,
            "data_checked": False,
            "is_next": gw == next_gw,
        }
        for gw, deadline in ((10, _DEADLINE_10), (12, _DEADLINE_12))
    ]
    return {
        "total_players": 1000,
        "teams": [{"id": 1, "code": 3, "name": "Arsenal", "short_name": "ARS"}],
        "events": events,
        "elements": [
            {
                "id": code,
                "code": code,
                "team": 1,
                "element_type": 3,
                "transfers_in_event": moved_in,
                "transfers_out_event": moved_out,
                "selected_by_percent": pct,
            }
            for code, moved_in, moved_out, pct in elements
        ],
    }


_FIXTURE = {
    "id": 1,
    "event": 12,
    "team_h": 1,
    "team_a": 1,
    "kickoff_time": "2026-11-29T12:30:00Z",
}


def _stage(bootstrap: dict[str, Any], captured_at: datetime) -> dict[str, pl.DataFrame]:
    return stage_bootstrap(bootstrap, [_FIXTURE], captured_at, _SEASON)


def _vaastav(rows: list[tuple[int, int, int, int, datetime]]) -> pl.DataFrame:
    """``(player_key, gw, transfers_balance, selected, available_at)`` rows."""
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "gw": [r[1] for r in rows],
            "player_key": [r[0] for r in rows],
            "transfers_in": [max(r[2], 0) for r in rows],
            "transfers_out": [max(-r[2], 0) for r in rows],
            "transfers_balance": [r[2] for r in rows],
            "selected": [r[3] for r in rows],
            "available_at": [r[4] for r in rows],
            "source": ["vaastav"] * len(rows),
        },
        schema_overrides={"available_at": pl.Datetime("us", "UTC")},
    )


def test_bootstrap_stages_next_gw_counts_at_capture() -> None:
    captured = _DEADLINE_12 - timedelta(hours=1)
    rows = _stage(_bootstrap([(100, 50, 20, "25.4"), (200, 0, 7, "0.05")]), captured)[
        "player_transfers"
    ].sort("player_key")
    assert rows["gw"].to_list() == [12, 12]
    assert rows["transfers_in"].to_list() == [50, 0]
    assert rows["transfers_out"].to_list() == [20, 7]
    assert rows["transfers_balance"].to_list() == [30, -7]
    # round(pct / 100 * total_players): 25.4% and 0.05% of 1000 managers.
    assert rows["selected"].to_list() == [254, 0]
    assert rows["available_at"].to_list() == [captured, captured]
    assert rows["source"].to_list() == ["fpl_api", "fpl_api"]


def test_no_next_event_stages_no_transfers() -> None:
    frames = _stage(_bootstrap([(100, 1, 0, "1.0")], next_gw=None), _DEADLINE_12)
    assert frames["player_transfers"].is_empty()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda b: b.pop("total_players"), "no total_players"),
        (lambda b: b.update(total_players=0), "total_players=0"),
        (lambda b: b["elements"][0].pop("selected_by_percent"), "code=100"),
        (lambda b: b["elements"][0].update(transfers_in_event=None), "code=100"),
    ],
)
def test_missing_transfer_fields_fail_loudly(change: Any, message: str) -> None:
    bootstrap = _bootstrap([(100, 1, 0, "1.0")])
    change(bootstrap)
    with pytest.raises(BootstrapTransfersError, match=message) as info:
        _stage(bootstrap, _DEADLINE_12)
    assert f"{_SEASON} captured_at=" in str(info.value)
    assert "gw=12" in str(info.value)


def _live_store(root: Path) -> DataStore:
    """Live season: vaastav stopped at GW10; snapshots run up to GW12's deadline."""
    store = DataStore(root)
    store.write("player_transfers", _vaastav([(100, 10, 5, 100, _DEADLINE_10)]))
    for hours, moved_in in ((6, 40), (1, 90)):
        frames = _stage(
            _bootstrap([(100, moved_in, 10, "30.0"), (200, 0, 0, "20.0")]),
            _DEADLINE_12 - timedelta(hours=hours),
        )
        store.write("gameweeks", frames["gameweeks"])
        store.write("player_transfers", frames["player_transfers"])
    return store


def test_live_deadline_reads_its_own_gw_from_snapshots(tmp_path: Path) -> None:
    """Regression: at deadline N live had no GW N crowd row, only vaastav's GW10."""
    view = PITData(_live_store(tmp_path)).view(GWKey(_SEASON, 12))
    keys = pl.DataFrame({"season": [_SEASON], "gw": [12], "player_key": [100]})
    row = attach_crowd(keys, crowd_shares(view))
    # Latest capture before the deadline: 300 + 200 selected of 1000 managers
    # over 15 slots -> 500/15 managers; balance 90 - 10 = 80.
    managers = 500 / 15
    assert row["crowd_ownership"].item() == pytest.approx(300 / managers)
    assert row["crowd_net_transfers"].item() == pytest.approx(80 / managers)


def test_late_vaastav_row_never_replaces_the_snapshot_row(tmp_path: Path) -> None:
    store = _live_store(tmp_path)
    view = PITData(store).view(GWKey(_SEASON, 12))
    before = crowd_shares(view)
    # vaastav catches up weeks later, stamped at its GW12 deadline proxy.
    store.write(
        "player_transfers",
        _vaastav([(100, 12, -999, 1, _DEADLINE_12 - timedelta(minutes=30))]),
    )
    stored = store.read("player_transfers")
    by_source = stored.group_by("gw", "player_key").agg(pl.col("source").unique())
    sources = {(r[0], r[1]): r[2] for r in by_source.iter_rows()}
    assert sources[(12, 100)] == ["fpl_api"]  # snapshot rows win the entity
    assert sources[(10, 100)] == ["vaastav"]  # no snapshot: vaastav kept
    after = crowd_shares(PITData(store).view(GWKey(_SEASON, 12)))
    assert after.equals(before)


def test_unchanged_snapshot_copies_collapse_to_the_earliest(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    bootstrap = _bootstrap([(100, 5, 1, "2.0")])
    first = _DEADLINE_12 - timedelta(hours=12)
    for hours in (12, 11, 10):
        frames = _stage(bootstrap, _DEADLINE_12 - timedelta(hours=hours))
        store.write("player_transfers", frames["player_transfers"])
    assert store.read("player_transfers")["available_at"].to_list() == [first]


@settings(max_examples=25, deadline=None)
@given(order=st.permutations([0, 1, 2]))
def test_source_precedence_ignores_write_order(order: list[int]) -> None:
    snapshot = _stage(
        _bootstrap([(100, 9, 1, "3.0")]), _DEADLINE_12 - timedelta(hours=2)
    )["player_transfers"]
    batches = [
        snapshot,
        _vaastav([(100, 12, 7, 5, _DEADLINE_12 - timedelta(minutes=30))]),
        _vaastav([(100, 10, 3, 5, _DEADLINE_10)]),
    ]
    stacked = pl.concat([batches[i] for i in order])
    kept = prefer_sources(
        stacked, ["season", "gw", "player_key"], ("fpl_api", "vaastav"), table="t"
    ).sort("gw")
    assert kept.select("gw", "source").rows() == [(10, "vaastav"), (12, "fpl_api")]


def test_unknown_source_has_no_precedence() -> None:
    frame = _vaastav([(100, 10, 3, 5, _DEADLINE_10)]).with_columns(
        pl.lit("scrape").alias("source")
    )
    with pytest.raises(ValueError, match=r"player_transfers: source\(s\) \['scrape'\]"):
        prefer_sources(frame, ["gw"], ("fpl_api", "vaastav"), table="player_transfers")
