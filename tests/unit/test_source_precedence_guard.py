"""Kind guard: a table two sources stage must say which source wins (meaning).

vaastav backfills a season after the fact, stamping rows at deadlines it
published weeks later; FPL API snapshots are what a live run sees. When both
stage one entity with no precedence, a backtest can read the backfilled row a
live run never had (``player_transfers`` did, until it declared one). Every
table that both pipelines produce must be in ``SOURCE_PRECEDENCE`` or on the
shrink-only list below.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.data.staging import stage_bootstrap
from fplt.data.store import DataStore
from fplt.data.vaastav import import_season
from fplt.schemas.staged import SOURCE_PRECEDENCE, STAGED_SCHEMAS
from tests.unit.test_vaastav import _with_transfers, _write_season

_GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "staging_golden"

# Two-source tables with no precedence yet. THIS SET MUST ONLY SHRINK: their
# vaastav rows for the live season interleave with FPL snapshots by
# available_at; the §4.6 rule (FPL API preferred) is not built for them yet.
_NO_PRECEDENCE_YET = frozenset(
    {
        "fixtures",
        "gameweeks",
        "player_fixture_stats",
        "player_status",
        "players",
        "teams",
    }
)


class _RecordingStore(DataStore):
    """Record the staged tables a pipeline writes rows to."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.written: set[str] = set()

    def write(self, name: str, frame: pl.DataFrame) -> pl.DataFrame:
        if not frame.is_empty():
            self.written.add(name)
        return super().write(name, frame)


def _fpl_api_tables() -> set[str]:
    bootstrap = json.loads((_GOLDEN / "bootstrap_static.json").read_text())
    fixtures = json.loads((_GOLDEN / "fixtures.json").read_text())
    captured = datetime(2024, 8, 10, 12, tzinfo=UTC)
    frames = stage_bootstrap(bootstrap, fixtures, captured, "2024-25")
    # event/{gw}/live stages player_fixture_stats (fplt.data.raw.ingest_raw).
    return {name for name, frame in frames.items() if not frame.is_empty()} | {
        "player_fixture_stats"
    }


def _vaastav_tables(tmp_path: Path) -> set[str]:
    season = _write_season(tmp_path / "vaastav")
    _with_transfers(season)
    store = _RecordingStore(tmp_path / "store")
    import_season(store, season, "2021-22")
    return store.written


def test_two_source_tables_declare_precedence(tmp_path: Path) -> None:
    both = _fpl_api_tables() & _vaastav_tables(tmp_path)
    assert "player_transfers" in both  # the guard sees the table it was built for
    undeclared = both - set(SOURCE_PRECEDENCE)
    assert undeclared <= _NO_PRECEDENCE_YET, (
        f"{sorted(undeclared - _NO_PRECEDENCE_YET)} are staged by both fpl_api and "
        "vaastav: add each to SOURCE_PRECEDENCE (fplt.schemas.staged)"
    )
    # Shrink-only: drop an entry once its table declares a precedence.
    assert _NO_PRECEDENCE_YET <= undeclared


def test_precedence_names_staged_tables_and_both_sources() -> None:
    for table, sources in SOURCE_PRECEDENCE.items():
        assert table in STAGED_SCHEMAS
        assert sources[0] == "fpl_api"
        assert len(set(sources)) == len(sources) >= 2
