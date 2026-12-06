"""Synthetic builders mimic FPL's id quirks so tests see them (bug kind: grain)."""

from pathlib import Path

import polars as pl

from fplt.data.store import DataStore
from tests.builders import build_promoted_league


def _fixture_ids(tmp_path: Path, **kwargs: bool) -> dict[str, set[int]]:
    store = build_promoted_league(DataStore(tmp_path), **kwargs)
    fixtures = store.read("fixtures")
    return {
        season: set(fixtures.filter(pl.col("season") == season)["fixture_id"])
        for season in ("2023-24", "2024-25")
    }


def test_promoted_league_restarts_fixture_ids_each_season(tmp_path: Path) -> None:
    """FPL fixture ids restart every season; the default builder does too."""
    ids = _fixture_ids(tmp_path)
    # 10 teams, double round robin: 90 fixtures per season, ids 1..90 in both.
    assert ids["2023-24"] == set(range(1, 91))
    assert ids["2024-25"] == set(range(1, 91))


def test_promoted_league_can_keep_counting_fixture_ids(tmp_path: Path) -> None:
    ids = _fixture_ids(tmp_path, fixture_ids_per_season=False)
    assert ids["2023-24"] == set(range(1, 91))
    assert ids["2024-25"] == set(range(91, 181))
