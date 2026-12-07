"""API-Football injuries never reach the fixture-scoped overlay (known bug).

Bug kind ``meaning``, found in step 30 (F4 coverage universe). Every
``/injuries`` entry names its upstream fixture (``api_fixture_id``, with the
kickoff date and team), but ``rows_from_injuries_payload`` writes
``fixture_id = None`` on every row. So ``fixture_injuries`` in
``fplt.models.components.minutes.common`` returns nothing on real data, and
``injuries`` reads every row as a player-level tag (``fixture_id`` null) with
the recovery curve, though each one is scoped to a fixture.

Owner decision 2026-12-07: fix it in staging with a ``STAGING_VERSION`` bump,
specs unchanged, in its own PR after step 30's PR 3; that PR removes this
xfail. Production specs do not read ``player_injuries``. The
F4 guard is the classification: ``player_injuries.fixture_id`` counts null as
missing (``tests/unit/test_null_is_value.py``), so a spec that declares the
column fails its coverage check instead of running on a dead column.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest

from fplt.data.api_football import load_id_maps, stage_player_injuries
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.components.minutes.common import fixture_injuries
from fplt.types import GWKey

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "api_football"
_CAPTURE = datetime(2024, 8, 15, 12, 0, tzinfo=UTC)
_DEADLINE = datetime(2024, 8, 16, 10, 0, tzinfo=UTC)
_KICKOFF = datetime(2024, 8, 17, 14, 0, tzinfo=UTC)
_FPL_FIXTURE = 7


def _stage_schedule(store: DataStore) -> None:
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "gw": [1],
                "deadline_time": [_DEADLINE],
                "finished": [False],
                "data_checked": [False],
                "available_at": [_CAPTURE],
                "source": ["fpl_api"],
            }
        ),
    )
    # Newcastle (API team 34 -> team_key 4) plays FPL fixture 7 at the kickoff
    # the recorded payload gives its API fixture 1208000; the opponent is
    # arbitrary.
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": ["2024-25"],
                "fixture_id": [_FPL_FIXTURE],
                "gw": [1],
                "team_h_key": [4],
                "team_a_key": [3],
                "kickoff_time": [_KICKOFF],
                "team_h_score": [None],
                "team_a_score": [None],
                "finished": [False],
                "available_at": [_CAPTURE],
                "source": ["fpl_api"],
            }
        ),
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="known bug (meaning): injury staging never maps api_fixture_id to "
    "the FPL fixture_id, so fixture_injuries is empty on real data",
)
def test_staged_injury_reaches_the_fixture_scoped_overlay(tmp_path: Path) -> None:
    store = DataStore(tmp_path)
    _stage_schedule(store)
    payload = json.loads((_FIXTURES / "injuries.json").read_text(encoding="utf-8"))
    players, teams = load_id_maps(_FIXTURES / "id_maps.yaml")
    stage_player_injuries(store, payload, "2024-25", _CAPTURE, players, teams)
    view = PITData(store).view(GWKey("2024-25", 1))

    staged = view.table("player_injuries").filter(pl.col("player_key") == 100)
    assert staged.select("api_fixture_id").collect().to_series().to_list() == [1208000]
    assert (100, _FPL_FIXTURE) in fixture_injuries(view)
