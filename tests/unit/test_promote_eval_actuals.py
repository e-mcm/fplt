"""Equivalence actuals: one row per appearance, newest stats snapshot wins.

``gameweeks`` and ``player_fixture_stats`` both hold one row per snapshot.
Joining them unduplicated fans every appearance out, and an unsorted
``unique`` then keeps an arbitrary ``total_points`` (bug kind: grain).
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.backtest.eval_spec import EvalSpec, PromoteEvalPlan
from fplt.backtest.promote_eval import _actuals_for_equivalence
from fplt.data.store import DataStore
from tests.builders import uncollapsed_writes
from tests.unit.test_promote_eval import _base_payload

_SEASON = "2024-25"
_FIRST = datetime(2024, 8, 20, tzinfo=UTC)
_SECOND = datetime(2024, 9, 20, tzinfo=UTC)


def _plan() -> PromoteEvalPlan:
    return PromoteEvalPlan(
        eval_name="demo",
        kind="config",
        lever="hyperparam",
        control="c",
        treatment="t",
        seasons=[_SEASON],
        from_gw=1,
        to_gw=1,
        seasons_back=1,
        modes=["walk_forward"],
        suites=EvalSpec.model_validate(_base_payload()).suites,
        commands=[],
        diff=[],
        notes="",
        window_note="",
        warnings=[],
        dry_run=True,
    )


def _write(root: Path, *, points: list[int], stamps: list[datetime]) -> None:
    """Two data_checked GW1 snapshots; one stats row per (points, stamp)."""
    store = DataStore(root)
    with uncollapsed_writes():
        store.write(
            "gameweeks",
            pl.DataFrame(
                {
                    "season": [_SEASON, _SEASON],
                    "gw": [1, 1],
                    "deadline_time": [datetime(2024, 8, 16, 17, tzinfo=UTC)] * 2,
                    "finished": [True, True],
                    "data_checked": [True, True],
                    "available_at": [_FIRST, _SECOND],
                    "source": ["fpl_api", "fpl_api"],
                }
            ),
        )
        store.write(
            "player_fixture_stats",
            pl.DataFrame(
                {
                    "season": [_SEASON] * len(points),
                    "gw": [1] * len(points),
                    "player_key": [100] * len(points),
                    "fixture_id": [1] * len(points),
                    "minutes": [90] * len(points),
                    "total_points": points,
                    "available_at": stamps,
                    "source": ["fpl_api"] * len(points),
                }
            ),
        )


def _rows(root: Path) -> list[dict[str, object]]:
    actuals = _actuals_for_equivalence(root, _plan())
    assert actuals is not None
    return actuals.select(
        "target_season", "target_gw", "player_key", "fixture_id", "actual_pts"
    ).to_dicts()


def _expected(points: int) -> list[dict[str, object]]:
    return [
        {
            "target_season": _SEASON,
            "target_gw": 1,
            "player_key": 100,
            "fixture_id": 1,
            "actual_pts": points,
        }
    ]


def test_newest_stats_snapshot_wins(tmp_path: Path) -> None:
    _write(tmp_path, points=[2, 9], stamps=[_FIRST, _SECOND])
    assert _rows(tmp_path) == _expected(9)
