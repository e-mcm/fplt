"""A partly scored double gameweek is refused, not summed (``grain``).

``_actual_rows`` dropped ledger rows with null ``actual_pts`` and summed the
rest per player-gameweek. A double gameweek with realised points for one of
its two fixtures therefore gave that fixture's points as the gameweek total.
"""

from __future__ import annotations

import polars as pl
import pytest

from fplt.optimise import attainable
from fplt.optimise.actuals_guard import (
    PartialGameweekActualsError,
    require_whole_gameweek_actuals,
)
from fplt.optimise.decisions import actual_rows_from_ledger

_SEASON = "2025-26"
_MODEL = "m"


def _ledger(rows: list[tuple[int, int, int, int, int | None]]) -> pl.DataFrame:
    """Ledger rows ``(as_of_gw, target_gw, player_key, fixture_id, actual_pts)``."""
    return pl.DataFrame(
        {
            "model_id": [_MODEL] * len(rows),
            "target_season": [_SEASON] * len(rows),
            "as_of_gw": [r[0] for r in rows],
            "target_gw": [r[1] for r in rows],
            "horizon": [r[1] - r[0] + 1 for r in rows],
            "player_key": [r[2] for r in rows],
            "fixture_id": [r[3] for r in rows],
            "actual_pts": [r[4] for r in rows],
            "actual_minutes": [None if r[4] is None else 90 for r in rows],
        },
        schema_overrides={"actual_pts": pl.Int64, "actual_minutes": pl.Int64},
    )


def _check(ledger: pl.DataFrame) -> None:
    require_whole_gameweek_actuals(ledger, model_id=_MODEL, season=_SEASON)


@pytest.mark.parametrize(
    "collapse",
    [actual_rows_from_ledger, attainable._actual_rows_for_oracle],
    ids=["decisions", "oracle"],
)
def test_one_scored_fixture_of_a_double_is_not_the_gameweek_total(collapse) -> None:
    """Regression: 6 points from fixture 5 used to be returned as GW2's total."""
    ledger = _ledger([(2, 2, 1, 5, 6), (2, 2, 1, 8, None), (2, 2, 2, 5, 1)])
    with pytest.raises(PartialGameweekActualsError) as exc:
        collapse(ledger, _MODEL, _SEASON)
    message = str(exc.value)
    assert "season 2025-26 GW2: 1 player-gameweeks" in message
    assert "1 (no points for fixture 8)" in message
    assert (exc.value.gameweek, exc.value.player_keys, exc.value.total) == (2, [1], 1)


@pytest.mark.parametrize(
    "collapse",
    [actual_rows_from_ledger, attainable._actual_rows_for_oracle],
    ids=["decisions", "oracle"],
)
def test_a_fully_scored_double_is_summed(collapse) -> None:
    ledger = _ledger([(2, 2, 1, 5, 6), (2, 2, 1, 8, 2), (1, 2, 1, 5, 6)])
    out = collapse(ledger, _MODEL, _SEASON)
    assert out.select("gw", "player_key", "actual_pts", "actual_minutes").rows() == [
        (2, 1, 8, 180)
    ]


def test_a_wholly_unscored_gameweek_passes() -> None:
    """No realised row at all is the scorer's "not played", not a partial."""
    _check(_ledger([(2, 2, 1, 5, None), (2, 2, 1, 8, None), (2, 2, 2, 5, 3)]))


def test_a_fixture_only_an_earlier_deadline_placed_in_the_gameweek_passes() -> None:
    """GW1 forecast fixture 8 for GW2; by the GW2 deadline it had moved."""
    ledger = _ledger([(1, 2, 1, 5, 6), (1, 2, 1, 8, None), (2, 2, 1, 5, 6)])
    _check(ledger)
    assert actual_rows_from_ledger(ledger, _MODEL, _SEASON)["actual_pts"].to_list() == [
        6
    ]


def test_first_gameweek_is_named_and_the_season_is_counted() -> None:
    keys = [10, 11, 12, 13, 14, 15, 16]
    rows = [(3, 3, k, f, pts) for k in keys for f, pts in ((1, 2), (2, None))]
    rows += [(4, 4, 10, 7, None), (4, 4, 10, 8, None), (4, 4, 10, 9, 1)]
    with pytest.raises(PartialGameweekActualsError) as exc:
        _check(_ledger(rows))
    message = str(exc.value)
    assert "GW3: 7 player-gameweeks" in message
    assert "14 (no points for fixture 2) and 2 more" in message
    assert "15 (no points" not in message
    assert "Over the season 8 player-gameweeks" in message
    assert exc.value.total == 8


def test_ledger_without_fixture_ids_is_not_checked() -> None:
    ledger = _ledger([(2, 2, 1, 5, 6), (2, 2, 1, 8, None)]).drop("fixture_id")
    assert actual_rows_from_ledger(ledger, _MODEL, _SEASON)["actual_pts"].to_list() == [
        6
    ]
