"""apply_predicted_xi keys kickoffs and lineups on the view's season.

FPL ``fixture_id`` restarts every season, and a PIT view holds several
seasons. Kickoffs and lineups joined on ``fixture_id`` alone fan out to
earlier seasons' fixtures with the same id (bug kind: grain).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from fplt.data.predicted_lineups import ROLE_OUT, ROLE_START
from fplt.models.components.minutes.predicted_xi import apply_predicted_xi
from fplt.types import GWKey

_PRIOR = "2023-24"
_SEASON = "2024-25"
_CUTOFF = datetime(2024, 9, 1, 10, tzinfo=UTC)
_FIXTURE = 5
_PLAYER = 10
_TEAM = 1


@dataclass
class _View:
    """Minimal PIT view: ``latest`` over in-memory tables."""

    fixtures: pl.DataFrame
    lineups: pl.DataFrame
    cutoff: datetime = _CUTOFF
    as_of: GWKey = field(default_factory=lambda: GWKey(_SEASON, 3))

    def latest(self, name: str, by: list[str]) -> pl.LazyFrame:
        frame = {"fixtures": self.fixtures, "predicted_lineups": self.lineups}[name]
        return frame.lazy().sort("available_at").unique(subset=by, keep="last")


def _fixtures(current_kickoff: datetime) -> pl.DataFrame:
    """Fixture 5 in both seasons: last season's long past, this season's given."""
    return pl.DataFrame(
        {
            "season": [_PRIOR, _SEASON],
            "fixture_id": [_FIXTURE, _FIXTURE],
            "kickoff_time": [datetime(2023, 9, 1, 14, tzinfo=UTC), current_kickoff],
            "available_at": [
                datetime(2023, 7, 1, tzinfo=UTC),
                datetime(2024, 7, 1, tzinfo=UTC),
            ],
        }
    )


def _lineups(rows: list[tuple[str, int, str]]) -> pl.DataFrame:
    """Lineup rows ``(season, player_key, role)`` for fixture 5, team 1."""
    return pl.DataFrame(
        {
            "season": [season for season, _, _ in rows],
            "team_key": [_TEAM] * len(rows),
            "fixture_id": [_FIXTURE] * len(rows),
            "player_key": [player for _, player, _ in rows],
            "role": [role for _, _, role in rows],
            "confidence": [None] * len(rows),
            "available_at": [_CUTOFF - timedelta(hours=1)] * len(rows),
        },
        schema_overrides={"confidence": pl.Float64},
    )


def _apply(view: _View) -> tuple[float, float]:
    context = pl.DataFrame(
        {"player_key": [_PLAYER], "fixture_id": [_FIXTURE], "team_key": [_TEAM]}
    )
    start, sub = apply_predicted_xi(
        view,  # type: ignore[arg-type]
        context,
        np.array([0.9]),
        np.array([0.05]),
        window_hours=24.0,
        strength=0.5,
    )
    assert start.shape == (1,)
    return float(start[0]), float(sub[0])


def test_past_season_kickoff_does_not_open_the_window() -> None:
    # This season's fixture 5 is 120 h away, outside the 24 h window. Last
    # season's fixture 5 kicked off a year ago (negative hours_to_ko).
    view = _View(
        fixtures=_fixtures(_CUTOFF + timedelta(days=5)),
        lineups=_lineups([(_SEASON, _PLAYER, ROLE_OUT)]),
    )
    assert _apply(view) == (0.9, 0.05)


def test_in_window_mix_applies_once_with_current_season_lineup() -> None:
    # In window. Last season's lineup for the same (player, fixture, team)
    # said start; only this season's "out" may count, and only once.
    view = _View(
        fixtures=_fixtures(_CUTOFF + timedelta(hours=12)),
        lineups=_lineups([(_PRIOR, _PLAYER, ROLE_START), (_SEASON, _PLAYER, ROLE_OUT)]),
    )
    start, sub = _apply(view)
    assert start == pytest.approx(0.5 * 0.9 + 0.5 * 0.02)
    assert sub == pytest.approx(0.5 * 0.05 + 0.5 * 0.02)


def test_prior_season_full_xi_does_not_demote_unlisted_player() -> None:
    # Last season had a full predicted XI for (fixture 5, team 1) without
    # player 10. This season lists one other player only: no full XI, so
    # player 10 (unlisted) keeps the empirical rate.
    prior_xi = [(_PRIOR, 100 + slot, ROLE_START) for slot in range(11)]
    view = _View(
        fixtures=_fixtures(_CUTOFF + timedelta(hours=12)),
        lineups=_lineups([*prior_xi, (_SEASON, 99, ROLE_START)]),
    )
    assert _apply(view) == (0.9, 0.05)


def test_prior_season_lineups_only_leave_rates_alone() -> None:
    view = _View(
        fixtures=_fixtures(_CUTOFF + timedelta(hours=12)),
        lineups=_lineups([(_PRIOR, _PLAYER, ROLE_OUT)]),
    )
    assert _apply(view) == (0.9, 0.05)


def test_no_current_season_kickoff_leaves_rates_alone() -> None:
    fixtures = _fixtures(_CUTOFF + timedelta(hours=12)).filter(
        pl.col("season") == _PRIOR
    )
    view = _View(fixtures=fixtures, lineups=_lineups([(_SEASON, _PLAYER, ROLE_OUT)]))
    assert _apply(view) == (0.9, 0.05)
