"""PIT-safe signal covariates and the screen driver (#486)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.loop.signal_inputs import build_pit_covariates, screen_pit_signals
from fplt.schemas.signal_inputs import SignalCovariatesSchema
from fplt.schemas.signal_screen import SignalScreenSchema

_SEASON = "2024-25"
_START = datetime(2024, 7, 1, tzinfo=UTC)
_T0 = datetime(2024, 8, 17, 14, tzinfo=UTC)
_PLAYERS = [100, 101, 102, 200, 201, 202]


def _kick(gw: int) -> datetime:
    # GW3 is a short turnaround (3 days after GW2); others are weekly.
    offsets = {1: 0, 2: 7, 3: 10, 4: 17, 5: 24, 6: 31}
    return _T0 + timedelta(days=offsets[gw])


def _mins(gw: int, player: int) -> int:
    return (30 * gw + player) % 91


def _store(root: Path, *, gws: int = 5) -> DataStore:
    store = DataStore(root)
    gw_list = list(range(1, gws + 1))
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [_SEASON] * gws,
                "gw": gw_list,
                "deadline_time": [_kick(g) - timedelta(days=1) for g in gw_list],
                "finished": [True] * gws,
                "data_checked": [True] * gws,
                "available_at": [_START] * gws,
                "source": ["fpl_api"] * gws,
            }
        ),
    )
    store.write(
        "players",
        pl.DataFrame(
            {
                "season": [_SEASON] * 6,
                "player_key": _PLAYERS,
                "element_id": list(range(6)),
                "team_key": [3, 3, 3, 7, 7, 7],
                "position": ["MID", "FWD", "DEF"] * 2,
                "web_name": list("abcdef"),
                "available_at": [_START] * 6,
                "source": ["fpl_api"] * 6,
            }
        ),
    )
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                "season": [_SEASON] * gws,
                "fixture_id": gw_list,
                "gw": gw_list,
                "team_h_key": [3] * gws,
                "team_a_key": [7] * gws,
                "kickoff_time": [_kick(g) for g in gw_list],
                "team_h_score": [None] * gws,
                "team_a_score": [None] * gws,
                "finished": [False] * gws,
                "available_at": [_START] * gws,
                "source": ["fpl_api"] * gws,
            }
        ),
    )
    rows = [(g, p) for g in gw_list for p in _PLAYERS]
    store.write(
        "player_fixture_stats",
        pl.DataFrame(
            {
                "season": [_SEASON] * len(rows),
                "gw": [g for g, _ in rows],
                "player_key": [p for _, p in rows],
                "fixture_id": [g for g, _ in rows],
                "minutes": [_mins(g, p) for g, p in rows],
                "total_points": [2] * len(rows),
                "available_at": [_kick(g) + timedelta(hours=3) for g, _ in rows],
                "source": ["fpl_api"] * len(rows),
            }
        ),
    )
    return store


def _panel(gws: list[int], seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = [(g, p) for g in gws for p in _PLAYERS]
    n = len(rows)
    return pl.DataFrame(
        {
            "season": [_SEASON] * n,
            "gw": [g for g, _ in rows],
            "player_key": [p for _, p in rows],
            "fixture_id": [g for g, _ in rows],
            "position": [["MID", "FWD", "DEF"][i % 3] for i in range(n)],
            "mu_hat": rng.normal(size=n),
            "residual": rng.normal(size=n),
        }
    )


def test_covariate_values(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    out = build_pit_covariates(_panel([1, 3, 4]), data)
    SignalCovariatesSchema.validate(out)
    by = {(r["gw"], r["player_key"]): r for r in out.iter_rows(named=True)}
    # GW1: no history at all.
    assert by[(1, 100)]["rest_days"] is None
    assert by[(1, 100)]["minutes_last_3"] is None
    # GW3: previous kickoff is GW2, 3 days earlier; minutes from GW1+GW2.
    assert by[(3, 100)]["rest_days"] == 3.0
    assert by[(3, 100)]["minutes_last_3"] == float(_mins(1, 100) + _mins(2, 100))
    assert by[(4, 200)]["rest_days"] == 7.0


def test_minutes_last_3_caps_at_three_fixtures(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    out = build_pit_covariates(_panel([5]), data)
    row = out.filter(pl.col("player_key") == 101).row(0, named=True)
    assert row["minutes_last_3"] == float(sum(_mins(g, 101) for g in (2, 3, 4)))


def test_row_order_matches_panel(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    panel = _panel([4, 2, 3]).sample(fraction=1.0, shuffle=True, seed=3)
    out = build_pit_covariates(panel, data)
    keys = ["season", "gw", "player_key", "fixture_id"]
    assert out.select(keys).equals(panel.select(keys))


def test_leakage_future_rows_do_not_change_covariates(tmp_path: Path) -> None:
    """Rows published after a row's deadline never affect its covariates."""
    clean = _store(tmp_path / "a")
    leaky = _store(tmp_path / "b")
    # Late-stamped stats for GW2 (published after GW3's deadline) and a
    # late-published reschedule of GW3's fixture that would shift rest_days.
    late = _kick(3) + timedelta(days=30)
    stats = leaky.read("player_fixture_stats").filter(pl.col("gw") == 2)
    leaky.write(
        "player_fixture_stats",
        stats.with_columns(
            pl.lit(999).alias("minutes"),
            pl.lit(late).alias("available_at"),
        ),
    )
    fixture = leaky.read("fixtures").filter(pl.col("fixture_id") == 3)
    leaky.write(
        "fixtures",
        fixture.with_columns(
            pl.lit(_kick(2) + timedelta(hours=1)).alias("kickoff_time"),
            pl.lit(late).alias("available_at"),
        ),
    )
    panel = _panel([3])
    a = build_pit_covariates(panel, PITData(clean))
    b = build_pit_covariates(panel, PITData(leaky))
    assert a.equals(b)


def test_deterministic(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    panel = _panel([2, 3, 4, 5])
    assert build_pit_covariates(panel, data).equals(build_pit_covariates(panel, data))
    s1 = screen_pit_signals(panel, data)
    s2 = screen_pit_signals(panel, data)
    assert s1.equals(s2)


def test_empty_panel_returns_empty_valid_frame(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    out = build_pit_covariates(_panel([1]).head(0), data)
    assert out.height == 0
    assert out.columns[-2:] == ["rest_days", "minutes_last_3"]


def test_missing_key_column_raises(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    with pytest.raises(ValueError, match="missing columns"):
        build_pit_covariates(_panel([2]).drop("fixture_id"), data)


def test_thin_history_screen_is_valid_with_null_stats(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path))
    out = screen_pit_signals(_panel([1]), data)
    SignalScreenSchema.validate(out)
    assert sorted(out["covariate"].to_list()) == ["minutes_last_3", "rest_days"]
    assert out["effect_size"].null_count() == 2
    assert set(out["source"].to_list()) == {"derived"}


def test_screen_with_history_has_rows(tmp_path: Path) -> None:
    data = PITData(_store(tmp_path, gws=5))
    out = screen_pit_signals(_panel([2, 3, 4, 5]), data, component="points")
    SignalScreenSchema.validate(out)
    assert out.height == 2
    assert set(out["component"].to_list()) == {"points"}
