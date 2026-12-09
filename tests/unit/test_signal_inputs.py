"""PIT-safe signal covariates and the screen driver (#486)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.loop.signal_inputs import (
    COVARIATE_COLUMNS,
    build_pit_covariates,
    screen_pit_signals,
)
from fplt.schemas.signal_inputs import SignalCovariatesSchema
from fplt.schemas.signal_screen import SignalScreenSchema
from tests.reference_fit import copy_store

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


@pytest.fixture(scope="module")
def base_store(tmp_path_factory: pytest.TempPathFactory) -> DataStore:
    """The five-gameweek panel, built once. Writers copy it and change one table."""
    return _store(tmp_path_factory.mktemp("signal-base"))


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


def test_covariate_values(base_store: DataStore) -> None:
    data = PITData(base_store)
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


def test_minutes_last_3_caps_at_three_fixtures(base_store: DataStore) -> None:
    data = PITData(base_store)
    out = build_pit_covariates(_panel([5]), data)
    row = out.filter(pl.col("player_key") == 101).row(0, named=True)
    assert row["minutes_last_3"] == float(sum(_mins(g, 101) for g in (2, 3, 4)))


def test_row_order_matches_panel(base_store: DataStore) -> None:
    data = PITData(base_store)
    panel = _panel([4, 2, 3]).sample(fraction=1.0, shuffle=True, seed=3)
    out = build_pit_covariates(panel, data)
    keys = ["season", "gw", "player_key", "fixture_id"]
    assert out.select(keys).equals(panel.select(keys))


def test_leakage_future_rows_do_not_change_covariates(
    base_store: DataStore, tmp_path: Path
) -> None:
    """Rows published after a row's deadline never affect its covariates."""
    clean = base_store
    leaky = copy_store(base_store, tmp_path / "b")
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


def test_deterministic(base_store: DataStore) -> None:
    data = PITData(base_store)
    panel = _panel([2, 3, 4, 5])
    assert build_pit_covariates(panel, data).equals(build_pit_covariates(panel, data))
    s1 = screen_pit_signals(panel, data)
    s2 = screen_pit_signals(panel, data)
    assert s1.equals(s2)


def test_empty_panel_returns_empty_valid_frame(base_store: DataStore) -> None:
    data = PITData(base_store)
    out = build_pit_covariates(_panel([1]).head(0), data)
    assert out.height == 0
    assert out.columns[4:] == list(COVARIATE_COLUMNS)


def test_missing_key_column_raises(base_store: DataStore) -> None:
    data = PITData(base_store)
    with pytest.raises(ValueError, match="missing columns"):
        build_pit_covariates(_panel([2]).drop("fixture_id"), data)


def test_thin_history_screen_is_valid_with_null_stats(base_store: DataStore) -> None:
    data = PITData(base_store)
    out = screen_pit_signals(_panel([1]), data)
    SignalScreenSchema.validate(out)
    assert sorted(out["covariate"].to_list()) == sorted(COVARIATE_COLUMNS)
    assert out["effect_size"].null_count() == len(COVARIATE_COLUMNS)
    assert set(out["source"].to_list()) == {"derived"}


def test_screen_with_history_has_rows(base_store: DataStore) -> None:
    data = PITData(base_store)
    out = screen_pit_signals(_panel([2, 3, 4, 5]), data, component="points")
    SignalScreenSchema.validate(out)
    assert out.height == len(COVARIATE_COLUMNS)
    assert set(out["component"].to_list()) == {"points"}


# --- lineup confidence, odds-implied goals, set-piece duty, rotation (#486) ---


def _lineups(rows: list[tuple[int, int, str, float | None, datetime]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "team_key": [3] * len(rows),
            "fixture_id": [r[0] for r in rows],
            "player_key": [r[1] for r in rows],
            "element_id": [None] * len(rows),
            "role": [r[2] for r in rows],
            "confidence": [r[3] for r in rows],
            "available_at": [r[4] for r in rows],
            "source": ["touchline_wire"] * len(rows),
        },
        schema_overrides={"element_id": pl.Int64, "confidence": pl.Float64},
    )


def _odds(
    fid: int,
    at: datetime,
    kind: str = "prematch_scheduled",
    over: float | None = 1.9,
    home: float = 2.0,
) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [_SEASON],
            "fixture_id": [fid],
            "team_h_key": [3],
            "team_a_key": [7],
            "kickoff_time": [_kick(fid)],
            "home_odds": [home],
            "draw_odds": [3.5],
            "away_odds": [4.0],
            "over_25_odds": [over],
            "under_25_odds": [None if over is None else 1.95],
            "odds_kind": [kind],
            "available_at": [at],
            "source": ["football_data"],
        },
        schema_overrides={"under_25_odds": pl.Float64, "over_25_odds": pl.Float64},
    )


def _status(source: str, pen: int | None, at: datetime = _START) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": [_SEASON] * 2,
            "player_key": [100, 101],
            "status": ["a"] * 2,
            "news": [""] * 2,
            "news_added": [None] * 2,
            "price": [50] * 2,
            "ep_next": [None] * 2,
            "chance_of_playing": [None] * 2,
            "chance_of_playing_this_round": [None] * 2,
            "penalties_order": [pen, None],
            "corners_and_indirect_freekicks_order": [1, 2],
            "direct_freekicks_order": [None, None],
            "available_at": [at] * 2,
            "source": [source] * 2,
        },
        schema_overrides={
            "news_added": pl.Datetime(time_zone="UTC"),
            "ep_next": pl.Float64,
            "chance_of_playing": pl.Float64,
            "chance_of_playing_this_round": pl.Float64,
            "penalties_order": pl.Int64,
            "direct_freekicks_order": pl.Int64,
        },
    )


def _row(out: pl.DataFrame, gw: int, player: int) -> dict[str, float | None]:
    return out.filter((pl.col("gw") == gw) & (pl.col("player_key") == player)).row(
        0, named=True
    )


def _deadline(gw: int) -> datetime:
    return _kick(gw) - timedelta(days=1)


def test_lineup_confidence_uses_latest_visible_row(
    base_store: DataStore, tmp_path: Path
) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write(
        "predicted_lineups",
        _lineups(
            [
                (3, 100, "start", 0.4, _deadline(3) - timedelta(hours=5)),
                (3, 100, "start", 0.9, _deadline(3) - timedelta(hours=1)),
                (3, 101, "bench", 0.7, _deadline(3) - timedelta(hours=1)),
                (3, 102, "start", None, _deadline(3) - timedelta(hours=1)),
            ]
        ),
    )
    out = build_pit_covariates(_panel([3]), PITData(store))
    assert _row(out, 3, 100)["lineup_confidence"] == 0.9
    assert _row(out, 3, 101)["lineup_confidence"] == 0.0
    assert _row(out, 3, 102)["lineup_confidence"] is None
    assert _row(out, 3, 200)["lineup_confidence"] is None


def test_lineup_confidence_ignores_post_deadline_rows(
    base_store: DataStore, tmp_path: Path
) -> None:
    clean = copy_store(base_store, tmp_path / "a")
    leaky = copy_store(base_store, tmp_path / "b")
    early = (3, 100, "start", 0.4, _deadline(3) - timedelta(hours=5))
    late = (3, 100, "out", 0.99, _deadline(3) + timedelta(minutes=1))
    clean.write("predicted_lineups", _lineups([early]))
    leaky.write("predicted_lineups", _lineups([early, late]))
    panel = _panel([3])
    a = build_pit_covariates(panel, PITData(clean))
    b = build_pit_covariates(panel, PITData(leaky))
    assert a.equals(b)
    assert _row(b, 3, 100)["lineup_confidence"] == 0.4


def test_odds_implied_goals_values(base_store: DataStore, tmp_path: Path) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write("match_odds", _odds(3, _deadline(3) - timedelta(hours=6)))
    out = build_pit_covariates(_panel([3]), PITData(store))
    home, away = _row(out, 3, 100), _row(out, 3, 200)
    assert home["odds_implied_goals"] is not None
    assert away["odds_implied_goals"] is not None
    # Favourite (home, odds 2.0) is implied to score more; total is plausible.
    assert home["odds_implied_goals"] > away["odds_implied_goals"]
    total = home["odds_implied_goals"] + away["odds_implied_goals"]
    assert 2.0 < total < 3.5


def test_odds_implied_goals_null_without_ou_or_fixture(
    base_store: DataStore, tmp_path: Path
) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write("match_odds", _odds(3, _deadline(3) - timedelta(hours=6), over=None))
    out = build_pit_covariates(_panel([3, 4]), PITData(store))
    assert out["odds_implied_goals"].null_count() == out.height


def test_odds_ignore_closing_proxy_and_post_deadline(
    base_store: DataStore, tmp_path: Path
) -> None:
    clean = copy_store(base_store, tmp_path / "a")
    leaky = copy_store(base_store, tmp_path / "b")
    ok = _odds(3, _deadline(3) - timedelta(hours=6))
    clean.write("match_odds", ok)
    closing = _odds(3, _kick(3), kind="closing_proxy", home=1.2)
    late = _odds(3, _deadline(3) + timedelta(hours=1), home=1.1)
    leaky.write("match_odds", pl.concat([ok, closing]))
    panel = _panel([3])
    assert build_pit_covariates(panel, PITData(clean)).equals(
        build_pit_covariates(panel, PITData(leaky))
    )
    only_late = copy_store(base_store, tmp_path / "d")
    only_late.write("match_odds", late)
    out = build_pit_covariates(panel, PITData(only_late))
    assert out["odds_implied_goals"].null_count() == out.height
    only_closing = copy_store(base_store, tmp_path / "c")
    only_closing.write("match_odds", closing)
    out = build_pit_covariates(panel, PITData(only_closing))
    assert out["odds_implied_goals"].null_count() == out.height


def test_set_piece_duty_counts_first_choice_roles(
    base_store: DataStore, tmp_path: Path
) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write("player_status", _status("fpl_api", pen=1))
    out = build_pit_covariates(_panel([3]), PITData(store))
    assert _row(out, 3, 100)["set_piece_duty"] == 2.0
    assert _row(out, 3, 101)["set_piece_duty"] == 0.0
    assert _row(out, 3, 200)["set_piece_duty"] is None


def test_set_piece_duty_null_when_vaastav_degraded(
    base_store: DataStore, tmp_path: Path
) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write("player_status", _status("vaastav", pen=1))
    out = build_pit_covariates(_panel([3]), PITData(store))
    assert out["set_piece_duty"].null_count() == out.height


def test_set_piece_duty_ignores_post_deadline_snapshot(
    base_store: DataStore, tmp_path: Path
) -> None:
    clean = copy_store(base_store, tmp_path / "a")
    leaky = copy_store(base_store, tmp_path / "b")
    first = _status("fpl_api", pen=2)
    clean.write("player_status", first)
    later = _status("fpl_api", pen=1, at=_deadline(3) + timedelta(hours=1))
    leaky.write("player_status", pl.concat([first, later]))
    panel = _panel([3])
    assert build_pit_covariates(panel, PITData(clean)).equals(
        build_pit_covariates(panel, PITData(leaky))
    )


def test_rotation_index_is_minutes_std_over_last_five(base_store: DataStore) -> None:
    data = PITData(base_store)
    out = build_pit_covariates(_panel([2, 3, 4, 5]), data)
    # GW2 has one prior fixture, GW3 two: below the three-fixture minimum.
    assert _row(out, 2, 100)["rotation_index"] is None
    assert _row(out, 3, 100)["rotation_index"] is None
    mins = [_mins(g, 100) for g in (1, 2, 3)]
    assert _row(out, 4, 100)["rotation_index"] == pytest.approx(float(np.std(mins)))
    five = [_mins(g, 101) for g in (1, 2, 3, 4)]
    assert _row(out, 5, 101)["rotation_index"] == pytest.approx(float(np.std(five)))


def test_rotation_index_ignores_late_published_stats(
    base_store: DataStore, tmp_path: Path
) -> None:
    clean = base_store
    leaky = copy_store(base_store, tmp_path / "b")
    stats = leaky.read("player_fixture_stats").filter(pl.col("gw") == 3)
    leaky.write(
        "player_fixture_stats",
        stats.with_columns(
            pl.lit(0).alias("minutes"),
            pl.lit(_kick(4) + timedelta(days=9)).alias("available_at"),
        ),
    )
    panel = _panel([4])
    assert build_pit_covariates(panel, PITData(clean)).equals(
        build_pit_covariates(panel, PITData(leaky))
    )


def test_new_covariates_deterministic_and_screened(
    base_store: DataStore, tmp_path: Path
) -> None:
    store = copy_store(base_store, tmp_path / "s")
    store.write("match_odds", _odds(3, _deadline(3) - timedelta(hours=6)))
    store.write("player_status", _status("fpl_api", pen=1))
    store.write(
        "predicted_lineups",
        _lineups([(3, 100, "start", 0.8, _deadline(3) - timedelta(hours=1))]),
    )
    data = PITData(store)
    panel = _panel([2, 3, 4, 5])
    a = build_pit_covariates(panel, data)
    assert a.equals(build_pit_covariates(panel, data))
    SignalCovariatesSchema.validate(a)
    screen = screen_pit_signals(panel, data)
    assert set(screen["covariate"].to_list()) == set(COVARIATE_COLUMNS)


def test_minutes_last_3_counts_each_appearance_once(
    base_store: DataStore, tmp_path: Path
) -> None:
    """Regression (#609): live captures restage played fixtures every capture."""
    store = copy_store(base_store, tmp_path / "s")
    stats = store.read("player_fixture_stats").filter(pl.col("gw") <= 2)
    # Recapture GW1-2 three more times before the GW3 deadline.
    for i in range(1, 4):
        store.write(
            "player_fixture_stats",
            stats.with_columns(
                pl.lit(_kick(3) - timedelta(days=1, hours=i)).alias("available_at")
            ),
        )
    out = build_pit_covariates(_panel([3]), PITData(store))
    assert _row(out, 3, 100)["minutes_last_3"] == float(_mins(1, 100) + _mins(2, 100))
