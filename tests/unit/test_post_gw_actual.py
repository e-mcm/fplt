"""The manager's actual team as the post_gw ``actual`` line."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from fplt.automation.post_gw import run_post_gw
from fplt.automation.post_gw_actual import ACTUAL_LINE, actual_decisions
from fplt.data.store import DataStore
from fplt.optimise.realised import score_gameweek
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_post_gw import (
    _SEASON,
    _TS,
    _build,
    _decisions_for,
    _ops,
    _write_gameweeks,
)
from tests.unit.test_post_gw_inputs import _write_predictions
from tests.unit.test_post_gw_lines import _write_line, _write_outcomes


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_POSITIONS = [
    "GK",
    "DEF",
    "DEF",
    "DEF",
    "MID",
    "MID",
    "MID",
    "MID",
    "FWD",
    "FWD",
    "FWD",
]
_POSITIONS += ["GK", "DEF", "DEF", "MID"]
# XI: player 2 (DEF) did not play; bench: 12 GK 1, 13 DEF 5, 14 DEF 2, 15 MID 3.
_PTS = [2, 0, 4, 5, 1, 1, 1, 1, 1, 1, 8, 1, 5, 2, 3]
_MINS = [90, 0, *([90] * 13)]


def _players() -> pl.DataFrame:
    keys = [*range(1, 16), 20]
    return pl.DataFrame(
        {
            "player_key": keys,
            "element_id": [k + 100 for k in keys],
            "position": [*_POSITIONS, "FWD"],
        }
    )


def _outcomes(gw: int = 13) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "gw": [gw] * 15,
            "player_key": list(range(1, 16)),
            "actual_pts": _PTS,
            "actual_minutes": _MINS,
        }
    )


def _picks(
    *,
    chip: str | None = None,
    bench: tuple[int, ...] = (12, 13, 14, 15),
    points: int | None = 38,
    cost: int = 4,
) -> dict[str, Any]:
    order = [*range(1, 12), *bench]
    return {
        "active_chip": chip,
        "entry_history": {"points": points, "event_transfers_cost": cost},
        "picks": [
            {
                "element": key + 100,
                "position": slot,
                "is_captain": key == 11,
                "is_vice_captain": key == 1,
            }
            for slot, key in enumerate(order, start=1)
        ],
    }


def _build_actual(**kw: Any) -> pl.DataFrame:
    frame = actual_decisions(
        season=_SEASON,
        picks_by_gw={13: kw.pop("picks", _picks())},
        transfers=kw.pop("transfers", None),
        players=_players(),
        outcomes=_outcomes(),
        **kw,
    )
    assert frame is not None
    return frame


def test_actual_rows_reproduce_fpl_autosubs_captain_and_hits(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """XI 25 + captain 8 + autosub of bench slot 1 outfielder (5) - hit 4 = 34."""
    caplog.set_level(logging.WARNING)
    frame = _build_actual()
    assert frame.height == 15
    assert set(frame["model_id"]) == {ACTUAL_LINE}
    assert frame.filter(pl.col("in_xi")).height == 11
    assert frame.filter(pl.col("captain"))["player_key"].to_list() == [11]
    bench = frame.filter(~pl.col("in_xi")).sort("bench_slot")
    assert bench["player_key"].to_list() == [12, 13, 14, 15]
    assert score_gameweek(frame, hit=4.0) == 34
    assert "rescore" not in caplog.text  # matches FPL's 38 net of the 4 hit
    # FPL's bench order decides the autosub: DEF 14 (2 pts) first instead of 13.
    swapped = _build_actual(picks=_picks(bench=(12, 14, 13, 15), points=35))
    assert score_gameweek(swapped, hit=4.0) == 31


def test_actual_rows_carry_chip_transfers_and_xpts() -> None:
    boosted = _build_actual(
        picks=_picks(chip="bboost", points=44),
        transfers=[
            {"event": 13, "element_in": 115, "element_out": 120},
            {"event": 12, "element_in": 113, "element_out": 199},
            {"event": "bad"},
        ],
        xpts=pl.DataFrame({"gw": [13], "player_key": [11], "xpts": [6.5]}),
    )
    # Bench boost: XI 25 + captain 8 + bench 11 - hit 4.
    assert score_gameweek(boosted, hit=4.0) == 40
    assert set(boosted["chip"]) == {"bboost"}
    sold = boosted.filter(pl.col("sold"))
    assert sold["player_key"].to_list() == [20]
    assert not sold["in_xi"].any()
    assert boosted.filter(pl.col("bought"))["player_key"].to_list() == [15]
    xpts = dict(boosted.select("player_key", "xpts").iter_rows())
    assert xpts[11] == pytest.approx(6.5)
    assert xpts[1] == 0.0


def test_actual_keeps_a_week_whose_log_sells_one_player_twice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression: a wildcard week selling a player twice dropped the whole GW.

    2026-27, top 40 of the overall league: 13 of 520 team-gameweeks (all
    wildcard / free hit weeks) logged a player bought back and sold again, so
    two ``sold`` rows broke the decision key and the week was skipped.
    """
    caplog.set_level(logging.WARNING)
    frame = actual_decisions(
        season=_SEASON,
        picks_by_gw={13: _picks(chip="wildcard", points=38, cost=0)},
        transfers=[
            {"event": 13, "element_in": 115, "element_out": 120},
            {"event": 13, "element_in": 120, "element_out": 114},
            {"event": 13, "element_in": 114, "element_out": 120},
        ],
        players=_players(),
        outcomes=_outcomes(),
    )
    assert frame is not None
    assert frame.filter(pl.col("sold"))["player_key"].to_list() == [20]
    assert frame.height == 16
    assert score_gameweek(frame, hit=0.0) == 38
    assert "skipping" not in caplog.text


def test_actual_skips_bad_gws_and_warns_on_rescore_mismatch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING)
    unknown = _picks()
    unknown["picks"][0]["element"] = 999
    frame = actual_decisions(
        season=_SEASON,
        picks_by_gw={
            11: {"active_chip": None},  # no picks
            12: unknown,  # player missing from staged players
            13: _picks(points=50),
            14: {**_picks(), "entry_history": None},  # no official points to check
        },
        transfers=None,
        players=_players(),
        outcomes=pl.concat([_outcomes(13), _outcomes(14)]),
    )
    assert frame is not None
    assert sorted(set(frame["gw"])) == [13, 14]
    assert "skipping gw=11" in caplog.text
    assert "skipping gw=12" in caplog.text
    assert "gw=13 rescore 34 != FPL 46" in caplog.text
    assert (
        actual_decisions(
            season=_SEASON,
            picks_by_gw={11: {"active_chip": None}},
            transfers=None,
            players=_players(),
            outcomes=_outcomes(),
        )
        is None
    )


def test_run_post_gw_scores_the_actual_team_beside_the_lines(tmp_path: Path) -> None:
    """Regression: GW13's review had no record of the team actually played."""
    _write_gameweeks(tmp_path, checked=[13], n_fixtures_by_gw={13: 10})
    decisions = _decisions_for(gw=13, xi_pts=[2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 8])
    _write_outcomes(tmp_path, [decisions], dgw=False)
    # The primary line's official predictions give the actual team's xpts.
    _write_line(
        tmp_path,
        "primary",
        decisions.with_columns(
            pl.lit("m").alias("model_id"), pl.lit(None, dtype=pl.Utf8).alias("chip")
        ),
    )
    _write_predictions(tmp_path, decisions, "m")
    DataStore(tmp_path).write(
        "players",
        _players().with_columns(
            pl.lit(_SEASON).alias("season"),
            pl.lit(1).alias("team_key"),
            pl.format("p{}", pl.col("player_key")).alias("web_name"),
            pl.lit(_TS).alias("available_at"),
            pl.lit("fpl_api").alias("source"),
        ),
    )
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 13),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        notify=False,
        push=False,
        rank_snapshot=None,
        line_decisions={},
        entry_picks={13: _picks(points=None, cost=0)},
    )
    cmp = pl.read_parquet(run_dir(tmp_path, result.run_id) / "line_comparison.parquet")
    actual = cmp.filter(
        (pl.col("line") == ACTUAL_LINE)
        & ~pl.col("chip_adjusted")
        & (pl.col("gw") == 13)
    )
    assert actual.height == 1
    # Same fifteen players and captain as the plan, scored on the same outcomes.
    assert actual["primary_points"].to_list() == [36]
    assert actual["realised_points"].to_list() == [36]
    assert actual["weekly_diff"].to_list() == [0]
    summary = (run_dir(tmp_path, result.run_id) / "summary.md").read_text("utf-8")
    assert "**actual**" in summary


def test_run_post_gw_without_players_skips_the_actual_line(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[13], n_fixtures_by_gw={13: 10})
    decisions = _decisions_for(gw=13)
    _write_outcomes(tmp_path, [decisions], dgw=False)
    result = run_post_gw(
        tmp_path,
        GWKey(_SEASON, 13),
        build=_build(),
        ops=_ops(),
        decisions=decisions,
        notify=False,
        push=False,
        rank_snapshot=None,
        line_decisions={},
        entry_picks={13: _picks()},
    )
    cmp = pl.read_parquet(run_dir(tmp_path, result.run_id) / "line_comparison.parquet")
    assert ACTUAL_LINE not in set(cmp["line"])
