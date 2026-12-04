"""Hard plausibility bounds on realised-points outputs (fplt.optimise.sanity)."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from pathlib import Path

import polars as pl
import pytest
from pydantic import ValidationError

from fplt.data.store import DataStore
from fplt.optimise.attainable import actuals_from_staged
from fplt.optimise.sanity import (
    OutputBounds,
    OutputSanityError,
    check_player_gw_actuals,
    check_squad_gw_points,
    check_team_gw_points,
    fixture_points_range,
    gw_points_ceiling,
)
from fplt.scoring.rules import Rules
from tests.builders import add_recaptured_history

_BOUNDS = OutputBounds(
    max_fixtures_per_gw=2,
    max_minutes_per_fixture=90,
    max_events_per_fixture=4,
    max_team_gw_points=250,
)
_POSITIONS = (
    ["GK"] + ["DEF"] * 4 + ["MID"] * 4 + ["FWD"] * 2 + ["GK", "DEF", "MID", "FWD"]
)


def _actuals(pts: list[int | None], minutes: list[int | None]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "gw": [1] * len(pts),
            "player_key": list(range(1, len(pts) + 1)),
            "actual_pts": pts,
            "actual_minutes": minutes,
        },
        schema_overrides={"actual_pts": pl.Int64, "actual_minutes": pl.Int64},
    )


def _squad(pts: list[int], *, hit: float = 0.0, gw: int = 1) -> pl.DataFrame:
    """Fifteen kept players: 1-4-4-2 XI (keys 1..11) captained on key 11."""
    return pl.DataFrame(
        {
            "model_id": ["m"] * 15,
            "season": ["2026-27"] * 15,
            "gw": [gw] * 15,
            "player_key": list(range(1, 16)),
            "position": _POSITIONS,
            "in_xi": [True] * 11 + [False] * 4,
            "captain": [k == 11 for k in range(1, 16)],
            "vice": [k == 10 for k in range(1, 16)],
            "sold": [False] * 15,
            "actual_pts": pts,
            "actual_minutes": [90] * 15,
            "hit": [hit] * 15,
        }
    )


def test_committed_bounds_load_and_reject_unknown_keys(tmp_path: Path) -> None:
    assert OutputBounds.load() == _BOUNDS
    bad = tmp_path / "bounds.yaml"
    bad.write_text("max_fixtures_per_gw: 2\nsurprise: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        OutputBounds.load(bad)


def test_fixture_points_range_tracks_the_season_table() -> None:
    # 2026-27: 2 (appearance) + 2 (defcon) + 4 x (6 goal + 3 assist + 4 CS
    # + 1 save band + 5 pen saved + 1 bonus); low 4 x (-1 -2 -1 -3 -2).
    assert fixture_points_range(Rules.for_season("2026-27"), _BOUNDS) == (-36, 84)
    # No defensive award before 2025-26.
    assert fixture_points_range(Rules.for_season("2024-25"), _BOUNDS) == (-36, 82)
    looser = _BOUNDS.model_copy(update={"max_events_per_fixture": 1})
    assert fixture_points_range(Rules.for_season("2026-27"), looser) == (-9, 24)


def test_player_actuals_inside_double_gw_bounds_pass() -> None:
    check_player_gw_actuals(pl.DataFrame(), "2026-27", bounds=_BOUNDS)
    # Double GW edges: 2 x 84 points, 2 x 90 minutes, 2 x -36; null minutes.
    frame = _actuals([168, -72, 30], [180, 90, None])
    check_player_gw_actuals(frame, "2026-27", bounds=_BOUNDS)
    check_player_gw_actuals(frame.drop("actual_minutes"), "2026-27", bounds=_BOUNDS)


@pytest.mark.parametrize(
    ("pts", "minutes", "match"),
    [
        (169, 90, r"actual_pts outside \[-72, 168\]"),
        (-73, 90, r"actual_pts outside \[-72, 168\]"),
        (10, 181, "actual_minutes > 180"),
    ],
)
def test_player_actuals_outside_bounds_raise(
    pts: int, minutes: int, match: str
) -> None:
    with pytest.raises(OutputSanityError, match=match):
        check_player_gw_actuals(_actuals([pts], [minutes]), "2026-27", bounds=_BOUNDS)


def test_season_without_rules_keeps_only_the_minutes_check(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="fplt.optimise.sanity"):
        check_player_gw_actuals(_actuals([9999], [90]), "1999-00", bounds=_BOUNDS)
    assert "skipping points bound" in caplog.text
    with pytest.raises(OutputSanityError, match="actual_minutes"):
        check_player_gw_actuals(_actuals([1], [999]), "1999-00", bounds=_BOUNDS)


def test_pre_615_summed_recaptures_would_have_raised(tmp_path: Path) -> None:
    """Regression (#609/#615): summing every capture copy must fail loudly."""
    store = add_recaptured_history(DataStore(tmp_path), season="2026-27")
    stats = store.read("player_fixture_stats")
    # The pre-#615 actuals_from_staged: group and sum without deduping copies.
    naive = stats.group_by("gw", "player_key").agg(
        pl.col("total_points").sum().alias("actual_pts"),
        pl.col("minutes").sum().alias("actual_minutes"),
    )
    with pytest.raises(OutputSanityError, match="actual_minutes > 180"):
        check_player_gw_actuals(naive, "2026-27")
    # The fixed producer passes on the same store (GW6 = 6 pts, 90 minutes).
    fixed = actuals_from_staged(store, "2026-27").sort("gw")
    assert fixed["actual_pts"].to_list() == [1, 2, 3, 4, 5, 6]
    assert fixed["actual_minutes"].to_list() == [90] * 6


def test_577x_copies_fail_on_points_even_without_minutes() -> None:
    """Real 2026-27: 577 copies of a 23-point haul summed to 13,271."""
    naive = _actuals([23 * 577], [None])
    with pytest.raises(OutputSanityError, match="actual_pts outside"):
        check_player_gw_actuals(naive, "2026-27")


def test_actuals_from_staged_rejects_an_implausible_appearance() -> None:
    class _Store:
        def read(self, _name: str) -> pl.DataFrame:
            return pl.DataFrame(
                {
                    "season": ["2026-27"],
                    "gw": [1],
                    "player_key": [1],
                    "fixture_id": [1],
                    "total_points": [500],
                    "minutes": [90],
                    "available_at": [datetime(2026, 8, 22, tzinfo=UTC)],
                }
            )

    with pytest.raises(OutputSanityError, match="actual_pts"):
        actuals_from_staged(_Store(), "2026-27")  # type: ignore[arg-type]


def test_team_gw_points_bound() -> None:
    frame = pl.DataFrame({"a": [250, 10], "b": [0, 251]})
    check_team_gw_points(frame, ["a"], bounds=_BOUNDS)
    with pytest.raises(OutputSanityError, match="b > 250"):
        check_team_gw_points(frame, ["a", "b"], bounds=_BOUNDS)


def test_gw_points_ceiling_top_fifteen_plus_triple_captain() -> None:
    assert gw_points_ceiling(pl.DataFrame()) == {}
    # GW1: 20 players scoring 1..20, one null and a DGW pair for key 20.
    gw1 = pl.DataFrame(
        {
            "gw": [1] * 22,
            "player_key": [*range(1, 21), 20, 21],
            "actual_pts": [*range(1, 21), 5, None],
        }
    )
    # GW2: three players, one negative (clipped to zero).
    gw2 = pl.DataFrame(
        {"gw": [2] * 3, "player_key": [1, 2, 3], "actual_pts": [8, -3, 2]}
    )
    ceiling = gw_points_ceiling(pl.concat([gw1, gw2]))
    top15 = 25 + sum(range(6, 20))
    assert ceiling == {1: top15 + 2 * 25, 2: 10 + 2 * 8}


def test_squad_gw_points_within_ceiling_pass() -> None:
    check_squad_gw_points(pl.DataFrame(), pl.DataFrame(), bounds=_BOUNDS)
    squad = _squad([5] * 15, hit=4.0)
    actuals = squad.select("gw", "player_key", "actual_pts")
    check_squad_gw_points(squad, actuals, bounds=_BOUNDS)


def test_squad_gross_above_ceiling_raises() -> None:
    squad = _squad([5] * 15)
    # Ceiling computed from actuals that disagree with the scored rows.
    actuals = squad.select("gw", "player_key", pl.lit(1).alias("actual_pts"))
    with pytest.raises(OutputSanityError, match="gross 60 > ceiling 17"):
        check_squad_gw_points(squad, actuals, bounds=_BOUNDS)


def test_squad_net_above_team_bound_raises() -> None:
    squad = _squad([30] * 15)
    actuals = squad.select("gw", "player_key", "actual_pts")
    with pytest.raises(OutputSanityError, match="net_points > 250"):
        check_squad_gw_points(squad, actuals, bounds=_BOUNDS)
