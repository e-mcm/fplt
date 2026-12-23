"""Season-level chip scheduler: coarse scores and option-value windows."""

from __future__ import annotations

import math
from collections.abc import Sequence

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fplt.optimise.chip_scheduler import (
    ChipOpportunity,
    _best_packing,
    schedule_chip_windows,
    score_chip_opportunities,
    windows_from_opportunities,
)
from fplt.optimise.plan import plan_squad
from fplt.optimise.state import ChipInventory, SquadState
from fplt.scoring.chips import ChipGrant, ChipName, ChipRules
from tests.builders import staged_fixtures


def test_option_value_holds_chip_when_better_double_is_later() -> None:
    """Near-term weak BB is excluded when a bigger double sits after H."""
    fixtures = _fixtures_early_weak_late_strong()
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=8,
        short_horizon=2,
        inventory=inventory,
        gameweeks=list(range(8, 15)),
    )
    # GW10 is the big double (outside H=2 from GW8 → near_end=9).
    assert 10 in windows.allowed.get("bboost", frozenset())
    # Early weak double (GW8) must not beat holding for GW10.
    assert 8 not in windows.allowed.get("bboost", frozenset())
    assert 8 in windows.no_chip


def test_first_half_week_allowed_despite_higher_second_half_scores() -> None:
    """GW5 positive first-half score stays allowed when second-half scores dominate.

    Regression: option-value must key ``deferred_best`` by ``ChipGrant``.
    Merging halves emptied the first-half allow-list unless force-play packed
    GW16–19.
    """
    fixtures = _fixtures_first_half_and_stronger_second_half()
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=5,
        short_horizon=3,
        inventory=inventory,
        force_play=False,
    )
    assert windows.allows("bboost", 5)
    assert 5 in windows.allowed.get("bboost", frozenset())
    # Second-half double is still recorded, but must not empty the first-half list.
    assert 25 in windows.allowed.get("bboost", frozenset())


def test_chip_opportunity_grant_is_typed_map_key() -> None:
    """Opportunity maps must key by ChipGrant, not bare chip name."""
    first = ChipOpportunity(chip="bboost", window="first", gameweek=5, score=1.0)
    second = ChipOpportunity(chip="bboost", window="second", gameweek=25, score=9.0)
    assert first.grant == ChipGrant(name="bboost", window="first")
    assert second.grant == ChipGrant(name="bboost", window="second")
    assert first.grant != second.grant
    by_grant: dict[ChipGrant, list[ChipOpportunity]] = {}
    by_grant.setdefault(first.grant, []).append(first)
    by_grant.setdefault(second.grant, []).append(second)
    assert set(by_grant) == {
        ChipGrant(name="bboost", window="first"),
        ChipGrant(name="bboost", window="second"),
    }
    # Cross-half scores stay separate when fed through windows_from_opportunities.
    windows = windows_from_opportunities(
        (first, second),
        as_of_gw=5,
        short_horizon=3,
        force_play=False,
    )
    assert windows.allows("bboost", 5)
    assert windows.allows("bboost", 25)


def test_force_best_chip_inside_short_horizon_when_it_beats_later() -> None:
    fixtures = _fixtures_best_now()
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=10,
        short_horizon=3,
        inventory=inventory,
        gameweeks=list(range(10, 16)),
    )
    assert windows.forced.get("bboost") == frozenset({10})
    assert windows.allows("bboost", 10)
    assert windows.requires("bboost", 10)


def test_squad_continuity_boosts_free_hit_on_owned_blank() -> None:
    fixtures = staged_fixtures(
        pl.DataFrame(
            {
                "season": ["2024-25"] * 3,
                "gw": [11, 11, 12],
                "team_h_key": [2, 3, 1],
                "team_a_key": [3, 4, 2],
            }
        )
    )
    # Team 1 blanks GW11; owned players are all on team 1.
    player_teams = pl.DataFrame(
        {
            "player_key": list(range(1, 16)),
            "team_key": [1] * 15,
        }
    )
    predictions = pl.DataFrame(
        {
            "gw": [11] * 15 + [12] * 15,
            "player_key": list(range(1, 16)) * 2,
            "xpts": [6.0] * 15 + [4.0] * 15,
        }
    )
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 1, "bboost": 0, "3xc": 0},
        played=[],
    )
    opps = score_chip_opportunities(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=11,
        predictions=predictions,
        player_teams=player_teams,
        owned_player_keys=list(range(1, 16)),
        inventory=inventory,
        gameweeks=[11, 12],
    )
    fh = {row.gameweek: row.score for row in opps if row.chip == "freehit"}
    assert fh[11] > fh[12]


def test_scheduled_windows_constrain_short_horizon_milp() -> None:
    pool = _legal_pool()
    rows: list[dict[str, object]] = []
    for key, xpts in zip(
        pool["player_key"].to_list(), pool["xpts"].to_list(), strict=True
    ):
        for step in (0, 1):
            rows.append({"player_key": key, "step": step, "xpts": float(xpts)})
    # Scheduler output consumed by plan_squad (forced TC only on GW6).
    windows = schedule_chip_windows(
        staged_fixtures(
            pl.DataFrame(
                {
                    "season": ["2024-25", "2024-25", "2024-25"],
                    "gw": [5, 6, 6],
                    "team_h_key": [1, 1, 1],
                    "team_a_key": [2, 2, 3],
                }
            )
        ),
        season="2024-25",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=5,
        short_horizon=2,
        predictions=pl.DataFrame(
            {
                "gw": [5, 6],
                "player_key": [1, 1],
                "xpts": [4.0, 20.0],
            }
        ),
        player_teams=pool.select("player_key", "team_key"),
        inventory=ChipInventory(
            remaining={"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 1},
            played=[],
        ),
        gameweeks=[5, 6],
    )
    assert windows.requires("3xc", 6)
    plan = plan_squad(
        pool.drop("xpts"),
        pl.DataFrame(rows),
        SquadState(
            bank=1000,
            free_transfers=1,
            ft_bank_cap=2,
            hit_cost=4,
            decay=1.0,
            bench_weight=0.0,
            owned=[],
            chips=ChipInventory(
                remaining={"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 1},
                played=[],
            ),
        ),
        initial=True,
        horizon=2,
        season="2025-26",
        gameweeks=[5, 6],
        chip_windows=windows,
    )
    assert plan.chips == (None, "3xc")


def test_scheduler_skips_chip_already_played_in_window() -> None:
    """Regression: second-half remaining must not re-force a spent first-half chip."""
    from fplt.optimise.state import ChipPlay

    fixtures = _fixtures_best_now()
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 1, "freehit": 1, "bboost": 1, "3xc": 1},
        played=[ChipPlay(name="freehit", gw=10)],
    )
    opps = score_chip_opportunities(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=11,
        inventory=inventory,
        gameweeks=list(range(11, 19)),
    )
    assert not any(row.chip == "freehit" for row in opps)


def test_mid_window_unused_chip_is_optional() -> None:
    """Force-play does not fire mid-half when stop_event is beyond H."""
    fixtures = _fixtures_ordinary_first_half()
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=8,
        short_horizon=3,
        inventory=inventory,
        gameweeks=list(range(8, 15)),
    )
    assert not windows.forced.get("bboost")
    assert not windows.requires("bboost", 8)


def test_final_gw_of_half_forces_unused_chip() -> None:
    """Unused first-half chip is forced on GW19 (window stop)."""
    fixtures = _fixtures_ordinary_through(19)
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=19,
        short_horizon=3,
        inventory=inventory,
        gameweeks=[19, 20, 21],
    )
    assert windows.forced.get("bboost") == frozenset({19})
    assert windows.requires("bboost", 19)
    assert windows.allows("bboost", 19)


def test_final_gw_of_half_does_not_force_after_play() -> None:
    """Spent first-half chip is not forced again on the window stop."""
    from fplt.optimise.state import ChipPlay

    fixtures = _fixtures_ordinary_through(19)
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 0},
        played=[ChipPlay(name="bboost", gw=12)],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=19,
        short_horizon=3,
        inventory=inventory,
        gameweeks=[19, 20, 21],
    )
    assert not windows.forced.get("bboost")
    assert not windows.requires("bboost", 19)


def test_force_play_packs_multiple_chips_before_window_end() -> None:
    """Several unused half-grants pack onto the last eligible GWs (one per GW)."""
    fixtures = _fixtures_ordinary_through(19)
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 1, "bboost": 1, "3xc": 1},
        played=[],
    )
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=17,
        short_horizon=3,
        inventory=inventory,
        gameweeks=[17, 18, 19],
    )
    forced_gws = sorted(gw for weeks in windows.forced.values() for gw in weeks)
    assert forced_gws == [17, 18, 19]
    assert len(windows.forced) == 3
    assert set(windows.forced) <= {"freehit", "bboost", "3xc"}


def test_free_hit_expiring_in_horizon_is_must_use_not_pinned_last_week() -> None:
    """Regression (bug:calc): live GW17 2026-27, FH left, half ends GW19, H=3.

    No blanks, so the Free Hit heuristic scored GW17-19 equally and packing
    pinned it on GW19, the last week, while its points gain was highest in
    GW17. Every remaining week is in the horizon, so the MILP now chooses.
    """
    windows = schedule_chip_windows(
        _fixtures_ordinary_through(19),
        season="2024-25",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=17,
        short_horizon=3,
        inventory=ChipInventory(
            remaining={"wildcard": 0, "freehit": 1, "bboost": 0, "3xc": 0},
            played=[],
        ),
        gameweeks=[17, 18, 19],
    )
    assert windows.forced == {}
    assert windows.must_use == {"freehit": frozenset({17, 18, 19})}
    assert all(windows.allows("freehit", gw) for gw in (17, 18, 19))
    assert not windows.no_chip & {17, 18, 19}


def test_must_use_replaces_an_option_value_force_for_the_same_chip() -> None:
    """A unique-best option-value week no longer pins a chip packing frees."""
    weeks = [17, 18, 19]
    windows = windows_from_opportunities(
        _opps({"bboost": [5.0, 1.0, 1.0]}, weeks),
        as_of_gw=17,
        short_horizon=3,
        rules=_FIRST,
    )
    assert windows.forced == {}
    assert windows.must_use == {"bboost": frozenset(weeks)}


def test_no_force_play_skips_half_window_packing() -> None:
    """``force_play=False`` leaves remaining chips unforced at the half end."""
    fixtures = _fixtures_ordinary_through(19)
    rules = ChipRules.for_season("2025-26")
    inventory = ChipInventory(
        remaining={"wildcard": 0, "freehit": 1, "bboost": 1, "3xc": 1},
        played=[],
    )
    packed = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=17,
        short_horizon=3,
        inventory=inventory,
        gameweeks=[17, 18, 19],
        force_play=True,
    )
    free = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=rules,
        as_of_gw=17,
        short_horizon=3,
        inventory=inventory,
        gameweeks=[17, 18, 19],
        force_play=False,
    )
    assert len(packed.forced) == 3
    assert free.forced == {}
    # Option-value still allows chips inside the short horizon.
    assert any(free.allows(chip, 17) for chip in ("freehit", "bboost", "3xc"))


def test_force_play_windows_respected_by_plan_squad() -> None:
    """plan_squad plays a chip forced on the half-window stop."""
    pool = _legal_pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    fixtures = _fixtures_ordinary_through(19)
    windows = schedule_chip_windows(
        fixtures,
        season="2024-25",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=19,
        short_horizon=1,
        inventory=ChipInventory(
            remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
            played=[],
        ),
        gameweeks=[19],
    )
    assert windows.requires("bboost", 19)
    plan = plan_squad(
        pool.drop("xpts"),
        points,
        SquadState(
            bank=1000,
            free_transfers=1,
            ft_bank_cap=2,
            hit_cost=4,
            decay=1.0,
            bench_weight=0.0,
            owned=[],
            chips=ChipInventory(
                remaining={"wildcard": 0, "freehit": 0, "bboost": 1, "3xc": 0},
                played=[],
            ),
        ),
        initial=True,
        horizon=1,
        season="2025-26",
        gameweeks=[19],
        chip_windows=windows,
    )
    assert plan.chips == ("bboost",)


def _score_tc(predictions: pl.DataFrame) -> tuple[ChipOpportunity, ...]:
    return score_chip_opportunities(
        staged_fixtures(
            [
                {"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2}
                for gw in (5, 6)
            ]
        ),
        season="2024-25",
        rules=ChipRules.for_season("2025-26"),
        as_of_gw=5,
        predictions=predictions,
        inventory=ChipInventory(
            remaining={"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 1},
            played=[],
        ),
        gameweeks=[5, 6],
    )


def test_predictions_with_two_rows_per_player_gw_raise() -> None:
    """Kind guard (bug:grain): one forecast per player × GW, or refuse.

    A frame mixing forecast deadlines (or unsummed fixtures) has duplicate
    ``(gw, player_key)`` keys; the score lookup silently kept the last row.
    """
    with pytest.raises(ValueError, match=r"one row per \(gw, player_key\)"):
        _score_tc(
            pl.DataFrame({"gw": [6, 6], "player_key": [1, 1], "xpts": [6.0, 30.0]})
        )


def test_predictions_from_another_deadline_raise() -> None:
    """Kind guard (bug:grain): an ``as_of_gw`` other than the deadline leaks."""
    with pytest.raises(ValueError, match="as_of_gw 8"):
        _score_tc(
            pl.DataFrame(
                {"as_of_gw": [8], "gw": [8], "player_key": [1], "xpts": [30.0]}
            )
        )


def test_predictions_at_the_deadline_are_scored() -> None:
    """An ``as_of_gw`` column matching the deadline is accepted and used."""
    opps = _score_tc(
        pl.DataFrame(
            {"as_of_gw": [5, 5], "gw": [5, 6], "player_key": [1, 1], "xpts": [9.0, 2.0]}
        )
    )
    tc = {row.gameweek: row.score for row in opps if row.chip == "3xc"}
    assert tc == {5: 9.0, 6: 2.0}


def test_as_of_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="as_of_gw"):
        schedule_chip_windows(
            pl.DataFrame(
                {
                    "season": ["2024-25"],
                    "gw": [1],
                    "team_h_key": [1],
                    "team_a_key": [2],
                }
            ),
            season="2024-25",
            rules=ChipRules.for_season("2025-26"),
            as_of_gw=0,
        )


def _fixtures_early_weak_late_strong() -> pl.DataFrame:
    """GW8 small double, GW10 large double (first-half window)."""
    rows: list[dict[str, object]] = []
    # GW8: one team doubles (teams 1–3).
    rows.extend(
        [
            {"season": "2024-25", "gw": 8, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 8, "team_h_key": 1, "team_a_key": 3},
        ]
    )
    # GW9: ordinary.
    rows.append({"season": "2024-25", "gw": 9, "team_h_key": 1, "team_a_key": 2})
    # GW10: bigger double (four teams doubled).
    rows.extend(
        [
            {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 3},
            {"season": "2024-25", "gw": 10, "team_h_key": 4, "team_a_key": 5},
            {"season": "2024-25", "gw": 10, "team_h_key": 2, "team_a_key": 4},
        ]
    )
    for gw in (11, 12, 13, 14):
        rows.append({"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2})
    return staged_fixtures(rows)


def _fixtures_best_now() -> pl.DataFrame:
    """Biggest double is GW10; later weeks are ordinary."""
    rows: list[dict[str, object]] = [
        {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 2},
        {"season": "2024-25", "gw": 10, "team_h_key": 1, "team_a_key": 3},
        {"season": "2024-25", "gw": 10, "team_h_key": 4, "team_a_key": 5},
        {"season": "2024-25", "gw": 10, "team_h_key": 2, "team_a_key": 4},
    ]
    for gw in (11, 12, 13, 14, 15):
        rows.append({"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2})
    return staged_fixtures(rows)


def _fixtures_first_half_and_stronger_second_half() -> pl.DataFrame:
    """Modest GW5 double plus a much larger GW25 double (cross-half trap)."""
    rows: list[dict[str, object]] = [
        {"season": "2024-25", "gw": 5, "team_h_key": 1, "team_a_key": 2},
        {"season": "2024-25", "gw": 5, "team_h_key": 1, "team_a_key": 3},
    ]
    for gw in list(range(6, 20)) + list(range(20, 25)) + list(range(26, 39)):
        rows.append({"season": "2024-25", "gw": gw, "team_h_key": 1, "team_a_key": 2})
    # GW25: four teams doubled — beats any first-half league_term if halves merge.
    rows.extend(
        [
            {"season": "2024-25", "gw": 25, "team_h_key": 1, "team_a_key": 2},
            {"season": "2024-25", "gw": 25, "team_h_key": 1, "team_a_key": 3},
            {"season": "2024-25", "gw": 25, "team_h_key": 4, "team_a_key": 5},
            {"season": "2024-25", "gw": 25, "team_h_key": 2, "team_a_key": 4},
        ]
    )
    return staged_fixtures(rows)


def _fixtures_ordinary_first_half() -> pl.DataFrame:
    """Ordinary single fixtures across early first-half weeks."""
    return _fixtures_ordinary_through(14)


def _fixtures_ordinary_through(last_gw: int) -> pl.DataFrame:
    """One fixture per GW from 2..``last_gw`` (first-half force-play fixtures)."""
    rows = [
        {
            "season": "2024-25",
            "gw": gw,
            "team_h_key": 1,
            "team_a_key": 2,
        }
        for gw in range(2, last_gw + 1)
    ]
    return staged_fixtures(rows)


def _legal_pool() -> pl.DataFrame:
    """Thirty-player draft pool (six clubs) matching plan chip tests."""
    rows: list[dict[str, object]] = []
    player = 1
    for club in range(1, 7):
        for position in ("GK", "DEF", "DEF", "MID", "FWD"):
            rows.append(
                {
                    "player_key": player,
                    "position": position,
                    "team_key": club,
                    "price": 40 + club,
                    "xpts": float(club),
                }
            )
            player += 1
    return pl.DataFrame(rows)


# --- force-play packing: best remaining weeks ---------------------------------

_FIRST = ChipRules.for_season("2025-26")
_ORDER: tuple[ChipName, ...] = ("bboost", "3xc", "freehit", "wildcard")
_LIVE_WEEKS = list(range(14, 20))
_LIVE_FH = [5.9, 5.8, 5.8, 8.1, 3.8, 5.5]


def _grants(chips: Sequence[ChipName]) -> list[ChipGrant]:
    return [ChipGrant(name=chip, window="first") for chip in chips]


def _last_n_rule(
    grants: Sequence[ChipGrant],
    weeks: Sequence[int],
    score_at: dict[tuple[ChipName, int], float],
) -> dict[ChipGrant, int]:
    """Reference copy of the pre-fix packing (last n weeks, greedy by max)."""
    n_pack = min(len(grants), len(weeks))
    pack_gws = list(weeks)[-n_pack:]
    ranked = sorted(
        grants,
        key=lambda grant: (
            max(score_at.get((grant.name, gw), 0.0) for gw in pack_gws),
            -_ORDER.index(grant.name),
        ),
        reverse=True,
    )
    available = set(pack_gws)
    plan: dict[ChipGrant, int] = {}
    for grant in ranked[:n_pack]:
        best = max(available, key=lambda gw: (score_at.get((grant.name, gw), 0.0), gw))
        plan[grant] = best
        available.remove(best)
    return plan


def _opps(
    scores: dict[ChipName, list[float]], weeks: Sequence[int]
) -> tuple[ChipOpportunity, ...]:
    return tuple(
        ChipOpportunity(chip=chip, window="first", gameweek=gw, score=score)
        for chip, values in scores.items()
        for gw, score in zip(weeks, values, strict=True)
    )


def _hold_all(
    chips: Sequence[ChipName], weeks: Sequence[int]
) -> dict[ChipGrant, dict[int, float]]:
    """Gate thresholds no week clears: packing is the only source of forces."""
    return {grant: dict.fromkeys(weeks, 99.0) for grant in _grants(chips)}


@pytest.mark.parametrize("short_horizon", [7, 9])
def test_force_play_packs_free_hit_on_best_remaining_week(short_horizon: int) -> None:
    """Regression (bug:calc): live GW14, BB + FH left, half ends GW19.

    Packing only ever looked at the last two weeks, forcing FH onto GW18
    (score 3.8, the worst week) instead of GW17 (8.1, the best). With every
    remaining week inside these horizons no week is pinned now (must_use);
    the packing search itself still puts FH on GW17.
    """
    opps = _opps({"bboost": [0.0] * 6, "freehit": _LIVE_FH}, _LIVE_WEEKS)
    windows = windows_from_opportunities(
        opps,
        as_of_gw=14,
        short_horizon=short_horizon,
        rules=_FIRST,
    )
    assert windows.forced == {}
    assert windows.must_use == {
        "freehit": frozenset(_LIVE_WEEKS),
        "bboost": frozenset(_LIVE_WEEKS),
    }
    score_at = {(row.chip, row.gameweek): row.score for row in opps}
    packed = _best_packing(
        _grants(("bboost", "freehit")), _LIVE_WEEKS, score_at, frozenset()
    )
    assert packed == {
        ChipGrant(name="freehit", window="first"): 17,
        ChipGrant(name="bboost", window="first"): 19,
    }


@pytest.mark.parametrize("short_horizon", [3, 7, 9])
def test_gated_window_does_not_pack_while_weeks_outnumber_chips(
    short_horizon: int,
) -> None:
    """Regression (bug:calc): the gate, not the horizon, decides until scarce.

    Live GW14 with BB + FH left and six weeks to the half's end: H=7 and
    H=9 used to force both chips as soon as GW19 entered the horizon while
    H=3 held them. Under the gate every horizon now holds.
    """
    windows = windows_from_opportunities(
        _opps({"bboost": [0.0] * 6, "freehit": _LIVE_FH}, _LIVE_WEEKS),
        as_of_gw=14,
        short_horizon=short_horizon,
        rules=_FIRST,
        thresholds=_hold_all(("bboost", "freehit"), _LIVE_WEEKS),
    )
    assert windows.forced == {}
    assert windows.allowed == {"bboost": frozenset(), "freehit": frozenset()}
    assert windows.no_chip >= set(_LIVE_WEEKS[:short_horizon])


def test_gated_window_packs_once_chips_match_weeks_left() -> None:
    """GW18, BB + FH left, two weeks left: held chips are packed by points."""
    weeks = [18, 19]
    windows = windows_from_opportunities(
        _opps({"bboost": [0.0, 0.0], "freehit": _LIVE_FH[-2:]}, weeks),
        as_of_gw=18,
        short_horizon=3,
        rules=_FIRST,
        thresholds=_hold_all(("bboost", "freehit"), weeks),
    )
    assert windows.forced == {
        "freehit": frozenset({19}),
        "bboost": frozenset({18}),
    }


def test_gated_run_still_packs_a_window_holding_only_wildcard() -> None:
    """Wildcard is not gated, so its window keeps the stop-in-horizon trigger."""
    windows = windows_from_opportunities(
        _opps({"wildcard": [0.0] * 6}, _LIVE_WEEKS),
        as_of_gw=14,
        short_horizon=7,
        rules=_FIRST,
        thresholds=_hold_all(("bboost", "freehit"), _LIVE_WEEKS),
    )
    assert windows.forced == {}
    assert windows.must_use == {"wildcard": frozenset(_LIVE_WEEKS)}


def test_no_force_play_leaves_scarce_gated_window_unforced() -> None:
    weeks = [18, 19]
    windows = windows_from_opportunities(
        _opps({"bboost": [0.0, 0.0], "freehit": _LIVE_FH[-2:]}, weeks),
        as_of_gw=18,
        short_horizon=3,
        rules=_FIRST,
        force_play=False,
        thresholds=_hold_all(("bboost", "freehit"), weeks),
    )
    assert windows.forced == {}
    assert windows.no_chip >= set(weeks)


def test_force_play_two_chips_wanting_one_week_take_higher_total() -> None:
    """BB peaks on GW18, but TC there plus BB on GW19 sums higher (8+9 > 10+1)."""
    weeks = [18, 19]
    opps = _opps({"bboost": [10.0, 9.0], "3xc": [8.0, 1.0]}, weeks)
    windows = windows_from_opportunities(
        opps, as_of_gw=18, short_horizon=2, rules=_FIRST
    )
    assert windows.forced == {"3xc": frozenset({18}), "bboost": frozenset({19})}
    score_at = {(row.chip, row.gameweek): row.score for row in opps}
    # The old greedy rule gave BB its peak and TC the scraps.
    assert _last_n_rule(_grants(("bboost", "3xc")), weeks, score_at) == {
        ChipGrant(name="bboost", window="first"): 18,
        ChipGrant(name="3xc", window="first"): 19,
    }


def test_force_play_scarce_chips_fill_every_remaining_week() -> None:
    """GW16, H=1: four chips for four weeks pack although GW19 is far."""
    weeks = [16, 17, 18, 19]
    opps = _opps(
        {
            "bboost": [1.0, 9.0, 1.0, 1.0],
            "3xc": [2.0, 2.0, 2.0, 7.0],
            "freehit": [6.0, 1.0, 1.0, 1.0],
            "wildcard": [0.0, 0.0, 0.0, 0.0],
        },
        weeks,
    )
    windows = windows_from_opportunities(
        opps, as_of_gw=16, short_horizon=1, rules=_FIRST
    )
    assert windows.forced == {
        "freehit": frozenset({16}),
        "bboost": frozenset({17}),
        "wildcard": frozenset({18}),
        "3xc": frozenset({19}),
    }


def test_force_play_single_remaining_week_takes_best_chip() -> None:
    weeks = [19]
    best = windows_from_opportunities(
        _opps({"bboost": [1.0], "freehit": [3.0]}, weeks),
        as_of_gw=19,
        short_horizon=1,
        rules=_FIRST,
    )
    assert best.forced == {"freehit": frozenset({19})}
    tied = windows_from_opportunities(
        _opps({"bboost": [0.0], "freehit": [0.0]}, weeks),
        as_of_gw=19,
        short_horizon=1,
        rules=_FIRST,
    )
    assert tied.forced == {"bboost": frozenset({19})}


def test_force_play_ranks_points_before_wildcard_heuristic() -> None:
    """Gated FH (points) and WC (heuristic) are never summed together.

    WC's heuristic 50 on GW18 would buy that week from FH in a plain sum
    (50 + 5 > 6 + 0); with FH in points it keeps its better week.
    """
    weeks = [18, 19]
    opps = _opps({"freehit": [6.0, 5.0], "wildcard": [50.0, 0.0]}, weeks)
    gated = windows_from_opportunities(
        opps,
        as_of_gw=18,
        short_horizon=2,
        rules=_FIRST,
        thresholds=_hold_all(("freehit",), weeks),
    )
    assert gated.forced == {"freehit": frozenset({18}), "wildcard": frozenset({19})}
    ungated = windows_from_opportunities(
        opps, as_of_gw=18, short_horizon=2, rules=_FIRST
    )
    assert ungated.forced == {"wildcard": frozenset({18}), "freehit": frozenset({19})}


@pytest.mark.parametrize("n_chips", [1, 2, 3, 4])
@pytest.mark.parametrize("n_weeks", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("score", [0.0, 2.5])
def test_best_packing_with_all_ties_matches_last_n_rule(
    n_chips: int, n_weeks: int, score: float
) -> None:
    """Identity: equal scores reproduce the old last-n mapping exactly."""
    grants = _grants(_ORDER[:n_chips])
    weeks = list(range(20 - n_weeks, 20))
    score_at = {(grant.name, gw): score for grant in grants for gw in weeks}
    expected = _last_n_rule(grants, weeks, score_at)
    assert _best_packing(grants, weeks, score_at, frozenset()) == expected
    assert _best_packing(grants, weeks, score_at, frozenset(grants)) == expected


@settings(max_examples=60, deadline=None)
@given(data=st.data())
def test_best_packing_is_matching_no_worse_than_last_n(data: st.DataObject) -> None:
    """Kind guard (bug:calc): valid one-per-week matching, total >= old rule."""
    chips = data.draw(
        st.lists(st.sampled_from(_ORDER), min_size=1, max_size=4, unique=True)
    )
    grants = _grants(sorted(chips, key=_ORDER.index))
    n_weeks = data.draw(st.integers(1, 7))
    weeks = list(range(20 - n_weeks, 20))
    values = st.sampled_from([0.0, 1.0, 2.5, 5.8, 8.1])
    score_at = {(grant.name, gw): data.draw(values) for grant in grants for gw in weeks}
    plan = _best_packing(grants, weeks, score_at, frozenset())
    assert len(plan) == min(len(grants), len(weeks))
    assert set(plan) <= set(grants)
    assert len(set(plan.values())) == len(plan)
    assert set(plan.values()) <= set(weeks)

    def total(chosen: dict[ChipGrant, int]) -> float:
        return math.fsum(score_at[(grant.name, gw)] for grant, gw in chosen.items())

    assert total(plan) >= total(_last_n_rule(grants, weeks, score_at))
