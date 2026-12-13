"""Kind guard (calc): every free-transfer transition agrees with ``ChipRules``.

``ChipRules.next_free_transfers`` states the rule once. The public-squad
replay, the season simulator's state advance, the plan's reported counts and
the MILP's banking constraints must all give the same next-week count for
every chip, under every season's chip rules.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from fplt.optimise.chip_windows import ChipUseWindows
from fplt.optimise.decisions import _next_free_after_chip
from fplt.optimise.plan import next_free_transfers, plan_squad
from fplt.optimise.public_squad import replay_free_transfers
from fplt.optimise.state import ChipInventory, OwnedPlayer, SquadState
from fplt.scoring import ChipRules
from tests.squad_builder import selected_six_club, six_club_pool

_SEASONS = sorted(
    path.stem
    for path in (Path(__file__).resolve().parents[2] / "configs" / "chips").glob(
        "*.yaml"
    )
)
_CHIPS = (None, "wildcard", "freehit", "bboost", "3xc")
_CAP = 5


def _state(
    free: int, *, owned: list[OwnedPlayer], bank: int = 0, bench_weight: float = 0.0
) -> SquadState:
    return SquadState.model_validate(
        {
            "bank": bank,
            "free_transfers": free,
            "ft_bank_cap": _CAP,
            "hit_cost": 4,
            "decay": 1.0,
            "bench_weight": bench_weight,
            "owned": owned,
        }
    )


def _replayed(rules: ChipRules, free: int, chip: str | None, moves: int) -> int:
    """Replay ``free - 1`` quiet weeks to reach ``free``, then the chip week."""
    current = [{"event": gw, "event_transfers": 0} for gw in range(1, free)]
    current.append({"event": free, "event_transfers": moves})
    chips = [] if chip is None else [{"name": chip, "event": free}]
    return replay_free_transfers(current, chips, ft_bank_cap=_CAP, rules=rules)


def test_seasons_are_discovered() -> None:
    assert "2023-24" in _SEASONS
    assert "2025-26" in _SEASONS


@pytest.mark.parametrize("season", _SEASONS)
def test_replay_and_season_sim_agree_with_chip_rules(season: str) -> None:
    rules = ChipRules.for_season(season)
    for chip in _CHIPS:
        for free in range(1, _CAP + 1):
            for moves in range(7):
                if chip == "freehit" and moves:
                    continue  # a Free Hit makes no permanent moves
                expected = rules.next_free_transfers(
                    free, chip=chip, moves=moves, cap=_CAP
                )
                assert _replayed(rules, free, chip, moves) == expected
                state = _state(free, owned=[])
                sim = _next_free_after_chip(state, chip=chip, moves=moves, rules=rules)
                assert sim == expected
                if chip not in {"wildcard", "freehit"}:
                    assert next_free_transfers(free, moves, _CAP) == expected


def _swap_world() -> tuple[pl.DataFrame, pl.DataFrame, list[OwnedPlayer], int]:
    """Four next-week swaps worth 3 each: taken only with free transfers.

    Week 0: every owned player scores 1000 and each mirror 0; even at the
    small bench weight (0.009 x 1000 > 3), a Wildcard loses by buying a
    mirror early. Week 1: each
    mirror beats its template by 3, less than a 4-point hit, so the solver
    makes exactly as many week-1 moves as it has free transfers, up to four.
    """
    pool = six_club_pool()
    selected = selected_six_club().players
    templates = (
        selected.filter(pl.col("position") != "GK")
        .group_by("position", maintain_order=True)
        .head(2)
        .head(4)
    )
    mirrors = templates.with_columns((pl.col("player_key") + 1000).alias("player_key"))
    candidates = pl.concat(
        [
            pool.select("player_key", "position", "team_key", "price"),
            mirrors.select("player_key", "position", "team_key", "price"),
        ]
    )
    owned_keys = set(selected["player_key"].to_list())
    mirror_keys = set(mirrors["player_key"].to_list())
    rows: list[dict[str, object]] = []
    for key in candidates["player_key"].to_list():
        if key in mirror_keys:
            week0, week1 = 0.0, 4.0
        elif key in owned_keys:
            week0, week1 = 1000.0, 1.0
        else:
            week0, week1 = 0.0, 0.0
        rows.append({"player_key": key, "step": 0, "xpts": week0})
        rows.append({"player_key": key, "step": 1, "xpts": week1})
    owned = [
        OwnedPlayer(player_key=int(key), selling_price=int(price))
        for key, price in selected.select("player_key", "price").iter_rows()
    ]
    bank = 1000 - int(selected["price"].sum())
    return candidates, pl.DataFrame(rows), owned, bank


@pytest.mark.slow
@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    ("chip", "keeps"),
    [
        (None, True),
        ("bboost", True),
        ("wildcard", True),
        ("wildcard", False),
        ("freehit", True),
        ("freehit", False),
    ],
)
def test_milp_banking_agrees_with_chip_rules(
    chip: str | None, keeps: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    rules = ChipRules.for_season("2025-26").model_copy(
        update={
            "wildcard_keeps_free_transfers": keeps,
            "free_hit_keeps_free_transfers": keeps,
        }
    )
    monkeypatch.setattr(ChipRules, "for_season", classmethod(lambda cls, season: rules))
    candidates, points, owned, bank = _swap_world()
    remaining = {"wildcard": 0, "freehit": 0, "bboost": 0, "3xc": 0}
    forced: dict[str, frozenset[int]] = {}
    if chip is not None:
        remaining[chip] = 1
        forced[chip] = frozenset({5})
    state = _state(3, owned=owned, bank=bank, bench_weight=0.009).model_copy(
        update={"chips": ChipInventory(remaining=remaining, played=[])}
    )
    plan = plan_squad(
        candidates,
        points,
        state,
        initial=False,
        horizon=2,
        season="2025-26",
        gameweeks=[5, 6],
        chip_windows=ChipUseWindows(allowed=forced, forced=forced),  # type: ignore[arg-type]
    )
    assert plan.chips == (chip, None)
    week0_moves = plan.picks.filter((pl.col("step") == 0) & pl.col("bought")).height
    if chip in {"wildcard", "freehit"}:
        week0_moves = 0
    after = rules.next_free_transfers(3, chip=chip, moves=week0_moves, cap=_CAP)
    week1_moves = plan.picks.filter((pl.col("step") == 1) & pl.col("bought")).height
    # The MILP's own banking decides how many week-1 swaps are hit-free.
    assert week1_moves == min(4, after)
    assert plan.free_transfers[1] == after
    assert plan.hits[1] == 0.0
