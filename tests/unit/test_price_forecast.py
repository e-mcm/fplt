"""Within-horizon list-price forecasts and plan wiring."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import polars as pl
import pytest

from fplt.data.pit import PITView
from fplt.optimise.price_forecast import (
    forecast_list_prices,
    pit_deadline_prices,
)
from fplt.optimise.prices import (
    fpl_selling_price,
    list_price_matrix,
    sell_price_matrix,
)
from fplt.optimise.state import OwnedPlayer
from fplt.types import GWKey


def test_flat_forecast_copies_as_of() -> None:
    frame = forecast_list_prices({1: 50, 2: 80}, horizon=3, method="flat")
    assert frame.height == 6
    assert set(frame.filter(pl.col("step") == 0)["list_price"].to_list()) == {50, 80}
    assert set(frame.filter(pl.col("step") == 2)["list_price"].to_list()) == {50, 80}


def test_mean_gw_delta_accumulates_rounded_steps() -> None:
    history = pl.DataFrame(
        {
            "player_key": [1, 1, 1, 2, 2, 2],
            "gw": [1, 2, 3, 1, 2, 3],
            "list_price": [50, 52, 54, 80, 80, 79],
        }
    )
    frame = forecast_list_prices(
        {1: 54, 2: 79},
        horizon=3,
        method="mean_gw_delta",
        deadline_prices=history,
        delta_lookback=2,
    )
    by = {
        (int(key), int(step)): int(price)
        for key, step, price in frame.select(
            "player_key", "step", "list_price"
        ).iter_rows()
    }
    # Player 1: last two deltas +2,+2 → mean 2; steps 0/1/2 → 54/56/58.
    assert by[(1, 0)] == 54
    assert by[(1, 1)] == 56
    assert by[(1, 2)] == 58
    # Player 2: last two deltas 0,-1 → mean -0.5; 79 / 79 / 78.
    assert by[(2, 0)] == 79
    assert by[(2, 1)] == 78  # round(79 - 0.5) = 78
    assert by[(2, 2)] == 78  # round(79 - 1.0) = 78


def test_mean_gw_delta_without_history_is_flat() -> None:
    frame = forecast_list_prices(
        {7: 45}, horizon=2, method="mean_gw_delta", deadline_prices=None
    )
    assert frame["list_price"].to_list() == [45, 45]


def test_forecast_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="horizon"):
        forecast_list_prices({1: 40}, horizon=0)
    with pytest.raises(ValueError, match="as_of_prices"):
        forecast_list_prices({}, horizon=1)
    with pytest.raises(ValueError, match="unknown price forecast method"):
        forecast_list_prices({1: 40}, horizon=1, method="magic")  # type: ignore[arg-type]


def test_simulate_decisions_mean_gw_delta_requires_store() -> None:
    from fplt.optimise.decisions import simulate_decisions
    from fplt.optimise.state import SquadState

    with pytest.raises(ValueError, match="DataStore"):
        simulate_decisions(
            pl.DataFrame(
                {
                    "gw": [1],
                    "player_key": [1],
                    "position": ["MID"],
                    "team_key": [1],
                    "price": [45],
                }
            ),
            pl.DataFrame(
                {
                    "as_of_gw": [1],
                    "target_gw": [1],
                    "player_key": [1],
                    "xpts": [1.0],
                }
            ),
            pl.DataFrame(
                {
                    "gw": [1],
                    "player_key": [1],
                    "actual_pts": [1],
                    "actual_minutes": [90],
                }
            ),
            SquadState(bank=1000, free_transfers=1, ft_bank_cap=2, owned=[]),
            model_id="toy",
            season="2025-26",
            gameweeks=[1],
            horizon=1,
            price_forecast_method="mean_gw_delta",
            store=None,
        )


def test_list_price_matrix_none_matches_flat() -> None:
    keys = [1, 2]
    as_of = {1: 50, 2: 60}
    flat = forecast_list_prices(as_of, horizon=2, method="flat")
    left = list_price_matrix(keys, 2, as_of, price_forecast=None)
    right = list_price_matrix(keys, 2, as_of, price_forecast=flat)
    assert left.tolist() == right.tolist() == [[50.0, 60.0], [50.0, 60.0]]


def test_list_price_matrix_rejects_step0_mismatch() -> None:
    forecast = pl.DataFrame(
        {
            "player_key": [1, 1],
            "step": [0, 1],
            "list_price": [51, 52],
        }
    )
    with pytest.raises(ValueError, match="step 0"):
        list_price_matrix([1], 2, {1: 50}, price_forecast=forecast)


def test_sell_price_matrix_applies_sell_on_per_step() -> None:
    list_prices = list_price_matrix(
        [1, 2],
        2,
        {1: 50, 2: 80},
        price_forecast=pl.DataFrame(
            {
                "player_key": [1, 1, 2, 2],
                "step": [0, 1, 0, 1],
                "list_price": [50, 60, 80, 70],
            }
        ),
    )
    owned = [OwnedPlayer(player_key=1, purchase_price=50, selling_price=50)]
    sell = sell_price_matrix(list_prices, owned, {1: 0, 2: 1})
    assert sell[0, 0] == float(fpl_selling_price(50, 50))
    assert sell[1, 0] == float(fpl_selling_price(50, 60))
    assert sell[0, 1] == 80.0
    assert sell[1, 1] == 70.0


class _MemorySource:
    """Minimal table source for PIT deadline-price tests."""

    def __init__(self, tables: dict[str, pl.DataFrame], deadlines: dict[int, datetime]):
        self._tables = tables
        self._deadlines = deadlines

    def table(self, name: str) -> pl.LazyFrame:
        return self._tables[name].lazy()

    def replace_table(self, name: str, frame: pl.DataFrame) -> None:
        """Swap a table in place (tests re-stage snapshots)."""
        self._tables[name] = frame

    def get_table(self, name: str) -> pl.DataFrame:
        """Return the eager table."""
        return self._tables[name]

    def deadline(self, gw: GWKey) -> datetime:
        return self._deadlines[gw.gw]


def test_pit_deadline_prices_hides_future_snapshots() -> None:
    t0 = datetime(2025, 8, 1, 12, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=7)
    t2 = t0 + timedelta(days=14)
    source = _MemorySource(
        {
            "gameweeks": pl.DataFrame(
                {
                    "season": ["2025-26", "2025-26", "2025-26"],
                    "gw": [1, 2, 3],
                    "deadline_time": [t0, t1, t2],
                    "available_at": [t0, t1, t2],
                }
            ),
            "player_status": pl.DataFrame(
                {
                    "season": ["2025-26"] * 4,
                    "player_key": [1, 1, 1, 1],
                    "price": [50, 51, 52, 99],
                    "available_at": [
                        t0 - timedelta(hours=1),
                        t1 - timedelta(hours=1),
                        t1 + timedelta(hours=1),  # after GW2 deadline
                        t2 - timedelta(hours=1),  # future vs as_of GW2
                    ],
                    "status": ["a"] * 4,
                    "news": [""] * 4,
                    "news_added": [None] * 4,
                    "ep_next": [None] * 4,
                    "chance_of_playing": [None] * 4,
                    "chance_of_playing_this_round": [None] * 4,
                    "penalties_order": [None] * 4,
                    "source": ["test"] * 4,
                }
            ),
        },
        {1: t0, 2: t1, 3: t2},
    )
    view = PITView(as_of=GWKey("2025-26", 2), cutoff=t1, _source=source)
    prices = pit_deadline_prices(view)
    # As-of GW2: only deadlines ≤ t1; GW2 price is 51 (pre-deadline), not 52/99.
    assert prices.sort("gw")["list_price"].to_list() == [50, 51]
    assert prices["gw"].to_list() == [1, 2]


def test_plan_squad_price_forecast_none_matches_flat() -> None:
    from fplt.optimise.plan import plan_squad
    from fplt.optimise.squad import select_squad
    from fplt.optimise.state import SquadState

    base = _candidate_pool()
    selected = select_squad(base.with_columns(pl.lit(1.0).alias("xpts"))).players
    owned = [
        OwnedPlayer(
            player_key=int(key),
            purchase_price=int(price),
            selling_price=int(price),
        )
        for key, price in selected.select("player_key", "price").iter_rows()
    ]
    state = SquadState(
        bank=0,
        free_transfers=1,
        ft_bank_cap=2,
        hit_cost=4,
        decay=1.0,
        bench_weight=0.0,
        owned=owned,
    )
    keys = base["player_key"].to_list()
    owned_keys = {int(k) for k in selected["player_key"]}
    points = pl.DataFrame(
        {
            "player_key": keys * 2,
            "step": [0] * len(keys) + [1] * len(keys),
            "xpts": [1.0 if key in owned_keys else 0.0 for key in keys] * 2,
        }
    )
    flat = forecast_list_prices(
        {int(k): int(p) for k, p in base.select("player_key", "price").iter_rows()},
        horizon=2,
        method="flat",
    )
    control = plan_squad(
        base, points, state, initial=False, horizon=2, prune=False, lineup_reopt=False
    )
    treatment = plan_squad(
        base,
        points,
        state,
        initial=False,
        horizon=2,
        prune=False,
        lineup_reopt=False,
        price_forecast=flat,
    )
    assert control.picks.sort(["step", "player_key"]).equals(
        treatment.picks.sort(["step", "player_key"])
    )


def test_plan_squad_forecast_rise_funds_later_buy() -> None:
    """Predicted step-1 sell-on can fund a buy that step-0 cash cannot."""
    from fplt.optimise.plan import plan_squad
    from fplt.optimise.squad import select_squad
    from fplt.optimise.state import SquadState

    base = _candidate_pool()
    selected = select_squad(base.with_columns(pl.lit(1.0).alias("xpts"))).players
    sell_key = int(selected.filter(pl.col("position") == "MID")["player_key"][0])
    sell_team = int(selected.filter(pl.col("player_key") == sell_key)["team_key"][0])
    purchase = 45
    # Step 0 list 45 → sell 45; step 1 list 55 → sell-on 50.
    replacement_key = 9001
    candidates = pl.concat(
        [
            base,
            pl.DataFrame(
                {
                    "player_key": [replacement_key],
                    "position": ["MID"],
                    "team_key": [sell_team + 50],
                    "price": [50],
                }
            ),
        ]
    )
    owned_keys = {int(key) for key in selected["player_key"].to_list()}
    owned = [
        OwnedPlayer(
            player_key=int(key),
            purchase_price=purchase,
            selling_price=purchase,
        )
        for key in owned_keys
    ]
    state = SquadState(
        bank=0,
        free_transfers=2,
        ft_bank_cap=2,
        hit_cost=4,
        decay=1.0,
        bench_weight=0.0,
        owned=owned,
    )
    # Prefer keeping everyone at step 0; at step 1 the risen sell + replacement wins.
    rows: list[dict[str, object]] = []
    for step in (0, 1):
        for key in candidates["player_key"].to_list():
            if key == replacement_key:
                xpts = 0.0 if step == 0 else 30.0
            elif key == sell_key:
                xpts = 1.0 if step == 0 else 0.0
            elif key in owned_keys:
                xpts = 1.0
            else:
                xpts = 0.0
            rows.append({"player_key": key, "step": step, "xpts": xpts})
    points = pl.DataFrame(rows)
    as_of = {
        int(key): int(price)
        for key, price in candidates.select("player_key", "price").iter_rows()
    }
    forecast_rows: list[dict[str, int]] = []
    for key, price in as_of.items():
        forecast_rows.append({"player_key": key, "step": 0, "list_price": price})
        step1 = 55 if key == sell_key else price
        forecast_rows.append({"player_key": key, "step": 1, "list_price": step1})
    forecast = pl.DataFrame(forecast_rows)

    # Without forecast, selling at 45 cannot buy the 50 replacement.
    flat_plan = plan_squad(
        candidates,
        points,
        state,
        initial=False,
        horizon=2,
        prune=False,
        lineup_reopt=False,
    )
    flat_bought = set(
        flat_plan.picks.filter((pl.col("step") == 1) & pl.col("bought"))[
            "player_key"
        ].to_list()
    )
    assert replacement_key not in flat_bought

    risen = plan_squad(
        candidates,
        points,
        state,
        initial=False,
        horizon=2,
        prune=False,
        lineup_reopt=False,
        price_forecast=forecast,
    )
    step1 = risen.picks.filter(pl.col("step") == 1)
    bought = set(step1.filter(pl.col("bought"))["player_key"].to_list())
    sold = set(step1.filter(pl.col("sold"))["player_key"].to_list())
    assert sell_key in sold
    assert replacement_key in bought


def _candidate_pool() -> pl.DataFrame:
    rows: list[dict[str, object]] = []
    key = 1
    for position, count in (("GK", 4), ("DEF", 10), ("MID", 10), ("FWD", 6)):
        for index in range(count):
            rows.append(
                {
                    "player_key": key,
                    "position": position,
                    "team_key": (index % 5) + 1,
                    "price": 45,
                }
            )
            key += 1
    return pl.DataFrame(rows)


def _status_source(
    rows: list[tuple[int, int, datetime]], deadlines: list[datetime]
) -> tuple[_MemorySource, datetime]:
    """Build a source from (player_key, price, available_at) rows."""
    n = len(rows)
    status = pl.DataFrame(
        {
            "season": ["2026-27"] * n,
            "player_key": [r[0] for r in rows],
            "price": [r[1] for r in rows],
            "available_at": [r[2] for r in rows],
            "status": ["a"] * n,
            "news": [""] * n,
            "news_added": [None] * n,
            "ep_next": [None] * n,
            "chance_of_playing": [None] * n,
            "chance_of_playing_this_round": [None] * n,
            "penalties_order": [None] * n,
            "source": ["test"] * n,
        }
    )
    gws = pl.DataFrame(
        {
            "season": ["2026-27"] * len(deadlines),
            "gw": list(range(1, len(deadlines) + 1)),
            "deadline_time": deadlines,
            "available_at": deadlines,
        }
    )
    source = _MemorySource(
        {"gameweeks": gws, "player_status": status},
        {i + 1: d for i, d in enumerate(deadlines)},
    )
    return source, deadlines[-1]


def _reference_deadline_prices(
    rows: list[tuple[int, int, datetime]], deadlines: list[datetime]
) -> dict[tuple[int, int], int]:
    """Brute-force latest price at or before each deadline."""
    out: dict[tuple[int, int], int] = {}
    for key in {r[0] for r in rows}:
        mine = sorted((r for r in rows if r[0] == key), key=lambda r: r[2])
        for gw, deadline in enumerate(deadlines, start=1):
            seen = [r for r in mine if r[2] <= deadline]
            if seen:
                out[(key, gw)] = seen[-1][1]
    return out


def test_pit_deadline_prices_matches_bruteforce_with_many_snapshots() -> None:
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deadlines = [t0 + timedelta(days=7 * i) for i in range(4)]
    rows = [
        (
            key,
            50 + (key + snap // 7) % 5,
            t0 - timedelta(days=1) + timedelta(hours=snap),
        )
        for key in range(1, 6)
        for snap in range(0, 24 * 21, 3)
        # Player 5 first appears after the GW1 deadline: no GW1 row for them.
        if key != 5 or snap > 24 * 8
    ]
    source, cutoff = _status_source(rows, deadlines)
    view = PITView(as_of=GWKey("2026-27", 4), cutoff=cutoff, _source=source)
    got = {
        (int(k), int(g)): int(p)
        for k, g, p in pit_deadline_prices(view)
        .select("player_key", "gw", "list_price")
        .iter_rows()
    }
    assert got == _reference_deadline_prices(rows, deadlines)
    assert (5, 1) not in got


def test_pit_deadline_prices_no_snapshot_before_any_deadline_is_empty() -> None:
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    source, cutoff = _status_source([(1, 50, t0 + timedelta(days=3))], [t0])
    view = PITView(as_of=GWKey("2026-27", 1), cutoff=cutoff, _source=source)
    prices = pit_deadline_prices(view)
    assert prices.is_empty()
    assert prices.columns == ["player_key", "gw", "list_price", "deadline_time"]


def test_pit_deadline_prices_does_not_cross_join_snapshots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: snapshots x deadlines cross join OOM-killed the ops runner.

    Live ops stages a ``player_status`` snapshot per tick, so the table grows
    without bound. The intermediate frame must stay at players x deadlines.
    """
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deadlines = [t0 + timedelta(days=7 * i) for i in range(6)]
    players, snaps = 40, 300
    rows = [
        (key, 50, t0 + timedelta(minutes=15 * s))
        for s in range(snaps)
        for key in range(players)
    ]
    source, cutoff = _status_source(rows, deadlines)
    view = PITView(as_of=GWKey("2026-27", 6), cutoff=cutoff, _source=source)
    heights: list[int] = []
    original = pl.DataFrame.join

    def spy(self: pl.DataFrame, other: pl.DataFrame, *args: Any, **kwargs: Any) -> Any:
        out = original(self, other, *args, **kwargs)
        if kwargs.get("how") == "cross":
            heights.append(out.height)
        return out

    monkeypatch.setattr(pl.DataFrame, "join", spy)
    prices = pit_deadline_prices(view)
    assert prices.height == players * len(deadlines)
    assert heights
    assert max(heights) <= players * len(deadlines)


def test_pit_deadline_prices_last_n_keeps_most_recent_deadlines() -> None:
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deadlines = [t0 + timedelta(days=7 * i) for i in range(5)]
    rows = [(1, 50 + i, d - timedelta(hours=1)) for i, d in enumerate(deadlines)]
    source, cutoff = _status_source(rows, deadlines)
    view = PITView(as_of=GWKey("2026-27", 5), cutoff=cutoff, _source=source)
    full = pit_deadline_prices(view)
    tail = pit_deadline_prices(view, last_n=2)
    assert tail["gw"].to_list() == [4, 5]
    assert tail.equals(full.filter(pl.col("gw") >= 4))


def test_pit_deadline_prices_last_n_rejects_non_positive() -> None:
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    source, cutoff = _status_source([(1, 50, t0)], [t0])
    view = PITView(as_of=GWKey("2026-27", 1), cutoff=cutoff, _source=source)
    with pytest.raises(ValueError, match="last_n"):
        pit_deadline_prices(view, last_n=0)


def test_pit_deadline_prices_collapses_repeated_snapshots_losslessly() -> None:
    """Regression: the whole snapshot history was materialised per plan."""
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deadlines = [t0 + timedelta(days=7 * i) for i in range(4)]
    rows = [
        (
            key,
            50 + (snap // 200) % 3,
            t0 - timedelta(days=1) + timedelta(minutes=15 * snap),
        )
        for key in range(1, 4)
        for snap in range(0, 2000)
    ]
    source, cutoff = _status_source(rows, deadlines)
    view = PITView(as_of=GWKey("2026-27", 4), cutoff=cutoff, _source=source)
    got = {
        (int(k), int(g)): int(p)
        for k, g, p in pit_deadline_prices(view)
        .select("player_key", "gw", "list_price")
        .iter_rows()
    }
    assert got == _reference_deadline_prices(rows, deadlines)


def test_pit_deadline_prices_dedupes_snapshotted_gameweeks() -> None:
    """Regression: ``gameweeks`` is staged per snapshot (3133 rows live).

    ``last_n`` must count gameweeks, not snapshot rows, and the newest
    PIT-visible deadline per gameweek wins.
    """
    t0 = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deadlines = [t0 + timedelta(days=7 * i) for i in range(5)]
    rows = [(1, 50 + i, d - timedelta(hours=1)) for i, d in enumerate(deadlines)]
    source, cutoff = _status_source(rows, deadlines)
    gws = source.get_table("gameweeks")
    # Re-stage every gameweek 50 times (one row per tick).
    many = pl.concat(
        [
            gws.with_columns(
                (pl.col("available_at") - pl.duration(minutes=15 * k)).alias(
                    "available_at"
                )
            )
            for k in range(50)
        ]
    )
    source.replace_table("gameweeks", many)
    view = PITView(as_of=GWKey("2026-27", 5), cutoff=cutoff, _source=source)
    prices = pit_deadline_prices(view, last_n=2)
    assert prices["gw"].to_list() == [4, 5]
    assert pit_deadline_prices(view).height == len(deadlines)
