"""Free Hit capture: how well a chip policy timed its Free Hit (opt-in).

``chip_capture`` (``fplt.optimise.chip_timing``) measures Bench Boost and
Triple Captain on the ledger alone. A Free Hit needs a re-solve, so this
module asks, for each ledger week of a Free Hit window: what would a Free
Hit have gained here? The week's gain is the realised score of the best
legal fifteen by that deadline's forecasts minus the realised score of the
permanent fifteen. ``capture`` is then the played week's gain over the best
week's, as for the other chips.

Approximations (see ``docs/design.md`` §5.5.1):

* The budget is the list-price value of the permanent fifteen at the
  deadline. The ledger has no bank or selling prices.
* The counterfactual squad is the exact ``feasible_free_hit_squad`` solve on
  the deadline forecasts (``as_of_gw == target_gw``, as
  ``chip_gain_series`` reads them). Its bench is a cheapest legal fill;
  XI, captain, vice and bench order are then chosen by forecast
  (``select_lineup_expected``).
* In the week the policy played Free Hit the ledger holds only the
  one-week squad, so the permanent fifteen is the kept fifteen of the last
  earlier non-Free-Hit ledger week, with its lineup chosen by forecast. Every
  other week uses the ledger's own lineup.
* Both squads are scored with ``score_gameweek`` (autosubs, captain, double
  gameweeks summed), no chip and no hit. A player with no realised row that
  week did not play (0 points, 0 minutes), so a blanking starter is
  autosubbed.
* The squad path is held fixed: later weeks do not change with the Free Hit.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from fplt.backtest.ledger import read_predictions
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.optimise.actuals_guard import require_realised_points
from fplt.optimise.chip_timing import spanned_windows
from fplt.optimise.decisions import (
    actual_rows_from_ledger,
    candidates_as_of,
    prediction_rows_from_ledger,
)
from fplt.optimise.free_hit_gain import FreeHitMarket, feasible_free_hit_squad
from fplt.optimise.lineup import select_lineup_expected
from fplt.optimise.realised import resolve_chip, score_gameweek
from fplt.schemas.attainable import FreeHitCaptureSchema
from fplt.scoring.chips import ChipRules
from fplt.types import GWKey
from fplt.utils.frames import require_dataframe

__all__ = [
    "FreeHitCaptureError",
    "free_hit_capture",
    "free_hit_capture_from_data",
]

_FREE_HIT = "freehit"
_LINEUP = ["player_key", "position", "in_xi", "captain", "vice"]
_REQUIRED = frozenset({"model_id", "season", "gw", "bought", "sold", "chip", *_LINEUP})
_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.Utf8(),
    "season": pl.Utf8(),
    "chip": pl.Utf8(),
    "window": pl.Utf8(),
    "held": pl.Boolean(),
    "played_gw": pl.Int64(),
    "gain_at_played": pl.Int64(),
    "best_gw": pl.Int64(),
    "best_gain": pl.Int64(),
    "capture": pl.Float64(),
    "actual_gain_at_played": pl.Int64(),
}


class FreeHitCaptureError(ValueError):
    """Free Hit capture lacks forecasts, realised points, prices or clubs."""


class _Week:
    """One deadline's forecasts, realised points and market."""

    def __init__(
        self,
        gw: int,
        forecasts: pl.DataFrame,
        actuals: pl.DataFrame,
        candidates: pl.DataFrame,
        where: str,
    ) -> None:
        self.where = f"{where} GW{gw}"
        self.xpts = dict(
            forecasts.filter((pl.col("as_of_gw") == gw) & (pl.col("target_gw") == gw))
            .select("player_key", "xpts")
            .iter_rows()
        )
        self.realised = {
            key: (pts, mins)
            for key, pts, mins in actuals.filter(pl.col("gw") == gw)
            .select("player_key", "actual_pts", "actual_minutes")
            .iter_rows()
        }
        pool = candidates.filter(pl.col("gw") == gw)
        self.positions = dict(pool.select("player_key", "position").iter_rows())
        self.clubs = dict(pool.select("player_key", "team_key").iter_rows())
        self.prices = dict(pool.select("player_key", "price").iter_rows())
        for name, found in (
            ("forecasts made at the deadline", self.xpts),
            ("realised points", self.realised),
            ("candidates (prices, clubs)", self.prices),
        ):
            if not found:
                raise FreeHitCaptureError(f"{self.where}: no {name}")

    def score(self, lineup: pl.DataFrame) -> int:
        """Realised points of a fifteen with its lineup (no chip, no hit)."""
        rows = [self.realised.get(key, (0, 0)) for key in lineup["player_key"]]
        return score_gameweek(
            lineup.select(_LINEUP).with_columns(
                pl.Series("actual_pts", [pts for pts, _ in rows], dtype=pl.Int64),
                pl.Series("actual_minutes", [m for _, m in rows], dtype=pl.Int64),
            ),
            hit=0.0,
            chip=None,
        )

    def lineup(self, keys: list[int]) -> pl.DataFrame:
        """Forecast-best XI, armbands and bench order of a fifteen."""
        missing = [key for key in keys if key not in self.positions]
        if missing:
            raise FreeHitCaptureError(f"{self.where}: no position for {missing}")
        squad = pl.DataFrame(
            {
                "player_key": keys,
                "position": [self.positions[key] for key in keys],
                "xpts": [float(self.xpts.get(key, 0.0)) for key in keys],
            },
            schema={"player_key": pl.Int64, "position": pl.Utf8, "xpts": pl.Float64},
        )
        return select_lineup_expected(squad).players

    def best_squad(self, permanent: list[int]) -> pl.DataFrame:
        """Best legal fifteen within the permanent fifteen's list-price value."""
        unpriced = [
            key for key in permanent if key not in self.prices or key not in self.clubs
        ]
        if unpriced:
            raise FreeHitCaptureError(f"{self.where}: no price or club for {unpriced}")
        market = FreeHitMarket(
            prices=self.prices,
            clubs=self.clubs,
            selling={key: self.prices[key] for key in permanent},
            bank=0,
        )
        pool = [key for key in self.xpts if key in self.positions]
        chosen = feasible_free_hit_squad(
            self.xpts, self.positions, owned=permanent, pool=pool, market=market
        )
        return self.lineup(list(chosen.squad))


def free_hit_capture(
    decisions: pl.DataFrame,
    rules: ChipRules,
    *,
    forecasts: pl.DataFrame,
    actuals: pl.DataFrame,
    candidates: pl.DataFrame,
) -> pl.DataFrame:
    """Return the share of each Free Hit grant's best week the policy captured.

    For each model × Free Hit window, every eligible ledger week gets a
    counterfactual gain (module docstring). Eligible weeks are the window's
    ledger weeks minus the draft and, when ``rules.one_chip_per_gameweek``
    holds, weeks where another chip was played. ``capture`` follows
    ``chip_capture``: 0 when held and expired unplayed, null when not held
    (``spanned_windows``) or the best gain is not positive. A window with no
    eligible week gives no row.

    Args:
        decisions: ``DecisionSchema`` rows for one season (one or more model
            ids sharing ``forecasts``).
        rules: The season's ``ChipRules``.
        forecasts: ``as_of_gw``, ``target_gw``, ``player_key``, ``xpts``
            (``prediction_rows_from_ledger``).
        actuals: ``gw``, ``player_key``, ``actual_pts``, ``actual_minutes``
            (``actual_rows_from_ledger``).
        candidates: ``CandidateSchema`` rows plus ``gw`` (``candidates_as_of``
            per deadline).

    Returns:
        A frame matching ``FreeHitCaptureSchema``.

    Raises:
        FreeHitCaptureError: An eligible week has no forecasts, realised
            points or candidates, a squad player has no price, club or
            position, or a played Free Hit has no earlier ledger week.
        FreeHitInfeasibleError: A permanent fifteen that is itself illegal
            and no legal fifteen within its value (``feasible_free_hit_squad``).
        ValueError: Columns are missing, several seasons, or Free Hit played
            twice in a window or outside every window that grants it.
    """
    missing = _REQUIRED - set(decisions.columns)
    if missing:
        raise ValueError(f"decisions missing columns: {sorted(missing)}")
    seasons = sorted(decisions["season"].unique().to_list())
    if len(seasons) > 1:
        raise ValueError(f"free_hit_capture needs one season, got {seasons}")
    windows = {window.id: window for window in rules.windows}
    granted = [
        windows[w]
        for w in dict.fromkeys(g.window for g in rules.grants if g.name == _FREE_HIT)
    ]
    rows: list[dict[str, object]] = []
    for model_id in sorted(decisions["model_id"].unique().to_list()):
        policy = decisions.filter(pl.col("model_id") == model_id)
        weeks = {
            int(gw): part.sort("player_key") for (gw,), part in policy.group_by("gw")
        }
        played = {gw: resolve_chip(part, None) for gw, part in weeks.items()}
        plays = sorted(gw for gw, chip in played.items() if chip == _FREE_HIT)
        for gw in plays:
            if not any(w.start_event <= gw <= w.stop_event for w in granted):
                raise ValueError(
                    f"model_id={model_id} played freehit in gw={gw}, "
                    "outside every chip window that grants it"
                )
        held = spanned_windows(list(weeks), rules)
        where = f"{model_id} {seasons[0]}"
        for window in granted:
            in_window = [
                gw
                for gw in sorted(weeks)
                if window.start_event <= gw <= window.stop_event
            ]
            window_plays = [gw for gw in in_window if gw in plays]
            if len(window_plays) > 1:
                raise ValueError(
                    f"freehit played {len(window_plays)} times in one window: "
                    f"gws {window_plays}"
                )
            eligible = [
                gw
                for gw in in_window
                if not _is_draft(weeks[gw])
                and not (
                    rules.one_chip_per_gameweek and played[gw] not in (None, _FREE_HIT)
                )
            ]
            if not eligible:
                continue
            gains: dict[int, int] = {}
            actual = None
            for gw in eligible:
                week = _Week(gw, forecasts, actuals, candidates, where)
                kept = weeks[gw].filter(~pl.col("sold"))
                if played[gw] == _FREE_HIT:
                    base = week.lineup(_permanent(weeks, played, gw, where))
                    actual = week.score(kept) - week.score(base)
                else:
                    base = kept
                keys = [int(key) for key in base["player_key"]]
                gains[gw] = week.score(week.best_squad(keys)) - week.score(base)
            best_gw = min(gains, key=lambda gw: (-gains[gw], gw))
            played_gw = window_plays[0] if window_plays else None
            gain = None if played_gw is None else gains[played_gw]
            is_held = window.id in held
            capture = (
                None
                if not is_held or gains[best_gw] <= 0
                else (gain or 0) / gains[best_gw]
            )
            rows.append(
                {
                    "model_id": model_id,
                    "season": seasons[0],
                    "chip": _FREE_HIT,
                    "window": window.id,
                    "held": is_held,
                    "played_gw": played_gw,
                    "gain_at_played": gain,
                    "best_gw": best_gw,
                    "best_gain": gains[best_gw],
                    "capture": capture,
                    "actual_gain_at_played": actual,
                }
            )
    frame = pl.DataFrame(rows, schema=_COLUMNS)
    return require_dataframe(FreeHitCaptureSchema.validate(frame))


def _is_draft(week: pl.DataFrame) -> bool:
    """A week whose whole kept fifteen was bought (the GW1 draft)."""
    return week.filter(~pl.col("sold") & ~pl.col("bought")).is_empty()


def _permanent(
    weeks: dict[int, pl.DataFrame],
    played: dict[int, str | None],
    gw: int,
    where: str,
) -> list[int]:
    """Kept fifteen of the last earlier ledger week without a Free Hit."""
    earlier = [g for g in weeks if g < gw and played[g] != _FREE_HIT]
    if not earlier:
        raise FreeHitCaptureError(
            f"{where} GW{gw}: Free Hit played with no earlier ledger week, so "
            "the permanent fifteen is unknown"
        )
    kept = weeks[max(earlier)].filter(~pl.col("sold"))
    return [int(key) for key in kept["player_key"]]


def free_hit_capture_from_data(
    data_dir: Path, decisions: pl.DataFrame, rules: ChipRules, *, season: str
) -> pl.DataFrame:
    """Run ``free_hit_capture`` with inputs read from a data dir.

    Forecasts and realised points come from the prediction ledger
    (``read_predictions``, as ``run_decisions`` reads them) under the
    forecast model id, the ledger id's part before the first ``::`` (arm,
    Wildcard pin and draft seed suffixes dropped). Candidates come from
    ``candidates_as_of`` at each ledger deadline.

    Args:
        data_dir: Root with ``staged/`` and ``runs/`` (or ``ledger/``).
        decisions: ``DecisionSchema`` rows for ``season``.
        rules: The season's ``ChipRules``.
        season: Season of ``decisions``.

    Returns:
        A frame matching ``FreeHitCaptureSchema``.

    Raises:
        FreeHitCaptureError: As ``free_hit_capture``.
        MissingRealisedPointsError: Staged stats show a forecast player
            played a ledger gameweek the prediction ledger has no realised
            points for (``require_realised_points``).
    """
    if decisions.is_empty():
        return free_hit_capture(
            decisions,
            rules,
            forecasts=pl.DataFrame(),
            actuals=pl.DataFrame(),
            candidates=pl.DataFrame(),
        )
    store = DataStore(data_dir)
    pit = PITData(store)
    gameweeks = sorted(int(gw) for gw in decisions["gw"].unique())
    candidates = pl.concat(
        [
            candidates_as_of(pit.view(GWKey(season, gw))).with_columns(
                pl.lit(gw).alias("gw")
            )
            for gw in gameweeks
        ]
    )
    ledger = read_predictions(data_dir)
    stats = store.read("player_fixture_stats")
    forecast_ids = decisions["model_id"].str.split("::").list.first()
    parts: list[pl.DataFrame] = []
    for forecast_id in sorted(forecast_ids.unique().to_list()):
        require_realised_points(
            ledger, stats, model_id=forecast_id, season=season, gameweeks=gameweeks
        )
        parts.append(
            free_hit_capture(
                decisions.filter(forecast_ids == forecast_id),
                rules,
                forecasts=prediction_rows_from_ledger(ledger, forecast_id, season),
                actuals=actual_rows_from_ledger(ledger, forecast_id, season),
                candidates=candidates,
            )
        )
    return require_dataframe(FreeHitCaptureSchema.validate(pl.concat(parts)))
