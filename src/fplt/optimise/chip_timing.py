"""Season-level Bench Boost / Triple Captain timing on the policy's own squads.

``component_regret`` only asks which scoring chip was best in the week a chip
was played. This module asks the season question: inside each ``ChipRules``
window, which week would Bench Boost or Triple Captain have added the most
realised points on the fifteen the policy actually owned, and how far was the
week it chose from that best week and from a typical week.

Main caveat: this is a counterfactual on the policy's own squad path. It
ignores that the squad would have differed if the chip had been planned for
another week (for example a bench built for Bench Boost, or a captain bought
for a double gameweek). It measures timing *given the squad*, not the full
value of a different chip plan. Free Hit and Wildcard need re-solves and are
out of scope.
"""

from __future__ import annotations

import polars as pl

from fplt.optimise.realised import resolve_chip, score_gameweek
from fplt.schemas.attainable import ChipTimingSchema
from fplt.scoring.chips import ChipRules
from fplt.utils.frames import require_dataframe

__all__ = ["chip_timing"]

_TIMED_CHIPS: tuple[str, ...] = ("bboost", "3xc")
_REQUIRED = frozenset(
    {
        "model_id",
        "season",
        "gw",
        "player_key",
        "position",
        "in_xi",
        "captain",
        "vice",
        "sold",
        "actual_pts",
        "actual_minutes",
        "chip",
    }
)
_OUTPUT_SCHEMA: dict[str, pl.DataType] = {
    "model_id": pl.Utf8(),
    "season": pl.Utf8(),
    "chip": pl.Utf8(),
    "window": pl.Utf8(),
    "played_gw": pl.Int64(),
    "gain_at_played": pl.Int64(),
    "best_gw": pl.Int64(),
    "best_gain": pl.Int64(),
    "median_gain": pl.Float64(),
    "n_weeks": pl.Int64(),
    "regret_vs_best": pl.Int64(),
    "vs_median": pl.Float64(),
}


def chip_timing(decisions: pl.DataFrame, rules: ChipRules) -> pl.DataFrame:
    """Measure Bench Boost / Triple Captain timing per chip window.

    For every ledger gameweek the gain of a chip is
    ``score_gameweek(kept, chip=X) - score_gameweek(kept, chip=None)`` on the
    kept (non-sold) fifteen, so autosubs, vice-on-blank, double gameweeks
    (``actual_pts`` already summed over fixtures) and blanks are scored
    exactly as the realised scorer does. Each chip × window then reports the
    played week, the best week (earliest on ties), the median gain and the
    regret ``best_gain - gain_at_played``.

    Eligible weeks: Free Hit weeks are always excluded, because the ledger
    records only the one-week Free Hit squad (the permanent fifteen is not
    stored) and that squad would not exist without the Free Hit. When
    ``rules.one_chip_per_gameweek`` holds, weeks where any *other* chip was
    played are excluded too, since the chip could not legally have gone there
    with the other chips left in place. ``median_gain`` is the median over
    eligible weeks (mean of the two middle values for an even count), so it
    can be a half point. Windows with no eligible ledger week (for example a
    partial-season run) produce no row.

    The main caveat is in the module docstring: the squad path is held fixed,
    so this is timing given the squad, not the value of a different plan.

    Args:
        decisions: ``DecisionSchema`` rows with realised outcomes for one
            season (one or more ``model_id``).
        rules: The season's ``ChipRules``; only ``bboost`` / ``3xc`` grants
            are measured.

    Returns:
        A frame matching ``ChipTimingSchema``.

    Raises:
        ValueError: Columns are missing, more than one season is present, a
            chip is played twice in one window, or a chip is played in a week
            outside every window that grants it.
    """
    missing = _REQUIRED - set(decisions.columns)
    if missing:
        raise ValueError(f"decisions missing columns: {sorted(missing)}")
    if decisions.is_empty():
        return _validated(pl.DataFrame(schema=_OUTPUT_SCHEMA))
    seasons = sorted(decisions["season"].unique().to_list())
    if len(seasons) > 1:
        raise ValueError(f"chip_timing needs one season, got {seasons}")
    weekly = _weekly_gains(decisions)
    _check_plays_in_windows(weekly, rules)
    windows = {window.id: window for window in rules.windows}
    pairs = dict.fromkeys(
        (grant.name, grant.window)
        for grant in rules.grants
        if grant.name in _TIMED_CHIPS
    )
    rows: list[dict[str, object]] = []
    for model_id in sorted(weekly["model_id"].unique().to_list()):
        policy = weekly.filter(pl.col("model_id") == model_id)
        for chip, window_id in pairs:
            window = windows[window_id]
            in_window = policy.filter(
                pl.col("gw").is_between(window.start_event, window.stop_event)
            )
            row = _summarise(in_window, chip=chip, rules=rules)
            if row is not None:
                row.update(
                    model_id=model_id, season=seasons[0], chip=chip, window=window_id
                )
                rows.append(row)
    return _validated(pl.DataFrame(rows, schema=_OUTPUT_SCHEMA))


def _weekly_gains(decisions: pl.DataFrame) -> pl.DataFrame:
    """Return ``model_id``, ``gw``, ``played`` and one gain column per chip."""
    rows: list[dict[str, object]] = []
    keys = decisions.select("model_id", "gw").unique().sort("model_id", "gw")
    for model_id, gameweek in keys.iter_rows():
        part = decisions.filter(
            (pl.col("model_id") == model_id) & (pl.col("gw") == gameweek)
        )
        played = resolve_chip(part, None)
        # Drop ``chip`` so ``chip=None`` really scores no chip: the scorer
        # otherwise falls back to the ledger's chip column.
        kept = part.filter(~pl.col("sold")).drop("chip")
        base = score_gameweek(kept, hit=0.0, chip=None)
        row: dict[str, object] = {"model_id": model_id, "gw": gameweek}
        row["played"] = played
        for chip in _TIMED_CHIPS:
            row[chip] = score_gameweek(kept, hit=0.0, chip=chip) - base
        rows.append(row)
    schema = {"model_id": pl.Utf8(), "gw": pl.Int64(), "played": pl.Utf8()}
    return pl.DataFrame(
        rows, schema={**schema, **dict.fromkeys(_TIMED_CHIPS, pl.Int64())}
    )


def _check_plays_in_windows(weekly: pl.DataFrame, rules: ChipRules) -> None:
    windows = {window.id: window for window in rules.windows}
    for model_id, gameweek, played in weekly.select(
        "model_id", "gw", "played"
    ).iter_rows():
        if played not in _TIMED_CHIPS:
            continue
        granted = [
            windows[grant.window] for grant in rules.grants if grant.name == played
        ]
        if not any(w.start_event <= gameweek <= w.stop_event for w in granted):
            raise ValueError(
                f"model_id={model_id} played {played} in gw={gameweek}, "
                "outside every chip window that grants it"
            )


def _summarise(
    in_window: pl.DataFrame, *, chip: str, rules: ChipRules
) -> dict[str, object] | None:
    plays = in_window.filter(pl.col("played") == chip)
    if plays.height > 1:
        raise ValueError(
            f"{chip} played {plays.height} times in one window: "
            f"gws {plays['gw'].to_list()}"
        )
    other = pl.col("played").is_not_null() & (pl.col("played") != chip)
    excluded = other if rules.one_chip_per_gameweek else pl.col("played") == "freehit"
    eligible = in_window.filter(~excluded.fill_null(False))
    if eligible.is_empty():
        return None
    best_gw, best_gain = (
        eligible.sort([chip, "gw"], descending=[True, False]).select("gw", chip).row(0)
    )
    median = float(eligible.select(pl.col(chip).median()).item())
    played_gw = gain = regret = vs_median = None
    if plays.height:
        played_gw, gain = plays.select("gw", chip).row(0)
        regret = best_gain - gain
        vs_median = gain - median
    return {
        "played_gw": played_gw,
        "gain_at_played": gain,
        "best_gw": best_gw,
        "best_gain": best_gain,
        "median_gain": median,
        "n_weeks": eligible.height,
        "regret_vs_best": regret,
        "vs_median": vs_median,
    }


def _validated(frame: pl.DataFrame) -> pl.DataFrame:
    return require_dataframe(ChipTimingSchema.validate(frame))
