"""Season-level Bench Boost / Triple Captain timing on the policy's own squads.

This module asks the season question: inside each ``ChipRules``
window, which week would Bench Boost or Triple Captain have added the most
realised points on the fifteen the policy actually owned, and how far was the
week it chose from that best week and from a typical week.

Main caveat: this is a counterfactual on the policy's own squad path. It
ignores that the squad would have differed if the chip had been planned for
another week (for example a bench built for Bench Boost, or a captain bought
for a double gameweek). It measures timing *given the squad*, not the full
value of a different chip plan. Wildcard needs a re-solve and is out of
scope; Free Hit capture re-solves each week in
``fplt.optimise.free_hit_capture``. ``chip_grant_regret`` turns the per-window table into one regret
per chip grant, which ``component_regret`` charges to a single week.
"""

from __future__ import annotations

import polars as pl

from fplt.optimise.realised import resolve_chip, score_gameweek
from fplt.schemas.attainable import (
    ChipCaptureSchema,
    ChipGrantRegretSchema,
    ChipTimingSchema,
)
from fplt.scoring.chips import ChipRules
from fplt.utils.frames import require_dataframe

__all__ = ["chip_capture", "chip_grant_regret", "chip_timing", "spanned_windows"]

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

_GRANT_KEYS: tuple[str, ...] = (
    "model_id",
    "season",
    "chip",
    "window",
    "played_gw",
    "gain_at_played",
    "best_gw",
    "best_gain",
)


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


def spanned_windows(gameweeks: list[int], rules: ChipRules) -> set[str]:
    """Return ids of the chip windows a policy's ledger weeks span.

    A window is spanned when the first ledger week is at or before its
    ``start_event`` and the last is at or after its ``stop_event``. The ledger
    carries no chip inventory, so this is how a grant is known to have been
    held for its whole window: a season run starts with every grant, and a
    run that starts mid-window may already have spent it. Spanning (rather
    than listing every week) keeps a league-wide blank week inside the window
    from hiding it.

    Args:
        gameweeks: The policy's ledger gameweeks (any order, may repeat).
        rules: The season's ``ChipRules``.

    Returns:
        Window ids; empty when ``gameweeks`` is empty.
    """
    if not gameweeks:
        return set()
    first, last = min(gameweeks), max(gameweeks)
    return {
        window.id
        for window in rules.windows
        if first <= window.start_event and last >= window.stop_event
    }


def chip_grant_regret(decisions: pl.DataFrame, rules: ChipRules) -> pl.DataFrame:
    """Charge Bench Boost / Triple Captain timing regret once per chip grant.

    For each grant (chip × ``ChipRules`` window) whose window the policy's
    ledger spans (see ``spanned_windows``), regret is the best realised
    single-week gain in the window's eligible weeks minus the gain in the
    week the chip was played (0 if it expired unplayed), floored at 0. Gains
    and eligible weeks are exactly those of ``chip_timing``. The regret is
    charged to the played week, or to the window's last ledger week when the
    chip expired unplayed. Grants in windows the ledger does not span get no
    row: the ledger cannot show they were held.

    Args:
        decisions: ``DecisionSchema`` rows with realised outcomes for one
            season (one or more ``model_id``).
        rules: The season's ``ChipRules``.

    Returns:
        A frame matching ``ChipGrantRegretSchema``.

    Raises:
        ValueError: As ``chip_timing``.
    """
    timing = chip_timing(decisions, rules)
    weeks = _ledger_weeks(decisions)
    windows = {window.id: window for window in rules.windows}
    rows: list[dict[str, object]] = []
    for row in timing.iter_rows(named=True):
        policy_weeks = weeks[row["model_id"]]
        if row["window"] not in spanned_windows(policy_weeks, rules):
            continue
        window = windows[row["window"]]
        played = row["played_gw"]
        charged = (
            played
            if played is not None
            else max(gw for gw in policy_weeks if gw <= window.stop_event)
        )
        gain = row["gain_at_played"] if played is not None else 0
        rows.append(
            {key: row[key] for key in _GRANT_KEYS}
            | {"charged_gw": charged, "regret": max(0, row["best_gain"] - gain)}
        )
    schema = {key: _OUTPUT_SCHEMA[key] for key in _GRANT_KEYS} | {
        "charged_gw": pl.Int64(),
        "regret": pl.Int64(),
    }
    frame = pl.DataFrame(rows, schema=schema)
    return require_dataframe(ChipGrantRegretSchema.validate(frame))


def chip_capture(decisions: pl.DataFrame, rules: ChipRules) -> pl.DataFrame:
    """Return the share of each chip grant's best week the policy captured.

    ``capture = gain_at_played / best_gain`` per Bench Boost / Triple Captain
    grant, from the ``chip_timing`` gains (realised points on the policy's own
    fifteen; double gameweeks summed, blanks score 0). It is 0 when the chip
    expired unplayed and null when the grant was not held (the ledger does
    not span its window, see ``spanned_windows``) or the best gain is not
    positive, where a ratio means nothing. A played week with a negative gain
    gives a negative capture. Unlike season points, it does not move with
    the squad's overall luck, so it compares chip policies with less noise.

    Args:
        decisions: ``DecisionSchema`` rows with realised outcomes for one
            season (one or more ``model_id``).
        rules: The season's ``ChipRules``.

    Returns:
        A frame matching ``ChipCaptureSchema``: one row per model × chip ×
        window that has an eligible ledger week.

    Raises:
        ValueError: As ``chip_timing``.
    """
    timing = chip_timing(decisions, rules)
    weeks = _ledger_weeks(decisions)
    held = pl.Series(
        "held",
        [
            window in spanned_windows(weeks[model_id], rules)
            for model_id, window in timing.select("model_id", "window").iter_rows()
        ],
        dtype=pl.Boolean,
    )
    gain = pl.col("gain_at_played").fill_null(0).cast(pl.Float64)
    capture = (
        pl.when(~pl.col("held") | (pl.col("best_gain") <= 0))
        .then(None)
        .otherwise(gain / pl.col("best_gain"))
    )
    frame = timing.with_columns(held).select(
        *_GRANT_KEYS[:4],
        "held",
        *_GRANT_KEYS[4:],
        capture.alias("capture"),
    )
    return require_dataframe(ChipCaptureSchema.validate(frame))


def _ledger_weeks(decisions: pl.DataFrame) -> dict[str, list[int]]:
    """Return each model's sorted ledger gameweeks."""
    return {
        str(model_id): sorted(gws)
        for model_id, gws in decisions.group_by("model_id")
        .agg(pl.col("gw").unique())
        .iter_rows()
    }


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
