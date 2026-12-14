"""Shadow-line comparison: chips / ex-chips paired diffs + cumulative CI (#392).

Per Spec ``weekly-lines-and-post-gw.md`` §1.1 PR4. Realised scoring reuses
``score_gameweek``. Ex-chips follows the owner table (BB no bench; TC ×2;
FH pre-FH squad re-lined by ``select_lineup_expected``; WC unchanged, flagged).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from fplt.backtest.intervals import (
    DEFAULT_BOOTSTRAP_REPS,
    DEFAULT_BOOTSTRAP_SEED,
    paired_interval,
)
from fplt.optimise.decision_scoring import classify_gameweek
from fplt.optimise.lineup import select_lineup_expected
from fplt.optimise.realised import score_gameweek
from fplt.schemas.line_comparison import (
    LINE_COMPARISON_COLUMNS,
    LineComparisonSchema,
)
from fplt.utils.frames import require_dataframe

__all__ = [
    "compare_lines",
    "decision_line_points_clause",
    "empty_line_comparison",
    "pre_freehit_squad",
    "score_ex_chips",
    "score_line_weeks",
]

# The manager's played squad. The ntfy alert already leads with those points.
_ACTUAL_LINE = "actual"
_CLAUSE_COLUMNS = (
    "gw",
    "line",
    "chip_adjusted",
    "realised_points",
    "weekly_diff",
)


def empty_line_comparison() -> pl.DataFrame:
    """Return an empty ``LineComparisonSchema`` frame."""
    return require_dataframe(
        LineComparisonSchema.validate(pl.DataFrame(schema=LINE_COMPARISON_COLUMNS))
    )


def score_ex_chips(picks: pl.DataFrame, *, hit: float | None = None) -> int:
    """Score one GW as if no chip had been active (Spec §1.1 ex-chips table).

    Args:
        picks: Decision rows for one line × season × GW (``DecisionSchema``
            columns plus optional ``chip``). Free Hit weeks should include
            temporary buys/sells so ``pre_freehit_squad`` can recover the
            carried-over fifteen.
        hit: Transfer hit; defaults to the ``hit`` column on ``picks``.

    Returns:
        Net ex-chips points.

    Raises:
        ValueError: Missing columns, empty XI, or Free Hit without a recoverable
            pre-FH fifteen.
    """
    chip = _chip(picks)
    cost = float(picks["hit"][0]) if hit is None else float(hit)
    if chip is None:
        return score_gameweek(picks, hit=cost, chip="")
    if chip == "wildcard":
        # Wildcard changes the squad, not the scoring rule.
        return score_gameweek(picks, hit=cost, chip=chip)
    if chip in {"bboost", "3xc"}:
        return score_gameweek(picks, hit=cost, chip="")
    if chip == "freehit":
        pre = pre_freehit_squad(picks)
        lined = select_lineup_expected(pre).players
        scored = _merge_actuals(lined, picks)
        return score_gameweek(scored, hit=cost, chip="")
    return score_gameweek(picks, hit=cost, chip="")


def pre_freehit_squad(picks: pl.DataFrame) -> pl.DataFrame:
    """Return the carried-over fifteen for a Free Hit week.

    Permanent ownership is the set of non-bought players (stayers plus players
    temporarily sold for the FH). Callers must supply ``xpts`` for lineup
    re-pick and ``actual_*`` for scoring.

    Args:
        picks: FH-week decision rows including temporary buys/sells.

    Returns:
        Fifteen rows with ``player_key``, ``position``, ``xpts``, and actuals.

    Raises:
        ValueError: Cannot recover exactly fifteen permanent players.
    """
    if "bought" not in picks.columns:
        raise ValueError("freehit ex-chips needs a bought column")
    pre = picks.filter(~pl.col("bought"))
    if pre.height != 15:
        raise ValueError(
            f"freehit pre-squad needs 15 non-bought players, got {pre.height}"
        )
    return pre


def score_line_weeks(
    decisions: pl.DataFrame,
    *,
    line: str,
    model_id: str | None = None,
    n_fixtures_by_gw: Mapping[int, int] | None = None,
) -> pl.DataFrame:
    """Score each GW of one line for with-chips and ex-chips points.

    Args:
        decisions: Decision rows for one model × season (multiple GWs).
        line: Line name written onto every output row.
        model_id: Required when ``decisions`` covers more than one model.
        n_fixtures_by_gw: Optional fixture counts for blank/double labels.

    Returns:
        One row per GW with ``points_with_chips``, ``points_ex_chips``,
        ``chip``, ``wildcard_active``, and ``gw_kind``.
    """
    part = _one_model(decisions, model_id)
    mid = str(part["model_id"][0])
    season = str(part["season"][0])
    rows: list[dict[str, Any]] = []
    for gw in sorted(int(g) for g in part["gw"].unique().to_list()):
        week = part.filter(pl.col("gw") == gw)
        hit = float(week["hit"][0])
        chip = _chip(week)
        kept = week.filter(~pl.col("sold")) if "sold" in week.columns else week
        all_zero = kept.height > 0 and bool(
            (kept["actual_minutes"].fill_null(0) == 0).all()
        )
        n_fx = None if n_fixtures_by_gw is None else n_fixtures_by_gw.get(gw)
        if kept.filter(pl.col("in_xi")).is_empty():
            with_pts = -int(max(hit, 0.0))
            ex_pts = with_pts
            kind = classify_gameweek(n_fixtures=n_fx, all_zero_minutes=True)
        else:
            with_pts = score_gameweek(week, hit=hit, chip=chip)
            try:
                ex_pts = score_ex_chips(week, hit=hit)
            except ValueError:
                # Incomplete Free Hit ledger (no recoverable pre-FH fifteen).
                ex_pts = with_pts
            kind = classify_gameweek(n_fixtures=n_fx, all_zero_minutes=all_zero)
        rows.append(
            {
                "line": line,
                "model_id": mid,
                "season": season,
                "gw": gw,
                "gw_kind": kind,
                "chip": chip,
                "wildcard_active": chip == "wildcard",
                "points_with_chips": with_pts,
                "points_ex_chips": ex_pts,
            }
        )
    return pl.DataFrame(rows)


def compare_lines(
    weeks: pl.DataFrame,
    *,
    primary_line: str,
    through_gw: int | None = None,
    bootstrap_reps: int = DEFAULT_BOOTSTRAP_REPS,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> pl.DataFrame:
    """Build weekly + cumulative paired diffs vs primary (chips and ex-chips).

    Args:
        weeks: Output of :func:`score_line_weeks` (one or more lines), or any
            frame with those columns. Must include ``primary_line``.
        primary_line: Reference line for paired differences.
        through_gw: Optional inclusive GW ceiling.
        bootstrap_reps: Stationary bootstrap replications for cumulative CI.
        bootstrap_seed: Bootstrap seed (shared across lines for pairing).

    Returns:
        ``LineComparisonSchema`` — two rows per line × GW (``chip_adjusted``
        false/true). Primary weekly diffs are zero.

    Raises:
        ValueError: ``primary_line`` missing from ``weeks``.
    """
    if weeks.is_empty():
        return empty_line_comparison()
    frame = weeks
    if through_gw is not None:
        frame = frame.filter(pl.col("gw") <= through_gw)
    if frame.is_empty():
        return empty_line_comparison()
    primary = frame.filter(pl.col("line") == primary_line)
    if primary.is_empty():
        raise ValueError(f"primary_line={primary_line!r} has no scored weeks")
    out: list[dict[str, Any]] = []
    for adjusted, pts_col in (
        (False, "points_with_chips"),
        (True, "points_ex_chips"),
    ):
        prim_pts = {
            int(r["gw"]): int(r[pts_col]) for r in primary.iter_rows(named=True)
        }
        for line in sorted(frame["line"].unique().to_list()):
            line_weeks = frame.filter(pl.col("line") == line).sort("gw")
            diffs: list[float] = []
            for row in line_weeks.iter_rows(named=True):
                gw = int(row["gw"])
                if gw not in prim_pts:
                    continue
                realised = int(row[pts_col])
                base = prim_pts[gw]
                weekly = realised - base
                diffs.append(float(weekly))
                n = len(diffs)
                cum = int(sum(diffs))
                ci_lo: float | None = None
                ci_hi: float | None = None
                if n >= 2:
                    interval = paired_interval(
                        diffs,
                        metric="line_diff",
                        bootstrap_reps=bootstrap_reps,
                        bootstrap_seed=bootstrap_seed,
                    )
                    if (
                        interval.bootstrap_ci_low is not None
                        and interval.bootstrap_ci_high is not None
                    ):
                        # Scale mean CI → cumulative sum CI.
                        ci_lo = float(interval.bootstrap_ci_low) * n
                        ci_hi = float(interval.bootstrap_ci_high) * n
                out.append(
                    {
                        "line": line,
                        "model_id": str(row["model_id"]),
                        "season": str(row["season"]),
                        "gw": gw,
                        "gw_kind": str(row["gw_kind"]),
                        "chip_adjusted": adjusted,
                        "chip": row["chip"],
                        "wildcard_active": bool(row["wildcard_active"]),
                        "realised_points": realised,
                        "primary_points": base,
                        "weekly_diff": weekly,
                        "cumulative_diff": cum,
                        "ci_lo": ci_lo,
                        "ci_hi": ci_hi,
                        "n_gw": n,
                    }
                )
    return require_dataframe(LineComparisonSchema.validate(pl.DataFrame(out)))


def decision_line_points_clause(
    line_comparison: pl.DataFrame | None,
    *,
    gw: int,
    skip_lines: tuple[str, ...] = (_ACTUAL_LINE,),
) -> str | None:
    """Format each decision line's with-chips points for one ntfy alert.

    Lists every line scored in ``gw`` except ``skip_lines`` (the manager's
    ``actual`` squad, whose points already lead the alert). A week whose only
    remaining line is the primary (weekly diff 0) returns None, so the alert
    does not repeat the plan total.

    Args:
        line_comparison: ``LineComparisonSchema`` rows, or None.
        gw: Gameweek to report.
        skip_lines: Line names left out of the clause.

    Returns:
        ``lines: name (model) [chip] points (±diff), ...``, highest points
        first, or None when there is no shadow squad to report.

    Raises:
        ValueError: The frame has rows but is missing a required column.
    """
    if line_comparison is None or line_comparison.is_empty():
        return None
    missing = [name for name in _CLAUSE_COLUMNS if name not in line_comparison.columns]
    if missing:
        raise ValueError(
            f"line_comparison missing columns {missing} for the GW{gw} points clause"
        )
    week = line_comparison.filter(
        (pl.col("gw") == gw)
        & (~pl.col("chip_adjusted"))
        & (~pl.col("line").is_in(list(skip_lines)))
    )
    if week.is_empty():
        return None
    rows = list(week.iter_rows(named=True))
    if len(rows) == 1 and int(rows[0]["weekly_diff"]) == 0:
        return None
    rows.sort(key=lambda row: (-int(row["realised_points"]), str(row["line"])))
    has_model = "model_id" in week.columns
    has_chip = "chip" in week.columns
    tokens = [
        _points_token(row, has_model=has_model, has_chip=has_chip) for row in rows
    ]
    return "lines: " + ", ".join(tokens)


def _points_token(row: Mapping[str, Any], *, has_model: bool, has_chip: bool) -> str:
    """One ``name (model) chip points (±diff)`` token."""
    bits = [str(row["line"])]
    if has_model:
        model = row["model_id"]
        if model is not None and str(model) != "":
            bits.append(f"({model})")
    if has_chip:
        chip = row["chip"]
        if chip is not None and str(chip) != "":
            bits.append(str(chip))
    token = " ".join(bits) + f" {int(row['realised_points'])}"
    diff = int(row["weekly_diff"])
    if diff != 0:
        token += f" ({diff:+d})"
    return token


def _chip(picks: pl.DataFrame) -> str | None:
    if "chip" not in picks.columns or picks.is_empty():
        return None
    value = picks["chip"][0]
    if value is None:
        return None
    text = str(value)
    return None if text == "" else text


def _one_model(decisions: pl.DataFrame, model_id: str | None) -> pl.DataFrame:
    if decisions.is_empty():
        raise ValueError("decisions frame is empty")
    models = decisions["model_id"].unique().to_list()
    if model_id is not None:
        part = decisions.filter(pl.col("model_id") == model_id)
        if part.is_empty():
            raise ValueError(f"no decisions for model_id={model_id}")
        return part
    if len(models) > 1:
        raise ValueError("multiple models present; pass model_id=")
    return decisions


def _merge_actuals(lined: pl.DataFrame, source: pl.DataFrame) -> pl.DataFrame:
    """Attach actuals / hit / sold from ``source`` onto a re-lined fifteen."""
    actuals = source.select(
        "player_key",
        "actual_pts",
        "actual_minutes",
        "hit",
        "sold",
    ).unique(subset=["player_key"])
    merged = lined.join(actuals, on="player_key", how="left", validate="m:1")
    return merged.with_columns(
        pl.col("actual_pts").fill_null(0),
        pl.col("actual_minutes").fill_null(0),
        pl.col("hit").fill_null(float(source["hit"][0])),
        pl.col("sold").fill_null(False),
    )
