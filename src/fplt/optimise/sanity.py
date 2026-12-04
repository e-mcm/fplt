"""Hard plausibility bounds on realised-points outputs.

Order-of-magnitude bugs in actuals (summed snapshot copies, #609: ~577x) used
to flow silently into oracle, regret and decision boards. These checks run
where those tables are produced and raise :class:`OutputSanityError`.

Bounds are loose and come from ``configs/output_sanity.yaml`` plus the
season's scoring table (``fplt.scoring.Rules``); no points value lives here.

Which "realised <= attainable <= oracle" relations are checked, and why:

- **Checked**: a squad's gross GW points (any chip, autosubs, before hits)
  never exceed :func:`gw_points_ceiling` from the same actuals — the 15 best
  non-negative scores plus two extra copies of the best one (Triple Captain).
  One chip per GW means Bench Boost (15 counted, captain x2) and Triple
  Captain (11 counted, captain x3) both sit under it, so it holds for the
  policy and the hindsight oracle alike.
- **Not checked**: policy season total <= oracle season total. The oracle is
  a horizon-limited, decayed planner and may run a different chip arm, so a
  policy can legitimately beat it. Per GW it may take a hit a policy skips.
- **Not checked**: realised <= local hindsight (``captaincy_regret`` /
  ``xi_bench_regret`` >= 0). Those regrets are clamped at zero by
  construction, so the relation cannot fail and adds nothing.
"""

from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from fplt.optimise.realised import score_gameweek
from fplt.scoring.rules import Rules

logger = logging.getLogger(__name__)

_DEFAULT_PATH = Path(__file__).resolve().parents[3] / "configs" / "output_sanity.yaml"
# FPL squad size and the most extra captain copies (Triple Captain = x3).
_SQUAD = 15
_EXTRA_CAPTAIN = 2

__all__ = [
    "OutputBounds",
    "OutputSanityError",
    "check_player_gw_actuals",
    "check_squad_gw_points",
    "check_team_gw_points",
    "fixture_points_range",
    "gw_points_ceiling",
]


class OutputSanityError(ValueError):
    """A realised-points output is outside its hard plausibility bound."""


class OutputBounds(BaseModel):
    """Loose bounds from ``configs/output_sanity.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_fixtures_per_gw: int = Field(ge=1)
    max_minutes_per_fixture: int = Field(ge=1)
    max_events_per_fixture: int = Field(ge=1)
    max_team_gw_points: int = Field(ge=1)

    @classmethod
    def load(cls, path: Path | None = None) -> OutputBounds:
        """Load and validate the bounds file (default: the committed config).

        Raises:
            FileNotFoundError: ``path`` does not exist.
            pydantic.ValidationError: The file does not match ``OutputBounds``.
        """
        source = _DEFAULT_PATH if path is None else path
        return cls.model_validate(yaml.safe_load(source.read_text(encoding="utf-8")))


def fixture_points_range(rules: Rules, bounds: OutputBounds) -> tuple[int, int]:
    """Return the loose ``(low, high)`` points one player can score in a fixture.

    Every per-event award in ``rules`` counts at most
    ``bounds.max_events_per_fixture`` times; appearance and the defensive
    contribution award count once.
    """
    scalars = [
        rules.assists,
        rules.goals_conceded.points,
        rules.saves.points,
        rules.penalties_saved,
        rules.penalties_missed,
        rules.yellow_cards,
        rules.red_cards,
        rules.own_goals,
        rules.bonus,
    ]
    tables = [list(rules.goals.values()), list(rules.clean_sheets.values())]
    best = sum(max(0, a) for a in scalars) + sum(max(0, *t) for t in tables)
    worst = sum(min(0, a) for a in scalars) + sum(min(0, *t) for t in tables)
    # Appearance and the defensive award (one rule per position) count once.
    appearance = [rules.appearance.short, rules.appearance.long]
    defensive = [rule.points for rule in rules.defensive_contributions]
    events = bounds.max_events_per_fixture
    low = min(0, *appearance) + min(0, 0, *defensive) + events * worst
    high = max(0, *appearance) + max(0, 0, *defensive) + events * best
    return low, high


def check_player_gw_actuals(
    actuals: pl.DataFrame, season: str, *, bounds: OutputBounds | None = None
) -> None:
    """Raise when a player–GW actual is outside the loose per-GW range.

    Args:
        actuals: ``gw``, ``player_key``, ``actual_pts`` and optional
            ``actual_minutes`` (nulls skipped), one row per player–GW.
        season: Season whose scoring table sets the points range. A season
            without a table only gets the minutes check (logged).
        bounds: Defaults to ``OutputBounds.load()``.

    Raises:
        OutputSanityError: Points outside ``fixture_points_range`` x
            ``max_fixtures_per_gw``, or minutes above
            ``max_minutes_per_fixture`` x ``max_fixtures_per_gw``.
    """
    if actuals.is_empty():
        return
    limits = OutputBounds.load() if bounds is None else bounds
    fixtures = limits.max_fixtures_per_gw
    checks: list[tuple[str, pl.Expr]] = []
    if "actual_minutes" in actuals.columns:
        cap = limits.max_minutes_per_fixture * fixtures
        checks.append((f"actual_minutes > {cap}", pl.col("actual_minutes") > cap))
    try:
        rules = Rules.for_season(season)
    except (FileNotFoundError, ValueError):
        logger.warning("no scoring rules for %s; skipping points bound", season)
    else:
        low, high = fixture_points_range(rules, limits)
        low, high = low * fixtures, high * fixtures
        outside = ~pl.col("actual_pts").is_between(low, high)
        checks.append((f"actual_pts outside [{low}, {high}]", outside))
    for label, expr in checks:
        bad = actuals.filter(expr.fill_null(False))
        if not bad.is_empty():
            sample = bad.head(3).select("gw", "player_key", "actual_pts").to_dicts()
            raise OutputSanityError(
                f"{season}: {bad.height} player-GW actuals with {label} "
                f"(e.g. {sample}); duplicated stats rows? "
                "see fplt.data.appearances.unique_appearances"
            )


def check_team_gw_points(
    frame: pl.DataFrame, columns: list[str], *, bounds: OutputBounds | None = None
) -> None:
    """Raise when any team GW total in ``columns`` exceeds ``max_team_gw_points``.

    Raises:
        OutputSanityError: A value is above the configured bound.
    """
    cap = (OutputBounds.load() if bounds is None else bounds).max_team_gw_points
    for column in columns:
        bad = frame.filter(pl.col(column) > cap)
        if not bad.is_empty():
            raise OutputSanityError(
                f"{bad.height} team GW totals with {column} > {cap}: "
                f"{bad.head(3).to_dicts()}"
            )


def gw_points_ceiling(actuals: pl.DataFrame) -> dict[int, int]:
    """Return the most points any 15-man squad could score in each GW.

    Sum of the 15 best non-negative player–GW scores plus two extra copies of
    the best (Triple Captain). See the module docstring for why every chip
    and autosub outcome sits under it.

    Args:
        actuals: ``gw``, ``player_key``, ``actual_pts`` (nulls count as 0).
    """
    if actuals.is_empty():
        return {}
    ceilings = (
        actuals.group_by("gw", "player_key")
        .agg(pl.col("actual_pts").fill_null(0).sum().clip(lower_bound=0))
        .group_by("gw")
        .agg(
            pl.col("actual_pts").top_k(_SQUAD).sum().alias("squad"),
            pl.col("actual_pts").max().alias("best"),
        )
    )
    return {
        int(gw): int(squad) + _EXTRA_CAPTAIN * int(best)
        for gw, squad, best in ceilings.iter_rows()
    }


def check_squad_gw_points(
    decisions: pl.DataFrame,
    actuals: pl.DataFrame,
    *,
    bounds: OutputBounds | None = None,
) -> None:
    """Check each decision GW against the team bound and the GW ceiling.

    Args:
        decisions: Rows matching ``DecisionSchema``.
        actuals: The actuals the rows were scored from (``gw_points_ceiling``).
        bounds: Defaults to ``OutputBounds.load()``.

    Raises:
        OutputSanityError: Net points above ``max_team_gw_points``, or gross
            points (before hits) above the GW ceiling.
    """
    if decisions.is_empty():
        return
    ceiling = gw_points_ceiling(actuals)
    rows: list[dict[str, object]] = []
    keys = decisions.select("model_id", "gw").unique().sort("model_id", "gw")
    for model_id, gw in keys.iter_rows():
        part = decisions.filter((pl.col("model_id") == model_id) & (pl.col("gw") == gw))
        gross = score_gameweek(part, hit=0.0)
        top = ceiling.get(int(gw), 0)
        if gross > top:
            raise OutputSanityError(
                f"model_id={model_id} gw={gw}: gross {gross} > ceiling {top} "
                "from the same actuals (scoring double count?)"
            )
        net = gross - float(part["hit"][0])
        rows.append({"model_id": model_id, "gw": gw, "net_points": net})
    check_team_gw_points(pl.DataFrame(rows), ["net_points"], bounds=bounds)
