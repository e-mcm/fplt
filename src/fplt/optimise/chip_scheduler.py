"""Season-level chip scheduler → ``ChipUseWindows`` for the short-horizon MILP.

Wave C5 / eval §5.4. FPL-Optimization-Tools exposes ``allowed_chip_gws`` /
``forced_chip_gws`` / ``no_chip_gws`` as settings knobs but ships no installable
season scheduler (~CLI/JSON workflow). We fill the same ``ChipUseWindows``
contract with a coarse half-season model already in-tree (polars + fixture
counts from ``chip_windows``).

**Option-value heuristic.** For each remaining chip in each active
``ChipRules`` half-window, score every gameweek from ``as_of_gw`` through
that window's end (fixture doubles/blanks, team-level expected points,
squad continuity). The option-value cut is keyed by ``ChipGrant`` (chip ×
window id) — ``deferred_best`` / ``best_score`` never mix first- and
second-half opportunities, and bare chip-name maps cannot fold grants.
Let ``H`` be the short planning horizon and ``V* = max score`` over weeks
of that window strictly after the short horizon (0 if none). A near-term
week is allowed only when its score is at least ``V*`` — play now only if
the gain beats the best expected opportunity left in the same half. Later
near-best weeks stay allowed so the MILP can wait. The unique best week is
forced when it falls inside the short horizon and clears ``V*``.
Near-horizon weeks where every remaining chip is held join ``no_chip``.

**Force-play at window end.** Remaining unused chips in a half-season
``ChipRules`` window are forced onto distinct remaining gameweeks of that
window (one chip per GW) so grants cannot expire unused. The placement
maximises the summed score over every remaining week of the window, not
just the last ones; ties prefer later weeks in fixed chip order, so with
equal scores the chips land on the last weeks as before. Mid-window
deadlines stay optional under the option-value cut; packing triggers when
the window's ``stop_event`` falls inside the short horizon, or when
remaining chips are at least as many as remaining gameweeks in the window.
In the first case, with more weeks than chips, no week is pinned: each chip
goes into ``ChipUseWindows.must_use`` (once over every remaining week) and
the MILP picks the week.
With the points hold gate on, a window that still holds a gated chip packs
only in the second case: until then the gate decides, so the planning
horizon does not change which week a chip is played. Chips already spent
in the window are omitted.

**Points hold gate (opt-in).** With ``hold_gate`` set, Bench Boost, Triple
Captain and Free Hit are scored in expected points (``fplt.optimise.chip_gate``)
and allowed in a near week only when that gain is at least the calibrated
value of holding the chip to a later week of its half (an optimal-stopping
threshold); there is no option-value force, and far weeks are not allowed.
Wildcard keeps the option-value cut. Force-play packing still applies: it
maximises the gated chips' summed points first and only then Wildcard's
heuristic score, so the two units are never added together. Far weeks
without forecasts score 0 points; that only matters when weeks are scarce
(every remaining week gets a chip, so a 0 week takes the chip whose
forecast weeks gain least), because a window ending inside the horizon
has forecasts for every remaining week.

**Forecast scores (opt-in ``forecast`` arm).** With ``forecast_scores`` set,
Bench Boost and Free Hit are scored in expected points instead of by
counting doubles / blanks, so a half with neither still ranks its weeks;
everything else (option-value cut, its unique-best force, force-play) is
the default path. A week with forecasts made at the deadline scores
``deadline_chip_gain`` for the owned squad: a double doubles the bench's
xPts, a blank raises the Free Hit gain. The Free Hit gain is an optimistic
bound (it ignores budget and the club cap); that is fine here because the
arm only compares Free Hit weeks with each other. A later week without a
forecast has no points estimate. If the deadline's fixtures show it as a
landmark for the chip (``landmark_gameweeks``: a double for BB, a blank
for FH) it gets ``RANK_LANDMARK`` and beats every forecast week, so the
chip is held for it; otherwise it gets ``RANK_UNSCORED`` and does not
enter the comparison. Ranks order weeks before scores, so points are never
compared with a stand-in number. Force-play packing counts these BB / FH
grants as points grants (summed apart from the heuristic TC / WC scores)
and first maximises how many land on ``RANK_LANDMARK`` weeks.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from itertools import combinations, permutations

import polars as pl

from fplt.optimise.chip_gate import (
    LANDMARK_OF,
    ChipHoldGate,
    GatedChip,
    deadline_chip_gain,
    landmark_gameweeks,
)
from fplt.optimise.chip_windows import (
    ChipUseWindows,
    gameweek_landmarks,
    team_fixture_counts,
)
from fplt.optimise.free_hit_gain import FreeHitMarket
from fplt.optimise.plan import DEFAULT_PLAN_HORIZON
from fplt.optimise.state import ChipInventory
from fplt.scoring.chips import ChipGrant, ChipName, ChipRules, ChipWindow

_CHIP_ORDER: tuple[ChipName, ...] = ("bboost", "3xc", "freehit", "wildcard")
# Chips the ``forecast`` arm scores in expected points.
_FORECAST_CHIPS: tuple[GatedChip, ...] = ("bboost", "freehit")
RANK_UNSCORED = -1
"""Opportunity rank of a week left out of the option-value comparison."""
RANK_SCORED = 0
"""Opportunity rank of a week compared by its score (the default)."""
RANK_LANDMARK = 1
"""Opportunity rank of an unforecast landmark week: beats every scored week."""
logger = logging.getLogger(__name__)
_SCORE_EPS = 1e-9


@dataclass(frozen=True)
class ChipOpportunity:
    """One coarse (chip, window, gameweek) opportunity score.

    ``rank`` orders weeks before ``score`` in the option-value cut:
    ``RANK_SCORED`` (default) compares by score, ``RANK_LANDMARK`` beats
    every scored week, ``RANK_UNSCORED`` is left out of the comparison. Only
    the ``forecast`` arm sets a rank other than the default.
    """

    chip: ChipName
    window: str
    gameweek: int
    score: float
    rank: int = RANK_SCORED

    @property
    def grant(self) -> ChipGrant:
        """Typed chip×window key for opportunity maps (never bare chip name)."""
        return ChipGrant(name=self.chip, window=self.window)


def schedule_chip_windows(
    fixtures: pl.DataFrame,
    *,
    season: str,
    rules: ChipRules,
    as_of_gw: int,
    short_horizon: int = DEFAULT_PLAN_HORIZON,
    predictions: pl.DataFrame | None = None,
    player_teams: pl.DataFrame | None = None,
    owned_player_keys: Sequence[int] | None = None,
    inventory: ChipInventory | None = None,
    gameweeks: Sequence[int] | None = None,
    force_play: bool = True,
    hold_gate: ChipHoldGate | None = None,
    forecast_scores: bool = False,
    free_hit_market: FreeHitMarket | None = None,
) -> ChipUseWindows:
    """Build allowed / forced / no-chip windows for the rest of the half.

    Applies the option-value cut and, when ``force_play`` is true, force-packs
    remaining unused chips onto their best remaining gameweeks of each
    ``ChipRules`` half-window near its end so grants cannot expire.

    Args:
        fixtures: Staged fixtures visible at the deadline (``season``,
            ``fixture_id``, ``gw``, ``team_h_key``, ``team_a_key``,
            ``available_at``); see ``team_fixture_counts``.
        season: Fixture season label.
        rules: Chip allotment (often 2025-26 rules).
        as_of_gw: Current deadline; only ``gw >= as_of_gw`` are scheduled.
        short_horizon: Planner look-ahead ``H`` used for the option-value cut.
        predictions: Optional ``gw`` / ``player_key`` / ``xpts`` (or
            ``target_gw``) rows for team-level and captain scores: one row per
            player × GW, all forecast at ``as_of_gw`` (an ``as_of_gw`` column,
            when present, must equal it).
        player_teams: Optional ``player_key`` / ``team_key`` map (from
            candidates). Required for squad continuity when owned keys are set.
            The hold gate also needs ``position``; its rows are the Free Hit
            pool.
        owned_player_keys: Current squad; empty / omitted uses league landmarks
            only.
        inventory: Remaining chip uses. When omitted, every grant in ``rules``
            is treated as available.
        gameweeks: Optional filter; landmarks outside are ignored.
        force_play: When true (default), pack remaining half-window chips onto
            their best remaining gameweeks (one per GW). When false, only the
            option-value cut may force a unique near-horizon best.
        hold_gate: When set, gate BB / TC / FH on expected-points gains
            (see module docstring). ``None`` (default) keeps the heuristic.
        forecast_scores: When true (the ``forecast`` arm), score BB / FH
            weeks with ``deadline_chip_gain`` and rank unforecast weeks by
            their visible landmarks (see module docstring). Needs
            ``position`` on ``player_teams``; not with ``hold_gate``.
        free_hit_market: Prices, clubs, selling prices and bank for a hold
            gate whose ``free_hit_gain`` is ``feasible``; unused otherwise.

    Returns:
        ``ChipUseWindows`` ready for ``plan_squad(..., chip_windows=...)``.

    Raises:
        ValueError: ``as_of_gw`` or ``short_horizon`` is out of range, or
            ``predictions`` mixes forecast deadlines / repeats a player × GW.
            With ``hold_gate``: no ``position`` column, no
            forecasts for a near-horizon gameweek, or no calibration for a
            grant's window (``ChipGateConfigError``); a ``feasible`` Free
            Hit gate without a complete ``free_hit_market``
            (``FreeHitMarketError``).
            With ``forecast_scores``: also set ``hold_gate``, no
            ``position`` column, or no forecasts for a near-horizon
            gameweek.
    """
    if as_of_gw < 1 or as_of_gw > 38:
        raise ValueError(f"as_of_gw must be in 1..38, got {as_of_gw}")
    if short_horizon < 1:
        raise ValueError("short_horizon must be at least 1")
    if forecast_scores and hold_gate is not None:
        raise ValueError(
            "chip scheduler takes forecast_scores or hold_gate, not both "
            "(the forecast and gated arms)"
        )
    opportunities = score_chip_opportunities(
        fixtures,
        season=season,
        rules=rules,
        as_of_gw=as_of_gw,
        predictions=predictions,
        player_teams=player_teams,
        owned_player_keys=owned_player_keys,
        inventory=inventory,
        gameweeks=gameweeks,
    )
    thresholds = None
    points_grants: frozenset[ChipGrant] = frozenset()
    near_end = min(38, as_of_gw + short_horizon - 1)
    if forecast_scores:
        opportunities, points_grants = _forecast_scored(
            opportunities,
            fixtures=fixtures,
            season=season,
            as_of_gw=as_of_gw,
            near_end=near_end,
            predictions=predictions,
            player_teams=player_teams,
            owned_player_keys=owned_player_keys,
        )
    if hold_gate is not None:
        opportunities, thresholds = _points_gated(
            opportunities,
            hold_gate=hold_gate,
            fixtures=fixtures,
            season=season,
            rules=rules,
            as_of_gw=as_of_gw,
            near_end=near_end,
            predictions=predictions,
            player_teams=player_teams,
            owned_player_keys=owned_player_keys,
            free_hit_market=free_hit_market,
        )
    return windows_from_opportunities(
        opportunities,
        as_of_gw=as_of_gw,
        short_horizon=short_horizon,
        rules=rules,
        force_play=force_play,
        thresholds=thresholds,
        points_grants=points_grants,
    )


def _forecast_scored(
    opportunities: Sequence[ChipOpportunity],
    *,
    fixtures: pl.DataFrame,
    season: str,
    as_of_gw: int,
    near_end: int,
    predictions: pl.DataFrame | None,
    player_teams: pl.DataFrame | None,
    owned_player_keys: Sequence[int] | None,
) -> tuple[tuple[ChipOpportunity, ...], frozenset[ChipGrant]]:
    """Rescore BB / FH in points for the ``forecast`` arm; rank unforecast weeks.

    Returns the rescored rows and the BB / FH grants (points grants for
    force-play packing). Like the hold gate, a draft deadline (no owned
    squad) holds BB / FH: every week is ``RANK_UNSCORED``, so the cut
    allows none and only force-play packing can place them.

    Raises:
        ValueError: ``player_teams`` has no ``position`` column, or a
            near-horizon gameweek has no forecasts.
    """
    grants = frozenset(
        row.grant for row in opportunities if row.chip in _FORECAST_CHIPS
    )
    owned = list(owned_player_keys or ())
    if not owned:
        logger.info("forecast chip arm gw=%s: no owned squad, holding BB/FH", as_of_gw)
        held = tuple(
            replace(row, score=0.0, rank=RANK_UNSCORED) if row.grant in grants else row
            for row in opportunities
        )
        return held, grants
    if player_teams is None or "position" not in player_teams.columns:
        raise ValueError(f"forecast chip arm at GW{as_of_gw} needs player positions")
    positions = {
        int(key): str(position)
        for key, position in player_teams.select("player_key", "position").iter_rows()
    }
    xpts_by_gw: dict[int, dict[int, float]] = {}
    for gw, key, xpts in _normalise_predictions(predictions, as_of_gw).iter_rows():
        xpts_by_gw.setdefault(int(gw), {})[int(key)] = float(xpts)
    landmarks = landmark_gameweeks(fixtures, season=season)
    rows: list[ChipOpportunity] = []
    for row in opportunities:
        chip = row.chip
        if chip != "bboost" and chip != "freehit":
            rows.append(row)
            continue
        week = xpts_by_gw.get(row.gameweek)
        if week:
            gain = deadline_chip_gain(chip, week=week, positions=positions, owned=owned)
            rows.append(replace(row, score=gain))
        elif row.gameweek <= near_end:
            raise ValueError(
                f"forecast chip arm at GW{as_of_gw} has no forecasts for "
                f"GW{row.gameweek} inside the short horizon"
            )
        elif row.gameweek in landmarks[LANDMARK_OF[chip]]:
            rows.append(replace(row, score=0.0, rank=RANK_LANDMARK))
        else:
            rows.append(replace(row, score=0.0, rank=RANK_UNSCORED))
        logger.debug(
            "forecast chip arm gw=%s chip=%s target_gw=%s score=%.2f rank=%s",
            as_of_gw,
            chip,
            row.gameweek,
            rows[-1].score,
            rows[-1].rank,
        )
    return tuple(rows), grants


def _points_gated(
    opportunities: Sequence[ChipOpportunity],
    *,
    hold_gate: ChipHoldGate,
    fixtures: pl.DataFrame,
    season: str,
    rules: ChipRules,
    as_of_gw: int,
    near_end: int,
    predictions: pl.DataFrame | None,
    player_teams: pl.DataFrame | None,
    owned_player_keys: Sequence[int] | None,
    free_hit_market: FreeHitMarket | None,
) -> tuple[tuple[ChipOpportunity, ...], dict[ChipGrant, dict[int, float]]]:
    """Rescore BB / TC / FH in points and build per-grant near-week thresholds.

    Far weeks without forecasts score 0 (used only to rank force-play packing).
    Under ``centre: squad`` each grant's thresholds shift by
    ``hold_gate.squad_shift`` of its forecast gains over the window's
    remaining weeks (near and far).
    """
    owned = list(owned_player_keys or ())
    if not owned:
        # A draft deadline has no squad to value a chip on: hold BB / TC / FH
        # (the next deadline re-plans with the drafted fifteen); force-play
        # packing still applies.
        logger.info("chip hold gate gw=%s: no owned squad, holding BB/TC/FH", as_of_gw)
        held = tuple(
            row if row.chip == "wildcard" else replace(row, score=0.0)
            for row in opportunities
        )
        return held, {row.grant: {} for row in held if row.chip != "wildcard"}
    if player_teams is None or "position" not in player_teams.columns:
        raise ValueError(f"chip hold gate at GW{as_of_gw} needs player positions")
    positions = {
        int(key): str(position)
        for key, position in player_teams.select("player_key", "position").iter_rows()
    }
    xpts_by_gw: dict[int, dict[int, float]] = {}
    for gw, key, xpts in _normalise_predictions(predictions, as_of_gw).iter_rows():
        xpts_by_gw.setdefault(int(gw), {})[int(key)] = float(xpts)
    landmarks = landmark_gameweeks(fixtures, season=season)
    stops = {window.id: window.stop_event for window in rules.windows}
    gains: dict[ChipOpportunity, float] = {}
    forecast_gains: dict[ChipGrant, list[float]] = {}
    for row in opportunities:
        chip = row.chip
        if chip == "wildcard":
            continue
        week = xpts_by_gw.get(row.gameweek, {})
        if row.gameweek <= near_end and not week:
            raise ValueError(
                f"chip hold gate at GW{as_of_gw} has no forecasts for "
                f"GW{row.gameweek} inside the short horizon"
            )
        if week:
            gains[row] = deadline_chip_gain(
                chip,
                week=week,
                positions=positions,
                owned=owned,
                free_hit_gain=hold_gate.free_hit_gain,
                market=free_hit_market,
            )
            forecast_gains.setdefault(row.grant, []).append(gains[row])
    shifts: dict[ChipGrant, float] = {}
    rows: list[ChipOpportunity] = []
    thresholds: dict[ChipGrant, dict[int, float]] = {}
    for row in opportunities:
        chip = row.chip
        if chip == "wildcard":
            rows.append(row)
            continue
        gate = thresholds.setdefault(row.grant, {})
        if row.gameweek <= near_end:
            # ``centre: squad``: one shift per grant from every forecast week
            # left in its window (a near week always has forecasts).
            if row.grant not in shifts:
                shifts[row.grant] = hold_gate.squad_shift(
                    chip, row.window, forecast_gains[row.grant]
                )
            gate[row.gameweek] = hold_gate.threshold(
                chip,
                row.window,
                gameweek=row.gameweek,
                stop=stops[row.window],
                visible_landmarks=landmarks[LANDMARK_OF[chip]],
                shift=shifts[row.grant],
            )
        gain = gains.get(row, 0.0)
        logger.debug(
            "chip gate gw=%s chip=%s target_gw=%s gain=%.2f threshold=%s shift=%s",
            as_of_gw,
            chip,
            row.gameweek,
            gain,
            gate.get(row.gameweek),
            shifts.get(row.grant),
        )
        rows.append(replace(row, score=gain))
    return tuple(rows), thresholds


def score_chip_opportunities(
    fixtures: pl.DataFrame,
    *,
    season: str,
    rules: ChipRules,
    as_of_gw: int,
    predictions: pl.DataFrame | None = None,
    player_teams: pl.DataFrame | None = None,
    owned_player_keys: Sequence[int] | None = None,
    inventory: ChipInventory | None = None,
    gameweeks: Sequence[int] | None = None,
) -> tuple[ChipOpportunity, ...]:
    """Score coarse chip opportunities over the remaining half-season windows.

    Args:
        fixtures: Staged fixtures for double / blank counts.
        season: Fixture season label.
        rules: Chip allotment defining half-season windows and grants.
        as_of_gw: First gameweek to consider.
        predictions: Optional player expected points, one row per player × GW,
            forecast at ``as_of_gw``.
        player_teams: Optional ``player_key`` / ``team_key`` map.
        owned_player_keys: Current squad keys for continuity terms.
        inventory: Remaining uses; omitted means all grants available.
        gameweeks: Optional deadline filter.

    Returns:
        Opportunity rows sorted by chip order then gameweek.

    Raises:
        ValueError: ``predictions`` carries an ``as_of_gw`` other than
            ``as_of_gw`` or more than one row per ``(gw, player_key)``.
    """
    counts = team_fixture_counts(fixtures, season=season)
    landmarks = gameweek_landmarks(counts)
    if gameweeks is not None:
        landmarks = landmarks.filter(pl.col("gw").is_in(list(gameweeks)))
    landmark_by_gw: dict[int, tuple[int, int]] = {
        int(row["gw"]): (
            int(row["n_double_teams"]),
            int(row["n_blank_teams"]),
        )
        for row in landmarks.iter_rows(named=True)
    }
    fixtures_by_team = _fixture_count_lookup(counts)
    pred = _normalise_predictions(predictions, as_of_gw)
    teams = _player_team_lookup(player_teams)
    owned = list(owned_player_keys or ())
    owned_teams = [teams[key] for key in owned if key in teams]
    player_xpts = _player_xpts_by_gw(pred)
    team_xpts = _team_xpts_by_gw(pred, teams)
    bag = inventory if inventory is not None else None
    scored: list[ChipOpportunity] = []
    for window in rules.windows:
        if as_of_gw > window.stop_event:
            continue
        grants = {grant.name: grant for grant in rules.grants_for_window(window.id)}
        gws = _window_gameweeks(window, as_of_gw, gameweeks)
        for chip in _CHIP_ORDER:
            grant = grants.get(chip)
            if grant is None:
                continue
            if _window_uses_left(rules, bag, chip, window) <= 0:
                continue
            for gameweek in gws:
                score = _score_chip(
                    chip,
                    gameweek,
                    landmark_by_gw=landmark_by_gw,
                    fixtures_by_team=fixtures_by_team,
                    owned_teams=owned_teams,
                    player_teams=teams,
                    player_xpts=player_xpts,
                    team_xpts=team_xpts,
                    window=window,
                )
                scored.append(
                    ChipOpportunity(
                        chip=grant.name,
                        window=grant.window,
                        gameweek=gameweek,
                        score=score,
                    )
                )
    scored.sort(key=lambda row: (_CHIP_ORDER.index(row.chip), row.window, row.gameweek))
    return tuple(scored)


def windows_from_opportunities(
    opportunities: Sequence[ChipOpportunity],
    *,
    as_of_gw: int,
    short_horizon: int = DEFAULT_PLAN_HORIZON,
    rules: ChipRules | None = None,
    force_play: bool = True,
    thresholds: Mapping[ChipGrant, Mapping[int, float]] | None = None,
    points_grants: AbstractSet[ChipGrant] = frozenset(),
) -> ChipUseWindows:
    """Apply the option-value cut and emit ``ChipUseWindows``.

    Args:
        opportunities: Output of ``score_chip_opportunities``.
        as_of_gw: Current deadline.
        short_horizon: Planner look-ahead ``H``.
        rules: Optional chip windows; when set and ``force_play`` is true,
            remaining chips are force-packed onto their best remaining
            gameweeks of each half (see ``_best_packing``).
        force_play: When false, skip half-window force-packing even if
            ``rules`` is set. Option-value unique-best forces still apply.
        thresholds: Optional hold gate per grant: near gameweek → minimum
            score. A listed grant skips the option-value cut and is allowed
            only in its listed weeks whose score clears the threshold (an
            empty map holds it everywhere); force-play packing still applies
            and maximises listed (points) grants' scores before the rest.
        points_grants: Further grants scored in expected points (the
            ``forecast`` arm's BB / FH). They keep the option-value cut and
            its packing triggers; packing and forced-week collisions keep
            their scores apart from heuristic ones.

    The cut compares weeks by ``(rank, score)``; ``RANK_UNSCORED`` weeks
    are left out, and a grant with no other week is held (empty set).

    Returns:
        Allowed / forced / no-chip hooks for the short-horizon MILP.
    """
    near_end = min(38, as_of_gw + short_horizon - 1)
    # Grant-keyed only: bare chip-name maps would fold first-/second-half uses.
    by_grant: dict[ChipGrant, list[ChipOpportunity]] = {}
    for row in opportunities:
        by_grant.setdefault(row.grant, []).append(row)

    allowed: dict[ChipName, set[int]] = {}
    forced_candidates: dict[ChipName, int] = {}
    must_use: dict[ChipName, frozenset[int]] = {}
    # Option-value cut is per ChipGrant: second-half doubles must not empty the
    # first-half allow-list (and vice versa).
    for grant, rows in by_grant.items():
        if thresholds is not None and grant in thresholds:
            scores = {row.gameweek: row.score for row in rows}
            allowed.setdefault(grant.name, set()).update(
                gw
                for gw, limit in thresholds[grant].items()
                if gw in scores and scores[gw] + _SCORE_EPS >= limit
            )
            continue
        ranked = {
            row.gameweek: (row.rank, row.score)
            for row in rows
            if row.rank != RANK_UNSCORED
        }
        if not ranked:
            allowed.setdefault(grant.name, set())
            continue
        best = max(ranked.values())
        later = [value for gw, value in ranked.items() if gw > near_end]
        deferred_best = max(later) if later else (RANK_SCORED, 0.0)
        keep: set[int] = set()
        for gameweek, value in ranked.items():
            if _at_least(value, deferred_best if gameweek <= near_end else best):
                keep.add(gameweek)
        best_gws = [
            gw
            for gw, (rank, score) in ranked.items()
            if rank == best[0] and abs(score - best[1]) <= _SCORE_EPS
        ]
        keep.update(best_gws)
        allowed.setdefault(grant.name, set()).update(keep)
        if (
            len(best_gws) == 1
            and best_gws[0] <= near_end
            and _at_least(best, deferred_best)
        ):
            forced_candidates[grant.name] = best_gws[0]

    if force_play and rules is not None:
        _apply_force_play_packing(
            rules,
            by_grant=by_grant,
            allowed=allowed,
            forced_candidates=forced_candidates,
            must_use=must_use,
            as_of_gw=as_of_gw,
            near_end=near_end,
            gated_grants=frozenset(thresholds or ()),
            points_grants=frozenset(thresholds or ()) | frozenset(points_grants),
        )

    points_chips = {grant.name for grant in (*(thresholds or ()), *points_grants)}
    forced = _resolve_forced_collisions(forced_candidates, by_grant, points_chips)
    # Force-play packing may have dropped a colliding option-value force;
    # keep every surviving forced week allowed.
    for chip, gameweek in forced.items():
        allowed.setdefault(chip, set()).add(gameweek)

    no_chip: set[int] = set()
    if allowed:
        for gameweek in range(as_of_gw, near_end + 1):
            if any(gameweek in weeks for weeks in allowed.values()):
                continue
            no_chip.add(gameweek)
    # Forced weeks must never land in no_chip.
    for gameweek in forced.values():
        no_chip.discard(gameweek)

    # Keep empty sets: a missing key would leave a held chip unrestricted.
    # The option-value cut always keeps a best week, so only gated chips
    # can be empty here.
    return ChipUseWindows(
        allowed={chip: frozenset(weeks) for chip, weeks in allowed.items()},
        forced={chip: frozenset({gw}) for chip, gw in forced.items()},
        must_use=must_use,
        no_chip=frozenset(no_chip),
    )


def _apply_force_play_packing(
    rules: ChipRules,
    *,
    by_grant: Mapping[ChipGrant, Sequence[ChipOpportunity]],
    allowed: dict[ChipName, set[int]],
    forced_candidates: dict[ChipName, int],
    must_use: dict[ChipName, frozenset[int]],
    as_of_gw: int,
    near_end: int,
    gated_grants: AbstractSet[ChipGrant],
    points_grants: AbstractSet[ChipGrant],
) -> None:
    """Pack remaining chips onto their best remaining GWs of each half-window.

    Triggers when ``stop_event`` is inside the short horizon, or when the
    number of remaining chips is at least the number of remaining
    gameweeks in the window (must play from now or a grant expires). A
    window with a remaining grant in ``gated_grants`` (hold gate on) uses
    only the second trigger: the gate's hold value already falls to zero
    as the window ends, and forcing on a long-range forecast as soon as
    the window end enters the horizon made the played week depend on the
    horizon (live GW14: Free Hit forced at once under H=7, held under H=3). Each
    remaining grant gets a distinct week from every remaining week of the
    window, chosen by ``_best_packing`` (``points_grants`` are scored in
    expected points). Assignments overwrite option-value forces for the
    same chip; per-GW collisions are resolved later by
    ``_resolve_forced_collisions``. When the window's ``stop_event`` is inside
    the horizon and remaining weeks outnumber chips, no week is pinned: each
    chip goes into ``must_use`` with every remaining week, so the MILP plays
    it once on the week its own objective prefers.
    """
    for window in rules.windows:
        if as_of_gw > window.stop_event:
            continue
        grants_left: list[ChipGrant] = [
            ChipGrant(name=chip, window=window.id)
            for chip in _CHIP_ORDER
            if by_grant.get(ChipGrant(name=chip, window=window.id))
        ]
        if not grants_left:
            continue
        eligible = list(range(max(window.start_event, as_of_gw), window.stop_event + 1))
        if not eligible:
            continue
        stop_in_horizon = window.stop_event <= near_end
        scarce = len(eligible) <= len(grants_left)
        gated = any(grant in gated_grants for grant in grants_left)
        if not scarce and (gated or not stop_in_horizon):
            continue
        score_at: dict[tuple[ChipName, int], float] = {
            (row.chip, row.gameweek): row.score
            for grant in grants_left
            for row in by_grant.get(grant, ())
        }
        landmarks = frozenset(
            (row.chip, row.gameweek)
            for grant in grants_left
            for row in by_grant.get(grant, ())
            if row.rank == RANK_LANDMARK
        )
        if stop_in_horizon and not scarce:
            # Every remaining week is inside the horizon, so the MILP can see
            # them all: require each chip once and let it pick the week. A
            # pinned week came from heuristic scores that tie in a half with
            # no landmarks, which put a Free Hit on the last week (bug:calc).
            for grant in grants_left:
                forced_candidates.pop(grant.name, None)
                must_use[grant.name] = frozenset(eligible)
                allowed.setdefault(grant.name, set()).update(eligible)
            continue
        plan = _best_packing(
            grants_left, eligible, score_at, points_grants, landmarks=landmarks
        )
        for grant, gameweek in plan.items():
            forced_candidates[grant.name] = gameweek
            allowed.setdefault(grant.name, set()).add(gameweek)


def _best_packing(
    grants: Sequence[ChipGrant],
    weeks: Sequence[int],
    score_at: Mapping[tuple[ChipName, int], float],
    points_grants: AbstractSet[ChipGrant],
    *,
    landmarks: AbstractSet[tuple[str, int]] = frozenset(),
) -> dict[ChipGrant, int]:
    """Return the best one-chip-per-week placement of ``grants`` on ``weeks``.

    Places ``min(len(grants), len(weeks))`` grants on distinct weeks (a
    missing score counts 0.0) and picks the placement that maximises, in
    order: (0) how many grants land on one of their ``landmarks`` weeks
    (``RANK_LANDMARK``: unforecast, so no score; empty except under the
    ``forecast`` arm), (1) the summed score of ``points_grants`` (expected points under
    the hold gate), (2) the summed score of the other grants (heuristic
    units: Wildcard, or every grant when ungated), so a heuristic score is
    never traded against points; (3) each grant's week, compared in
    ``grants`` order (fixed chip order BB, TC, FH, WC), later first, an
    unplaced grant counting as week 0. With all scores equal, (3) puts BB
    on the last week, TC on the one before, and so on: the old last-n rule.

    Exhaustive search: at most 4 grants, and packing fires only near a
    window's end or when weeks are scarce, so at most ``P(19, 4)`` (in
    practice ``P(H, 4)``) placements. Sums use ``math.fsum`` so equal
    multisets of scores tie exactly and fall through to the week order.
    """
    n_pack = min(len(grants), len(weeks))

    def key(plan: dict[ChipGrant, int]) -> tuple[int, float, float, tuple[int, ...]]:
        scores = [
            (grant, score_at.get((grant.name, gw), 0.0)) for grant, gw in plan.items()
        ]
        return (
            sum((grant.name, gw) in landmarks for grant, gw in plan.items()),
            math.fsum(score for grant, score in scores if grant in points_grants),
            math.fsum(score for grant, score in scores if grant not in points_grants),
            tuple(plan.get(grant, 0) for grant in grants),
        )

    plans = (
        dict(zip(chosen, placed, strict=True))
        for chosen in combinations(grants, n_pack)
        for placed in permutations(weeks, n_pack)
    )
    return max(plans, key=key)


def _resolve_forced_collisions(
    forced_candidates: Mapping[ChipName, int],
    by_grant: Mapping[ChipGrant, Sequence[ChipOpportunity]],
    points_chips: AbstractSet[str] = frozenset(),
) -> dict[ChipName, int]:
    """Keep at most one forced chip per gameweek (higher score wins).

    When the colliding chips mix ``points_chips`` (expected points) with
    heuristic ones, scores are not compared and fixed chip order decides.
    """
    score_at = {
        (row.chip, row.gameweek): row.score
        for rows in by_grant.values()
        for row in rows
    }
    by_gw: dict[int, list[ChipName]] = {}
    for chip, gameweek in forced_candidates.items():
        by_gw.setdefault(gameweek, []).append(chip)
    chosen: dict[ChipName, int] = {}
    for gameweek, chips in by_gw.items():
        mixed = len({chip in points_chips for chip in chips}) > 1
        winner = max(
            chips,
            key=lambda chip: (
                0.0 if mixed else score_at.get((chip, gameweek), 0.0),
                -_CHIP_ORDER.index(chip),
            ),
        )
        chosen[winner] = gameweek
    return chosen


def _at_least(value: tuple[int, float], other: tuple[int, float]) -> bool:
    """Return whether ``(rank, score)`` ``value`` ranks at least ``other``.

    A higher rank wins outright; equal ranks compare scores with
    ``_SCORE_EPS`` slack (the cut's tolerance).
    """
    if value[0] != other[0]:
        return value[0] > other[0]
    return value[1] + _SCORE_EPS >= other[1]


def _score_chip(
    chip: ChipName,
    gameweek: int,
    *,
    landmark_by_gw: Mapping[int, tuple[int, int]],
    fixtures_by_team: Mapping[tuple[int, int], int],
    owned_teams: Sequence[int],
    player_teams: Mapping[int, int],
    player_xpts: Mapping[tuple[int, int], float],
    team_xpts: Mapping[tuple[int, int], float],
    window: ChipWindow,
) -> float:
    n_double, n_blank = landmark_by_gw.get(gameweek, (0, 0))
    owned_doubles = sum(
        1 for team in owned_teams if fixtures_by_team.get((gameweek, team), 0) >= 2
    )
    owned_blanks = sum(
        1 for team in owned_teams if fixtures_by_team.get((gameweek, team), 0) == 0
    )
    mean_owned = _mean_owned_xpts(gameweek, owned_teams, team_xpts, player_xpts)
    peak = _peak_player_xpts(gameweek, player_xpts)
    peak_team_double = _peak_on_double(
        gameweek, player_xpts, player_teams, fixtures_by_team, n_double
    )
    if chip == "bboost":
        squad_term = owned_doubles * mean_owned
        league_term = float(n_double) * 0.5
        return squad_term + league_term
    if chip == "3xc":
        double_bonus = 0.5 if peak_team_double else 0.0
        return peak * (1.0 + double_bonus) + 0.1 * float(n_double)
    if chip == "freehit":
        squad_term = owned_blanks * mean_owned
        league_term = float(n_blank) * 0.5
        return squad_term + league_term
    # Wildcard: restructure before the next double in this half.
    next_double = _next_double_gw(gameweek, landmark_by_gw, window)
    if next_double is None:
        return float(owned_blanks) + 0.1 * float(n_blank)
    ahead_doubles = sum(
        1 for team in owned_teams if fixtures_by_team.get((next_double, team), 0) >= 2
    )
    mismatch = max(0, len(owned_teams) - ahead_doubles) if owned_teams else 15
    gap = next_double - gameweek
    proximity = 1.0 / float(gap) if gap > 0 else 0.0
    next_n_double, _ = landmark_by_gw.get(next_double, (0, 0))
    return float(mismatch) * proximity + 0.25 * float(next_n_double)


def _next_double_gw(
    gameweek: int,
    landmark_by_gw: Mapping[int, tuple[int, int]],
    window: ChipWindow,
) -> int | None:
    candidates = [
        gw
        for gw, (n_double, _) in landmark_by_gw.items()
        if gameweek < gw <= window.stop_event and n_double > 0
    ]
    return min(candidates) if candidates else None


def _window_gameweeks(
    window: ChipWindow,
    as_of_gw: int,
    gameweeks: Sequence[int] | None,
) -> list[int]:
    start = max(window.start_event, as_of_gw)
    gws = list(range(start, window.stop_event + 1))
    if gameweeks is not None:
        allowed = set(gameweeks)
        gws = [gw for gw in gws if gw in allowed]
    return gws


def _window_uses_left(
    rules: ChipRules,
    inventory: ChipInventory | None,
    chip: ChipName,
    window: ChipWindow,
) -> int:
    """Return uses left for ``chip`` inside ``window`` (mirrors plan caps)."""
    granted = sum(
        1 for grant in rules.grants if grant.name == chip and grant.window == window.id
    )
    if inventory is None:
        return granted
    if inventory.remaining.get(chip, 0) <= 0:
        return 0
    played = sum(
        1
        for play in inventory.played
        if play.name == chip and window.start_event <= play.gw <= window.stop_event
    )
    return max(0, granted - played)


def _fixture_count_lookup(
    counts: pl.DataFrame,
) -> dict[tuple[int, int], int]:
    if counts.is_empty():
        return {}
    return {
        (int(gw), int(team)): int(n)
        for gw, team, n in counts.select("gw", "team_key", "n_fixtures").iter_rows()
    }


def _normalise_predictions(
    predictions: pl.DataFrame | None, as_of_gw: int
) -> pl.DataFrame:
    if predictions is None or predictions.is_empty():
        return pl.DataFrame(
            schema={
                "gw": pl.Int64(),
                "player_key": pl.Int64(),
                "xpts": pl.Float64(),
            }
        )
    frame = predictions
    if "gw" not in frame.columns and "target_gw" in frame.columns:
        frame = frame.rename({"target_gw": "gw"})
    needed = {"gw", "player_key", "xpts"}
    if not needed <= set(frame.columns):
        return pl.DataFrame(
            schema={
                "gw": pl.Int64(),
                "player_key": pl.Int64(),
                "xpts": pl.Float64(),
            }
        )
    if "as_of_gw" in frame.columns:
        other = sorted(
            int(gw)
            for gw in frame["as_of_gw"].unique().to_list()
            if gw is not None and int(gw) != as_of_gw
        )
        if other:
            raise ValueError(
                f"chip scheduler at GW{as_of_gw} got predictions made at as_of_gw "
                f"{', '.join(map(str, other))}; pass only forecasts made at the "
                "deadline being planned"
            )
    frame = frame.select("gw", "player_key", "xpts")
    duplicates = frame.height - frame.select("gw", "player_key").n_unique()
    if duplicates:
        raise ValueError(
            f"chip scheduler at GW{as_of_gw} needs one row per (gw, player_key) "
            f"(one forecast deadline, fixtures summed); got {duplicates} duplicate rows"
        )
    return frame


def _player_team_lookup(player_teams: pl.DataFrame | None) -> dict[int, int]:
    if player_teams is None or player_teams.is_empty():
        return {}
    if not {"player_key", "team_key"} <= set(player_teams.columns):
        return {}
    return {
        int(player): int(team)
        for player, team in player_teams.select("player_key", "team_key")
        .unique(subset=["player_key"])
        .iter_rows()
    }


def _player_xpts_by_gw(
    predictions: pl.DataFrame,
) -> dict[tuple[int, int], float]:
    if predictions.is_empty():
        return {}
    return {
        (int(gw), int(player)): float(xpts)
        for gw, player, xpts in predictions.select(
            "gw", "player_key", "xpts"
        ).iter_rows()
    }


def _team_xpts_by_gw(
    predictions: pl.DataFrame, teams: Mapping[int, int]
) -> dict[tuple[int, int], float]:
    if predictions.is_empty() or not teams:
        return {}
    totals: dict[tuple[int, int], float] = {}
    for gw, player, xpts in predictions.select("gw", "player_key", "xpts").iter_rows():
        team = teams.get(int(player))
        if team is None:
            continue
        key = (int(gw), int(team))
        totals[key] = totals.get(key, 0.0) + float(xpts)
    return totals


def _mean_owned_xpts(
    gameweek: int,
    owned_teams: Sequence[int],
    team_xpts: Mapping[tuple[int, int], float],
    player_xpts: Mapping[tuple[int, int], float],
) -> float:
    if owned_teams:
        values = [team_xpts.get((gameweek, team), 0.0) for team in owned_teams]
        if values:
            return sum(values) / float(len(values))
    week = [score for (gw, _), score in player_xpts.items() if gw == gameweek]
    if not week:
        return 1.0
    return sum(week) / float(len(week))


def _peak_player_xpts(
    gameweek: int, player_xpts: Mapping[tuple[int, int], float]
) -> float:
    week = [score for (gw, _), score in player_xpts.items() if gw == gameweek]
    return max(week) if week else 0.0


def _peak_on_double(
    gameweek: int,
    player_xpts: Mapping[tuple[int, int], float],
    player_teams: Mapping[int, int],
    fixtures_by_team: Mapping[tuple[int, int], int],
    n_double_teams: int,
) -> bool:
    """Return whether the peak-xpts player's team has a double this week."""
    peak = _peak_player_xpts(gameweek, player_xpts)
    if peak <= 0.0:
        return n_double_teams > 0
    for (gw, player), score in player_xpts.items():
        if gw != gameweek or abs(score - peak) > _SCORE_EPS:
            continue
        team = player_teams.get(player)
        if team is None:
            return n_double_teams > 0
        return fixtures_by_team.get((gameweek, team), 0) >= 2
    return n_double_teams > 0
