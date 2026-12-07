"""Sample-average XI / bench / captain selection on a fixed fifteen.

Wave D1 (M2/M3): maximise mean realised points across shared scenarios with
autosub and captain/vice fallback applied per draw. Exact enumeration of
valid lineups for a locked 15 (formations × captain/vice × outfield bench
order) is the sample-average approximation for the single-GW problem.
``bench_weight`` is not used.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import combinations, permutations

import numpy as np
import polars as pl

from fplt.optimise.scenarios import ScenarioBundle, mean_realised_lineup
from fplt.optimise.squad_integrity import locked_fifteen_issue
from fplt.scoring.chips import armband_multiplier

_XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
_XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
_XI_SIZE = 11
_POS = ("GK", "DEF", "MID", "FWD")
_POS_ORDER = {"GK": 0, "DEF": 1, "MID": 2, "FWD": 3}
_log = logging.getLogger(__name__)

DEFAULT_HAUL_WEIGHT = 0.05


@dataclass(frozen=True)
class LineupSelection:
    """XI, bench order, and armbands that maximise scenario-mean points."""

    players: pl.DataFrame
    mean_points: float


def select_lineup_scenarios(
    squad: pl.DataFrame,
    bundle: ScenarioBundle,
    *,
    chip: str | None = None,
    p_haul: dict[int, float] | None = None,
    haul_tiebreak: float = 1e-3,
) -> LineupSelection:
    """Choose XI, bench order, captain, and vice by sample-average realised pts.

    Args:
        squad: Exactly fifteen rows with ``player_key`` and ``position``.
            Optional ``xpts`` / ``team_key`` / ``price`` are passed through.
        bundle: Shared scenarios covering every squad ``player_key``.
        chip: Optional chip (``bboost`` / ``3xc``) applied in every scenario.
        p_haul: Optional haul probabilities for captaincy tie-break (M3).
        haul_tiebreak: Weight on captain ``p_haul`` added to the mean so near
            ties prefer explosive captains when ``p_haul`` is provided.

    Returns:
        The fifteen with ``in_xi``, ``captain``, ``vice``, ``bench_slot``, and
        the scenario-mean realised points.

    Raises:
        ValueError: Squad size/positions invalid, or bundle missing a player.
    """
    locked = _validate_squad(squad)
    keys = [int(value) for value in locked["player_key"].to_list()]
    positions = {
        int(row["player_key"]): str(row["position"])
        for row in locked.iter_rows(named=True)
    }
    by_pos = {
        position: [key for key in keys if positions[key] == position]
        for position in _POS
    }
    for position, members in by_pos.items():
        if not members and position == "GK":
            raise ValueError("squad needs two goalkeepers")
    index = {key: bundle.index_of(key) for key in keys}
    points = bundle.points
    minutes = bundle.minutes
    haul = p_haul or {}
    any_blank = bool(np.any(minutes <= 0))
    # Player keys that blank in at least one sim — only they need every vice.
    may_blank = frozenset(key for key in keys if bool(np.any(minutes[index[key]] <= 0)))

    best_mean = -np.inf
    best_score = -np.inf
    best: tuple[tuple[int, ...], tuple[int, ...], int, int] | None = None
    n_sims = int(points.shape[1])

    for xi_keys in _iter_valid_xis(by_pos):
        xi_set = set(xi_keys)
        bench_outfield = tuple(
            key for key in keys if key not in xi_set and positions[key] != "GK"
        )
        reserve_gk = next(
            key for key in keys if key not in xi_set and positions[key] == "GK"
        )
        xi_idx = [index[key] for key in xi_keys]
        xi_pos = [positions[key] for key in xi_keys]
        # Bench order only affects autosub; armbands are scored on the
        # resulting active set. Evaluate autosub once per (XI, bench), then
        # try captain/vice pairs without re-running substitutions.
        outfield_orders: Iterable[tuple[int, ...]]
        if any_blank:
            outfield_orders = permutations(bench_outfield)
        else:
            outfield_orders = (bench_outfield,)
        armbands = _armband_pairs(
            xi_keys,
            any_blank=any_blank,
            haul=haul,
            captain_may_blank=may_blank,
        )
        for outfield_order in outfield_orders:
            bench_keys = outfield_order + (reserve_gk,)
            bench_idx = [index[key] for key in bench_keys]
            bench_pos = [positions[key] for key in bench_keys]
            states = [
                _autosub_state(
                    xi_idx=xi_idx,
                    xi_pos=xi_pos,
                    bench_idx=bench_idx,
                    bench_pos=bench_pos,
                    pts=points[:, sim],
                    mins=minutes[:, sim],
                )
                for sim in range(n_sims)
            ]
            for captain, vice in armbands:
                means = _mean_from_states(
                    states,
                    captain_i=index[captain],
                    vice_i=index[vice],
                    points=points,
                    minutes=minutes,
                    chip=chip,
                    bench_idx=bench_idx,
                )
                haul_bonus = haul_tiebreak * float(haul.get(captain, 0.0))
                score = means + haul_bonus
                if score > best_score + 1e-12:
                    best_score = score
                    best_mean = means
                    best = (xi_keys, bench_keys, captain, vice)

    if best is None:
        raise ValueError("no valid XI for this squad")
    xi_keys, bench_keys, captain, vice = best
    return LineupSelection(
        players=_annotate(locked, xi_keys, bench_keys, captain, vice),
        mean_points=float(best_mean),
    )


def select_lineup_expected(
    squad: pl.DataFrame,
    *,
    haul_weight: float = 0.05,
) -> LineupSelection:
    """EV lineup with optional ``p_haul`` captaincy tilt when samples are absent.

    Builds a one-sim bundle from ``xpts`` (everyone plays 90) so the same
    enumerator applies. Captain objective uses ``xpts + haul_weight * p_haul``.

    Args:
        squad: Fifteen rows with ``player_key``, ``position``, ``xpts``, and
            optionally ``p_haul``.
        haul_weight: Weight on ``p_haul`` in the captaincy tie-break.

    Returns:
        A :class:`LineupSelection` under the degenerate one-sim bundle.
    """
    required = {"player_key", "position", "xpts"}
    missing = required - set(squad.columns)
    if missing:
        raise ValueError(f"squad missing columns: {sorted(missing)}")
    locked = _validate_squad(squad)
    keys = [int(value) for value in locked["player_key"].to_list()]
    xpts = {
        int(row["player_key"]): float(row["xpts"])
        for row in locked.iter_rows(named=True)
    }
    haul = {
        int(row["player_key"]): float(row["p_haul"])
        for row in locked.iter_rows(named=True)
        if "p_haul" in locked.columns and row["p_haul"] is not None
    }
    bundle = ScenarioBundle(
        player_keys=np.asarray(keys, dtype=np.int64),
        points=np.asarray([[xpts[key]] for key in keys], dtype=np.float64),
        minutes=np.full((len(keys), 1), 90, dtype=np.int64),
    )
    return select_lineup_scenarios(
        locked,
        bundle,
        p_haul=haul or None,
        haul_tiebreak=haul_weight,
    )


def _validate_squad(squad: pl.DataFrame) -> pl.DataFrame:
    issue = locked_fifteen_issue(squad)
    if issue is not None:
        raise ValueError(issue)
    return squad.sort("player_key")


def _armband_pairs(
    xi_keys: tuple[int, ...],
    *,
    any_blank: bool,
    haul: dict[int, float],
    captain_may_blank: frozenset[int] | None = None,
) -> Sequence[tuple[int, int]]:
    """Captain/vice pairs to try for one XI.

    When nobody ever blanks, vice never receives the armband, so pick a
    deterministic vice (lowest ``player_key`` among non-captains) and only
    vary the captain. With blanks, enumerate every ordered pair for captains
    who can blank; captains who play in every sim keep a fixed vice.
    """
    pairs: list[tuple[int, int]] = []
    if any_blank:
        blank_caps = captain_may_blank or frozenset(xi_keys)
        for captain in xi_keys:
            if captain in blank_caps:
                pairs.extend((captain, vice) for vice in xi_keys if vice != captain)
            else:
                pairs.append((captain, min(key for key in xi_keys if key != captain)))
    else:
        for captain in xi_keys:
            vice = min(key for key in xi_keys if key != captain)
            pairs.append((captain, vice))
    # Prefer higher-haul captains earlier only for readability; search is exact.
    if haul:
        pairs.sort(key=lambda pair: -float(haul.get(pair[0], 0.0)))
    return pairs


def _iter_valid_xis(
    by_pos: dict[str, list[int]],
) -> Sequence[tuple[int, ...]]:
    gks = by_pos["GK"]
    defs = by_pos["DEF"]
    mids = by_pos["MID"]
    fwds = by_pos["FWD"]
    formations: list[tuple[int, int, int]] = []
    for n_def in range(_XI_MIN["DEF"], _XI_MAX["DEF"] + 1):
        for n_mid in range(_XI_MIN["MID"], _XI_MAX["MID"] + 1):
            n_fwd = _XI_SIZE - 1 - n_def - n_mid
            if n_fwd < _XI_MIN["FWD"] or n_fwd > _XI_MAX["FWD"]:
                continue
            if n_def > len(defs) or n_mid > len(mids) or n_fwd > len(fwds):
                continue
            formations.append((n_def, n_mid, n_fwd))
    xis: list[tuple[int, ...]] = []
    for gk in gks:
        for n_def, n_mid, n_fwd in formations:
            for def_set in combinations(defs, n_def):
                for mid_set in combinations(mids, n_mid):
                    for fwd_set in combinations(fwds, n_fwd):
                        xi = (gk, *def_set, *mid_set, *fwd_set)
                        xis.append(tuple(sorted(xi)))
    return xis


@dataclass(frozen=True)
class _AutosubState:
    """Per-sim autosub outcome reused across captain/vice pairs."""

    active: frozenset[int]
    used_bench: frozenset[int]
    xi_sum: float


def _autosub_state(
    *,
    xi_idx: list[int],
    xi_pos: list[str],
    bench_idx: list[int],
    bench_pos: list[str],
    pts: np.ndarray,
    mins: np.ndarray,
) -> _AutosubState:
    """Apply FPL autosubs for one scenario; return active XI and points sum."""
    order = sorted(
        range(len(xi_idx)),
        key=lambda i: (_POS_ORDER[xi_pos[i]], xi_idx[i]),
    )
    active = set(xi_idx)
    counts = {position: 0 for position in _POS}
    for pos in xi_pos:
        counts[pos] += 1
    used_bench: set[int] = set()
    for slot in order:
        starter = xi_idx[slot]
        if int(mins[starter]) > 0:
            continue
        blank_pos = xi_pos[slot]
        for bench_slot, sub in enumerate(bench_idx):
            if sub in used_bench or int(mins[sub]) <= 0:
                continue
            sub_pos = bench_pos[bench_slot]
            if not _eligible_sub(blank_pos, sub_pos, counts):
                continue
            active.discard(starter)
            active.add(sub)
            used_bench.add(sub)
            counts[blank_pos] -= 1
            counts[sub_pos] += 1
            break
    xi_sum = 0.0
    for key in active:
        if int(mins[key]) > 0:
            xi_sum += float(pts[key])
    return _AutosubState(
        active=frozenset(active),
        used_bench=frozenset(used_bench),
        xi_sum=xi_sum,
    )


def _finish_one_sim(
    state: _AutosubState,
    *,
    captain_i: int,
    vice_i: int,
    pts: np.ndarray,
    mins: np.ndarray,
    chip: str | None,
    bench_idx: list[int],
) -> float:
    """Add captain/vice armband and optional bench boost to an autosub state."""
    total = state.xi_sum
    multiplier = float(armband_multiplier(chip))
    if int(mins[captain_i]) > 0:
        total += (multiplier - 1.0) * float(pts[captain_i])
    elif int(mins[vice_i]) > 0:
        # The vice inherits the whole armband, Triple Captain included.
        if vice_i in state.active:
            total += (multiplier - 1.0) * float(pts[vice_i])
        else:
            total += multiplier * float(pts[vice_i])
    if chip == "bboost":
        for sub in bench_idx:
            if sub not in state.used_bench and int(mins[sub]) > 0:
                total += float(pts[sub])
    return total


def _mean_from_states(
    states: Sequence[_AutosubState],
    *,
    captain_i: int,
    vice_i: int,
    points: np.ndarray,
    minutes: np.ndarray,
    chip: str | None,
    bench_idx: list[int],
) -> float:
    """Scenario-mean points for one captain/vice on precomputed autosub states."""
    total = 0.0
    for sim, state in enumerate(states):
        total += _finish_one_sim(
            state,
            captain_i=captain_i,
            vice_i=vice_i,
            pts=points[:, sim],
            mins=minutes[:, sim],
            chip=chip,
            bench_idx=bench_idx,
        )
    return total / float(len(states))


def _eligible_sub(
    blank_position: str, sub_position: str, counts: dict[str, int]
) -> bool:
    if blank_position == "GK":
        return sub_position == "GK"
    if sub_position == "GK":
        return False
    trial = dict(counts)
    trial[blank_position] -= 1
    trial[sub_position] += 1
    if sum(trial.values()) != _XI_SIZE:
        return False
    return all(trial[position] >= minimum for position, minimum in _XI_MIN.items())


def _annotate(
    squad: pl.DataFrame,
    xi_keys: tuple[int, ...],
    bench_keys: tuple[int, ...],
    captain: int,
    vice: int,
) -> pl.DataFrame:
    xi_set = set(xi_keys)
    slots = {key: slot for slot, key in enumerate(bench_keys, start=1)}
    return squad.with_columns(
        pl.col("player_key").is_in(list(xi_set)).alias("in_xi"),
        (pl.col("player_key") == captain).alias("captain"),
        (pl.col("player_key") == vice).alias("vice"),
        pl.col("player_key")
        .replace_strict(slots, default=None)
        .cast(pl.Int64)
        .alias("bench_slot"),
    )


def verify_lineup_mean(
    selection: LineupSelection,
    bundle: ScenarioBundle,
    *,
    chip: str | None = None,
) -> float:
    """Recompute mean via :func:`mean_realised_lineup` (slow path check)."""
    return mean_realised_lineup(selection.players, bundle, chip=chip)


@dataclass(frozen=True)
class EvVsSaaLineup:
    """Scenario-mean points for EV vs SAA lineups on one locked fifteen.

    ``delta`` is ``saa_mean - ev_mean`` (positive ⇒ SAA wins under the joint
    samples). Primary FDB-241 metric: scenario lineup points vs EV.
    """

    ev_mean: float
    saa_mean: float
    delta: float
    ev: LineupSelection
    saa: LineupSelection


def compare_ev_vs_saa_lineup(
    squad: pl.DataFrame,
    bundle: ScenarioBundle,
    *,
    chip: str | None = None,
    haul_weight: float = DEFAULT_HAUL_WEIGHT,
) -> EvVsSaaLineup:
    """Score EV and SAA lineups under the same joint scenario bundle.

    Both selections are evaluated with :func:`mean_realised_lineup` on
    ``bundle`` so the comparison is scenario lineup points vs EV — not
    season points (that gate lives on the promote board).

    Args:
        squad: Locked fifteen with ``player_key``, ``position``, ``xpts``,
            and optionally ``p_haul``.
        bundle: Joint Monte Carlo scenarios covering every squad player.
        chip: Optional chip applied in every scenario.
        haul_weight: Captaincy tilt weight for the EV path.

    Returns:
        Means, delta (SAA − EV), and both selections.

    Raises:
        ValueError: Squad or bundle is invalid.
    """
    ev = select_lineup_expected(squad, haul_weight=haul_weight)
    haul = {
        int(row["player_key"]): float(row["p_haul"])
        for row in squad.iter_rows(named=True)
        if "p_haul" in squad.columns and row.get("p_haul") is not None
    }
    saa = select_lineup_scenarios(
        squad,
        bundle,
        chip=chip,
        p_haul=haul or None,
        haul_tiebreak=haul_weight,
    )
    ev_mean = mean_realised_lineup(ev.players, bundle, chip=chip)
    saa_mean = float(saa.mean_points)
    return EvVsSaaLineup(
        ev_mean=float(ev_mean),
        saa_mean=saa_mean,
        delta=float(saa_mean - ev_mean),
        ev=ev,
        saa=saa,
    )


def reoptimize_plan_lineups(
    picks: pl.DataFrame,
    *,
    scenarios: ScenarioBundle | None = None,
    p_haul: pl.DataFrame | None = None,
    haul_weight: float = DEFAULT_HAUL_WEIGHT,
    scenario_step: int = 0,
) -> pl.DataFrame:
    """Replace XI / captain / vice on each *locked* fifteen via SAA / EV.

    Locked fifteens come from non-sold rows that pass the formation check.
    Steps that are not a legal fifteen (common for continuous far steps under
    relax-and-fix after 0.5-thresholding) keep the MILP lineup and are
    skipped — except ``scenario_step`` (default 0, the actionable week), which
    must be a legal locked fifteen.

    When ``scenarios`` is set, ``scenario_step`` uses the joint bundle; other
    reopted steps use EV + optional ``p_haul``. ``bench_slot`` is computed but
    dropped so the frame still matches ``HorizonPickSchema``.

    Args:
        picks: Horizon picks (``HorizonPickSchema`` columns).
        scenarios: Optional shared scenarios for ``scenario_step``.
        p_haul: Optional ``player_key``, ``step``, ``p_haul`` for captaincy.
        haul_weight: Weight on ``p_haul`` for the EV path.
        scenario_step: Horizon step that consumes ``scenarios`` and must be
            a legal locked fifteen.

    Returns:
        A copy of ``picks`` with updated ``in_xi`` / ``captain`` / ``vice``.

    Raises:
        ValueError: ``scenario_step``'s kept squad is not a valid fifteen.
    """
    if picks.is_empty():
        return picks
    steps = sorted(int(value) for value in picks["step"].unique().to_list())
    haul_by_step: dict[int, dict[int, float]] = {}
    if p_haul is not None and not p_haul.is_empty():
        required = {"player_key", "step", "p_haul"}
        missing = required - set(p_haul.columns)
        if missing:
            raise ValueError(f"p_haul missing columns: {sorted(missing)}")
        for row in p_haul.iter_rows(named=True):
            if row["p_haul"] is None:
                continue
            step = int(row["step"])
            haul_by_step.setdefault(step, {})[int(row["player_key"])] = float(
                row["p_haul"]
            )
    pieces: list[pl.DataFrame] = []
    for step in steps:
        part = picks.filter(pl.col("step") == step)
        kept = part.filter(~pl.col("sold")) if "sold" in part.columns else part
        issue = locked_fifteen_issue(kept)
        if issue is not None:
            if step == scenario_step:
                raise ValueError(
                    f"lineup reopt requires a locked fifteen on scenario_step "
                    f"{scenario_step}: {issue}"
                )
            # Far continuous steps under RAF often threshold to illegal counts;
            # they are look-ahead only — keep the MILP XI and move on.
            _log.warning(
                "skipping lineup reopt on step %s (%s); keeping MILP lineup",
                step,
                issue,
            )
            pieces.append(part)
            continue
        squad = kept.select(
            "player_key",
            "position",
            "xpts",
            *(["team_key"] if "team_key" in kept.columns else []),
            *(["price"] if "price" in kept.columns else []),
        )
        haul_map = haul_by_step.get(step, {})
        if haul_map:
            squad = squad.with_columns(
                pl.col("player_key")
                .replace_strict(haul_map, default=None)
                .cast(pl.Float64)
                .alias("p_haul")
            )
        if scenarios is not None and step == scenario_step:
            selection = select_lineup_scenarios(
                squad,
                scenarios,
                p_haul=haul_map or None,
                haul_tiebreak=haul_weight,
            )
        else:
            selection = select_lineup_expected(squad, haul_weight=haul_weight)
        lined = selection.players.select("player_key", "in_xi", "captain", "vice")
        refreshed = (
            kept.drop(["in_xi", "captain", "vice"])
            .join(lined, on="player_key", how="left", validate="m:1")
            .with_columns(
                pl.col("in_xi").fill_null(False),
                pl.col("captain").fill_null(False),
                pl.col("vice").fill_null(False),
            )
        )
        if "sold" in part.columns:
            sold = part.filter(pl.col("sold"))
            pieces.append(pl.concat([refreshed, sold], how="diagonal_relaxed"))
        else:
            pieces.append(refreshed)
    return pl.concat(pieces, how="diagonal_relaxed").sort("step", "player_key")
