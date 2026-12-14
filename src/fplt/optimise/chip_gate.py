"""Points-based hold gate for the season chip scheduler (opt-in mode).

The default scheduler compares coarse heuristic scores between near and far
weeks. In a half with no doubles or blanks those scores are all zero, every
week ties, and the planner's MILP (which gives an unused chip no terminal
value) fires each chip at the first allowed step. This gate instead values
Bench Boost, Triple Captain and Free Hit in **expected points** from the
deadline's forecasts and the owned squad, and plays a chip in a near week
only when that gain is at least the **value of holding** it.

The hold value is an optimal-stopping threshold. With one use left in a
half, ``V`` after the half's last gameweek is 0 (the chip expires; force-play
packing spends it) and, going backwards over the remaining weeks,
``V_before(w) = E[max(G_w, V_after(w))]``. ``G_w`` is a mixture: with
probability ``p_w`` week ``w`` is a landmark (a double for BB / TC, a blank
for FH) and its gain comes from the landmark-week distribution, otherwise
from the normal-week one. ``p_w`` is 1 when the deadline's fixtures already
show the landmark, else the historical per-GW rate. Each distribution is a
fixed set of empirical quantiles fitted on past seasons
(``fplt.optimise.chip_calibration``); the threshold is ``margin * V``. The
calibration lives in ``configs/optimise/chip_hold_gate.yaml``; the gate is
used only when a ``ChipHoldGate`` is passed to ``schedule_chip_windows``.

``centre: squad`` keeps the fitted spread but moves its location to the
squad: both quantile sets shift by ``median(squad gains over the rest of the
window) - median(normal-week quantiles)``, floored at 0, because a real
squad's bench or Free Hit gain sits far from the backtest squads' level.
"""

from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.optimise.chip_windows import gameweek_landmarks, team_fixture_counts
from fplt.optimise.free_hit_gain import (
    FreeHitGainMeasure,
    FreeHitMarket,
    FreeHitMarketError,
    feasible_free_hit_points,
)
from fplt.scoring.chips import ChipRules

GatedChip = Literal["bboost", "3xc", "freehit"]
GateCentre = Literal["calibrated", "squad"]
LandmarkKind = Literal["double", "blank"]
GATED_CHIPS: tuple[GatedChip, ...] = ("bboost", "3xc", "freehit")
LANDMARK_OF: dict[GatedChip, LandmarkKind] = {
    "bboost": "double",
    "3xc": "double",
    "freehit": "blank",
}
N_GAMEWEEKS = 38
_DEFAULT_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "optimise" / "chip_hold_gate.yaml"
)
_XI_MIN = {"GK": 1, "DEF": 3, "MID": 2, "FWD": 1}
_XI_MAX = {"GK": 1, "DEF": 5, "MID": 5, "FWD": 3}
_XI_SIZE = 11
logger = logging.getLogger(__name__)


class ChipGateConfigError(ValueError):
    """The hold-gate calibration cannot answer a question the gate asks."""


class GainQuantiles(BaseModel):
    """Normal-week and landmark-week gain quantiles for one chip × window.

    Each tuple holds gains at evenly spaced levels ``0, 1/(n-1), …, 1``
    (minimum to maximum). The distribution is the one whose quantile
    function interpolates linearly between them (see ``expected_max``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    normal: tuple[float, ...] = Field(min_length=2)
    landmark: tuple[float, ...] = Field(min_length=2)

    @field_validator("normal", "landmark")
    @classmethod
    def _sorted(cls, values: tuple[float, ...]) -> tuple[float, ...]:
        if any(not math.isfinite(value) for value in values):
            raise ValueError("quantiles must be finite")
        if any(b < a for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"quantiles must be non-decreasing, got {list(values)}")
        return values


class ChipGateProvenance(BaseModel):
    """Where a calibration came from; ``placeholder`` marks hand-set values."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    placeholder: bool
    seasons: tuple[str, ...] = ()
    model_id: str | None = None
    chip_rules_season: str | None = None
    created_at: datetime | None = None
    pooled_landmark: tuple[str, ...] = ()
    note: str = ""
    free_hit_gain: FreeHitGainMeasure = "unconstrained"


class ChipHoldGate(BaseModel):
    """Calibrated hold values for the points-gated scheduler mode.

    ``quantiles`` maps chip → ``ChipRules`` window id → gain quantiles.
    ``p_landmark`` maps ``double`` / ``blank`` to 38 per-GW probabilities
    (index 0 is GW1) that the week turns out a landmark. ``margin``
    multiplies the hold value for forecast noise; it is the one tunable
    scalar. ``provenance.pooled_landmark`` lists ``chip/window`` keys whose
    landmark quantiles were pooled over all windows (none observed in that
    window). Wildcard is not gated: it keeps the option-value cut, since its
    value is the MILP's transfer plan rather than a one-week points gain.
    ``centre`` is a policy, not a fitted value: ``calibrated`` (default)
    uses the quantiles as fitted; ``squad`` re-centres them on the squad's
    own forecast gains each deadline (``squad_shift``).
    ``provenance.free_hit_gain`` names the Free Hit gain the quantiles were
    fitted on (``unconstrained`` when absent); every gain compared with them
    uses the same measure (``free_hit_gain``).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    margin: float = Field(default=1.0, ge=0.0)
    centre: GateCentre = "calibrated"
    provenance: ChipGateProvenance
    quantiles: dict[GatedChip, dict[str, GainQuantiles]]
    p_landmark: dict[LandmarkKind, tuple[float, ...]]

    @model_validator(mode="after")
    def _complete(self) -> ChipHoldGate:
        missing = [chip for chip in GATED_CHIPS if not self.quantiles.get(chip)]
        if missing:
            raise ValueError(f"chip hold gate is missing quantiles for {missing}")
        lengths = {
            len(values)
            for windows in self.quantiles.values()
            for pair in windows.values()
            for values in (pair.normal, pair.landmark)
        }
        if len(lengths) != 1:
            raise ValueError(f"all quantile lists need one length, got {lengths}")
        for kind in ("double", "blank"):
            probs = self.p_landmark.get(kind)
            if probs is None or len(probs) != N_GAMEWEEKS:
                raise ValueError(f"p_landmark.{kind} needs {N_GAMEWEEKS} values")
            if any(not 0.0 <= p <= 1.0 for p in probs):
                raise ValueError(f"p_landmark.{kind} values must be in [0, 1]")
        return self

    @property
    def free_hit_gain(self) -> FreeHitGainMeasure:
        """Return the Free Hit gain measure this calibration was fitted on."""
        return self.provenance.free_hit_gain

    def require_windows(self, rules: ChipRules) -> None:
        """Raise unless every BB / TC / FH grant window of ``rules`` is fitted.

        Args:
            rules: Chip rules the gated scheduler will run under.

        Raises:
            ChipGateConfigError: Some chip × window has no quantiles.
        """
        missing = [
            f"{chip}/{grant.window}"
            for chip in GATED_CHIPS
            for grant in rules.grants
            if grant.name == chip and grant.window not in self.quantiles[chip]
        ]
        if missing:
            raise ChipGateConfigError(
                f"chip hold gate has no quantiles for {missing}; calibrate under "
                "the chip rules the scheduler uses"
            )

    def _pair(self, chip: GatedChip, window: str) -> GainQuantiles:
        pair = self.quantiles[chip].get(window)
        if pair is None:
            raise ChipGateConfigError(
                f"chip hold gate has no {chip} quantiles for window {window!r}; "
                "calibrate under the chip rules the scheduler uses"
            )
        return pair

    def hold_value(
        self,
        chip: GatedChip,
        window: str,
        *,
        gameweek: int,
        stop: int,
        visible_landmarks: Iterable[int] = (),
        shift: float = 0.0,
    ) -> float:
        """Return the expected gain of holding ``chip`` past ``gameweek``.

        Backward recursion over weeks ``stop, stop - 1, …, gameweek + 1``
        (the rest of the chip's window), starting from 0 after ``stop``.

        Args:
            chip: Gated chip name.
            window: ``ChipRules`` window id of the grant.
            gameweek: Week being decided.
            stop: Window's last gameweek (``stop_event``).
            visible_landmarks: Weeks the deadline's fixtures already show as
                doubles (BB / TC) or blanks (FH); their ``p`` is 1.
            shift: Added to every normal and landmark quantile, then floored
                at 0 (a gain cannot be negative); see ``squad_shift``. 0
                uses the fitted quantiles unchanged.

        Returns:
            ``V`` before ``margin``; 0 on the window's last gameweek.

        Raises:
            ChipGateConfigError: No quantiles for this chip × window.
            ValueError: Not ``1 <= gameweek <= stop <= 38``.
        """
        if not 1 <= gameweek <= stop <= N_GAMEWEEKS:
            raise ValueError(f"need 1 <= gameweek ({gameweek}) <= stop ({stop}) <= 38")
        pair = self._pair(chip, window)
        normal, landmark = pair.normal, pair.landmark
        if shift != 0.0:
            normal = tuple(max(q + shift, 0.0) for q in normal)
            landmark = tuple(max(q + shift, 0.0) for q in landmark)
        probs = self.p_landmark[LANDMARK_OF[chip]]
        seen = set(visible_landmarks)
        value = 0.0
        for week in range(stop, gameweek, -1):
            p = 1.0 if week in seen else probs[week - 1]
            value = p * expected_max(landmark, value) + (1.0 - p) * (
                expected_max(normal, value)
            )
        return value

    def threshold(
        self,
        chip: GatedChip,
        window: str,
        *,
        gameweek: int,
        stop: int,
        visible_landmarks: Iterable[int] = (),
        shift: float = 0.0,
    ) -> float:
        """Return ``margin * hold_value(...)``: the gain needed to play now."""
        return self.margin * self.hold_value(
            chip,
            window,
            gameweek=gameweek,
            stop=stop,
            visible_landmarks=visible_landmarks,
            shift=shift,
        )

    def squad_shift(
        self, chip: GatedChip, window: str, gains: Sequence[float]
    ) -> float:
        """Return the quantile shift that centres the gate on the squad.

        ``median(gains) - Q(0.5)`` of the chip × window normal-week
        quantiles under ``centre: squad``; 0 under ``calibrated``. The
        median is robust to the one landmark week a squad's forecasts may
        hold. With one forecast week the shift makes that week the squad's
        typical week.

        Args:
            chip: Gated chip name.
            window: ``ChipRules`` window id of the grant.
            gains: The squad's forecast gains (``deadline_chip_gain``) for
                every remaining week of the window that has forecasts.

        Returns:
            The ``shift`` to pass to ``hold_value`` / ``threshold``.

        Raises:
            ChipGateConfigError: No quantiles for this chip × window.
            ValueError: ``centre`` is ``squad`` and ``gains`` is empty.
        """
        if self.centre == "calibrated":
            return 0.0
        pair = self._pair(chip, window)
        if not gains:
            raise ValueError(
                f"squad-centred chip gate needs forecast gains for {chip}/{window}"
            )
        return statistics.median(gains) - quantile_at(pair.normal, 0.5)


def expected_max(quantiles: Sequence[float], floor: float) -> float:
    """Return ``E[max(G, floor)]`` for ``G`` given by evenly spaced quantiles.

    ``G``'s quantile function interpolates linearly between the knots (``G``
    is uniform between neighbouring quantiles), so the integral of
    ``max(Q(u), floor)`` over each segment is exact.

    Args:
        quantiles: Non-decreasing gains at levels ``0 .. 1`` (at least two).
        floor: Value kept when ``G`` falls below it.

    Returns:
        The expectation: ``mean(G)`` when ``floor <= min``, ``floor`` when
        ``floor >= max``.

    Raises:
        ValueError: Fewer than two quantiles.
    """
    if len(quantiles) < 2:
        raise ValueError("expected_max needs at least two quantiles")
    total = 0.0
    for low, high in zip(quantiles, quantiles[1:], strict=False):
        if floor <= low:
            total += 0.5 * (low + high)
        elif floor >= high:
            total += floor
        else:
            below = (floor - low) / (high - low)
            total += below * floor + (1.0 - below) * 0.5 * (floor + high)
    return total / (len(quantiles) - 1)


def quantile_at(quantiles: Sequence[float], level: float) -> float:
    """Return ``Q(level)`` of evenly spaced quantiles, linearly interpolated.

    Args:
        quantiles: Non-decreasing gains at levels ``0 .. 1`` (at least two).
        level: Probability level in ``[0, 1]``.

    Returns:
        The interpolated quantile (``expected_max``'s distribution).

    Raises:
        ValueError: Fewer than two quantiles, or ``level`` outside ``[0, 1]``.
    """
    if len(quantiles) < 2:
        raise ValueError("quantile_at needs at least two quantiles")
    if not 0.0 <= level <= 1.0:
        raise ValueError(f"level must be in [0, 1], got {level}")
    position = level * (len(quantiles) - 1)
    low = min(int(position), len(quantiles) - 2)
    weight = position - low
    return (1.0 - weight) * quantiles[low] + weight * quantiles[low + 1]


def landmark_gameweeks(
    fixtures: pl.DataFrame, *, season: str
) -> dict[LandmarkKind, frozenset[int]]:
    """Return league-level double and blank gameweeks from staged fixtures.

    A double is a gameweek in which any team has two or more fixtures; a
    blank, one in which any team has none (``gameweek_landmarks`` over the
    latest row per fixture). Pass deadline-visible rows for what the gate may
    see, or every row for the final schedule.

    Args:
        fixtures: Staged fixtures (``season``, ``fixture_id``, ``gw``,
            ``team_h_key``, ``team_a_key``, ``available_at``).
        season: Season label to keep.

    Returns:
        ``{"double": gameweeks, "blank": gameweeks}``.
    """
    marks = gameweek_landmarks(team_fixture_counts(fixtures, season=season))
    marks = marks.filter(pl.col("gw").is_not_null())
    doubles = marks.filter(pl.col("n_double_teams") > 0)["gw"].to_list()
    blanks = marks.filter(pl.col("n_blank_teams") > 0)["gw"].to_list()
    return {
        "double": frozenset(int(gw) for gw in doubles),
        "blank": frozenset(int(gw) for gw in blanks),
    }


def chip_hold_gate_config_path(name: str | None = None) -> Path:
    """Return the path of a hold-gate file under ``configs/optimise/``.

    Args:
        name: File name (``None``: the default ``chip_hold_gate.yaml``).

    Returns:
        The path; it is not checked for existence.
    """
    return _DEFAULT_PATH if name is None else _DEFAULT_PATH.with_name(name)


def load_chip_hold_gate(path: Path | None = None) -> ChipHoldGate:
    """Load and validate the chip hold-gate calibration.

    Args:
        path: YAML file. Defaults to ``configs/optimise/chip_hold_gate.yaml``.

    Returns:
        The validated ``ChipHoldGate``. A placeholder logs a WARNING.

    Raises:
        FileNotFoundError: The file is missing.
        ValueError: The document is not a mapping or fails validation.
    """
    source = _DEFAULT_PATH if path is None else path
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    gate = ChipHoldGate.model_validate(cast(dict[str, Any], loaded))
    if gate.provenance.placeholder:
        logger.warning(
            "chip hold gate %s is a placeholder; fit it with fplt calibrate-chip-gate",
            source,
        )
    return gate


def write_chip_hold_gate(gate: ChipHoldGate, path: Path) -> Path:
    """Write a calibration as YAML that ``load_chip_hold_gate`` reads back.

    Args:
        gate: Calibration to write, provenance included.
        path: Destination file; parent directories are created.

    Returns:
        ``path``.
    """
    header = (
        "# Chip hold-gate calibration (fplt.optimise.chip_gate), written by\n"
        "# write_chip_hold_gate. quantiles: chip -> window -> gains at evenly\n"
        "# spaced levels 0..1; p_landmark: index 0 = GW1.\n"
    )
    body = yaml.safe_dump(
        gate.model_dump(mode="json"), sort_keys=False, default_flow_style=None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + body, encoding="utf-8")
    return path


def best_xi_points(
    xpts: Mapping[int, float], positions: Mapping[int, str], players: Iterable[int]
) -> float:
    """Return the expected points of the best valid XI among ``players``.

    Greedy: each position's formation minimum by xPts, then the best
    remaining players under the position maxima. This is exact for summed
    expected points (no autosubs, armbands or club cap).

    Args:
        xpts: Player key to expected points this gameweek; a missing key
            (blank) counts as 0.
        positions: Player key to ``GK`` / ``DEF`` / ``MID`` / ``FWD``.
        players: Candidate player keys.

    Returns:
        Summed xPts of the chosen eleven.

    Raises:
        ValueError: A player has no known position, or no valid XI exists.
    """
    by_pos: dict[str, list[float]] = {position: [] for position in _XI_MIN}
    for key in set(players):
        position = positions.get(key)
        if position not in by_pos:
            raise ValueError(f"player {key} has no GK/DEF/MID/FWD position")
        by_pos[position].append(xpts.get(key, 0.0))
    for values in by_pos.values():
        values.sort(reverse=True)
    extras = sorted(
        (
            value
            for pos, values in by_pos.items()
            for value in values[_XI_MIN[pos] : _XI_MAX[pos]]
        ),
        reverse=True,
    )
    n_extra = _XI_SIZE - sum(_XI_MIN.values())
    if any(len(by_pos[pos]) < need for pos, need in _XI_MIN.items()) or (
        len(extras) < n_extra
    ):
        raise ValueError("no valid XI among these players")
    base = sum(sum(by_pos[pos][:need]) for pos, need in _XI_MIN.items())
    return base + sum(extras[:n_extra])


def chip_points_gain(
    chip: GatedChip,
    *,
    xpts: Mapping[int, float],
    positions: Mapping[int, str],
    owned: Iterable[int],
    pool: Iterable[int],
    market: FreeHitMarket | None = None,
) -> float:
    """Return a chip's expected-points gain for one gameweek.

    * ``bboost``: xPts of owned players outside the best XI (the bench).
    * ``3xc``: the best owned player's xPts (the extra armband).
    * ``freehit`` without ``market`` (``unconstrained``): best XI from
      ``pool`` plus owned, ignoring budget and the club cap, minus the owned
      best XI. An optimistic upper bound: its level is roughly flat week to
      week and it rises when owned players blank.
    * ``freehit`` with ``market`` (``feasible``): the XI of the best legal
      fifteen within the bank plus the owned selling value and the club cap
      (``feasible_free_hit_points``) minus the owned best XI. Never above
      the unconstrained gain.

    Args:
        chip: Gated chip name.
        xpts: Player key to xPts this gameweek (double fixtures already
            summed; missing key = blank = 0).
        positions: Player key to position for owned and pool players.
        owned: Current fifteen.
        pool: Purchasable player keys this gameweek (Free Hit only).
        market: Prices, clubs, selling prices and bank for the ``feasible``
            Free Hit gain; ``None`` gives the ``unconstrained`` one.

    Returns:
        Expected points the chip adds this gameweek.

    Raises:
        FreeHitMarketError: ``market`` lacks data the feasible gain needs.
        FreeHitInfeasibleError: ``market`` given and no legal fifteen fits
            its budget (only when the owned fifteen is itself illegal).
        ValueError: An owned player lacks a position or no valid XI exists.
    """
    squad = set(owned)
    current = best_xi_points(xpts, positions, squad)
    if chip == "bboost":
        return sum(xpts.get(key, 0.0) for key in squad) - current
    if chip == "3xc":
        return max(xpts.get(key, 0.0) for key in squad)
    if market is not None:
        best = feasible_free_hit_points(
            xpts, positions, owned=squad, pool=pool, market=market
        )
        return best - current
    return best_xi_points(xpts, positions, squad | set(pool)) - current


def deadline_chip_gain(
    chip: GatedChip,
    *,
    week: Mapping[int, float],
    positions: Mapping[int, str],
    owned: Iterable[int],
    free_hit_gain: FreeHitGainMeasure = "unconstrained",
    market: FreeHitMarket | None = None,
) -> float:
    """Return the gate's gain for ``chip`` in one week, as the scheduler sees it.

    The Free Hit pool is every forecast player with a known position. The
    scheduler and ``chip_calibration`` both call this, so the calibration is
    fitted on exactly the gain the gate compares; pass the gate's
    ``free_hit_gain`` so a gate is always compared with its own measure.

    Args:
        chip: Gated chip name.
        week: Player key to xPts for the week (deadline forecasts).
        positions: Player key to position (the deadline's candidates).
        owned: Squad owned at the deadline.
        free_hit_gain: Free Hit measure (``ChipHoldGate.free_hit_gain``).
        market: Needed for a ``feasible`` Free Hit gain; ignored otherwise.

    Returns:
        ``chip_points_gain`` for that week.

    Raises:
        FreeHitMarketError: ``feasible`` Free Hit without ``market``, or a
            market missing data (``feasible_free_hit_points``).
        FreeHitInfeasibleError: ``feasible`` Free Hit and no legal fifteen
            fits the budget (``feasible_free_hit_points``).
        ValueError: An owned player lacks a position or no valid XI exists.
    """
    pool = [key for key in week if key in positions]
    feasible = chip == "freehit" and free_hit_gain == "feasible"
    if feasible and market is None:
        raise FreeHitMarketError(
            "feasible Free Hit gain needs a FreeHitMarket (prices, clubs, "
            "selling prices, bank)"
        )
    return chip_points_gain(
        chip,
        xpts=week,
        positions=positions,
        owned=owned,
        pool=pool,
        market=market if feasible else None,
    )
