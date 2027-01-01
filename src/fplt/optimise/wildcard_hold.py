"""Hold value of an unused Wildcard, calibrated on past chips-off seasons.

The ``valued`` chip arm gives an unused Bench Boost, Triple Captain or Free
Hit a value at the end of the short horizon (``fplt.optimise.chip_terminal``)
but gave the Wildcard none, so in a half with no doubles or blanks the MILP
played the Wildcard on the first allowed week whenever it gained anything
inside the horizon (live GW19 2026-27: Wildcard GW20 for six moves led by
one premium midfielder).

This module prices holding it. A Wildcard's gain is not a one-week points
gain, so it is measured the way the MILP sees one: ``measure_wildcard_value``
over the plan horizon ``H`` (decayed points with the Wildcard played at the
deadline minus points with it forbidden). ``wildcard_gain_series`` records
that gain at every deadline of a chips-off squad path; ``fit_wildcard_hold``
keeps its empirical quantiles per ``ChipRules`` window; ``hold_value`` is
the optimal-stopping value of holding one use to a later week of the window,
``V_before(w) = E[max(G, V_after(w))]`` backwards from 0 after the window's
``stop_event``, with ``G`` drawn from those quantiles (``expected_max``).

Approximations, all deliberate and kept simple:

* Weeks are treated as independent draws from one distribution per window.
  A squad's Wildcard gain really grows as it goes stale and drops after a
  rebuild; the chips-off path never rebuilds, so its gains are those of a
  squad kept up with one free transfer a week.
* The gain is measured over ``H`` weeks, though a rebuild pays back longer.
  Playing now and playing later are truncated alike, so the comparison is
  like with like; the terminal value is only valid for plans at the same
  ``H`` (``wildcard_terminal_values`` refuses another).
* No landmark term: a Wildcard before a double keeps the scheduler's
  heuristic score and force-play packing.
* ``calibrated`` centre only: the point is to compare this squad's gain
  with what a Wildcard usually gains, so it is not re-centred on the squad.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fplt.optimise.chip_gate import expected_max
from fplt.optimise.chip_windows import window_uses_left
from fplt.optimise.state import ChipInventory, SquadState
from fplt.optimise.wildcard_value import measure_wildcard_value
from fplt.schemas.wildcard_hold import WildcardGainSchema
from fplt.scoring.chips import ChipGrant, ChipRules, ChipWindow
from fplt.utils.frames import require_dataframe

__all__ = [
    "N_QUANTILES",
    "WildcardHold",
    "WildcardHoldError",
    "WildcardHoldProvenance",
    "fit_wildcard_hold",
    "load_wildcard_hold",
    "wildcard_gain_series",
    "wildcard_hold_config_path",
    "wildcard_terminal_values",
    "write_wildcard_hold",
]

N_QUANTILES = 21
_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "optimise"
logger = logging.getLogger(__name__)


class WildcardHoldError(ValueError):
    """The Wildcard hold value cannot be fitted or cannot answer a question."""


class WildcardHoldProvenance(BaseModel):
    """Where a Wildcard hold calibration came from."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    placeholder: bool
    seasons: tuple[str, ...] = ()
    model_id: str | None = None
    chip_rules_season: str | None = None
    created_at: datetime | None = None
    note: str = ""


class WildcardHold(BaseModel):
    """Calibrated Wildcard gains per ``ChipRules`` window and their hold value.

    ``quantiles`` maps window id → gains at evenly spaced levels ``0 .. 1``.
    ``horizon`` is the plan horizon the gains were measured over; the value
    only prices plans at that horizon. ``margin`` multiplies the hold value.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    margin: float = Field(default=1.0, ge=0.0)
    horizon: int = Field(ge=1, le=38)
    provenance: WildcardHoldProvenance
    quantiles: dict[str, tuple[float, ...]] = Field(min_length=1)

    @field_validator("quantiles")
    @classmethod
    def _sorted(
        cls, value: dict[str, tuple[float, ...]]
    ) -> dict[str, tuple[float, ...]]:
        lengths = {len(knots) for knots in value.values()}
        if len(lengths) != 1 or min(lengths) < 2:
            raise ValueError(
                f"every window needs >= 2 quantiles of one length: {lengths}"
            )
        for window, knots in value.items():
            if any(not math.isfinite(q) for q in knots):
                raise ValueError(f"window {window!r}: quantiles must be finite")
            if any(b < a for a, b in zip(knots, knots[1:], strict=False)):
                raise ValueError(f"window {window!r}: quantiles must be non-decreasing")
        return value

    @model_validator(mode="after")
    def _placeholder_warns(self) -> WildcardHold:
        if self.provenance.placeholder:
            logger.warning("Wildcard hold calibration is a placeholder")
        return self

    def hold_value(self, window: str, *, gameweek: int, stop: int) -> float:
        """Return the expected gain of holding one Wildcard past ``gameweek``.

        Args:
            window: ``ChipRules`` window id of the grant.
            gameweek: Last week it is not played in.
            stop: The window's ``stop_event``.

        Returns:
            ``V`` before ``margin``; 0 when ``gameweek == stop``.

        Raises:
            WildcardHoldError: No quantiles for ``window``.
            ValueError: Not ``1 <= gameweek <= stop <= 38``.
        """
        if not 1 <= gameweek <= stop <= 38:
            raise ValueError(f"need 1 <= gameweek ({gameweek}) <= stop ({stop}) <= 38")
        knots = self.quantiles.get(window)
        if knots is None:
            raise WildcardHoldError(
                f"Wildcard hold calibration has no quantiles for window {window!r}"
            )
        value = 0.0
        for _ in range(stop, gameweek, -1):
            value = expected_max(knots, value)
        return value

    def threshold(self, window: str, *, gameweek: int, stop: int) -> float:
        """Return ``margin * hold_value(...)``."""
        return self.margin * self.hold_value(window, gameweek=gameweek, stop=stop)


def wildcard_hold_config_path(name: str) -> Path:
    """Return the path of a Wildcard hold file under ``configs/optimise/``."""
    return _CONFIG_DIR / name


def load_wildcard_hold(path: Path) -> WildcardHold:
    """Load and validate a Wildcard hold calibration YAML.

    Raises:
        FileNotFoundError: The file is missing.
        ValueError: Not a mapping, or it fails validation.
    """
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path.name} must contain a mapping")
    return WildcardHold.model_validate(cast(dict[str, Any], loaded))


def write_wildcard_hold(hold: WildcardHold, path: Path) -> Path:
    """Write ``hold`` as YAML that ``load_wildcard_hold`` reads back."""
    header = (
        "# Wildcard hold calibration (fplt.optimise.wildcard_hold), written by\n"
        "# fplt calibrate-wildcard-hold. quantiles: window -> Wildcard gains over\n"
        "# `horizon` plan steps at evenly spaced levels 0..1.\n"
    )
    body = yaml.safe_dump(
        hold.model_dump(mode="json"), sort_keys=False, default_flow_style=None
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + body, encoding="utf-8")
    return path


def _wildcard_windows(rules: ChipRules) -> list[ChipWindow]:
    granting = {grant.window for grant in rules.grants if grant.name == "wildcard"}
    return [window for window in rules.windows if window.id in granting]


def wildcard_gain_series(
    states: Mapping[int, SquadState],
    candidates: pl.DataFrame,
    points_for: Mapping[int, tuple[pl.DataFrame, Sequence[int]]],
    *,
    model_id: str,
    season: str,
    rules: ChipRules,
    chip_rules_season: str,
    horizon: int,
) -> pl.DataFrame:
    """Return the Wildcard's gain at every deadline of a chips-off squad path.

    Args:
        states: Squad entering each deadline (``simulate_decisions``'
            ``squad_states_log`` of a chips-off run).
        candidates: ``CandidateSchema`` rows plus ``gw`` (the pool each week).
        points_for: Deadline → (``HorizonPointsSchema`` rows, target
            gameweeks), the forecasts made at that deadline.
        model_id: Model the forecasts came from.
        season: Season replayed.
        rules: Chip rules whose Wildcard windows label each row.
        chip_rules_season: Season label of ``rules``.
        horizon: Plan steps to measure over (capped at GW38).

    Returns:
        ``WildcardGainSchema`` rows. Drafts and deadlines outside every
        Wildcard window are skipped.

    Raises:
        WildcardHoldError: A squad has already played a Wildcard (the path
            is not chips-off), or a scored deadline has no forecasts.
    """
    windows = _wildcard_windows(rules)
    rows: list[dict[str, object]] = []
    for gw in sorted(states):
        state = states[gw]
        window = next((w for w in windows if w.start_event <= gw <= w.stop_event), None)
        if not state.owned or window is None:
            continue
        if window_uses_left(rules, state.chips, "wildcard", window) < 1:
            raise WildcardHoldError(
                f"{season} GW{gw}: Wildcard already played in window {window.id!r}; "
                "calibrate on a chips-off path"
            )
        if gw not in points_for:
            raise WildcardHoldError(f"{model_id} has no forecasts at {season} GW{gw}")
        points, gameweeks = points_for[gw]
        value = measure_wildcard_value(
            candidates.filter(pl.col("gw") == gw).drop("gw"),
            points,
            state,
            season=season,
            gameweeks=gameweeks,
            horizon=min(horizon, len(gameweeks)),
            chip_rules_season=chip_rules_season,
        )
        rows.append(
            {
                "model_id": model_id,
                "season": season,
                "gw": gw,
                "window": window.id,
                "horizon": value.horizon,
                "gain": value.gain,
            }
        )
    frame = pl.DataFrame(rows, schema=_GAIN_COLUMNS)
    return require_dataframe(WildcardGainSchema.validate(frame))


_GAIN_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.String(),
    "season": pl.String(),
    "gw": pl.Int64(),
    "window": pl.String(),
    "horizon": pl.Int64(),
    "gain": pl.Float64(),
}


def fit_wildcard_hold(
    gains: pl.DataFrame,
    *,
    rules: ChipRules,
    chip_rules_season: str,
    horizon: int,
    margin: float = 1.0,
    n_quantiles: int = N_QUANTILES,
    created_at: datetime | None = None,
) -> WildcardHold:
    """Fit a ``WildcardHold`` from ``WildcardGainSchema`` rows.

    Rows measured over fewer steps than ``horizon`` (the season's last
    weeks) are dropped, so every quantile is a full-horizon gain.

    Raises:
        WildcardHoldError: Several model ids, or a Wildcard window of
            ``rules`` with no full-horizon gains.
    """
    checked = require_dataframe(WildcardGainSchema.validate(gains))
    model_ids = sorted(checked["model_id"].unique().to_list())
    if len(model_ids) != 1:
        raise WildcardHoldError(f"Wildcard gains need one model id, got {model_ids}")
    full = checked.filter(pl.col("horizon") == horizon)
    seasons = sorted(full["season"].unique().to_list())
    levels = np.linspace(0.0, 1.0, n_quantiles)
    quantiles: dict[str, list[float]] = {}
    for window in _wildcard_windows(rules):
        values = full.filter(pl.col("window") == window.id)["gain"].to_numpy()
        if values.size == 0:
            raise WildcardHoldError(
                f"no {horizon}-step Wildcard gains for window {window.id!r}"
            )
        quantiles[window.id] = [round(float(q), 4) for q in np.quantile(values, levels)]
    return WildcardHold.model_validate(
        {
            "margin": margin,
            "horizon": horizon,
            "provenance": {
                "placeholder": False,
                "seasons": seasons,
                "model_id": model_ids[0],
                "chip_rules_season": chip_rules_season,
                "created_at": created_at or datetime.now(UTC),
            },
            "quantiles": quantiles,
        }
    )


def wildcard_terminal_values(
    hold: WildcardHold,
    *,
    rules: ChipRules,
    inventory: ChipInventory,
    horizon: Sequence[int],
) -> dict[ChipGrant, float]:
    """Return ``plan_squad`` terminal values for unused Wildcard grants.

    A grant with a use left whose window is open during the horizon gets
    ``hold.threshold`` at the horizon's last gameweek, or 0 when its window
    ends inside the horizon (an expiring Wildcard is still played).

    Args:
        hold: Calibrated Wildcard hold value.
        rules: Chip rules of the plan.
        inventory: Chips left entering the deadline.
        horizon: Target gameweek of each plan step, in order.

    Returns:
        Wildcard grant → value (xPts, ``>= 0``).

    Raises:
        WildcardHoldError: ``horizon`` is longer than ``hold.horizon``; a
            shorter one (the season's last weeks) is allowed.
        ValueError: ``horizon`` is empty.
    """
    if not horizon:
        raise ValueError("Wildcard terminal values need a non-empty horizon")
    if len(horizon) > hold.horizon:
        raise WildcardHoldError(
            f"Wildcard hold was measured over {hold.horizon} steps; a "
            f"{len(horizon)}-step plan needs its own calibration"
        )
    first, last = horizon[0], max(horizon)
    values: dict[ChipGrant, float] = {}
    for window in _wildcard_windows(rules):
        if window.stop_event < first or window.start_event > last:
            continue
        if window_uses_left(rules, inventory, "wildcard", window) < 1:
            continue
        grant = ChipGrant(name="wildcard", window=window.id)
        if window.stop_event <= last:
            values[grant] = 0.0
            continue
        values[grant] = hold.threshold(window.id, gameweek=last, stop=window.stop_event)
    return values
