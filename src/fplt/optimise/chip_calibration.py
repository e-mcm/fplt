"""Fit the chip hold gate's gain distributions from past seasons.

Two steps, each a reusable library function:

1. ``chip_gain_series`` replays a **chips-off** decision ledger and records,
   for every deadline and gated chip, the gate's own gain
   (``deadline_chip_gain``) on the fifteen owned entering that deadline,
   from forecasts made at that deadline for that week (``as_of_gw ==
   target_gw == gw``). Rows match ``ChipGainSchema``.
2. ``fit_chip_hold_gate`` turns gain series plus final fixture lists into a
   ``ChipHoldGate``: empirical quantiles of normal-week and landmark-week
   gains per chip × window, and per-GW ``p_landmark``.

Choices (see ``docs/design.md`` §5.5.1):

* The squad is the chips-off path's pre-transfer fifteen, as the gate sees
  it at that deadline; chips-on paths diverge after a chip, which this
  ignores.
* ``is_landmark`` is league-level (any team doubles / blanks) from the
  fixtures visible at the deadline, the same definition the gate uses for
  ``p_w = 1``, so fit and gate agree on what a landmark is.
* ``p_landmark`` is pooled per chip window: every GW of a window gets the
  window's landmark rate over all calibration seasons (final fixtures). Two
  seasons give per-GW rates of only 0, 0.5 or 1, which would read a single
  past double as a certainty.
* A chip × window with no landmark weeks pools the chip's landmark gains
  over all windows and records it in ``provenance.pooled_landmark``; a chip
  with none at all raises ``ChipGateCalibrationError``.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

import numpy as np
import polars as pl

from fplt.optimise.chip_gate import (
    GATED_CHIPS,
    LANDMARK_OF,
    N_GAMEWEEKS,
    ChipHoldGate,
    GatedChip,
    LandmarkKind,
    deadline_chip_gain,
    landmark_gameweeks,
)
from fplt.schemas.chip_calibration import ChipGainSchema
from fplt.scoring.chips import ChipRules, ChipWindow
from fplt.utils.frames import require_dataframe

N_QUANTILES = 21
_SQUAD_SIZE = 15
logger = logging.getLogger(__name__)


class ChipGateCalibrationError(ValueError):
    """The calibration inputs cannot support a fitted hold gate."""


def _gated_windows(rules: ChipRules) -> dict[GatedChip, list[ChipWindow]]:
    by_id = {window.id: window for window in rules.windows}
    out: dict[GatedChip, list[ChipWindow]] = {chip: [] for chip in GATED_CHIPS}
    for grant in rules.grants:
        for chip in GATED_CHIPS:
            if grant.name == chip:
                out[chip].append(by_id[grant.window])
    return out


def _window_at(windows: Sequence[ChipWindow], gw: int) -> str | None:
    for window in windows:
        if window.start_event <= gw <= window.stop_event:
            return window.id
    return None


def chip_gain_series(
    decisions: pl.DataFrame,
    predictions: pl.DataFrame,
    candidates: pl.DataFrame,
    fixtures: pl.DataFrame,
    rules: ChipRules,
    *,
    season: str,
    fixture_cutoffs: Mapping[int, datetime] | None = None,
) -> pl.DataFrame:
    """Return the gate's gain per deadline and gated chip on a squad path.

    Args:
        decisions: Chips-off ``DecisionSchema`` rows for one model (filtered
            to ``season`` here). The fifteen owned entering a deadline are
            its rows with ``bought`` false; a draft deadline (none) is
            skipped.
        predictions: ``as_of_gw``, ``target_gw``, ``player_key``, ``xpts``,
            one row per player × deadline × target (fixtures summed). Only
            ``as_of_gw == target_gw`` rows are read.
        candidates: ``gw``, ``player_key``, ``position`` (``CandidateSchema``
            plus ``gw``): positions and the Free Hit pool per deadline.
        fixtures: Staged fixtures for ``season`` (every capture).
        rules: Chip rules whose grant windows label each row.
        season: Season to replay.
        fixture_cutoffs: Deadline per gameweek; each deadline sees only
            fixture rows with ``available_at`` at or before it. ``None``
            uses every row.

    Returns:
        ``ChipGainSchema`` rows; deadlines outside a chip's windows are
        omitted.

    Raises:
        ChipGateCalibrationError: No decisions for ``season``, several
            model ids, a chip played, a squad that is not fifteen, duplicate
            forecasts, or no forecast or cutoff for a deadline.
        ValueError: An owned player has no position that deadline.
    """
    part = decisions.filter(pl.col("season") == season)
    if part.is_empty():
        raise ChipGateCalibrationError(f"no decisions for season {season}")
    model_ids = sorted(part["model_id"].unique().to_list())
    if len(model_ids) != 1:
        raise ChipGateCalibrationError(
            f"decisions for {season} mix model ids {model_ids}; pass one model"
        )
    if part["chip"].drop_nulls().len():
        raise ChipGateCalibrationError(
            f"decisions for {season} play chips; calibrate on a chips-off path"
        )
    weekly = predictions.filter(pl.col("as_of_gw") == pl.col("target_gw"))
    if weekly.height != weekly.select("target_gw", "player_key").n_unique():
        raise ChipGateCalibrationError(
            "predictions need one row per (as_of_gw, target_gw, player_key)"
        )
    xpts_by_gw: dict[int, dict[int, float]] = {}
    for gw, key, xpts in weekly.select("target_gw", "player_key", "xpts").iter_rows():
        xpts_by_gw.setdefault(int(gw), {})[int(key)] = float(xpts)
    positions_by_gw: dict[int, dict[int, str]] = {}
    for gw, key, pos in candidates.select("gw", "player_key", "position").iter_rows():
        positions_by_gw.setdefault(int(gw), {})[int(key)] = str(pos)
    windows = _gated_windows(rules)
    rows: list[dict[str, object]] = []
    for gw in sorted(int(g) for g in part["gw"].unique().to_list()):
        owned = part.filter((pl.col("gw") == gw) & ~pl.col("bought"))
        keys = [int(key) for key in owned["player_key"].to_list()]
        if not keys:
            logger.debug("chip calibration %s GW%s: draft, skipped", season, gw)
            continue
        if len(keys) != _SQUAD_SIZE:
            raise ChipGateCalibrationError(
                f"{season} GW{gw}: {len(keys)} players owned entering the deadline"
            )
        here: list[tuple[GatedChip, str]] = [
            (chip, window)
            for chip in GATED_CHIPS
            if (window := _window_at(windows[chip], gw)) is not None
        ]
        if not here:
            continue
        week = xpts_by_gw.get(gw)
        if not week:
            raise ChipGateCalibrationError(
                f"{model_ids[0]} has no GW{gw} forecasts made at the {season} "
                f"GW{gw} deadline"
            )
        visible = fixtures
        if fixture_cutoffs is not None:
            if gw not in fixture_cutoffs:
                raise ChipGateCalibrationError(f"no fixture cutoff for {season} GW{gw}")
            visible = fixtures.filter(pl.col("available_at") <= fixture_cutoffs[gw])
        marks = landmark_gameweeks(visible, season=season)
        for chip, window in here:
            gain = deadline_chip_gain(
                chip, week=week, positions=positions_by_gw.get(gw, {}), owned=keys
            )
            rows.append(
                {
                    "model_id": model_ids[0],
                    "season": season,
                    "gw": gw,
                    "window": window,
                    "chip": chip,
                    "gain": gain,
                    "is_landmark": gw in marks[LANDMARK_OF[chip]],
                }
            )
    frame = pl.DataFrame(rows, schema=_GAIN_COLUMNS)
    return require_dataframe(ChipGainSchema.validate(frame))


_GAIN_COLUMNS: dict[str, pl.DataType] = {
    "model_id": pl.String(),
    "season": pl.String(),
    "gw": pl.Int64(),
    "window": pl.String(),
    "chip": pl.String(),
    "gain": pl.Float64(),
    "is_landmark": pl.Boolean(),
}


def _quantiles(values: Sequence[float], n_quantiles: int) -> list[float]:
    levels = np.linspace(0.0, 1.0, n_quantiles)
    return [round(float(q), 4) for q in np.quantile(np.asarray(values), levels)]


def _p_landmark(
    fixtures: pl.DataFrame, seasons: Sequence[str], rules: ChipRules
) -> dict[str, list[float]]:
    """Per-GW landmark rate, pooled within each gated chip window."""
    groups: list[list[int]] = []
    covered: set[int] = set()
    spans = {
        (w.start_event, w.stop_event)
        for ws in _gated_windows(rules).values()
        for w in ws
    }
    for start, stop in sorted(spans):
        weeks = list(range(start, stop + 1))
        if covered & set(weeks):
            raise ChipGateCalibrationError(
                "gated chip windows overlap; cannot pool p_landmark by window"
            )
        covered |= set(weeks)
        groups.append(weeks)
    groups += [[gw] for gw in range(1, N_GAMEWEEKS + 1) if gw not in covered]
    marks: list[dict[LandmarkKind, frozenset[int]]] = []
    for season in seasons:
        if fixtures.filter(pl.col("season") == season).is_empty():
            raise ChipGateCalibrationError(f"no final fixtures for {season}")
        marks.append(landmark_gameweeks(fixtures, season=season))
    out: dict[str, list[float]] = {}
    kinds: tuple[LandmarkKind, ...] = ("double", "blank")
    for kind in kinds:
        probs = [0.0] * N_GAMEWEEKS
        for weeks in groups:
            hits = sum(gw in m[kind] for m in marks for gw in weeks)
            for gw in weeks:
                probs[gw - 1] = round(hits / (len(marks) * len(weeks)), 4)
        out[kind] = probs
    return out


def fit_chip_hold_gate(
    gains: pl.DataFrame,
    fixtures: pl.DataFrame,
    *,
    rules: ChipRules,
    chip_rules_season: str,
    margin: float = 1.0,
    n_quantiles: int = N_QUANTILES,
    created_at: datetime | None = None,
) -> ChipHoldGate:
    """Fit a ``ChipHoldGate`` from gain series and final fixture lists.

    Args:
        gains: ``ChipGainSchema`` rows for one model, one or more seasons.
        fixtures: Staged fixtures for those seasons (every row; the latest
            row per fixture is the final schedule).
        rules: Chip rules the gains were labelled with.
        chip_rules_season: Season label of ``rules`` (provenance).
        margin: Hold-value multiplier written to the calibration.
        n_quantiles: Quantile knots per distribution (levels ``0 .. 1``).
        created_at: Provenance timestamp; defaults to now (UTC).

    Returns:
        A calibration with ``provenance.placeholder`` false.

    Raises:
        ChipGateCalibrationError: Empty gains, several model ids, a chip ×
            window of ``rules`` with no normal weeks, a chip with no
            landmark weeks in any window, or no fixtures for a season.
    """
    checked = require_dataframe(ChipGainSchema.validate(gains))
    if checked.is_empty():
        raise ChipGateCalibrationError("no chip gains to fit")
    model_ids = sorted(checked["model_id"].unique().to_list())
    if len(model_ids) != 1:
        raise ChipGateCalibrationError(f"gains mix model ids {model_ids}")
    seasons = sorted(checked["season"].unique().to_list())
    p_landmark = _p_landmark(fixtures, seasons, rules)
    quantiles: dict[str, dict[str, dict[str, list[float]]]] = {}
    pooled: list[str] = []
    for chip, windows in _gated_windows(rules).items():
        rows = checked.filter(pl.col("chip") == chip)
        landmark_all = rows.filter(pl.col("is_landmark"))["gain"].to_list()
        quantiles[chip] = {}
        for window in windows:
            part = rows.filter(pl.col("window") == window.id)
            normal = part.filter(~pl.col("is_landmark"))["gain"].to_list()
            landmark = part.filter(pl.col("is_landmark"))["gain"].to_list()
            where = f"{chip} window {window.id!r} ({', '.join(seasons)})"
            if not normal:
                raise ChipGateCalibrationError(f"no normal-week gains for {where}")
            if not landmark:
                if not landmark_all:
                    raise ChipGateCalibrationError(
                        f"no {LANDMARK_OF[chip]} weeks for {chip} in any window "
                        f"({', '.join(seasons)}); cannot fit landmark gains"
                    )
                logger.warning("no landmark weeks for %s; pooling windows", where)
                pooled.append(f"{chip}/{window.id}")
                landmark = landmark_all
            quantiles[chip][window.id] = {
                "normal": _quantiles(normal, n_quantiles),
                "landmark": _quantiles(landmark, n_quantiles),
            }
    return ChipHoldGate.model_validate(
        {
            "margin": margin,
            "provenance": {
                "placeholder": False,
                "seasons": seasons,
                "model_id": model_ids[0],
                "chip_rules_season": chip_rules_season,
                "created_at": created_at or datetime.now(UTC),
                "pooled_landmark": pooled,
            },
            "quantiles": quantiles,
            "p_landmark": p_landmark,
        }
    )
