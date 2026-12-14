"""Fit the chip hold gate's gain distributions from past seasons.

Three steps, each a reusable library function:

1. ``chip_gain_series`` replays a **chips-off** decision ledger and records,
   for every deadline and gated chip, the gate's own gain
   (``deadline_chip_gain``) on the fifteen owned entering that deadline,
   from forecasts made at that deadline for that week (``as_of_gw ==
   target_gw == gw``). Rows match ``ChipGainSchema``.
2. ``fit_chip_hold_gate`` turns gain series plus final fixture lists into a
   ``ChipHoldGate``: empirical quantiles of normal-week and landmark-week
   gains per chip × window, and per-GW ``p_landmark``.
3. ``run_chip_gate_calibration`` wires both to a data dir (prediction
   ledger, staged candidates / fixtures, a chips-off squad path) and writes
   the YAML plus a readable hold-value report (``format_calibration_report``).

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
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import polars as pl

from fplt.backtest.ledger import read_predictions
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.optimise.actuals_guard import require_realised_points
from fplt.optimise.chip_gate import (
    GATED_CHIPS,
    LANDMARK_OF,
    N_GAMEWEEKS,
    ChipHoldGate,
    GatedChip,
    LandmarkKind,
    deadline_chip_gain,
    expected_max,
    landmark_gameweeks,
    write_chip_hold_gate,
)
from fplt.optimise.decisions import (
    actual_rows_from_ledger,
    candidates_as_of,
    fixture_cutoffs_for,
    prediction_rows_from_ledger,
    simulate_decisions,
)
from fplt.optimise.free_hit_gain import (
    FreeHitGainMeasure,
    FreeHitMarket,
    FreeHitMarketError,
    free_hit_market,
)
from fplt.optimise.state import SquadState, load_squad_state
from fplt.schemas.chip_calibration import ChipGainSchema
from fplt.schemas.plan import DecisionSchema
from fplt.scoring.chips import ChipRules, ChipWindow
from fplt.types import GWKey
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
    free_hit_gain: FreeHitGainMeasure = "unconstrained",
    markets: Mapping[int, FreeHitMarket] | None = None,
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
        free_hit_gain: Free Hit gain measure to record (``deadline_chip_gain``).
        markets: Deadline -> ``FreeHitMarket`` of the squad entering it;
            needed for every scored deadline when ``free_hit_gain`` is
            ``feasible``.

    Returns:
        ``ChipGainSchema`` rows; deadlines outside a chip's windows are
        omitted.

    Raises:
        ChipGateCalibrationError: No decisions for ``season``, several
            model ids, a chip played, a squad that is not fifteen, duplicate
            forecasts, or no forecast or cutoff for a deadline.
        FreeHitMarketError: ``feasible`` and a deadline has no market, or
            its market lacks a price, selling price, club or bank.
        FreeHitInfeasibleError: ``feasible`` and a deadline has no legal
            fifteen within its budget (``deadline_chip_gain``).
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
        market = None
        if free_hit_gain == "feasible":
            if markets is None or gw not in markets:
                raise FreeHitMarketError(
                    f"feasible Free Hit gain needs the {season} GW{gw} squad's "
                    "bank and selling prices"
                )
            market = markets[gw]
        for chip, window in here:
            gain = deadline_chip_gain(
                chip,
                week=week,
                positions=positions_by_gw.get(gw, {}),
                owned=keys,
                free_hit_gain=free_hit_gain,
                market=market,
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
    free_hit_gain: FreeHitGainMeasure = "unconstrained",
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
        free_hit_gain: Free Hit measure ``gains`` were computed with;
            written to ``provenance.free_hit_gain`` so the gate compares
            like with like.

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
                "free_hit_gain": free_hit_gain,
            },
            "quantiles": quantiles,
            "p_landmark": p_landmark,
        }
    )


def hold_value_table(gate: ChipHoldGate, rules: ChipRules) -> pl.DataFrame:
    """Tabulate the gate's hold value per chip × window × gameweek.

    Uses no visible landmarks (the calibrated ``p_landmark`` only), i.e.
    the threshold a deadline sees before any double / blank is announced.

    Args:
        gate: Calibration.
        rules: Chip rules whose grant windows to tabulate.

    Returns:
        ``chip``, ``window``, ``gw``, ``weeks_left``, ``hold_value``,
        ``threshold`` (``margin * hold_value``).

    Raises:
        ChipGateConfigError: ``gate`` has no quantiles for a window of
            ``rules``.
    """
    rows = [
        {
            "chip": chip,
            "window": window.id,
            "gw": gw,
            "weeks_left": window.stop_event - gw,
            "hold_value": (
                value := gate.hold_value(
                    chip, window.id, gameweek=gw, stop=window.stop_event
                )
            ),
            "threshold": gate.margin * value,
        }
        for chip, windows in _gated_windows(rules).items()
        for window in windows
        for gw in range(window.start_event, window.stop_event + 1)
    ]
    return pl.DataFrame(rows)


def format_calibration_report(
    gate: ChipHoldGate, rules: ChipRules, gains: pl.DataFrame | None = None
) -> str:
    """Render a calibration as markdown: provenance, distributions, thresholds.

    Args:
        gate: Calibration.
        rules: Chip rules whose windows to show.
        gains: Optional ``ChipGainSchema`` rows, for week counts.

    Returns:
        Markdown text.

    Raises:
        ChipGateConfigError: ``gate`` has no quantiles for a window of
            ``rules`` (the gate could not run under those rules).
    """
    table = hold_value_table(gate, rules)
    prov = gate.provenance
    lines = [
        "# Chip hold-gate calibration",
        "",
        f"- placeholder: {prov.placeholder}",
        f"- model_id: {prov.model_id}; seasons: {', '.join(prov.seasons) or '-'}",
        f"- chip rules: {prov.chip_rules_season}; margin: {gate.margin:g}",
        f"- pooled landmark gains: {', '.join(prov.pooled_landmark) or 'none'}",
        f"- Free Hit gain: {prov.free_hit_gain}",
        "",
        "## Gain distributions (xPts)",
        "",
        "| chip | window | weeks (normal / landmark) | normal p10 / p50 / p90 / mean "
        "| landmark p10 / p50 / p90 / mean | mean p_landmark |",
        "|---|---|---|---|---|---|",
    ]
    for chip, windows in _gated_windows(rules).items():
        for window in windows:
            pair = gate.quantiles[chip][window.id]
            counts = "-"
            if gains is not None:
                part = gains.filter(
                    (pl.col("chip") == chip) & (pl.col("window") == window.id)
                )
                n_mark = int(part["is_landmark"].sum())
                counts = f"{part.height - n_mark} / {n_mark}"
            probs = gate.p_landmark[LANDMARK_OF[chip]]
            weeks = range(window.start_event, window.stop_event + 1)
            mean_p = sum(probs[gw - 1] for gw in weeks) / len(weeks)
            lines.append(
                f"| {chip} | {window.id} | {counts} | {_summary(pair.normal)} "
                f"| {_summary(pair.landmark)} | {mean_p:.3f} |"
            )
    lines += [
        "",
        "## Thresholds by weeks left (no landmark visible)",
        "",
        "Play the chip in a week only if its forecast gain >= threshold.",
    ]
    for (chip, window), part in table.group_by(["chip", "window"], maintain_order=True):
        lines += [
            "",
            f"### {chip} / {window}",
            "",
            "| GW | weeks left | threshold |",
            "|---|---|---|",
        ]
        lines += [
            f"| {gw} | {left} | {thr:.2f} |"
            for gw, left, thr in part.select(
                "gw", "weeks_left", "threshold"
            ).iter_rows()
        ]
    return "\n".join(lines) + "\n"


def _summary(quantiles: Sequence[float]) -> str:
    levels = np.linspace(0.0, 1.0, len(quantiles))
    p10, p50, p90 = np.interp([0.1, 0.5, 0.9], levels, quantiles)
    mean = expected_max(quantiles, float("-inf"))
    return f"{p10:.1f} / {p50:.1f} / {p90:.1f} / {mean:.1f}"


@dataclass(frozen=True)
class ChipGateCalibration:
    """Result of ``run_chip_gate_calibration``."""

    gate: ChipHoldGate
    gains: pl.DataFrame
    path: Path
    report: str


def _decisions_for(path: Path, model_id: str, season: str) -> pl.DataFrame:
    frame = pl.read_parquet(path).filter(
        (pl.col("model_id") == model_id) & (pl.col("season") == season)
    )
    if frame.is_empty():
        raise ChipGateCalibrationError(
            f"{path} has no chips-off decisions for model_id {model_id} {season}"
        )
    return require_dataframe(DecisionSchema.validate(frame))


def run_chip_gate_calibration(
    data_dir: Path,
    model_name: str,
    seasons: Sequence[str],
    out: Path,
    *,
    chip_rules_season: str,
    decisions_path: Path | None = None,
    margin: float = 1.0,
    report_path: Path | None = None,
    free_hit_gain: FreeHitGainMeasure = "unconstrained",
) -> ChipGateCalibration:
    """Fit the chip hold gate end to end from a data dir and write the YAML.

    Per season: reads the model's prediction ledger (``read_predictions``:
    succeeded predict runs under ``runs/``, else the legacy ledger), staged
    candidates and fixtures, and a chips-off squad path — rows of
    ``decisions_path`` (e.g. ``ledger/decisions/part.parquet``) for the
    bare ``model_id`` when given, else a fresh chips-off
    ``simulate_decisions`` at horizon 1 from a GW1 draft. Then computes
    gains, fits, writes ``out`` and, optionally, the markdown report.

    Args:
        data_dir: Root with ``staged/`` and ``runs/`` (or ``ledger/``).
        model_name: YAML model spec name.
        seasons: Calibration seasons.
        out: Calibration YAML to write.
        chip_rules_season: ``configs/chips`` season whose windows the gate
            will use (e.g. ``2025-26``).
        decisions_path: Optional decision parquet to reuse.
        margin: Hold-value multiplier written to the calibration.
        report_path: Optional markdown report destination.
        free_hit_gain: Free Hit gain measure to fit on. ``feasible`` needs
            each deadline's bank and selling prices, so it simulates the
            squad path (``decisions_path`` is refused).

    Returns:
        The calibration, gain series, YAML path and report text.

    Raises:
        KeyError: Unknown model spec.
        ChipGateCalibrationError: No forecasts or decisions for a season, or
            the fit cannot proceed (see ``fit_chip_hold_gate``).
        MissingRealisedPointsError: The squad path is simulated and staged
            stats show a forecast player played a gameweek the ledger has
            no realised points for (``require_realised_points``).
    """
    if not seasons:
        raise ChipGateCalibrationError("pass at least one calibration season")
    if free_hit_gain == "feasible" and decisions_path is not None:
        raise ChipGateCalibrationError(
            "feasible Free Hit gains need each deadline's bank and selling "
            "prices, which a decision ledger lacks; omit decisions_path"
        )
    spec = load_model_specs()[model_name]
    rules = ChipRules.for_season(chip_rules_season)
    store = DataStore(data_dir)
    ledger = read_predictions(data_dir)
    all_fixtures = store.read("fixtures")
    series: list[pl.DataFrame] = []
    for season in seasons:
        predictions = prediction_rows_from_ledger(ledger, spec.model_id, season)
        if predictions.is_empty():
            raise ChipGateCalibrationError(
                f"no {model_name} ({spec.model_id}) predictions for {season} in "
                f"{data_dir}; pull or run walk-forward predict runs first"
            )
        pit = PITData(store)
        gameweeks = [key.gw for key in pit.window(season, 1, N_GAMEWEEKS)]
        candidates = pl.concat(
            [
                candidates_as_of(pit.view(GWKey(season, gw))).with_columns(
                    pl.lit(gw).alias("gw")
                )
                for gw in gameweeks
            ]
        )
        states: dict[int, SquadState] = {}
        if decisions_path is not None:
            decisions = _decisions_for(decisions_path, spec.model_id, season)
        else:
            # The replay reads realised points; refuse an incomplete join
            # as ``run_decisions`` does rather than replay on wrong actuals.
            require_realised_points(
                ledger,
                store.read("player_fixture_stats"),
                model_id=spec.model_id,
                season=season,
                gameweeks=gameweeks,
            )
            draft = load_squad_state().model_copy(
                update={"owned": [], "bank": 1000, "free_transfers": 1}
            )
            decisions = simulate_decisions(
                candidates,
                predictions,
                actual_rows_from_ledger(ledger, spec.model_id, season),
                draft,
                model_id=spec.model_id,
                season=season,
                gameweeks=gameweeks,
                horizon=1,
                squad_states_log=states,
            )
        series.append(
            chip_gain_series(
                decisions,
                predictions,
                candidates,
                all_fixtures.filter(pl.col("season") == season),
                rules,
                season=season,
                fixture_cutoffs=fixture_cutoffs_for(store, season, gameweeks),
                free_hit_gain=free_hit_gain,
                markets=_markets(candidates, states),
            )
        )
    gains = pl.concat(series)
    gate = fit_chip_hold_gate(
        gains,
        all_fixtures,
        rules=rules,
        chip_rules_season=chip_rules_season,
        margin=margin,
        free_hit_gain=free_hit_gain,
    )
    path = write_chip_hold_gate(gate, out)
    report = format_calibration_report(gate, rules, gains)
    if report_path is not None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report, encoding="utf-8")
    return ChipGateCalibration(gate=gate, gains=gains, path=path, report=report)


def _markets(
    candidates: pl.DataFrame, states: Mapping[int, SquadState]
) -> dict[int, FreeHitMarket]:
    """Return each deadline's Free Hit market from its candidates and squad."""
    return {
        gw: free_hit_market(
            candidates.filter(pl.col("gw") == gw),
            selling={p.player_key: p.selling_price for p in state.owned},
            bank=state.bank,
        )
        for gw, state in states.items()
    }
