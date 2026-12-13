"""Lazy decision-level scorer for ``decide_experiment`` (issue #494, 3/3).

``DecisionSeriesProducer`` implements the ``DecisionScorer`` protocol by
simulating each arm (``simulate_arm_gw_nets``) on demand. Selection windows
are only played for stage-1 survivors; the holdout season is only played in
``holdout_series`` for the single selected arm, so it cannot be touched during
selection. Every simulated row is kept so the caller can persist the
``PerUnitDiffSchema`` table once, after the decision, with
``write_experiment_results(per_unit=producer.per_unit_rows())``.

It also implements ``GateScorer`` for a frozen EvalSpec ``gate:`` (B2b):
one-step walk-forward ledgers per arm and window (same CRN seed), actuals
attached, decision pool applied, then ``eval_gate.gate_series`` against the
control, exactly as promote-eval's gate reads its compare ledger.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from fplt.backtest.component_experiment import (
    CONTROL_ARM,
    CacheStats,
    FitCacheAddress,
    cached_fit_predictor,
)
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.decision_pool import filter_decision_pool
from fplt.backtest.decision_series import (
    attach_outcomes,
    per_unit_decision_rows,
    simulate_arm_gw_nets,
)
from fplt.backtest.eval_gate import gate_series
from fplt.backtest.produce_ledger import produce_ledger
from fplt.data.store import DataStore
from fplt.models.contracts import PointsPredictor
from fplt.models.pipeline_spec import PolicyChips
from fplt.models.spec import ModelSpec
from fplt.schemas.experiment_results import PerUnitDiffSchema
from fplt.schemas.manifests import RETEST_ROLES, ExperimentManifest, ExperimentWindow
from fplt.types import GWKey
from fplt.utils.rng import seed_for

_EMPTY_ROWS = {
    "treatment_arm": pl.Utf8,
    "control_arm": pl.Utf8,
    "window": pl.Utf8,
    "metric": pl.Utf8,
    "unit_season": pl.Utf8,
    "unit_gw": pl.Int64,
    "player_key": pl.Int64,
    "diff": pl.Float64,
    "stage": pl.Utf8,
    "schema_version": pl.Int64,
}


@dataclass(frozen=True)
class DecisionWindow:
    """One season slice to play: ``season`` gameweeks ``from_gw..to_gw``."""

    season: str
    from_gw: int
    to_gw: int


def windows_from_manifest(
    manifest: ExperimentManifest,
) -> tuple[list[DecisionWindow], DecisionWindow | None]:
    """Split a manifest's windows into selection windows and the holdout.

    See ``decision_windows``.
    """
    return decision_windows(manifest.windows)


def decision_windows(
    windows: Sequence[ExperimentWindow],
) -> tuple[list[DecisionWindow], DecisionWindow | None]:
    """Split manifest windows into selection windows and the holdout.

    Selection windows are every non-re-test role (primary, confirm, ...), one
    per season. The holdout is the last season of the ``holdout`` window, or
    of an EvalSpec ``protocol: confirm`` window (``RETEST_ROLES``). Without
    either (an EvalSpec with ``protocol`` unset or ``holdout``), it is the
    standing holdout season, GW1-38, matching ``holdout_season_for`` in
    ``decide_experiment`` and the EvalSpec ``protocol`` contract ("re-tested
    on the standing holdout"). Before, such manifests got no holdout window
    here, so every selection ``keep`` ended "holdout not played". ``None``
    only when the standing season is itself a selection window (the decision
    reports that overlap).

    Returns:
        ``(selection_windows, holdout_or_None)``.
    """
    selection: list[DecisionWindow] = []
    holdout: DecisionWindow | None = None
    for window in windows:
        if window.role in RETEST_ROLES:
            holdout = DecisionWindow(window.seasons[-1], window.from_gw, window.to_gw)
        else:
            selection.extend(
                DecisionWindow(s, window.from_gw, window.to_gw) for s in window.seasons
            )
    if holdout is None:
        standing = standing_holdout_season()
        if all(w.season != standing for w in selection):
            holdout = DecisionWindow(standing, 1, 38)
    return selection, holdout


@dataclass
class DecisionSeriesProducer:
    """``DecisionScorer`` that simulates arms lazily on PIT data.

    Attributes:
        data_dir: Local data root (``staged/`` mirror).
        experiment_id: Seeds the shared paired-evaluation stream.
        control: Control arm ``ModelSpec``.
        arms: Treatment arm label to resolved ``ModelSpec``.
        selection: Windows scored for selection (``window == "primary"``).
        holdout: Holdout window, scored only by ``holdout_series``.
        horizon: Planner look-ahead.
        fit_cache: Component-cache address stage 1 wrote under (B6c). When
            set, layered arms inject cached component fits for deadlines
            stage 1 already fitted instead of refitting; ``None`` fits fresh.
        cache_stats: Hit / miss counts for those lookups.
        chips: Arm label (control included) to the chip policy it plays
            (``decision_chip_policies``); ``None`` plays every arm chips off.
    """

    data_dir: Path
    experiment_id: str
    control: ModelSpec
    arms: Mapping[str, ModelSpec]
    selection: Sequence[DecisionWindow]
    holdout: DecisionWindow | None
    horizon: int
    fit_cache: FitCacheAddress | None = None
    cache_stats: CacheStats = field(default_factory=CacheStats)
    chips: Mapping[str, PolicyChips] | None = None
    _nets: dict[tuple[str, DecisionWindow], pl.DataFrame] = field(
        default_factory=dict[tuple[str, DecisionWindow], pl.DataFrame], repr=False
    )
    _rows: dict[tuple[str, str], pl.DataFrame] = field(
        default_factory=dict[tuple[str, str], pl.DataFrame], repr=False
    )
    _ledgers: dict[tuple[str, DecisionWindow], pl.DataFrame] = field(
        default_factory=dict[tuple[str, DecisionWindow], pl.DataFrame], repr=False
    )

    def selection_series(self, arms: Sequence[str]) -> Mapping[str, list[float]]:
        """Return primary-window diffs per arm (arms without data omitted)."""
        out = {a: self._series(a, "primary", self.selection) for a in arms}
        return {a: s for a, s in out.items() if s}

    def holdout_series(self, arm: str) -> list[float]:
        """Return the holdout diffs for one arm (empty without a holdout)."""
        if self.holdout is None:
            return []
        return self._series(arm, "holdout", [self.holdout])

    def selection_gate_series(
        self, arms: Sequence[str], metrics: Sequence[str]
    ) -> Mapping[str, Mapping[str, list[float]]]:
        """Return gate-metric series per arm on the selection windows.

        Arms that are unknown or have no paired GW on the first metric are
        omitted.
        """
        out = {a: self._gate_series(a, self.selection, metrics) for a in arms}
        return {a: s for a, s in out.items() if s}

    def holdout_gate_series(
        self, arm: str, metrics: Sequence[str]
    ) -> Mapping[str, list[float]]:
        """Return gate-metric series for one arm on the holdout (else empty)."""
        if self.holdout is None:
            return {}
        return self._gate_series(arm, [self.holdout], metrics)

    def _gate_series(
        self, arm: str, windows: Sequence[DecisionWindow], metrics: Sequence[str]
    ) -> dict[str, list[float]]:
        if arm not in self.arms or not windows or not metrics:
            return {}
        frames = [
            self._scored(label, spec, win)
            for win in windows
            for label, spec in ((CONTROL_ARM, self.control), (arm, self.arms[arm]))
        ]
        series = gate_series(
            pl.concat(frames, how="diagonal_relaxed"),
            control_id=CONTROL_ARM,
            treatment_id=arm,
            metrics=metrics,
        )
        return series if series[metrics[0]] else {}

    def _scored(self, label: str, spec: ModelSpec, win: DecisionWindow) -> pl.DataFrame:
        """One-step walk-forward ledger with actuals, decision pool, ``label`` id."""
        key = (label, win)
        if key not in self._ledgers:
            produced = produce_ledger(
                self.data_dir,
                spec,
                win.season,
                mode="walk_forward",
                test_from_gw=win.from_gw,
                test_to_gw=win.to_gw,
                steps=1,
                eval_seed=self._eval_seed(win.season),
                model=self._model(spec),
            )
            store = DataStore(self.data_dir)
            ledger = attach_outcomes(
                produced.frame, store.read("player_fixture_outcomes")
            )
            # Relabel so arms sharing a model_id still pair control vs treatment.
            self._ledgers[key] = filter_decision_pool(ledger, store).with_columns(
                pl.lit(label).alias("model_id")
            )
        return self._ledgers[key]

    def per_unit_rows(self) -> pl.DataFrame:
        """Return every simulated row so far as validated ``PerUnitDiffSchema``."""
        if not self._rows:
            return PerUnitDiffSchema.validate(pl.DataFrame(schema=_EMPTY_ROWS))
        return pl.concat(list(self._rows.values()))

    def _series(
        self, arm: str, window: str, windows: Sequence[DecisionWindow]
    ) -> list[float]:
        if arm not in self.arms:
            return []
        parts: list[pl.DataFrame] = []
        for win in windows:
            key = (arm, f"{window}:{win.season}")
            if key not in self._rows:
                self._rows[key] = per_unit_decision_rows(
                    treatment_arm=arm,
                    control_arm=CONTROL_ARM,
                    window=window,
                    season=win.season,
                    treatment=self._arm_nets(self.arms[arm], arm, win),
                    control=self._arm_nets(self.control, CONTROL_ARM, win),
                )
            parts.append(self._rows[key])
        if not parts:
            return []
        return pl.concat(parts).sort("unit_season", "unit_gw")["diff"].to_list()

    def _arm_nets(
        self, spec: ModelSpec, label: str, win: DecisionWindow
    ) -> pl.DataFrame:
        key = (label, win)
        if key not in self._nets:
            self._nets[key] = simulate_arm_gw_nets(
                self.data_dir,
                spec,
                win.season,
                win.from_gw,
                win.to_gw,
                self.horizon,
                eval_seed=self._eval_seed(win.season),
                model=self._model(spec),
                chips=None if self.chips is None else self.chips[label],
            )
        return self._nets[key]

    def _model(self, spec: ModelSpec) -> PointsPredictor | None:
        """Stage-1 cached component fits for ``spec`` (``None``: fit fresh)."""
        if self.fit_cache is None:
            return None
        return cached_fit_predictor(
            spec, data_dir=self.data_dir, address=self.fit_cache, cache=self.cache_stats
        )

    def _eval_seed(self, season: str) -> int:
        """Shared (CRN) seed for every arm in a season, derived via ``seed_for``."""
        rng = seed_for(self.experiment_id, GWKey(season, 1), 0)
        return int(rng.integers(2**31 - 1))


__all__ = [
    "DecisionSeriesProducer",
    "DecisionWindow",
    "decision_windows",
    "windows_from_manifest",
]
