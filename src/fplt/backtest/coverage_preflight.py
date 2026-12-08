"""Experiment coverage preflight (F4; design §5.2, eval-protocol §2.9; step 30).

Every registered ``fit`` / ``predict`` already runs the F4 check, so a window
that lacks a declared source raises ``MissingDataError`` mid-run, after compute
has started. This preflight runs the same checks (``check_coverage``, on the
view ``pit.view(as_of)`` a stage-1 fit reads) for every arm × deadline of
every window an experiment may play, after the data pull and before anything
is submitted or fitted, and raises one ``CoveragePreflightError``: the first
failing check, with the count of the others.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from fplt.backtest.component_experiment import ParsedWindow
from fplt.backtest.decision_scorer import decision_windows
from fplt.backtest.walk_forward import horizon_for
from fplt.data.coverage import MissingDataError, Phase, check_coverage
from fplt.data.pit import PITData, PITView, staged_as_ofs
from fplt.data.store import DataStore
from fplt.models.data_sources import resolved_data_sources
from fplt.models.spec import ModelSpec
from fplt.schemas.manifests import CONFIRM_RETEST_ROLE, ExperimentWindow
from fplt.types import GWKey

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from fplt.backtest.eval_spec import EvalSpec

logger = logging.getLogger(__name__)

_PHASES: tuple[Phase, ...] = ("fit", "predict")


@dataclass(frozen=True)
class PreflightWindow:
    """One season slice an experiment plays, as the preflight checks it.

    Attributes:
        label: ``selection``, ``confirm`` or ``holdout`` (named in the error).
        season: Season played.
        from_gw: First deadline.
        to_gw: Last deadline, inclusive.
        seasons_back: Training window that some run on this window fits with
            besides each arm's own (the EvalSpec ``window.seasons_back`` of
            the inert pre-check and the compare engine), or ``None``. The fit
            check uses the longer window: each training season is checked on
            its own, so it covers the shorter one too.
    """

    label: str
    season: str
    from_gw: int
    to_gw: int
    seasons_back: int | None = None


class CoveragePreflightError(MissingDataError):
    """A declared source is below its floor somewhere in an experiment's windows.

    The ``MissingDataError`` fields describe the first failing check.

    Attributes:
        arm: ModelSpec name of that arm.
        window: Its window label.
        deadline: Its deadline.
        phase: ``fit`` or ``predict``.
        failing: Failing (arm, deadline, phase) checks in all.
    """

    def __init__(
        self,
        error: MissingDataError,
        *,
        arm: str,
        window: PreflightWindow,
        deadline: GWKey,
        phase: Phase,
        failing: int,
        sources: Sequence[str],
    ) -> None:
        super().__init__(
            error.table,
            error.column,
            error.season,
            error.gw,
            error.coverage,
            error.required,
        )
        self.arm = arm
        self.window = window.label
        self.deadline = deadline
        self.phase = phase
        self.failing = failing
        more = (
            f"; {failing - 1} more failing check(s), sources: {', '.join(sources)}"
            if failing > 1
            else ""
        )
        self.args = (
            "experiment coverage preflight (F4; nothing submitted or fitted): "
            f"arm={arm} window={window.label} {window.season} "
            f"GW{window.from_gw}-{window.to_gw} deadline={deadline.season} "
            f"GW{deadline.gw} phase={phase}: {error}{more}. Narrow train_window, "
            "pick another window or drop the source (eval-protocol §2.9)",
        )


def eval_spec_preflight_windows(spec: EvalSpec) -> list[PreflightWindow]:
    """Every window ``fplt exp run`` may play for ``spec`` (``preflight_windows``)."""
    from fplt.store.experiment_submit import eval_spec_windows

    return preflight_windows(eval_spec_windows(spec), spec.window.seasons_back)


def preflight_windows(
    windows: Sequence[ExperimentWindow], seasons_back: int | None = None
) -> list[PreflightWindow]:
    """Every window an experiment with these manifest windows may play.

    The selection seasons, then the re-test window stage 2 would play: a
    ``holdout`` or ``protocol: confirm`` window, else the standing holdout
    season (``decision_windows``, as ``decide_and_summarise`` reads them).

    Args:
        windows: Manifest windows, as submit freezes them.
        seasons_back: ``PreflightWindow.seasons_back`` of the selection windows.
    """
    selection, retest = decision_windows(windows)
    out = [
        PreflightWindow("selection", w.season, w.from_gw, w.to_gw, seasons_back)
        for w in selection
    ]
    if retest is not None:
        confirm = any(w.role == CONFIRM_RETEST_ROLE for w in windows)
        label = "confirm" if confirm else "holdout"
        out.append(PreflightWindow(label, retest.season, retest.from_gw, retest.to_gw))
    return out


def require_eval_coverage(
    data_dir: Path, spec: EvalSpec, arms: Mapping[str, ModelSpec]
) -> None:
    """Run the preflight for an EvalSpec (``submit_batch``).

    Args:
        data_dir: Local data root, after the data pull.
        spec: EvalSpec about to be submitted.
        arms: ModelSpec name to resolved spec, one per arm.

    Raises:
        CoveragePreflightError: As ``require_window_coverage``.
    """
    require_window_coverage(
        data_dir,
        arms,
        eval_spec_preflight_windows(spec),
        horizon=max(spec.suites.steps, 1),
    )


def require_window_coverage(
    data_dir: Path,
    arms: Mapping[str, ModelSpec],
    windows: Sequence[PreflightWindow],
    *,
    horizon: int,
) -> None:
    """Run the F4 fit and predict checks for every arm × deadline (design §5.2).

    Deadlines without a staged ``gameweeks`` row are skipped with a warning,
    as stage 1 skips them (``staged_as_ofs``). Arms with the same resolved
    sources share one check per deadline and phase.

    Args:
        data_dir: Local data root, after the data pull.
        arms: ModelSpec name to resolved spec, one per arm.
        windows: Windows to check.
        horizon: Predicted GWs per deadline (the longest any stage asks for).

    Raises:
        CoveragePreflightError: Some check failed; it names the first failing
            arm / window / deadline / phase / table / column / season / GW /
            coverage / floor and counts the rest.
    """
    store = DataStore(data_dir)
    pit = PITData(store)
    failures: list[tuple[str, PreflightWindow, GWKey, Phase, MissingDataError]] = []
    deadlines = 0
    for window in windows:
        nominal = ParsedWindow((window.season,), window.from_gw, window.to_gw)
        for as_of in staged_as_ofs(store, nominal.as_ofs()):
            deadlines += 1
            view = pit.view(as_of)
            memo: dict[tuple[Phase, int, str], MissingDataError | None] = {}
            for arm, spec in arms.items():
                for phase in _PHASES:
                    error = _check(view, spec, phase, window, horizon, memo)
                    if error is not None:
                        failures.append((arm, window, as_of, phase, error))
    if failures:
        arm, window, as_of, phase, error = failures[0]
        sources = sorted({f"{f[4].table}.{f[4].column}" for f in failures})
        raise CoveragePreflightError(
            error,
            arm=arm,
            window=window,
            deadline=as_of,
            phase=phase,
            failing=len(failures),
            sources=sources,
        )
    logger.info(
        "coverage preflight passed: %d arm(s) x %d deadline(s), horizon %d",
        len(arms),
        deadlines,
        horizon,
    )


def _check(
    view: PITView,
    spec: ModelSpec,
    phase: Phase,
    window: PreflightWindow,
    horizon: int,
    memo: dict[tuple[Phase, int, str], MissingDataError | None],
) -> MissingDataError | None:
    """One ``check_coverage`` call, memoised on (phase, window, sources)."""
    seasons_back = 0
    checked = spec
    if phase == "fit":
        seasons_back = max(spec.train_window.seasons_back, window.seasons_back or 0)
        train = spec.train_window.model_copy(update={"seasons_back": seasons_back})
        checked = spec.model_copy(update={"train_window": train})
    sources = json.dumps(
        {t: s.model_dump(mode="json") for t, s in resolved_data_sources(spec).items()},
        sort_keys=True,
    )
    key = (phase, seasons_back, sources)
    if key not in memo:
        gws = horizon_for(view.as_of, horizon) if phase == "predict" else []
        try:
            check_coverage(view, checked, phase, gws)
        except MissingDataError as exc:
            memo[key] = exc
        else:
            memo[key] = None
    return memo[key]
