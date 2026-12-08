"""Gate the official slate on its declared sources (F6, design §5.2; step 30).

Before the slate predicts, ``gate_decision_lines`` runs the F4 fit and
predict checks (``fplt.data.coverage.check_coverage``) for each decision line
at its own horizon. Running them up front, instead of letting ``predict``
raise mid-slate, lets the slate decide per line, and the fit check still runs
when a cached artifact skips ``fit``. ``apply_gate`` then acts by mode:

* ``official`` (T−90m and ``run_now``): a primary failure writes a
  ``SlateFailedMarker`` for every gated line (T−90m only), alerts and raises
  ``SlateInputError``: no predict, plan, PMF or pointer for any line. A
  candidate failure marks and alerts for that line only; the caller drops it,
  runs the rest and raises at the end.
* ``readiness`` (T−24h / T−6h / T−30m, F6b): alert only. No marker, no raise;
  a failing primary is not planned at that checkpoint.
* ``background`` (mid-week ad hoc runs, pre-deadline refresh; implementation
  choice, step 30): one WARNING per failing line, no alert, no marker, no
  raise. Nothing is recorded, so the next tick retries.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from fplt.automation.checkpoints import push_checkpoint_markers
from fplt.automation.notify import notify_recommendation
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.automation.runbook import SLATE_INPUT_MISSING
from fplt.backtest.walk_forward import horizon_for
from fplt.data.coverage import MissingDataError, check_coverage
from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.settings import Settings, get_settings
from fplt.store.official import slate_failed_path, write_slate_failed_markers
from fplt.types import GWKey

GateMode = Literal["official", "readiness", "background"]

RERUN_COMMAND = "gh workflow run ops-tick.yml -f force_live=true"

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LineGateFailure:
    """One decision line whose declared source is below its floor."""

    line: OfficialLine
    error: MissingDataError

    def describe(self) -> str:
        """One line naming the line, table, column, season, GW, coverage, floor."""
        err = self.error
        gw = "-" if err.gw is None else str(err.gw)
        return (
            f"line={self.line.line} ({self.line.role}, {self.line.spec}, "
            f"h{self.line.horizon}): table={err.table} column={err.column} "
            f"season={err.season} gw={gw} coverage={err.coverage:.1%} "
            f"floor={err.required:.1%}"
        )


@dataclass(frozen=True)
class GateResult:
    """Outcome of ``gate_decision_lines`` for one deadline.

    Attributes:
        key: Deadline gated.
        lines: Lines gated, in slate order.
        failures: Lines that failed, in slate order.
    """

    key: GWKey
    lines: tuple[OfficialLine, ...]
    failures: tuple[LineGateFailure, ...]

    @property
    def primary_failure(self) -> LineGateFailure | None:
        """The primary line's failure, if it was gated and failed."""
        return next((f for f in self.failures if f.line.role == "primary"), None)

    def runnable(self) -> tuple[OfficialLine, ...]:
        """Lines that may run: none when the primary failed, else the passing ones."""
        if self.primary_failure is not None:
            return ()
        failed = {f.line.line for f in self.failures}
        return tuple(line for line in self.lines if line.line not in failed)


class SlateInputError(RuntimeError):
    """A declared source is missing for official decision lines (F6).

    Names the table, season and GW of each failing line, so the job's error
    says what to fix.

    Attributes:
        key: Deadline of the slate.
        failures: The failing lines.
    """

    def __init__(self, key: GWKey, failures: Sequence[LineGateFailure]) -> None:
        self.key = key
        self.failures = tuple(failures)
        super().__init__(
            f"declared input missing for {key.season} GW{key.gw}: "
            + "; ".join(item.describe() for item in self.failures)
        )


def gate_decision_lines(
    view: PITView,
    ops: ProductionOps,
    key: GWKey,
    *,
    lines: Sequence[OfficialLine] | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> GateResult:
    """Run the F4 fit and predict checks for each decision line (design §5.2).

    Args:
        view: Unscoped view at ``key``'s deadline, as the slate predicts from.
        ops: Production config.
        key: Deadline the slate predicts.
        lines: Lines to gate; defaults to ``ops.decision_lines()``.
        specs: Preloaded ModelSpecs (default ``load_model_specs()``).

    Returns:
        The failing lines (first failing measure each); never raises
        ``MissingDataError``.
    """
    chosen = ops.decision_lines() if lines is None else tuple(lines)
    loaded = load_model_specs() if specs is None else specs
    checked: dict[tuple[str, int], MissingDataError | None] = {}
    failures: list[LineGateFailure] = []
    for line in chosen:
        for horizon in (0, line.horizon):  # 0 = the spec's fit check
            if (line.spec, horizon) not in checked:
                checked[(line.spec, horizon)] = _check(
                    view, loaded[line.spec], key, horizon
                )
        error = checked[(line.spec, 0)] or checked[(line.spec, line.horizon)]
        if error is not None:
            failures.append(LineGateFailure(line, error))
    return GateResult(key, chosen, tuple(failures))


def _check(
    view: PITView, spec: ModelSpec, key: GWKey, horizon: int
) -> MissingDataError | None:
    try:
        if horizon == 0:
            check_coverage(view, spec, "fit")
        else:
            check_coverage(view, spec, "predict", horizon_for(key, horizon))
    except MissingDataError as exc:
        return exc
    return None


def gate_alert(
    result: GateResult, *, mode: GateMode, checkpoint: str
) -> tuple[str, str]:
    """Return the ntfy ``(title, body)`` for a failed gate.

    The body names table / column / season / GW / coverage / floor per line,
    what the slate did, and the re-run command.
    """
    key = result.key
    primary = result.primary_failure is not None
    if mode == "official" and primary:
        did = "No predict, plan, PMF or pointer was written for any decision line."
    elif mode == "official":
        did = "Only these lines were skipped; the primary and other lines ran."
    elif primary:
        did = "Alert only (F6b): the primary was not planned at this checkpoint."
    else:
        did = "Alert only (F6b): candidates are decided at T-90m."
    body = "\n".join(
        [
            f"{checkpoint}: declared input missing for {key.season} gw{key.gw}.",
            *(f"- {item.describe()}" for item in result.failures),
            did,
            f"Fix the source, let curate publish a build, then re-run: {RERUN_COMMAND}",
        ]
    )
    title = f"fplt SLATE INPUT MISSING {key.season} gw{key.gw} {checkpoint}"
    return title, body


def apply_gate(
    data_dir: Path,
    result: GateResult,
    *,
    mode: GateMode,
    checkpoint: str,
    settings: Settings | None = None,
    notify: bool = True,
    now: datetime | None = None,
    already_marked: Collection[str] = (),
) -> None:
    """Mark, alert, log or raise for a gate result (module docstring).

    In ``official`` mode at ``T-90m`` the markers are pushed at once (an
    immutable conflict on retry counts as success), and the alert is sent
    only when a new marker was written (none in ``already_marked`` or on
    disk), so the retries every tick makes until the deadline do not
    re-alert.

    Args:
        data_dir: Local data root.
        result: Output of ``gate_decision_lines``.
        mode: ``official``, ``readiness`` or ``background``.
        checkpoint: Checkpoint label (``T-90m``, ``T-24h``, ``manual-…``).
        settings: Settings for ntfy and the push.
        notify: Send the alert (``official`` / ``readiness``).
        now: Marker ``failed_at``.
        already_marked: Lines whose marker the bucket already holds.

    Raises:
        SlateInputError: ``official`` mode and the primary line failed.
    """
    if not result.failures:
        return
    if mode == "background":
        for item in result.failures:
            logger.warning("slate_gate: skipping %s: %s", checkpoint, item.describe())
        return
    cfg = get_settings() if settings is None else settings
    primary = result.primary_failure
    alert = True
    if mode == "official" and checkpoint == "T-90m":
        alert = _mark(data_dir, result, cfg, now=now, already_marked=already_marked)
    for item in result.failures:
        logger.error("slate_gate: %s %s", checkpoint, item.describe())
    if notify and alert:
        title, body = gate_alert(result, mode=mode, checkpoint=checkpoint)
        notify_recommendation(
            cfg,
            title,
            body,
            priority="5" if primary else "4",
            runbook_anchor=SLATE_INPUT_MISSING,
        )
    if mode == "official" and primary is not None:
        raise SlateInputError(result.key, result.failures)


def _mark(
    data_dir: Path,
    result: GateResult,
    settings: Settings,
    *,
    now: datetime | None,
    already_marked: Collection[str],
) -> bool:
    """Write and push the T−90m markers; True when any marker is new."""
    primary = result.primary_failure
    if primary is not None:
        own = {item.line.line: item for item in result.failures}
        targets = [(line, own.get(line.line, primary)) for line in result.lines]
    else:
        targets = [(item.line, item) for item in result.failures]
    new = False
    for line, cause in targets:
        path = slate_failed_path(
            data_dir, season=result.key.season, gw=result.key.gw, line=line.line
        )
        if line.line in already_marked or path.exists():
            continue
        reason = cause.describe()
        if cause.line != line:
            reason = f"primary line failed the gate: {reason}"
        write_slate_failed_markers(
            data_dir,
            season=result.key.season,
            gw=result.key.gw,
            lines=[line.line],
            reason=reason,
            missing_tables=[cause.error.table],
            failed_at=now,
        )
        new = True
    push_checkpoint_markers(data_dir, result.key, "T-90m", settings=settings)
    return new


def check_slate(
    data_dir: Path,
    ops: ProductionOps,
    key: GWKey,
    *,
    mode: GateMode,
    checkpoint: str,
    lines: Sequence[OfficialLine] | None = None,
    settings: Settings | None = None,
    notify: bool = True,
    now: datetime | None = None,
    already_marked: Collection[str] = (),
) -> GateResult:
    """Gate ``lines`` on the staged data under ``data_dir``, then ``apply_gate``.

    Returns:
        The gate result; ``result.runnable()`` are the lines that may run.

    Raises:
        SlateInputError: As ``apply_gate``.
    """
    view = PITData(DataStore(data_dir)).view(key)
    result = gate_decision_lines(view, ops, key, lines=lines)
    apply_gate(
        data_dir,
        result,
        mode=mode,
        checkpoint=checkpoint,
        settings=settings,
        notify=notify,
        now=now,
        already_marked=already_marked,
    )
    return result
