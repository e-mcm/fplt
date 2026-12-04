"""Auto-dispatch merged proposals within the weekly GHA budget (B4 step 3).

Experiment-loop §4.2: with ``configs/loop.yaml`` ``auto_run: true``, a
proposal merged to ``main`` that still validates and fits the remaining
weekly budget is dispatched to ``experiment.yml`` without a human. Everything
else waits for a manual run. ``auto_run`` defaults to ``false``, so nothing
changes until a human flips it in a reviewed PR.

``experiment-autorun.yml`` stays thin: it lists the proposals a push added,
asks ``plan_auto_runs`` (through ``fplt loop auto-run``) which to dispatch,
and runs ``gh workflow run`` for each. The budget is the sum of recorded
runtimes in the current ISO week of ``status/experiments/budget.json`` in
``fplt-lab`` (read-only here; ``fplt exp publish`` writes it). Runs that are
dispatched but not yet published are not in that ledger, so the budget can be
overrun by the runs in flight; ``concurrency: experiments`` still runs them
one at a time.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fplt.data.remote import Remote, lsf, pull
from fplt.loop.config import LoopConfig
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.runner import BUDGET_KEY, STATUS_PREFIX, load_budget, week_minutes
from fplt.loop.validate import (
    ValidationResult,
    parse_proposal_filename,
    validate_proposal_path,
)
from fplt.schemas.loop_budget import BudgetLedger

logger = logging.getLogger(__name__)

Validator = Callable[[Path], ValidationResult]


@dataclass(frozen=True)
class AutoRunDecision:
    """Whether one merged proposal is dispatched, and why."""

    spec: Path
    dispatch: bool
    reason: str
    est_cost_minutes: float = 0.0


def _default_validator(spec: Path) -> ValidationResult:
    # The brief rule already ran on the proposal PR (CI has no briefs either).
    return validate_proposal_path(spec, require_brief=False)


def plan_auto_runs(
    specs: Sequence[Path],
    *,
    config: LoopConfig,
    ledger: BudgetLedger,
    now: datetime,
    validator: Validator | None = None,
) -> list[AutoRunDecision]:
    """Decide which merged proposals to dispatch (experiment-loop §4.2).

    A spec is dispatched only when ``config.auto_run`` is on, its name is a
    ``<season>-gw<N>-<slug>.yaml`` proposal, it validates, and its
    ``est_cost_minutes`` fits what is left of
    ``budget_gha_minutes_per_week`` this ISO week. Specs are taken in sorted
    order and each dispatch spends its estimate, so a batch never plans more
    than the remaining budget.

    Args:
        specs: Proposal files added by the merge.
        config: Loop config (``auto_run``, ``budget_gha_minutes_per_week``).
        ledger: Budget ledger (``status/experiments/budget.json``).
        now: Clock (UTC) choosing the ISO week.
        validator: Validation override (tests); defaults to
            ``validate_proposal_path`` without the brief rule.

    Returns:
        One decision per spec, in sorted order.
    """
    ordered = sorted(specs, key=lambda path: path.as_posix())
    if not config.auto_run:
        return [
            AutoRunDecision(spec, False, "auto_run is off (configs/loop.yaml)")
            for spec in ordered
        ]
    check = validator if validator is not None else _default_validator
    remaining = float(config.budget_gha_minutes_per_week) - week_minutes(ledger, now)
    out: list[AutoRunDecision] = []
    for spec in ordered:
        if parse_proposal_filename(spec) is None:
            out.append(AutoRunDecision(spec, False, "not a <season>-gw<N> proposal"))
            continue
        try:
            cost = float(load_proposal_spec(spec).est_cost_minutes)
            result = check(spec)
        except (FileNotFoundError, ValueError) as exc:
            out.append(AutoRunDecision(spec, False, f"cannot load: {exc}"))
            continue
        if not result.ok:
            rules = ", ".join(sorted({issue.rule for issue in result.issues}))
            out.append(AutoRunDecision(spec, False, f"validate failed ({rules})", cost))
            continue
        if cost > remaining:
            out.append(
                AutoRunDecision(
                    spec,
                    False,
                    f"over weekly budget (est {cost:g} min > {remaining:g} min left)",
                    cost,
                )
            )
            continue
        remaining -= cost
        out.append(
            AutoRunDecision(
                spec, True, f"within budget ({remaining:g} min left after)", cost
            )
        )
    return out


def pull_budget_ledger(data_dir: Path, lab: Remote) -> BudgetLedger:
    """Pull ``status/experiments/`` from ``fplt-lab`` (read-only) and load the ledger.

    Args:
        data_dir: Local data root; the status folder lands under it.
        lab: The ``fplt-lab`` remote.

    Returns:
        The budget ledger (empty when the lab has none yet).

    Raises:
        ValueError: ``lab`` is not a lab-kind remote.
    """
    if lab.kind != "lab":
        raise ValueError(f"the budget lives in the lab bucket; got {lab.kind!r}")
    status_dir = data_dir / STATUS_PREFIX
    if lsf(lab, STATUS_PREFIX):
        pull(lab, STATUS_PREFIX, status_dir)
    return load_budget(data_dir / BUDGET_KEY)


def format_decision(decision: AutoRunDecision) -> str:
    """Render one decision as the ``dispatch=`` / ``skip=`` line the workflow reads."""
    key = "dispatch" if decision.dispatch else "skip"
    return f"{key}={decision.spec.as_posix()} reason={decision.reason}"


__all__ = [
    "AutoRunDecision",
    "format_decision",
    "plan_auto_runs",
    "pull_budget_ledger",
]
