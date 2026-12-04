"""Library half of the ``experiment.yml`` runner (loop #447).

Everything the workflow does after ``fplt exp run`` lives here so it is tested
without GHA: push results to ``fplt-lab`` only, update the weekly budget ledger
(``status/experiments/budget.json``), record the idea-register status change
(``status/experiments/register_updates.jsonl``, folded into the next proposal
PR; experiment-loop §5) and build the ntfy one-liner.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.request import Request

import yaml

from fplt.automation.notify import notify
from fplt.automation.runbook import OPS_03_WORKFLOW_FAILURE
from fplt.data.remote import Remote, lsf, pull, push, push_replace
from fplt.loop.exp_delivery import DEFAULT_EXPIRE, send_summary
from fplt.loop.ideas import load_idea_register
from fplt.loop.ideas_sync import read_updates
from fplt.schemas.loop_budget import BudgetLedger, BudgetRun
from fplt.schemas.loop_ideas import IdeaEntry
from fplt.schemas.manifests import ExperimentVerdict
from fplt.store.experiments import experiment_dir, load_experiment_manifest

logger = logging.getLogger(__name__)

STATUS_PREFIX = "status/experiments"
BUDGET_KEY = f"{STATUS_PREFIX}/budget.json"
REGISTER_UPDATES_KEY = f"{STATUS_PREFIX}/register_updates.jsonl"
_VERDICT_STATUSES = ("keep", "revert", "inconclusive", "inert")
# Lifecycle steps that precede a verdict (STATUS_TRANSITIONS: proposed -> queued
# -> running -> verdict), in order.
_PRE_VERDICT_STATUSES = ("queued", "running")


def iso_week_key(when: datetime) -> str:
    """Return the ``YYYY-Www`` ISO-week key for ``when``."""
    year, week, _ = when.isocalendar()
    return f"{year}-W{week:02d}"


def load_budget(path: Path) -> BudgetLedger:
    """Load the budget ledger; a missing file is an empty ledger."""
    if not path.is_file():
        return BudgetLedger()
    return BudgetLedger.model_validate_json(path.read_text(encoding="utf-8"))


def record_run(ledger: BudgetLedger, run: BudgetRun) -> BudgetLedger:
    """Return ``ledger`` with ``run`` appended to its ISO week."""
    key = iso_week_key(run.finished_at)
    weeks = {k: list(v) for k, v in ledger.weeks.items()}
    weeks.setdefault(key, []).append(run)
    return ledger.model_copy(update={"weeks": weeks})


def week_minutes(ledger: BudgetLedger, now: datetime) -> float:
    """Sum recorded runtimes in the ISO week containing ``now``."""
    return sum(r.minutes for r in ledger.weeks.get(iso_week_key(now), []))


def pull_status(data_dir: Path, lab: Remote) -> Path:
    """Mirror ``status/experiments/`` from ``fplt-lab`` (read-only).

    Args:
        data_dir: Local data root.
        lab: The ``fplt-lab`` remote.

    Returns:
        The local status folder (created even when the lab has none yet).

    Raises:
        ValueError: ``lab`` is not a lab-kind remote.
    """
    if lab.kind != "lab":
        raise ValueError(f"experiment status lives in the lab bucket; got {lab.kind!r}")
    status_dir = data_dir / STATUS_PREFIX
    if lsf(lab, STATUS_PREFIX):
        pull(lab, STATUS_PREFIX, status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    return status_dir


def verdict_status(overall: str | None) -> str:
    """Map a verdict label to an idea-register status (unknown → inconclusive)."""
    if overall in _VERDICT_STATUSES:
        return str(overall)
    return "inconclusive"


def register_update_row(
    spec: str,
    experiment_id: str,
    overall: str | None,
    when: datetime,
    *,
    register_path: Path | None = None,
) -> dict[str, Any] | None:
    """Build one ``register_updates.jsonl`` row, or ``None`` if no idea has ``spec``.

    Args:
        spec: Spec path or stem the runner executed.
        experiment_id: Experiment that produced the verdict.
        overall: Verdict label (``keep`` / ``revert`` / ``inconclusive`` /
            ``inert``).
        when: Decision time (UTC).
        register_path: Idea register override (default: the repo register).

    Returns:
        Row with ``idea_id`` / ``status`` / ``experiment_id`` / ``decided_at``.
        When the register has no entry for ``spec``, the row also carries an
        ``entry`` seed built from the spec (``seed_idea_entry``, B4) so the
        verdict still reaches the register; ``None`` only when the spec
        cannot be read either.
    """
    stem = Path(spec).stem
    for idea in load_idea_register(register_path).ideas:
        if idea.spec == spec or Path(idea.spec).stem == stem:
            return {
                "idea_id": idea.idea_id,
                "status": verdict_status(overall),
                "experiment_id": experiment_id,
                "decided_at": when.isoformat(),
            }
    seed = seed_idea_entry(spec)
    if seed is None:
        logger.warning("no idea-register entry for spec %s; skipping update", spec)
        return None
    logger.info("idea register: seeding %s from spec %s", seed.idea_id, spec)
    return {
        "idea_id": seed.idea_id,
        "status": verdict_status(overall),
        "experiment_id": experiment_id,
        "decided_at": when.isoformat(),
        "entry": seed.model_dump(mode="json"),
    }


def seed_idea_entry(spec: str) -> IdeaEntry | None:
    """Build a register entry for a spec that ran without one (B4).

    Experiment runs logged "no idea-register entry for spec ...; skipping
    update" for every EvalSpec and for proposals whose entry was never
    appended, so verdicts never reached the register. The seed uses the
    spec's own fields: a proposal's ``hypothesis`` / ``gap_ids`` / ``base``,
    or an EvalSpec's ``question`` with its control as the base.

    Args:
        spec: Spec path or EvalSpec stem the runner executed.

    Returns:
        ``IdeaEntry`` at ``proposed`` keyed by the spec stem, or ``None`` when
        the spec cannot be loaded as a proposal or an EvalSpec.
    """
    from fplt.loop.ideas import load_proposal_spec
    from fplt.store.experiment_submit import load_eval_ref

    path = Path(spec)
    if path.is_file():
        try:
            proposal = load_proposal_spec(path)
        except (FileNotFoundError, ValueError):
            proposal = None
        if proposal is not None:
            return IdeaEntry(
                idea_id=path.stem,
                hypothesis=proposal.hypothesis,
                gap_ids=list(proposal.gap_ids),
                spec=spec,
                base=proposal.base,
            )
    try:
        evalspec = load_eval_ref(spec)
    except (FileNotFoundError, ValueError, KeyError, yaml.YAMLError):
        # An unreadable spec must not break publishing a finished experiment.
        return None
    return IdeaEntry(
        idea_id=path.stem,
        hypothesis=evalspec.question,
        spec=spec,
        base=evalspec.control,
    )


def current_idea_status(
    idea_id: str, updates_path: Path, *, register_path: Path | None = None
) -> str:
    """Return the idea's effective status: its latest update row, else the register's.

    Args:
        idea_id: Idea to look up.
        updates_path: Local ``register_updates.jsonl`` (may be absent; malformed
            lines are ignored).
        register_path: Idea register override (default: the repo register).

    Returns:
        Status string (``proposed`` when the idea is not in the register).
    """
    updates, _ = read_updates(updates_path)
    for update in reversed(updates):
        if update.idea_id == idea_id:
            return update.status
    for idea in load_idea_register(register_path).ideas:
        if idea.idea_id == idea_id:
            return idea.status
    return "proposed"


def lifecycle_rows(
    verdict_row: dict[str, Any], current_status: str
) -> list[dict[str, Any]]:
    """Expand a verdict row into the legal sequence from ``current_status``.

    ``STATUS_TRANSITIONS`` rejects a verdict for an idea still at ``proposed`` or
    ``queued``, so the missing ``queued`` / ``running`` rows are emitted first,
    stamped one second apart (ending one second before the verdict) so
    ``fplt loop ideas sync`` applies them in order.

    Args:
        verdict_row: Row from ``register_update_row``.
        current_status: Effective status before publishing.

    Returns:
        Intermediate rows (possibly none) followed by ``verdict_row``.
    """
    if current_status not in _PRE_VERDICT_STATUSES and current_status != "proposed":
        return [verdict_row]
    start = (
        0
        if current_status == "proposed"
        else _PRE_VERDICT_STATUSES.index(current_status) + 1
    )
    steps = _PRE_VERDICT_STATUSES[start:]
    decided = datetime.fromisoformat(verdict_row["decided_at"])
    rows: list[dict[str, Any]] = []
    for offset, status in enumerate(steps, start=-len(steps)):
        rows.append(
            {
                **verdict_row,
                "status": status,
                "decided_at": (decided + timedelta(seconds=offset)).isoformat(),
            }
        )
    return [*rows, verdict_row]


def format_verdict_line(experiment_id: str, spec: str, overall: str | None) -> str:
    """Return the one-line ntfy summary, e.g. ``exp <id> (<spec>): KEEP``."""
    label = verdict_status(overall).upper() if overall else "NO VERDICT"
    return f"exp {experiment_id} ({Path(spec).stem}): {label}"


def read_verdict(data_dir: Path, experiment_id: str) -> ExperimentVerdict | None:
    """Load ``results/verdict.json`` when stage 2 wrote one."""
    path = experiment_dir(data_dir, experiment_id) / "results" / "verdict.json"
    if not path.is_file():
        return None
    return ExperimentVerdict.model_validate_json(path.read_text(encoding="utf-8"))


def publish_experiment(
    data_dir: Path,
    experiment_id: str,
    *,
    spec: str,
    minutes: float,
    lab: Remote,
    ntfy_url: str | None = None,
    now: datetime | None = None,
    post: Callable[[Request], object] | None = None,
    register_path: Path | None = None,
    report_expire: timedelta | None = DEFAULT_EXPIRE,
    secrets: tuple[str, ...] = (),
) -> str:
    """Push an experiment to ``fplt-lab`` and record budget, register and ntfy.

    Args:
        data_dir: Local data root holding ``experiments/exp=<id>/``.
        experiment_id: Finished experiment.
        spec: Spec the runner executed (register lookup and summary).
        minutes: Wall-clock minutes the run consumed (budget ledger).
        lab: The ``fplt-lab`` remote, the only remote this function writes to.
        ntfy_url: ntfy topic; ``None`` sends nothing.
        now: Clock override (UTC).
        post: ntfy HTTP sender override (tests).
        register_path: Idea register override (tests).
        report_expire: Lifetime of the pre-signed report link (at most 7 days);
            ``None`` sends only the one-line ntfy message.
        secrets: Strings to redact from the rendered summary.

    Returns:
        The summary line that was (or would be) sent.

    Raises:
        ValueError: ``lab`` is not a lab-kind remote (never write ``fplt-data``).
    """
    if lab.kind != "lab":
        raise ValueError(f"experiment results push to the lab bucket; got {lab.kind!r}")
    stamp = now or datetime.now(UTC)
    manifest = load_experiment_manifest(data_dir, experiment_id)
    push(
        lab, experiment_dir(data_dir, experiment_id), f"experiments/exp={experiment_id}"
    )
    for arm in manifest.arms:
        run = data_dir / "runs" / f"run={arm.run_id}"
        if arm.run_id and (run / "_SUCCESS").is_file():
            push(lab, run, f"runs/run={arm.run_id}")
    verdict = read_verdict(data_dir, experiment_id)
    overall = verdict.overall if verdict else None
    status_dir = data_dir / STATUS_PREFIX
    if lsf(lab, STATUS_PREFIX):
        pull(lab, STATUS_PREFIX, status_dir)
    status_dir.mkdir(parents=True, exist_ok=True)
    budget_path = data_dir / BUDGET_KEY
    ledger = record_run(
        load_budget(budget_path),
        BudgetRun(
            experiment_id=experiment_id, spec=spec, minutes=minutes, finished_at=stamp
        ),
    )
    budget_path.write_text(ledger.model_dump_json(indent=2) + "\n", encoding="utf-8")
    push_replace(lab, budget_path, BUDGET_KEY)
    row = register_update_row(
        spec, experiment_id, overall, stamp, register_path=register_path
    )
    if row is not None:
        updates = data_dir / REGISTER_UPDATES_KEY
        rows = lifecycle_rows(
            row,
            current_idea_status(row["idea_id"], updates, register_path=register_path),
        )
        with updates.open("a", encoding="utf-8") as fh:
            for item in rows:
                fh.write(json.dumps(item, sort_keys=True) + "\n")
        push_replace(lab, updates, REGISTER_UPDATES_KEY)
    line = format_verdict_line(experiment_id, spec, overall)
    # Rich summary first (text body + pre-signed report link); any failure there
    # falls back to the one-liner so a rendering bug never fails the publish.
    if report_expire is None or not send_summary(
        lab,
        data_dir,
        experiment_id,
        ntfy_url=ntfy_url,
        title=line,
        spec=spec,
        minutes=minutes,
        expire=report_expire,
        secrets=secrets,
        post=post,
    ):
        notify(
            ntfy_url,
            "fplt experiment",
            line,
            post,
            runbook_anchor=OPS_03_WORKFLOW_FAILURE,
        )
    return line
