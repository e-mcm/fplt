"""Fold ``register_updates.jsonl`` into the idea register (#506).

``fplt exp publish`` appends status changes to
``status/experiments/register_updates.jsonl`` on ``fplt-lab``; this applies the
valid ones to the git-tracked ``configs/experiments/register.yaml``
(experiment-loop §5). Replaying a line is a no-op; invalid transitions and
unknown ``idea_id`` values are reported, never applied.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from fplt.backtest.experiment_register import (
    idea_register_view,
    load_experiment_register,
    with_idea_rows,
    write_experiment_register,
)
from fplt.loop.ideas import (
    IllegalStatusTransitionError,
    transition_status,
)
from fplt.schemas.loop_ideas import (
    STATUS_TRANSITIONS,
    IdeaEntry,
    IdeaRegister,
    RegisterUpdate,
)


@dataclass
class SyncResult:
    """Outcome of one ``sync_register`` call.

    Attributes:
        applied: ``idea_id`` values whose status changed, in application order.
        skipped: ``idea_id`` values whose update was already applied (replay).
        rejected: Human-readable reports for invalid, unknown or malformed rows.
        seeded: ``idea_id`` values added at ``proposed`` from a row's
            ``entry`` seed (B4) before their status was applied.
    """

    applied: list[str] = field(default_factory=list[str])
    skipped: list[str] = field(default_factory=list[str])
    rejected: list[str] = field(default_factory=list[str])
    seeded: list[str] = field(default_factory=list[str])


def read_updates(path: Path) -> tuple[list[RegisterUpdate], list[str]]:
    """Parse ``register_updates.jsonl``, sorted by ``decided_at`` (stable).

    Args:
        path: Local mirror of the jsonl. A missing or empty file yields no rows.

    Returns:
        ``(updates, errors)``; ``errors`` describes each unparseable line.
    """
    if not path.is_file():
        return [], []
    updates: list[RegisterUpdate] = []
    errors: list[str] = []
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            updates.append(RegisterUpdate.model_validate(json.loads(line)))
        except (ValueError, ValidationError) as exc:
            errors.append(f"line {number}: malformed update ({exc})")
    updates.sort(key=lambda u: u.decided_at)
    return updates, errors


def _terminal(status: str) -> bool:
    return not STATUS_TRANSITIONS[status]


def _replays_decided_experiment(entry: IdeaEntry, update: RegisterUpdate) -> bool:
    """An earlier lifecycle row (or older run) of an idea already decided later.

    The jsonl is append-only and replayed in full on every sync, so a decided
    entry sees its own ``queued`` / ``running`` rows again, and a re-run entry
    sees the superseded run's rows. Both are history, not conflicts.
    """
    if not _terminal(entry.status) or entry.experiment_id is None:
        return False
    if update.experiment_id == entry.experiment_id:
        return True
    return entry.decided_at is not None and update.decided_at <= entry.decided_at


def _is_rerun(entry: IdeaEntry, update: RegisterUpdate) -> bool:
    """A newer runner verdict for an idea the runner already decided.

    Re-running an EvalSpec (for example after a framework fix voided the first
    verdict) publishes only the verdict row, because the effective status is
    already terminal. It supersedes the earlier machine verdict. An entry with
    no ``experiment_id`` was decided by hand, so a conflicting machine verdict
    is still rejected.
    """
    return (
        _terminal(entry.status)
        and _terminal(update.status)
        and entry.experiment_id is not None
        and update.experiment_id != entry.experiment_id
    )


def apply_updates(
    register: IdeaRegister, updates: list[RegisterUpdate]
) -> tuple[IdeaRegister, SyncResult]:
    """Apply ``updates`` (already ordered) to ``register`` without mutating it.

    Args:
        register: Current register.
        updates: Rows in ``decided_at`` order.

    Returns:
        The new register and a ``SyncResult``.
    """
    ideas = {entry.idea_id: entry for entry in register.ideas}
    order = [entry.idea_id for entry in register.ideas]
    result = SyncResult()
    for update in updates:
        entry = ideas.get(update.idea_id)
        if entry is None and update.entry is not None:
            # B4: a spec run without a register entry seeds one at proposed.
            entry = update.entry.model_copy(
                update={
                    "status": "proposed",
                    "experiment_id": None,
                    "decided_at": None,
                    "reason": None,
                }
            )
            ideas[update.idea_id] = entry
            order.append(update.idea_id)
            result.seeded.append(update.idea_id)
        if entry is None:
            result.rejected.append(f"unknown idea_id {update.idea_id!r}")
            continue
        if (
            entry.status == update.status
            and entry.experiment_id == update.experiment_id
        ) or _replays_decided_experiment(entry, update):
            result.skipped.append(update.idea_id)
            continue
        if _is_rerun(entry, update):
            moved = entry.model_copy(update={"status": update.status})
        else:
            try:
                moved = transition_status(entry, update.status)
            except IllegalStatusTransitionError as exc:
                result.rejected.append(str(exc))
                continue
        ideas[update.idea_id] = moved.model_copy(
            update={
                "experiment_id": update.experiment_id,
                "decided_at": update.decided_at,
                "reason": update.reason,
            }
        )
        result.applied.append(update.idea_id)
    ordered = [ideas[idea_id] for idea_id in order]
    return register.model_copy(update={"ideas": ordered}), result


def sync_register(
    updates_path: Path, register_path: Path, *, dry_run: bool = False
) -> SyncResult:
    """Apply the jsonl at ``updates_path`` to the register file.

    The file is rewritten only when an update applied or seeded an idea
    (leading ``#`` comment lines are preserved). Only idea rows change; written
    calls on the same register (B2c) are kept as they are.

    Args:
        updates_path: Local mirror of ``register_updates.jsonl``.
        register_path: ``configs/experiments/register.yaml`` (or an override).
        dry_run: Report without writing.

    Returns:
        ``SyncResult`` (malformed lines are included in ``rejected``).

    Raises:
        FileNotFoundError: The register file does not exist.
        ValueError: The register fails validation.
    """
    full = load_experiment_register(register_path)
    updates, errors = read_updates(updates_path)
    new, result = apply_updates(idea_register_view(full), updates)
    result.rejected.extend(errors)
    if (result.applied or result.seeded) and not dry_run:
        write_experiment_register(with_idea_rows(full, new), register_path)
    return result


__all__ = ["SyncResult", "apply_updates", "read_updates", "sync_register"]
