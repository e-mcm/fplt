"""Localhost experiment dispatch via the owner's ``gh`` CLI (#451).

Builds argv for ``gh workflow run experiment.yml`` and ``gh run list``.
Subprocess calls go through ``fplt.utils.process.run_command`` (resolved
path; AGENTS.md ruff S rules). Never runs from a public UI — callers must
keep Streamlit bound to localhost.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

from fplt.utils.process import run_command

logger = logging.getLogger(__name__)

EXPERIMENT_WORKFLOW = "experiment.yml"
DEFAULT_REF = "main"


@dataclass(frozen=True)
class DispatchResult:
    """Outcome of a ``gh workflow run`` attempt."""

    ok: bool
    argv: tuple[str, ...]
    stdout: str
    stderr: str
    returncode: int


def build_run_command(
    spec: str,
    *,
    ref: str = DEFAULT_REF,
    workflow: str = EXPERIMENT_WORKFLOW,
    repo: str | None = None,
) -> list[str]:
    """Build ``gh workflow run`` argv for one experiment spec.

    Args:
        spec: Repo-relative path to the experiment YAML (``-f spec=``).
        ref: Git ref to check out (``-f ref=``); default ``main``.
        workflow: Workflow file name under ``.github/workflows/``.
        repo: Optional ``owner/name`` for ``--repo``.

    Returns:
        Argv starting with ``gh`` (basename; resolved at run time).

    Raises:
        ValueError: ``spec`` or ``ref`` is blank.
    """
    cleaned = spec.strip()
    if not cleaned:
        raise ValueError("spec must be non-blank")
    ref_clean = ref.strip()
    if not ref_clean:
        raise ValueError("ref must be non-blank")
    argv = [
        "gh",
        "workflow",
        "run",
        workflow,
        "-f",
        f"spec={cleaned}",
        "-f",
        f"ref={ref_clean}",
    ]
    if repo is not None and repo.strip():
        argv.extend(["--repo", repo.strip()])
    return argv


build_workflow_run_argv = build_run_command


def build_run_list_argv(
    *,
    workflow: str = EXPERIMENT_WORKFLOW,
    limit: int = 20,
    repo: str | None = None,
) -> list[str]:
    """Build ``gh run list`` argv for the experiment workflow queue.

    Args:
        workflow: Workflow file name.
        limit: Max runs to return.
        repo: Optional ``owner/name`` for ``--repo``.

    Returns:
        Argv starting with ``gh``.
    """
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    argv = [
        "gh",
        "run",
        "list",
        "--workflow",
        workflow,
        "--limit",
        str(limit),
        "--json",
        "databaseId,status,conclusion,displayTitle,createdAt,headBranch,url,event",
    ]
    if repo is not None and repo.strip():
        argv.extend(["--repo", repo.strip()])
    return argv


def dispatch_experiment(
    spec: str,
    *,
    ref: str = DEFAULT_REF,
    workflow: str = EXPERIMENT_WORKFLOW,
    repo: str | None = None,
) -> DispatchResult:
    """Run ``gh workflow run`` for ``spec`` (owner's logged-in ``gh``).

    Args:
        spec: Repo-relative experiment YAML path.
        ref: Checkout ref for the workflow.
        workflow: Workflow file name.
        repo: Optional ``owner/name``.

    Returns:
        ``DispatchResult`` with argv and process output.
    """
    argv = build_run_command(spec, ref=ref, workflow=workflow, repo=repo)
    try:
        completed = run_command(argv, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        logger.warning("gh missing for experiment dispatch: %s", exc)
        return DispatchResult(
            ok=False,
            argv=tuple(argv),
            stdout="",
            stderr=str(exc),
            returncode=127,
        )
    return DispatchResult(
        ok=completed.returncode == 0,
        argv=tuple(argv),
        stdout=(completed.stdout or "").strip(),
        stderr=(completed.stderr or "").strip(),
        returncode=int(completed.returncode),
    )


def list_experiment_workflow_runs(
    *,
    workflow: str = EXPERIMENT_WORKFLOW,
    limit: int = 20,
    repo: str | None = None,
) -> list[dict[str, Any]]:
    """Return parsed ``gh run list`` rows for the experiment workflow.

    Args:
        workflow: Workflow file name.
        limit: Max rows.
        repo: Optional ``owner/name``.

    Returns:
        List of run dicts (empty when ``gh`` fails or returns none).
    """
    argv = build_run_list_argv(workflow=workflow, limit=limit, repo=repo)
    try:
        completed = run_command(argv, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        logger.warning("gh missing for run list: %s", exc)
        return []
    if completed.returncode != 0:
        logger.warning(
            "gh run list failed (%s): %s",
            completed.returncode,
            (completed.stderr or "").strip(),
        )
        return []
    try:
        raw: object = json.loads(completed.stdout or "[]")
    except json.JSONDecodeError as exc:
        logger.warning("gh run list JSON invalid: %s", exc)
        return []
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item_raw in cast(list[object], raw):
        if isinstance(item_raw, dict):
            out.append(cast(dict[str, Any], item_raw))
    return out


list_workflow_runs = list_experiment_workflow_runs


def queue_rows(runs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalise ``gh run list`` dicts into queue-panel rows."""
    rows: list[dict[str, Any]] = []
    for item in runs:
        rows.append(
            {
                "id": item.get("databaseId"),
                "status": item.get("status"),
                "conclusion": item.get("conclusion"),
                "title": item.get("displayTitle"),
                "created_at": item.get("createdAt"),
                "branch": item.get("headBranch"),
                "url": item.get("url"),
                "event": item.get("event"),
            }
        )
    return rows


__all__ = [
    "DEFAULT_REF",
    "EXPERIMENT_WORKFLOW",
    "DispatchResult",
    "build_run_command",
    "build_run_list_argv",
    "build_workflow_run_argv",
    "dispatch_experiment",
    "list_experiment_workflow_runs",
    "list_workflow_runs",
    "queue_rows",
]
