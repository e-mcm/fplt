"""Owner ``/run-experiment`` comment kick-off (loop #448, experiment-loop §4.1).

``experiment-command.yml`` stays thin: it passes the comment body and actor
through env (never interpolates them into ``run:`` lines), asks this module
(via ``fplt loop run-command``) whether the actor may dispatch and which
proposal specs on ``main`` match ``<slug|all>``, then runs
``gh workflow run experiment.yml`` and replies with the run link(s).

Non-owners without admin permission are ignored: we log and print
``allowed=false`` with no reply details.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from fplt.loop.validate import default_proposals_dir, iter_proposal_specs

logger = logging.getLogger(__name__)

COMMAND = "/run-experiment"
DEFAULT_REF = "main"
EXPERIMENT_WORKFLOW = "experiment.yml"

# One line that is exactly the command plus a single target token.
_CMD_LINE_RE = re.compile(
    rf"^\s*{re.escape(COMMAND)}(?:\s+(?P<target>\S+))?\s*$",
    re.MULTILINE,
)
_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")

PermissionFetcher = Callable[[str, str], str | None]


@dataclass(frozen=True)
class RunCommandPlan:
    """Parsed ``/run-experiment`` request ready for the workflow to dispatch."""

    target: str
    specs: tuple[Path, ...]
    allowed: bool
    reason: str


class RunCommandError(ValueError):
    """The comment is a run-experiment command but cannot be planned."""


def parse_run_experiment_command(body: str) -> str | None:
    """Parse ``/run-experiment <slug|all>`` from a comment body.

    Looks for a whole line that is only the command (optional surrounding
    whitespace). Returns the target token (``all`` or a slug/path), or
    ``None`` when the body is not a run-experiment command.

    Args:
        body: Raw ``issue_comment`` body.

    Returns:
        Target string, or ``None`` when no command line is present.

    Raises:
        RunCommandError: The command line is present but the target is
            missing, blank, or has extra tokens.
    """
    match = _CMD_LINE_RE.search(body)
    if match is None:
        return None
    target = match.group("target")
    if target is None or not target.strip():
        raise RunCommandError(
            f"{COMMAND} requires a target (<slug|all>); got no argument"
        )
    cleaned = target.strip()
    if cleaned != target or any(ch.isspace() for ch in cleaned):
        raise RunCommandError(f"invalid {COMMAND} target: {target!r}")
    if not _SLUG_RE.fullmatch(cleaned):
        raise RunCommandError(
            f"invalid {COMMAND} target {cleaned!r}: use a slug, path, or 'all'"
        )
    return cleaned


def may_run_experiment(
    *,
    author_association: str,
    permission: str | None = None,
) -> bool:
    """Return whether the comment author may dispatch ``experiment.yml``.

    Accepts GitHub ``author_association == OWNER``, or an explicit collaborator
    ``permission`` of ``admin`` (from the collaborators permission API).
    Everyone else is denied.

    Args:
        author_association: ``github.event.comment.author_association``.
        permission: Optional repo permission for the actor (``admin``,
            ``write``, ``read``, …). Ignored when ``None``.

    Returns:
        True when the actor may dispatch.
    """
    if author_association.strip().upper() == "OWNER":
        return True
    if permission is not None and permission.strip().lower() == "admin":
        return True
    return False


def fetch_collaborator_permission(
    repo: str,
    actor: str,
    *,
    runner: Callable[..., object] | None = None,
) -> str | None:
    """Fetch ``permission`` for ``actor`` on ``repo`` via ``gh api``.

    Args:
        repo: ``owner/name``.
        actor: GitHub login.
        runner: Optional ``run_command`` override (tests).

    Returns:
        Permission string (e.g. ``admin``), or ``None`` when the lookup fails
        (missing collaborator, network, or ``gh`` missing).
    """
    from fplt.utils.process import run_command

    call = runner if runner is not None else run_command
    argv = [
        "gh",
        "api",
        f"repos/{repo}/collaborators/{actor}/permission",
        "--jq",
        ".permission",
    ]
    try:
        completed = call(argv, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        logger.warning("gh missing for permission check: %s", exc)
        return None
    returncode = int(getattr(completed, "returncode", 1))
    stdout = str(getattr(completed, "stdout", "") or "").strip()
    stderr = str(getattr(completed, "stderr", "") or "").strip()
    if returncode != 0 or not stdout:
        logger.info(
            "permission lookup failed for %s on %s (code=%s): %s",
            actor,
            repo,
            returncode,
            stderr or stdout or "(empty)",
        )
        return None
    return stdout


def resolve_run_targets(
    target: str,
    *,
    proposals_dir: Path | None = None,
    repo_root: Path | None = None,
) -> list[Path]:
    """Resolve ``all`` or a slug/path to proposal YAML paths on disk.

    Matching (after ``all``):

    * exact relative path under the repo root;
    * exact file stem (``2026-27-gw13-dc-halflife-long``);
    * trailing slug after ``-<slug>`` on a proposal filename.

    Args:
        target: ``all`` or a slug / relative path.
        proposals_dir: Override for ``configs/experiments/proposals/``.
        repo_root: Repo root for relative-path matches (default: parents of
            the proposals dir).

    Returns:
        Sorted unique repo-relative paths (as ``Path`` with posix parts).

    Raises:
        RunCommandError: No proposal matches ``target``.
    """
    root = default_proposals_dir() if proposals_dir is None else proposals_dir
    proposals = iter_proposal_specs(root)
    if target == "all":
        return [
            _repo_relative(path, repo_root=repo_root, proposals_dir=root)
            for path in proposals
        ]

    # Exact path (absolute or repo-relative).
    candidates: list[Path] = []
    raw = Path(target)
    if raw.is_file():
        candidates.append(raw.resolve())
    elif repo_root is not None:
        joined = (repo_root / raw).resolve()
        if joined.is_file():
            candidates.append(joined)
    else:
        # Infer repo root from the default proposals dir layout.
        inferred = root.parent.parent.parent  # configs/experiments/proposals → repo
        joined = (inferred / raw).resolve()
        if joined.is_file():
            candidates.append(joined)

    for path in proposals:
        stem = path.stem
        if stem == target or stem.endswith(f"-{target}"):
            candidates.append(path.resolve())

    unique = sorted({p.resolve() for p in candidates}, key=lambda p: p.as_posix())
    if not unique:
        raise RunCommandError(f"no proposal on main matches {target!r}")
    return [
        _repo_relative(path, repo_root=repo_root, proposals_dir=root) for path in unique
    ]


def plan_run_command(
    body: str,
    *,
    author_association: str,
    actor: str,
    repo: str,
    proposals_dir: Path | None = None,
    repo_root: Path | None = None,
    permission: str | None = None,
    permission_fetcher: PermissionFetcher | None = None,
) -> RunCommandPlan | None:
    """Parse, authorize, and resolve a ``/run-experiment`` comment.

    Args:
        body: Comment body.
        author_association: GitHub association for the comment author.
        actor: Comment author login (for admin lookup / logs).
        repo: ``owner/name``.
        proposals_dir: Override proposals directory.
        repo_root: Override repo root for relative paths.
        permission: Pre-fetched permission (tests); skips the fetcher.
        permission_fetcher: Optional ``(repo, actor) -> permission`` override.

    Returns:
        A plan, or ``None`` when the body is not a run-experiment command.

    Raises:
        RunCommandError: Command present but target/resolution is invalid
            (only raised when the actor is allowed; unauthorized actors get
            ``allowed=False`` even for malformed commands after a successful
            parse attempt — see notes below).
    """
    try:
        target = parse_run_experiment_command(body)
    except RunCommandError:
        # Malformed command: still gate on permission so we do not leak
        # parse details to strangers; authorized callers re-raise below.
        if not _is_allowed(
            author_association=author_association,
            actor=actor,
            repo=repo,
            permission=permission,
            permission_fetcher=permission_fetcher,
        ):
            logger.info(
                "ignoring malformed %s from %s (association=%s)",
                COMMAND,
                actor,
                author_association,
            )
            return RunCommandPlan(
                target="",
                specs=(),
                allowed=False,
                reason="not owner or admin",
            )
        raise

    if target is None:
        return None

    allowed = _is_allowed(
        author_association=author_association,
        actor=actor,
        repo=repo,
        permission=permission,
        permission_fetcher=permission_fetcher,
    )
    if not allowed:
        logger.info(
            "ignoring %s from %s (association=%s); not owner or admin",
            COMMAND,
            actor,
            author_association,
        )
        return RunCommandPlan(
            target=target,
            specs=(),
            allowed=False,
            reason="not owner or admin",
        )

    specs = resolve_run_targets(
        target, proposals_dir=proposals_dir, repo_root=repo_root
    )
    return RunCommandPlan(
        target=target,
        specs=tuple(specs),
        allowed=True,
        reason="owner or admin",
    )


def format_plan_lines(plan: RunCommandPlan) -> list[str]:
    """Render plan lines the workflow reads (``allowed=``, ``dispatch=``)."""
    lines = [f"allowed={'true' if plan.allowed else 'false'}"]
    if not plan.allowed:
        lines.append(f"reason={plan.reason}")
        return lines
    lines.append(f"target={plan.target}")
    for spec in plan.specs:
        lines.append(f"dispatch={spec.as_posix()}")
    return lines


def format_dispatch_reply(
    *,
    specs: Sequence[Path],
    run_urls: Sequence[str],
    ref: str = DEFAULT_REF,
) -> str:
    """Build the issue/PR reply naming each dispatched spec and run URL.

    Args:
        specs: Specs that were dispatched.
        run_urls: Matching workflow run URLs (may be shorter if lookup lagged).
        ref: Checkout ref passed to ``experiment.yml``.

    Returns:
        Markdown body for ``gh api …/issues/…/comments``.
    """
    if not specs:
        return f"No specs to dispatch on `{ref}`."
    lines = [f"Dispatched `{EXPERIMENT_WORKFLOW}` on `{ref}`:"]
    for i, spec in enumerate(specs):
        url = run_urls[i] if i < len(run_urls) else ""
        if url:
            lines.append(f"- `{spec.as_posix()}` → {url}")
        else:
            lines.append(f"- `{spec.as_posix()}` (run URL pending in Actions)")
    return "\n".join(lines)


def _is_allowed(
    *,
    author_association: str,
    actor: str,
    repo: str,
    permission: str | None,
    permission_fetcher: PermissionFetcher | None,
) -> bool:
    if may_run_experiment(author_association=author_association, permission=permission):
        return True
    if permission is not None:
        return False
    if permission_fetcher is not None:
        looked_up = permission_fetcher(repo, actor)
    else:
        looked_up = fetch_collaborator_permission(repo, actor)
    return may_run_experiment(
        author_association=author_association, permission=looked_up
    )


def _repo_relative(
    path: Path,
    *,
    repo_root: Path | None,
    proposals_dir: Path,
) -> Path:
    resolved = path.resolve()
    if repo_root is not None:
        root = repo_root.resolve()
    else:
        root = proposals_dir.resolve().parents[2]
    try:
        return resolved.relative_to(root)
    except ValueError:
        return Path(resolved.as_posix())


__all__ = [
    "COMMAND",
    "DEFAULT_REF",
    "EXPERIMENT_WORKFLOW",
    "RunCommandError",
    "RunCommandPlan",
    "fetch_collaborator_permission",
    "format_dispatch_reply",
    "format_plan_lines",
    "may_run_experiment",
    "parse_run_experiment_command",
    "plan_run_command",
    "resolve_run_targets",
]
