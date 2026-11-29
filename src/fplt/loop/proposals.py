"""Open GW experiment-proposal GitHub issues from weekly briefs (#442).

After ``post_gw`` writes ``brief.md`` / ``brief.json``, the workflow calls
``ensure_proposal_issue`` (idempotent: done = an issue with that title exists).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from fplt.schemas.loop_brief import LoopBrief

logger = logging.getLogger(__name__)

PROPOSAL_LABEL = "experiment-proposal"
_DEFAULT_BUCKET = "fplt-data"


@dataclass(frozen=True)
class ProposalIssuePayload:
    """Title, body and labels for one GW proposal issue."""

    season: str
    gw: int
    title: str
    body: str
    labels: tuple[str, ...]
    run_id: str | None
    brief_json_uri: str


@dataclass(frozen=True)
class OpenProposalResult:
    """Outcome of an idempotent ``ensure_proposal_issue`` call."""

    title: str
    created: bool
    issue_number: int | None
    reason: str


class IssueClient(Protocol):
    """Minimal GitHub issues API used by ``ensure_proposal_issue``."""

    def find_issue_number(self, title: str) -> int | None:
        """Return the number of an existing issue with exact ``title``, if any."""
        ...

    def create_issue(self, *, title: str, body: str, labels: Sequence[str]) -> int:
        """Create an issue and return its number."""
        ...


def proposal_issue_title(season: str, gw: int) -> str:
    """Return the canonical proposal-issue title for ``season`` / ``gw``."""
    return f"{season} GW{gw} experiment proposals"


def brief_json_r2_uri(run_id: str, *, bucket: str = _DEFAULT_BUCKET) -> str:
    """Return the R2 object URI for ``brief.json`` under a post_gw run."""
    return f"r2://{bucket}/runs/run={run_id}/brief.json"


def build_proposal_issue_body(brief_md: str, *, brief_json_uri: str) -> str:
    """Build the issue body: ``brief.md`` plus a ``brief.json`` R2 link."""
    md = brief_md.rstrip("\n")
    return f"{md}\n\n---\n\n`brief.json`: `{brief_json_uri}`\n"


def proposal_payload_from_files(
    *,
    brief_json: Path,
    brief_md: Path,
    bucket: str = _DEFAULT_BUCKET,
) -> ProposalIssuePayload:
    """Load ``brief.json`` / ``brief.md`` into a create-issue payload.

    Raises:
        FileNotFoundError: Either artifact is missing.
        ValueError: JSON is not a valid ``LoopBrief``, or ``run_id`` is missing.
    """
    if not brief_json.is_file():
        raise FileNotFoundError(f"missing brief.json: {brief_json}")
    if not brief_md.is_file():
        raise FileNotFoundError(f"missing brief.md: {brief_md}")
    brief = LoopBrief.model_validate(json.loads(brief_json.read_text(encoding="utf-8")))
    run_id = brief.run_id
    if run_id is None:
        parent = brief_json.parent.name
        run_id = parent.removeprefix("run=") if parent.startswith("run=") else None
    if run_id is None:
        raise ValueError(f"brief.json at {brief_json} has no run_id")
    uri = brief_json_r2_uri(run_id, bucket=bucket)
    return ProposalIssuePayload(
        season=brief.season,
        gw=brief.gw,
        title=proposal_issue_title(brief.season, brief.gw),
        body=build_proposal_issue_body(
            brief_md.read_text(encoding="utf-8"),
            brief_json_uri=uri,
        ),
        labels=(PROPOSAL_LABEL,),
        run_id=run_id,
        brief_json_uri=uri,
    )


def iter_local_brief_payloads(
    data_dir: Path,
    *,
    bucket: str = _DEFAULT_BUCKET,
    season: str | None = None,
    gw: int | None = None,
) -> list[ProposalIssuePayload]:
    """Scan ``data_dir/runs/run=*/`` for briefs; one payload per season/GW.

    Raises:
        ValueError: ``gw`` set without ``season``.
        FileNotFoundError: Filtered season/gw has no brief on disk.
    """
    if gw is not None and season is None:
        raise ValueError("gw requires season")
    root = data_dir / "runs"
    payloads: list[ProposalIssuePayload] = []
    if root.is_dir():
        for run_path in sorted(root.glob("run=*")):
            json_path = run_path / "brief.json"
            md_path = run_path / "brief.md"
            if not json_path.is_file() or not md_path.is_file():
                continue
            payload = proposal_payload_from_files(
                brief_json=json_path,
                brief_md=md_path,
                bucket=bucket,
            )
            if season is not None and payload.season != season:
                continue
            if gw is not None and payload.gw != gw:
                continue
            payloads.append(payload)
    if season is not None and gw is not None and not payloads:
        raise FileNotFoundError(
            f"no brief.json/brief.md for {season} GW{gw} under {data_dir}"
        )
    payloads.sort(key=lambda p: (p.season, p.gw, p.run_id or ""))
    by_gw: dict[tuple[str, int], ProposalIssuePayload] = {}
    for payload in payloads:
        by_gw[(payload.season, payload.gw)] = payload
    return [by_gw[key] for key in sorted(by_gw)]


def ensure_proposal_issue(
    client: IssueClient,
    payload: ProposalIssuePayload,
) -> OpenProposalResult:
    """Create the proposal issue when no issue with that title exists."""
    existing = client.find_issue_number(payload.title)
    if existing is not None:
        logger.info("proposal issue already exists: %s (#%s)", payload.title, existing)
        return OpenProposalResult(
            title=payload.title,
            created=False,
            issue_number=existing,
            reason="already_exists",
        )
    number = client.create_issue(
        title=payload.title,
        body=payload.body,
        labels=payload.labels,
    )
    logger.info("created proposal issue #%s: %s", number, payload.title)
    return OpenProposalResult(
        title=payload.title,
        created=True,
        issue_number=number,
        reason="created",
    )


def open_local_proposal_issues(
    data_dir: Path,
    client: IssueClient,
    *,
    bucket: str = _DEFAULT_BUCKET,
    season: str | None = None,
    gw: int | None = None,
    dry_run: bool = False,
) -> list[OpenProposalResult]:
    """Open proposal issues for every matching local brief (idempotent)."""
    payloads = iter_local_brief_payloads(data_dir, bucket=bucket, season=season, gw=gw)
    if dry_run:
        return [
            OpenProposalResult(
                title=p.title,
                created=False,
                issue_number=None,
                reason="dry_run",
            )
            for p in payloads
        ]
    return [ensure_proposal_issue(client, p) for p in payloads]


__all__ = [
    "PROPOSAL_LABEL",
    "IssueClient",
    "OpenProposalResult",
    "ProposalIssuePayload",
    "brief_json_r2_uri",
    "build_proposal_issue_body",
    "ensure_proposal_issue",
    "iter_local_brief_payloads",
    "open_local_proposal_issues",
    "proposal_issue_title",
    "proposal_payload_from_files",
]
