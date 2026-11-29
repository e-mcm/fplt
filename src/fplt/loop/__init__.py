"""Weekly experiment loop: brief → proposals → runner (`experiment-loop.md`)."""

from fplt.loop.brief import build_brief, format_brief_md, run_loop_brief, write_brief
from fplt.loop.config import LoopConfig, default_loop_path, load_loop_config
from fplt.loop.proposals import (
    PROPOSAL_LABEL,
    OpenProposalResult,
    ProposalIssuePayload,
    build_proposal_issue_body,
    ensure_proposal_issue,
    open_local_proposal_issues,
    proposal_issue_title,
)

__all__ = [
    "PROPOSAL_LABEL",
    "LoopConfig",
    "OpenProposalResult",
    "ProposalIssuePayload",
    "build_brief",
    "build_proposal_issue_body",
    "default_loop_path",
    "ensure_proposal_issue",
    "format_brief_md",
    "load_loop_config",
    "open_local_proposal_issues",
    "proposal_issue_title",
    "run_loop_brief",
    "write_brief",
]
