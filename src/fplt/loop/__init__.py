"""Weekly experiment loop: brief → proposals → runner (`experiment-loop.md`)."""

from fplt.loop.brief import build_brief, format_brief_md, run_loop_brief, write_brief
from fplt.loop.config import LoopConfig, default_loop_path, load_loop_config
from fplt.loop.ideas import (
    DuplicateIdeaError,
    IllegalStatusTransitionError,
    check_proposal,
    check_proposal_path,
    default_register_path,
    list_ideas,
    load_idea_register,
    load_proposal_spec,
    resolve_proposal_hashes,
    transition_status,
)
from fplt.loop.proposals import (
    PROPOSAL_LABEL,
    OpenProposalResult,
    ProposalIssuePayload,
    build_proposal_issue_body,
    ensure_proposal_issue,
    open_local_proposal_issues,
    proposal_issue_title,
)
from fplt.loop.validate import (
    ProposalValidationError,
    ValidationIssue,
    ValidationResult,
    validate_proposal,
    validate_proposal_path,
)

__all__ = [
    "PROPOSAL_LABEL",
    "DuplicateIdeaError",
    "IllegalStatusTransitionError",
    "LoopConfig",
    "OpenProposalResult",
    "ProposalIssuePayload",
    "ProposalValidationError",
    "ValidationIssue",
    "ValidationResult",
    "build_brief",
    "build_proposal_issue_body",
    "check_proposal",
    "check_proposal_path",
    "default_loop_path",
    "default_register_path",
    "ensure_proposal_issue",
    "format_brief_md",
    "list_ideas",
    "load_idea_register",
    "load_loop_config",
    "load_proposal_spec",
    "open_local_proposal_issues",
    "proposal_issue_title",
    "resolve_proposal_hashes",
    "run_loop_brief",
    "transition_status",
    "validate_proposal",
    "validate_proposal_path",
    "write_brief",
]
