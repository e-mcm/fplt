"""Scheduled experiment-proposer agent: gate, target and prompt (B4).

``.github/workflows/experiment-proposer.yml`` runs a coding agent on the latest
GW brief to write config-only proposal specs, following
``docs/agents/experiment-proposer.md``. The agent needs an LLM API key that
the repo may not hold, so the first decision is whether to run at all: with
no key the workflow logs one clear line and exits green (runbook: "Experiment
proposer agent" in ``docs/ops-runbook.md``). The workflow, not the agent,
validates the specs and opens the PR.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from fplt.loop.proposals import iter_local_brief_payloads

PROPOSER_KEY_ENV = "ANTHROPIC_API_KEY"
PROPOSALS_RELDIR = "configs/experiments/proposals"
# Under the data dir: proposal files of open proposal PRs, fetched by the
# workflow so ``fplt exp validate --open-proposals`` can reject repeats.
OPEN_PROPOSALS_DIRNAME = "open-proposals"


@dataclass(frozen=True)
class ProposerTarget:
    """The GW brief the proposer writes proposals for."""

    season: str
    gw: int
    run_id: str

    @property
    def branch(self) -> str:
        """Head branch of the proposals PR (one per GW, so reruns collide)."""
        return f"bot/proposals-{self.season}-gw{self.gw}"

    @property
    def spec_prefix(self) -> str:
        """File-name prefix of this GW's proposals (``<season>-gw<N>-``)."""
        return f"{self.season}-gw{self.gw}-"


def proposer_key_missing(env: Mapping[str, str]) -> str | None:
    """Return the skip reason when the agent's API key is absent, else ``None``."""
    if env.get(PROPOSER_KEY_ENV, "").strip():
        return None
    return (
        f"{PROPOSER_KEY_ENV} is not set; no proposer agent ran "
        "(docs/ops-runbook.md: Experiment proposer agent)"
    )


def latest_proposer_target(
    data_dir: Path,
    *,
    season: str | None = None,
    gw: int | None = None,
) -> ProposerTarget | None:
    """Pick the GW to propose for from the local briefs (latest by default).

    Args:
        data_dir: Data root holding ``runs/run=*/brief.{json,md}``.
        season: Restrict to this season.
        gw: Restrict to this GW (requires ``season``).

    Returns:
        The latest matching brief, or ``None`` when there is none.

    Raises:
        ValueError: ``gw`` without ``season``.
        FileNotFoundError: The requested season/GW has no brief.
    """
    payloads = iter_local_brief_payloads(data_dir, season=season, gw=gw)
    if not payloads:
        return None
    last = payloads[-1]
    return ProposerTarget(season=last.season, gw=last.gw, run_id=str(last.run_id))


def existing_proposals(target: ProposerTarget, proposals_dir: Path) -> list[str]:
    """Return this GW's proposal files already on the branch (sorted names)."""
    return sorted(p.name for p in proposals_dir.glob(f"{target.spec_prefix}*.yaml"))


def build_proposer_prompt(
    target: ProposerTarget, *, max_proposals: int, data_dir: Path
) -> str:
    """Return the agent prompt for ``target``.

    The prompt points at the checked-in instructions instead of copying them,
    and narrows the agent to writing files: no git, no PR, no R2, because the
    workflow validates the result and opens the PR itself. Paths are
    absolute because the agent cannot expand environment variables.
    """
    run_dir = data_dir / "runs" / f"run={target.run_id}"
    open_dir = data_dir / OPEN_PROPOSALS_DIRNAME
    return (
        f"Write experiment proposals for {target.season} GW{target.gw}.\n\n"
        "Follow docs/agents/experiment-proposer.md exactly. Read the context "
        f"pack first: {run_dir}/context.md (and context.json), then "
        f"{run_dir}/brief.md.\n\n"
        "Rules for this run:\n"
        f"- At most {max_proposals} proposals, named "
        f"{PROPOSALS_RELDIR}/{target.spec_prefix}<slug>.yaml.\n"
        "- Only create or edit files under configs/experiments/. Never edit "
        "configs/ops/, configs/models/, source code or tests.\n"
        "- Run `uv run fplt loop ideas sync`, `uv run fplt loop ideas check "
        "<spec>` and `uv run fplt exp validate <spec> --open-proposals "
        f"{open_dir}` as the instructions say; fix a spec that fails or drop "
        "it (`duplicate_content` means the idea is already on the register or "
        "in an open proposal PR: drop it).\n"
        "- Do not run git, open a PR or call any network service; the workflow "
        "validates your files and opens the PR.\n"
        "- Finish with one line per proposal: `<file>: <hypothesis>`.\n"
    )


__all__ = [
    "OPEN_PROPOSALS_DIRNAME",
    "PROPOSALS_RELDIR",
    "PROPOSER_KEY_ENV",
    "ProposerTarget",
    "build_proposer_prompt",
    "existing_proposals",
    "latest_proposer_target",
    "proposer_key_missing",
]
