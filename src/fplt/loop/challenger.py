"""Approve-as-challenger PR builders and promotion-weeks check (#453 / §8).

Builds the ``configs/ops/production.yaml`` challenger-slot diff and PR body
that cite a ``keep`` experiment. Promotion to primary stays a separate owner
PR gated by :func:`check_promotion_weeks`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from fplt.loop.config import load_loop_config
from fplt.schemas.manifests import ExperimentArm, ExperimentManifest

CHALLENGER_LINE = "challenger_h3"
DEFAULT_CHALLENGER_HORIZON = 3
PRODUCTION_RELPATH = "configs/ops/production.yaml"

_CHALLENGER_LINE_RE = re.compile(
    r"^[ \t]*-[ \t]*\{line:[ \t]*challenger_h3\b[^}\n]*\}[ \t]*\n",
    re.MULTILINE,
)
_CHALLENGER_SLOT_ANCHOR = (
    "  # Challenger slot (#391): leave empty until an experiment is approved;\n"
    "  # at most 6 candidate (virtual) lines total (validator).\n"
)


@dataclass(frozen=True)
class ChallengerPrBundle:
    """Title, body, and head ``production.yaml`` for an approve-as-challenger PR."""

    experiment_id: str
    spec_label: str
    title: str
    body: str
    production_yaml: str
    branch_name: str
    line_name: str = CHALLENGER_LINE


@dataclass(frozen=True)
class PromotionWeeksResult:
    """Whether a challenger line may be promoted to primary."""

    ready: bool
    min_weeks: int
    weeks_chips: int
    weeks_ex_chips: int
    reasons: tuple[str, ...] = ()


def winning_treatment_arm(
    manifest: ExperimentManifest,
    *,
    preferred_arm: str | None = None,
) -> ExperimentArm:
    """Return the treatment arm to install as the challenger.

    Args:
        manifest: Submitted experiment manifest.
        preferred_arm: Optional arm name (e.g. stage-2 selected).

    Returns:
        Winning ``ExperimentArm``.

    Raises:
        ValueError: No treatment / preferred arm is present, or the preferred
            arm is a readout-only ``baseline`` (never a challenger).
    """
    by_name = {arm.arm: arm for arm in manifest.arms}
    if preferred_arm is not None:
        arm = by_name.get(preferred_arm)
        if arm is None:
            raise ValueError(f"preferred arm {preferred_arm!r} missing from manifest")
        if arm.readout_only:
            raise ValueError(
                f"arm {preferred_arm!r} is a baseline (readout only); "
                "it cannot be installed as challenger"
            )
        return arm
    treatments = [arm for arm in manifest.arms if arm.role == "treatment"]
    if not treatments:
        raise ValueError("experiment has no treatment arm to approve")
    return treatments[0]


def preferred_arm_from_screen(screen: pl.DataFrame) -> str | None:
    """Pick the stage-2 selected treatment arm name from a screen table.

    ``baseline`` readout rows are never picked, not even as the fallback.
    """
    if screen.is_empty() or "arm" not in screen.columns:
        return None
    treatments = screen.filter(pl.col("arm") != "control")
    if "stop_reason" in treatments.columns:
        treatments = treatments.filter(pl.col("stop_reason") != "baseline")
    if treatments.is_empty():
        return None
    if "stage2_selected" in treatments.columns:
        selected = treatments.filter(pl.col("stage2_selected"))
        if not selected.is_empty():
            return str(selected["arm"][0])
    return str(treatments["arm"][0])


def build_challenger_line_yaml(
    spec_label: str,
    *,
    horizon: int = DEFAULT_CHALLENGER_HORIZON,
    line: str = CHALLENGER_LINE,
) -> str:
    """Return one flow-style candidate line for ``production.yaml``."""
    cleaned = spec_label.strip()
    if not cleaned:
        raise ValueError("spec_label must be non-blank")
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    return (
        f"  - {{line: {line}, spec: {cleaned}, horizon: {horizon}, "
        f"role: candidate, squad_mode: virtual}}\n"
    )


def apply_challenger_to_production(
    production_yaml: str,
    *,
    spec_label: str,
    horizon: int = DEFAULT_CHALLENGER_HORIZON,
    line: str = CHALLENGER_LINE,
) -> str:
    """Insert or replace the challenger candidate line in ``production.yaml``.

    Args:
        production_yaml: Current file text.
        spec_label: Winning ModelSpec / pipeline label.
        horizon: Plan horizon for the challenger line.
        line: Line name (default ``challenger_h3``).

    Returns:
        Updated YAML text.
    """
    new_line = build_challenger_line_yaml(spec_label, horizon=horizon, line=line)
    if line == CHALLENGER_LINE and _CHALLENGER_LINE_RE.search(production_yaml):
        return _CHALLENGER_LINE_RE.sub(new_line, production_yaml, count=1)
    if _CHALLENGER_SLOT_ANCHOR in production_yaml:
        return production_yaml.replace(
            _CHALLENGER_SLOT_ANCHOR, _CHALLENGER_SLOT_ANCHOR + new_line, 1
        )
    # Fallback: append after the last candidate-looking flow line.
    candidate_re = re.compile(
        r"^[ \t]*-[ \t]*\{line:[^\n]*role:[ \t]*candidate[^\n]*\n",
        re.MULTILINE,
    )
    matches = list(candidate_re.finditer(production_yaml))
    if matches:
        last = matches[-1]
        return production_yaml[: last.end()] + new_line + production_yaml[last.end() :]
    raise ValueError(
        "could not locate challenger slot or candidate lines in production.yaml"
    )


def build_challenger_pr_title(experiment_id: str) -> str:
    """Title for the approve-as-challenger PR."""
    return f"Approve experiment {experiment_id} as challenger shadow line"


def build_challenger_pr_body(
    experiment_id: str,
    *,
    question: str,
    spec_label: str,
    verdict: str = "keep",
    line: str = CHALLENGER_LINE,
) -> str:
    """PR body citing the experiment and linking ``promote-eval-run``.

    Governance resolves experiment ``verdict.json`` via the same
    ``promote-eval-run:`` marker used for promote-eval keeps.
    """
    return (
        f"Set `{line}` in `{PRODUCTION_RELPATH}` to winning spec "
        f"`{spec_label}` from experiment `{experiment_id}` "
        f"(verdict `{verdict}`).\n\n"
        f"**Hypothesis:** {question.strip()}\n\n"
        f"promote-eval-run: {experiment_id}\n\n"
        "Promotion to primary remains a separate owner PR after "
        "`loop.promotion_min_weeks` of non-negative paired diff "
        "(chips + ex-chips).\n"
    )


def build_challenger_pr_bundle(
    manifest: ExperimentManifest,
    production_yaml: str,
    *,
    screen: pl.DataFrame | None = None,
    horizon: int = DEFAULT_CHALLENGER_HORIZON,
    verdict: str = "keep",
    selected_arm: str | None = None,
) -> ChallengerPrBundle:
    """Build title/body/head YAML for approving ``manifest`` as challenger.

    ``selected_arm`` is the verdict's winner. ``screen`` only stands in for
    verdicts without one: it flags every arm that reached stage 2.
    """
    preferred = selected_arm
    if preferred is None and screen is not None:
        preferred = preferred_arm_from_screen(screen)
    arm = winning_treatment_arm(manifest, preferred_arm=preferred)
    head = apply_challenger_to_production(
        production_yaml, spec_label=arm.spec_label, horizon=horizon
    )
    return ChallengerPrBundle(
        experiment_id=manifest.experiment_id,
        spec_label=arm.spec_label,
        title=build_challenger_pr_title(manifest.experiment_id),
        body=build_challenger_pr_body(
            manifest.experiment_id,
            question=manifest.question,
            spec_label=arm.spec_label,
            verdict=verdict,
        ),
        production_yaml=head,
        branch_name=f"challenger/{manifest.experiment_id}",
    )


def build_gh_pr_create_argv(
    *,
    title: str,
    body: str,
    base: str = "main",
    repo: str | None = None,
) -> list[str]:
    """Build ``gh pr create`` argv (branch must already be pushed)."""
    if not title.strip():
        raise ValueError("title must be non-blank")
    argv = [
        "gh",
        "pr",
        "create",
        "--title",
        title,
        "--body",
        body,
        "--base",
        base,
    ]
    if repo is not None and repo.strip():
        argv.extend(["--repo", repo.strip()])
    return argv


def check_promotion_weeks(
    comparison: pl.DataFrame,
    *,
    line: str = CHALLENGER_LINE,
    min_weeks: int | None = None,
) -> PromotionWeeksResult:
    """Return whether ``line`` has enough non-negative live weeks for primary.

    Requires ≥ ``min_weeks`` GWs for **both** chips (``chip_adjusted=False``)
    and ex-chips (``chip_adjusted=True``), with every ``weekly_diff`` ≥ 0.

    Args:
        comparison: ``LineComparisonSchema`` frame.
        line: Challenger line name.
        min_weeks: Override; default from ``configs/loop.yaml``.

    Returns:
        ``PromotionWeeksResult``.
    """
    required = (
        load_loop_config().promotion_min_weeks if min_weeks is None else int(min_weeks)
    )
    if required < 1:
        raise ValueError(f"min_weeks must be >= 1, got {required}")
    if comparison.is_empty():
        return PromotionWeeksResult(
            ready=False,
            min_weeks=required,
            weeks_chips=0,
            weeks_ex_chips=0,
            reasons=("line comparison is empty",),
        )

    weeks_chips = _nonneg_week_count(comparison, line=line, chip_adjusted=False)
    weeks_ex = _nonneg_week_count(comparison, line=line, chip_adjusted=True)
    reasons: list[str] = []
    if weeks_chips < required:
        reasons.append(
            f"chips: {weeks_chips} non-negative week(s) < required {required}"
        )
    if weeks_ex < required:
        reasons.append(
            f"ex-chips: {weeks_ex} non-negative week(s) < required {required}"
        )
    return PromotionWeeksResult(
        ready=not reasons,
        min_weeks=required,
        weeks_chips=weeks_chips,
        weeks_ex_chips=weeks_ex,
        reasons=tuple(reasons),
    )


def _nonneg_week_count(
    comparison: pl.DataFrame, *, line: str, chip_adjusted: bool
) -> int:
    rows = comparison.filter(
        (pl.col("line") == line) & (pl.col("chip_adjusted") == chip_adjusted)
    ).sort(["season", "gw"])
    if rows.is_empty():
        return 0
    diffs: Sequence[Any] = rows["weekly_diff"].to_list()
    if any(int(d) < 0 for d in diffs):
        # Count only a trailing streak of non-negative weeks.
        streak = 0
        for diff in reversed([int(d) for d in diffs]):
            if diff < 0:
                break
            streak += 1
        return streak
    return len(diffs)


def is_challenger_line_name(name: str) -> bool:
    """True when ``name`` is the reserved challenger shadow-line slot."""
    return name.strip() == CHALLENGER_LINE or name.strip().startswith("challenger_")


__all__ = [
    "CHALLENGER_LINE",
    "DEFAULT_CHALLENGER_HORIZON",
    "PRODUCTION_RELPATH",
    "ChallengerPrBundle",
    "PromotionWeeksResult",
    "apply_challenger_to_production",
    "build_challenger_line_yaml",
    "build_challenger_pr_body",
    "build_challenger_pr_bundle",
    "build_challenger_pr_title",
    "build_gh_pr_create_argv",
    "check_promotion_weeks",
    "is_challenger_line_name",
    "preferred_arm_from_screen",
    "winning_treatment_arm",
]
