"""Keep → challenger mint PR (model review B4 step 5).

A ``keep`` verdict on an EvalSpec whose treatment is a patched arm
(``{base, patch}``, B3c) leaves the winner with no ModelSpec file and no
registry-lock entry, so nothing can run it live. ``experiment.yml`` plans the
mint here after ``fplt exp publish``; its ``challenger`` job then runs
``fplt spec mint`` and opens a PR with the new spec and lock line for a human
to approve. The PR never touches ``configs/ops/production.yaml``: installing
the challenger line (``fplt.loop.challenger``) stays a human edit, because
promotion is human-approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from fplt.loop.challenger import PRODUCTION_RELPATH, build_challenger_line_yaml
from fplt.models.spec_patch import PATCH_NAME_SEPARATOR, SpecPatch


@dataclass(frozen=True)
class KeepMintPlan:
    """What the challenger job mints for one ``keep`` experiment."""

    experiment_id: str
    eval_name: str
    arm: str
    base: str
    name: str

    @property
    def branch(self) -> str:
        """Head branch of the challenger PR."""
        return f"challenger/{self.experiment_id}"


def minted_challenger_name(patch: SpecPatch) -> str:
    """Return the ModelSpec name a kept patched arm is minted as.

    ``<base>_k<first 8 hex of the arm digest>``: deterministic, so a re-run
    names the same spec (and ``fplt spec mint`` refuses a second mint), and
    not itself a patched name, so the minted spec can be patched again.
    """
    digest = patch.name.rpartition(PATCH_NAME_SEPARATOR)[2]
    return f"{patch.base}_k{digest[:8]}"


def plan_keep_mint(
    spec_ref: str,
    experiment_id: str,
    overall: str | None,
    *,
    evals_dir: Path | None = None,
) -> KeepMintPlan | str:
    """Decide whether a finished experiment gets a challenger mint PR.

    Args:
        spec_ref: Spec stem or path the experiment ran.
        experiment_id: Experiment id the PR cites.
        overall: Verdict label (``keep`` / ``revert`` / ...), ``None`` if absent.
        evals_dir: Override ``configs/evals`` for a stem.

    Returns:
        A ``KeepMintPlan``, or the reason no PR is opened: the verdict is not
        ``keep``, the spec is not an EvalSpec (proposal arms are pipeline
        patches; mint those by hand), or the treatment is already registered.
    """
    from fplt.store.experiment_submit import load_eval_ref

    if overall != "keep":
        return f"verdict is {overall or 'missing'}, not keep"
    try:
        spec = load_eval_ref(spec_ref, evals_dir=evals_dir)
    except (FileNotFoundError, ValueError, KeyError, yaml.YAMLError):
        return f"{spec_ref} is not an EvalSpec; mint proposal arms by hand"
    patch = spec.patched_arms.get(spec.treatment)
    if patch is None:
        return f"treatment {spec.treatment} is already a registered ModelSpec"
    return KeepMintPlan(
        experiment_id=experiment_id,
        eval_name=spec.name,
        arm=spec.treatment,
        base=patch.base,
        name=minted_challenger_name(patch),
    )


def keep_mint_pr_title(plan: KeepMintPlan) -> str:
    """Title of the challenger mint PR."""
    return f"Mint {plan.name} from keep experiment {plan.experiment_id}"


def keep_mint_pr_body(plan: KeepMintPlan) -> str:
    """Body of the challenger mint PR.

    It carries the ``promote-eval-run:`` marker governance reads, so a human
    who adds the challenger line to this PR gets the verdict check.
    """
    line = build_challenger_line_yaml(plan.name)
    return (
        f"Experiment `{plan.experiment_id}` (`{plan.eval_name}`) returned "
        f"**keep** for its treatment `{plan.arm}`, a patched arm of "
        f"`{plan.base}`. This PR mints it as the registered ModelSpec "
        f"`{plan.name}` with `fplt spec mint {plan.eval_name} --name "
        f"{plan.name}`: one new `configs/models/{plan.name}.yaml` (an "
        "`extends` fork) and one new `registry.lock.yaml` line. Existing "
        "lock entries are unchanged.\n\n"
        f"It does **not** touch `{PRODUCTION_RELPATH}`. To run the winner as "
        "the challenger shadow line, add this line to the challenger slot "
        "there (in this PR or a follow-up):\n\n"
        f"```yaml\n{line}```\n\n"
        f"promote-eval-run: {plan.experiment_id}\n\n"
        "Promotion to primary stays a separate owner PR after "
        "`loop.promotion_min_weeks` of non-negative paired difference.\n\n"
        "CI does not start on its own for this bot PR (events from "
        "`GITHUB_TOKEN` trigger no `pull_request` run). The job dispatched "
        "`ci.yml` on this branch, so its checks show on the PR head; if they "
        "are missing, run `ci.yml` on this branch by hand or push a commit "
        "to it.\n\n"
        "Opened by `experiment.yml` (B4 step 5).\n"
    )


__all__ = [
    "KeepMintPlan",
    "keep_mint_pr_body",
    "keep_mint_pr_title",
    "minted_challenger_name",
    "plan_keep_mint",
]
