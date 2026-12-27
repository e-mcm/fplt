"""Keep → challenger mint PR (model review B4 step 5).

A ``keep`` verdict on an EvalSpec whose winning arm (the verdict's
``selected_arm``: the treatment or a dose arm) is a patched arm
(``{base, patch}``, B3c), or on a loop proposal's winning arm (a
``PipelineSpec`` patch, ``fplt.loop.proposal_run``), leaves the winner with
no ModelSpec file and no registry-lock entry, so nothing can run it live.
``proposal_arm_patch`` turns a proposal arm whose levers are all under
``model.`` into the same ``SpecPatch`` the EvalSpec path mints.
``experiment.yml`` plans the mint here after ``fplt exp publish``; its
``challenger`` job then runs ``fplt spec mint`` and opens a PR with the new
spec and lock line for a human to approve. The PR never touches
``configs/ops/production.yaml``: installing the challenger line
(``fplt.loop.challenger``) stays a human edit, because promotion is
human-approved.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fplt.backtest.eval_spec import EvalSpec
from fplt.loop.challenger import PRODUCTION_RELPATH, build_challenger_line_yaml
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import behaviour_hash, load_registry_lock, spec_hash
from fplt.models.spec_patch import (
    PATCH_NAME_SEPARATOR,
    SpecPatch,
    materialise_patch,
)

_MODEL_PREFIX = "model."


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

    @property
    def mint_command(self) -> str:
        """The ``fplt spec mint`` call the challenger job runs."""
        return f"fplt spec mint {self.eval_name} --arm '{self.arm}' --name {self.name}"


def minted_challenger_name(patch: SpecPatch) -> str:
    """Return the ModelSpec name a kept patched arm is minted as.

    ``<base>_k<first 8 hex of the arm digest>``: deterministic, so a re-run
    names the same spec (and ``fplt spec mint`` refuses a second mint), and
    not itself a patched name, so the minted spec can be patched again.
    """
    digest = patch.name.rpartition(PATCH_NAME_SEPARATOR)[2]
    return f"{patch.base}_k{digest[:8]}"


def proposal_arm_patch(
    ref: str,
    arm: str | None = None,
    *,
    proposals_dir: Path | None = None,
    specs: dict[str, ModelSpec] | None = None,
) -> tuple[str, SpecPatch]:
    """Return a proposal treatment arm as a ``SpecPatch`` on its base ModelSpec.

    Each ``model.<path>`` lever becomes ``<path>`` in the patch; a component
    swap by name becomes that spec's mapping. The patch must resolve to
    exactly the arm's model (``spec_hash``), so ``fplt spec mint`` writes a
    spec that runs what the experiment ran.

    Args:
        ref: Proposal path or stem.
        arm: Treatment arm label (the verdict's ``selected_arm``). ``None``
            picks the only treatment arm.
        proposals_dir: Override ``configs/experiments/proposals``.
        specs: ModelSpec registry override (default ``load_model_specs()``).

    Returns:
        ``(arm label, patch)``.

    Raises:
        FileNotFoundError: Proposal missing.
        KeyError: Unknown base or swapped-in ModelSpec.
        ValueError: Unknown or ambiguous arm, a lever outside ``model.``, or
            a patch that does not resolve to the arm's model (e.g. an
            unregistered inline base model).
    """
    from fplt.loop.ideas import load_proposal_spec
    from fplt.loop.proposal_run import resolve_proposal_path
    from fplt.loop.proposal_submit import resolve_proposal_arms
    from fplt.models.pipeline_spec import resolve_pipeline_model

    loaded = specs if specs is not None else load_model_specs()
    path = resolve_proposal_path(ref, proposals_dir=proposals_dir)
    control, treatments = resolve_proposal_arms(load_proposal_spec(path), specs=loaded)
    labels = [t.label for t in treatments]
    if arm is None and len(treatments) != 1:
        raise ValueError(
            f"{len(treatments)} treatment arms; pass --arm (one of {labels})"
        )
    chosen = treatments[0] if arm is None else None
    for treatment in treatments:
        if treatment.label == arm:
            chosen = treatment
    if chosen is None:
        raise ValueError(f"arm {arm!r} is not a treatment arm (one of {labels})")
    patch: dict[str, Any] = {}
    for lever, value in chosen.patch.items():
        if not lever.startswith(_MODEL_PREFIX):
            raise ValueError(f"lever {lever!r} is outside the model; mint it by hand")
        key = lever.removeprefix(_MODEL_PREFIX)
        slot_swap = key.startswith("components.") and key.count(".") == 1
        if slot_swap and isinstance(value, str):
            value = loaded[value].model_dump(mode="json")
        patch[key] = value
    spec_patch = SpecPatch(base=control.pipeline.model_name, patch=patch)
    expected = spec_hash(resolve_pipeline_model(chosen.pipeline, specs=loaded))
    if spec_hash(materialise_patch(spec_patch, loaded)) != expected:
        raise ValueError(f"arm {chosen.label!r} does not map onto a ModelSpec patch")
    return chosen.label, spec_patch


def _registered_as(patch: SpecPatch, specs: dict[str, ModelSpec]) -> str | None:
    """Return the locked spec name that predicts like ``patch``.

    Compares ``behaviour_hash``, so a registered spec that differs from the
    arm only in ``data_sources`` counts as the same arm.
    """
    digest = behaviour_hash(materialise_patch(patch, specs))
    by_hash = {
        behaviour_hash(specs[name]): name
        for name in sorted(load_registry_lock())
        if name in specs
    }
    return by_hash.get(digest)


def _eval_winner(spec: EvalSpec, arm: str | None) -> str:
    """Return the ModelSpec or patch name of an EvalSpec's winning arm.

    Raises:
        ValueError: ``arm`` cannot be promoted (control, a baseline, unknown),
            or it is ``None`` and there is more than one candidate.
    """
    candidates = [spec.treatment, *spec.dose_arms]
    if arm is None and len(candidates) > 1:
        raise ValueError(f"the verdict names no winning arm (one of {candidates})")
    if arm is None or arm == "treatment":
        return spec.treatment
    if arm not in candidates:
        raise ValueError(f"arm {arm!r} is not a candidate arm (one of {candidates})")
    return arm


def plan_keep_mint(
    spec_ref: str,
    experiment_id: str,
    overall: str | None,
    *,
    arm: str | None = None,
    evals_dir: Path | None = None,
    proposals_dir: Path | None = None,
) -> KeepMintPlan | str:
    """Decide whether a finished experiment gets a challenger mint PR.

    Args:
        spec_ref: Spec stem or path the experiment ran (EvalSpec or proposal).
        experiment_id: Experiment id the PR cites.
        overall: Verdict label (``keep`` / ``revert`` / ...), ``None`` if absent.
        arm: Winning arm label (verdict ``selected_arm``). ``None`` picks the
            only candidate arm.
        evals_dir: Override ``configs/evals`` for a stem.
        proposals_dir: Override ``configs/experiments/proposals`` for a stem.

    Returns:
        A ``KeepMintPlan``, or the reason no PR is opened: the verdict is not
        ``keep``, the spec is neither an EvalSpec nor a proposal, the winning
        arm is ambiguous or not a candidate, a proposal arm does not map onto
        a ModelSpec patch, or the arm is already registered.
    """
    from fplt.loop.proposal_run import is_proposal_ref
    from fplt.store.experiment_submit import load_eval_ref

    if overall != "keep":
        return f"verdict is {overall or 'missing'}, not keep"
    if is_proposal_ref(spec_ref, proposals_dir=proposals_dir):
        specs = load_model_specs()
        try:
            label, proposal_patch = proposal_arm_patch(
                spec_ref, arm, proposals_dir=proposals_dir, specs=specs
            )
        except (KeyError, ValueError) as exc:
            return f"proposal arm cannot be minted: {exc}"
        registered = _registered_as(proposal_patch, specs)
        if registered is not None:
            return f"arm {label} is already registered as {registered}"
        return KeepMintPlan(
            experiment_id=experiment_id,
            eval_name=spec_ref,
            arm=label,
            base=proposal_patch.base,
            name=minted_challenger_name(proposal_patch),
        )
    try:
        spec = load_eval_ref(spec_ref, evals_dir=evals_dir)
    except (FileNotFoundError, ValueError, KeyError, yaml.YAMLError):
        return f"{spec_ref} is neither an EvalSpec nor a proposal"
    try:
        winner = _eval_winner(spec, arm)
    except ValueError as exc:
        return f"EvalSpec arm cannot be minted: {exc}"
    patch = spec.patched_arms.get(winner)
    if patch is None:
        return f"arm {winner} is already a registered ModelSpec"
    return KeepMintPlan(
        experiment_id=experiment_id,
        eval_name=spec.name,
        arm=winner,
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
        f"**keep** for its arm `{plan.arm}`, a patched arm of "
        f"`{plan.base}`. This PR mints it as the registered ModelSpec "
        f"`{plan.name}` with `{plan.mint_command}`: one new "
        f"`configs/models/{plan.name}.yaml` (an "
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
    "proposal_arm_patch",
]
