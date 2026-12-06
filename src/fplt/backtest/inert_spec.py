"""Refuse an A/B whose arms resolve to the control's ModelSpec (E3, spec diff).

The EvalSpec schema already rejects ``control == treatment`` by name, but two
names can still resolve to one model: a registered spec that ``extends`` the
control and overrides nothing, an override equal to the inherited value, or a
param set explicitly to its default. Such an arm cannot differ from control,
so the run would spend its compute and then stop ``inert`` (or read as
``drop``). This check compares ``spec_hash`` (the resolved, name-free payload)
before anything is submitted or fitted. Equal ``model_id`` implies equal
``spec_hash``, so one comparison covers both.

Equivalence kinds (``environment`` / ``refactor``) compare one ModelSpec across
two lockfiles or git refs by design and are never refused here.

The data half of E3 (every input the treatment changes is null or constant on
the window) waits for declared ``data_sources``
(``docs/proposals/fail-loud-correctness.md`` §E3).
"""

from __future__ import annotations

from collections.abc import Mapping

from fplt.backtest.equivalence import is_equivalence_kind
from fplt.backtest.eval_spec import EvalSpec
from fplt.models.spec import ModelSpec
from fplt.models.spec_identity import spec_hash


class InertSpecDiffError(ValueError):
    """A treatment or dose arm resolves to the control's ModelSpec."""


def identical_arm_failures(
    spec: EvalSpec, models: Mapping[str, ModelSpec]
) -> list[str]:
    """List the lever arms whose resolved ModelSpec equals the control's.

    Treatment and dose arms are the lever. Baselines are comparison-only
    readouts and are not checked. An arm missing from ``models`` is left to
    the caller's unknown-ModelSpec check.

    Args:
        spec: EvalSpec about to run.
        models: Resolved arm ModelSpecs (``eval_spec_models``).

    Returns:
        One message per identical arm; always empty for equivalence kinds.
    """
    if is_equivalence_kind(spec.kind) or spec.control not in models:
        return []
    control = spec_hash(models[spec.control])
    return [
        f"arm {name!r} resolves to the control {spec.control!r} "
        f"(spec_hash {control[:12]}; empty diff after resolution)"
        for name in (spec.treatment, *spec.dose_arms)
        if name in models and spec_hash(models[name]) == control
    ]


def require_distinct_arms(spec: EvalSpec, models: Mapping[str, ModelSpec]) -> None:
    """Raise when a lever arm cannot differ from the control.

    Args:
        spec: EvalSpec about to run.
        models: Resolved arm ModelSpecs (``eval_spec_models``).

    Raises:
        InertSpecDiffError: Treatment or a dose arm has the control's
            ``spec_hash``.
    """
    failures = identical_arm_failures(spec, models)
    if failures:
        raise InertSpecDiffError(
            f"EvalSpec {spec.name!r} is inert before compute: "
            + "; ".join(failures)
            + ". Change the arm so its resolved spec differs (check extends / "
            "overrides against the control); to compare one spec across code "
            "versions use kind: refactor."
        )


__all__ = ["InertSpecDiffError", "identical_arm_failures", "require_distinct_arms"]
