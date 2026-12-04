"""CLI wiring for ``fplt spec mint`` (B3c): promote a patched arm to a spec.

Experiment arms can be in-memory patches (``{base, patch}`` in an EvalSpec)
with no ModelSpec file or lock entry. Promotion mints both: an ``extends``
fork of the base with the patch as ``overrides``, plus one new
``registry.lock.yaml`` line. Existing lock entries are kept byte-for-byte.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any


def add_spec_parser(sub: Any, log_flags: argparse.ArgumentParser) -> None:
    """Register ``fplt spec mint`` on the top-level subparsers."""
    spec = sub.add_parser(
        "spec",
        parents=[log_flags],
        help="ModelSpec helpers (mint a patched experiment arm on promotion)",
    )
    spec_sub = spec.add_subparsers(dest="spec_command")
    mint = spec_sub.add_parser(
        "mint",
        parents=[log_flags],
        help=(
            "Write configs/models/<name>.yaml for a patched EvalSpec arm and pin "
            "it in registry.lock.yaml (B3c)"
        ),
    )
    mint.add_argument("eval_spec", help="EvalSpec stem or YAML path")
    mint.add_argument("--name", required=True, help="New registered ModelSpec name")
    mint.add_argument(
        "--arm",
        default="treatment",
        help="'treatment' (default) or the patched arm name from arms:",
    )
    mint.add_argument("--evals-dir", type=Path, help="Override configs/evals")
    mint.add_argument("--models-dir", type=Path, help="Override configs/models")
    mint.add_argument(
        "--lock",
        type=Path,
        help="Override configs/models/registry.lock.yaml",
    )
    challenger = spec_sub.add_parser(
        "challenger",
        parents=[log_flags],
        help=(
            "Plan the keep -> challenger mint PR for a finished experiment "
            "(B4): prints mint=<name> or skip=<reason>"
        ),
    )
    challenger.add_argument("eval_spec", help="Spec stem or YAML path that ran")
    challenger.add_argument("--experiment", required=True, help="Experiment id")
    challenger.add_argument(
        "--verdict",
        help="Verdict label (default: read results/verdict.json under the data dir)",
    )
    challenger.add_argument(
        "--body-out", type=Path, help="Write the PR body (markdown) here"
    )
    challenger.add_argument("--evals-dir", type=Path, help="Override configs/evals")


def run_spec_cli(args: argparse.Namespace) -> None:
    """Dispatch ``fplt spec`` subcommands.

    Raises:
        SystemExit: Unknown subcommand (2) or a mint failure (1).
    """
    command = getattr(args, "spec_command", None)
    if command == "challenger":
        _spec_challenger(args)
        return
    if command != "mint":
        print("usage: fplt spec mint|challenger <eval_spec> ...", file=sys.stderr)
        raise SystemExit(2)
    from fplt.models.spec_patch import mint_patched_arm
    from fplt.store.experiment_submit import load_eval_ref

    try:
        spec = load_eval_ref(str(args.eval_spec), evals_dir=args.evals_dir)
        name = spec.treatment if args.arm == "treatment" else str(args.arm)
        if name not in spec.patched_arms:
            raise ValueError(
                f"arm {args.arm!r} of {spec.name!r} is not a patched arm "
                f"(patched: {sorted(spec.patched_arms)})"
            )
        minted = mint_patched_arm(
            spec.patched_arms[name],
            str(args.name),
            models_dir=args.models_dir,
            lock_path=args.lock,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"spec={minted.spec_path}")
    print(f"lock={minted.lock_path}")
    print(f"spec_hash={minted.spec_hash}")


def _spec_challenger(args: argparse.Namespace) -> None:
    from fplt.loop.keep_mint import (
        keep_mint_pr_body,
        keep_mint_pr_title,
        plan_keep_mint,
    )

    overall: str | None = args.verdict
    if overall is None:
        from fplt.loop.runner import read_verdict
        from fplt.settings import get_settings

        verdict = read_verdict(get_settings().data_dir, str(args.experiment))
        overall = verdict.overall if verdict is not None else None
    plan = plan_keep_mint(
        str(args.eval_spec),
        str(args.experiment),
        overall,
        evals_dir=args.evals_dir,
    )
    if isinstance(plan, str):
        print(f"skip={plan}")
        return
    if args.body_out is not None:
        args.body_out.write_text(keep_mint_pr_body(plan), encoding="utf-8")
    print(f"mint={plan.name}")
    print(f"branch={plan.branch}")
    print(f"title={keep_mint_pr_title(plan)}")


__all__ = ["add_spec_parser", "run_spec_cli"]
