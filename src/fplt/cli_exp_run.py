"""CLI wiring for ``fplt exp run`` (loop #445).

Kept out of the giant ``cli.py``: one ``add_exp_run_parser`` call at parse
time and one ``run_exp_run_cli`` dispatch line.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

from fplt.settings import get_settings

logger = logging.getLogger(__name__)


def add_exp_run_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp run <spec>`` under the ``exp`` subparser."""
    exp_run = exp_sub.add_parser(
        "run",
        parents=[log_flags],
        help=(
            "Submit an EvalSpec or a proposal spec (freeze gates, catalog arm "
            "reuse) then execute the stage-1 component/forecast screen (loop #445)"
        ),
    )
    exp_run.add_argument(
        "spec",
        help=(
            "EvalSpec stem or path (configs/evals/<name>.yaml), or a proposal "
            "spec path / stem (configs/experiments/proposals/<name>.yaml)"
        ),
    )
    exp_run.add_argument(
        "--batch",
        default="exp-run",
        metavar="LABEL",
        help="Batch label for submit (default: exp-run)",
    )
    exp_run.add_argument(
        "--evals-dir",
        type=Path,
        help="Override configs/evals when a stem is passed",
    )
    exp_run.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (default: settings.data_dir)",
    )
    exp_run.add_argument(
        "--build-id",
        help="Pin curated build_id for submit + component cache",
    )
    exp_run.add_argument(
        "--stage1-n-sims",
        type=int,
        help="Reduced stage-1 n_sims (default: configs/loop.yaml)",
    )
    exp_run.add_argument(
        "--n-sims",
        type=int,
        help="Absolute n_sims override for all arms (tests / smoke)",
    )
    exp_run.add_argument(
        "--stage1-only",
        action="store_true",
        help="Stop after the stage-1 screen (no stage 2, holdout or verdict)",
    )
    exp_run.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Check the spec from config alone (structural preflight, slot, arm "
            "resolution) and exit; reads no data and fits nothing (B6d)"
        ),
    )


def _validate_only(args: argparse.Namespace) -> None:
    """``fplt exp run --validate-only``: config-only checks, no data access."""
    from fplt.backtest.exp_run import validate_eval_spec
    from fplt.loop.proposal_run import is_proposal_ref, validate_proposal_ref
    from fplt.store.experiment_submit import load_eval_ref

    ref = str(args.spec)
    try:
        if is_proposal_ref(ref):
            kind, slot = "proposal", validate_proposal_ref(ref)
        else:
            evals_dir = Path(args.evals_dir) if args.evals_dir is not None else None
            spec = load_eval_ref(ref, evals_dir=evals_dir)
            kind, slot = "evalspec", validate_eval_spec(spec)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"spec invalid: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"spec_ok={ref} kind={kind} slot={slot}")


def run_exp_run_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt exp run`` and print a short summary."""
    from fplt.backtest.exp_run import (
        ExpRunResult,
        decide_and_summarise,
        run_experiment,
    )
    from fplt.loop.proposal_run import is_proposal_ref, run_proposal_experiment

    if getattr(args, "validate_only", False):
        _validate_only(args)
        return
    data_dir = (
        Path(args.data_dir) if args.data_dir is not None else get_settings().data_dir
    )
    result: ExpRunResult
    try:
        if is_proposal_ref(str(args.spec)):
            result = run_proposal_experiment(
                data_dir,
                str(args.spec),
                stage1_n_sims=args.stage1_n_sims,
                build_id=args.build_id,
                n_sims_override=args.n_sims,
            )
        else:
            from fplt.backtest.eval_structure import structural_eval_failures
            from fplt.store.experiment_submit import load_eval_ref

            evals_dir = Path(args.evals_dir) if args.evals_dir is not None else None
            spec = load_eval_ref(str(args.spec), evals_dir=evals_dir)
            failures = structural_eval_failures(spec)
            if failures:
                raise ValueError(
                    f"EvalSpec {spec.name!r} fails structural preflight "
                    "(no fit run): " + "; ".join(failures)
                )
            result = run_experiment(
                data_dir,
                spec,
                batch_label=str(args.batch),
                stage1_n_sims=args.stage1_n_sims,
                build_id=args.build_id,
                n_sims_override=args.n_sims,
            )
        decision = None if args.stage1_only else decide_and_summarise(data_dir, result)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        logger.exception("exp run failed: %s", exc)
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc
    print(f"batch_id={result.batch_id}")
    print(f"experiment_id={result.experiment_id}")
    print(f"resumed={result.resumed}")
    if result.skipped_arms:
        print(f"skipped_arms={','.join(result.skipped_arms)}")
    if not result.arm_metrics.is_empty():
        print(f"arm_metrics_rows={result.arm_metrics.height}")
    if not result.screen.is_empty():
        print(f"screen_rows={result.screen.height}")
    if result.stage1_n_sims is not None:
        print(f"stage1_n_sims={result.stage1_n_sims}")
    if result.screen_metric is not None:
        print(f"screen_metric={result.screen_metric}")
    if result.stage1_skip_reason is not None:
        print(f"stage1_skipped={result.stage1_skip_reason}")
    if (
        result.stage2_skip_reason is not None
        and result.inert is None
        and not args.stage1_only
    ):
        print(f"stage2_skipped={result.stage2_skip_reason}")
    hits = sum(result.cache.hits.values())
    misses = sum(result.cache.misses.values())
    print(f"cache_hits={hits} cache_misses={misses}")
    if result.inert is not None:
        print(f"verdict=inert stopped_at=inert source={result.inert.source}")
        print(f"reason={result.inert.reason}")
    if decision is not None:
        print(f"verdict={decision.label} stopped_at={decision.stopped_at}")
        print(f"reason={decision.reason}")


__all__ = ["add_exp_run_parser", "run_exp_run_cli"]
