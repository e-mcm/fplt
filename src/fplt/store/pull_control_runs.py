"""Pull the backtest runs the experiment power gate reads (read-only).

The power gate estimates the window from earlier backtest runs in the local
runs catalog (``fplt.backtest.power.prior_window_losses``). A fresh
``experiment.yml`` runner has only the curated build, so without this pull it
has no estimate. Backtest runs are ``kind=adhoc``, so they live in
``fplt-lab`` (``docs/design.md`` §4.3). Nothing here pushes.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import polars as pl

from fplt.data.remote import Remote, RemoteError, pull
from fplt.store.catalog import (
    catalog_inbox_dir,
    read_runs_catalog,
    write_run_inbox_row,
)
from fplt.store.push import load_run_manifest
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PowerRunTargets:
    """Catalog rows the power estimate reads for one spec.

    Attributes:
        spec_labels: ModelSpec names (catalog ``spec_label``) whose runs count.
        seasons: Window seasons (catalog ``as_of_season``).
    """

    spec_labels: tuple[str, ...] = ()
    seasons: tuple[str, ...] = ()


def power_run_targets(
    ref: str,
    *,
    evals_dir: Path | None = None,
    proposals_dir: Path | None = None,
) -> PowerRunTargets:
    """Return the ModelSpec names and seasons the spec's power estimate reads.

    An EvalSpec with a ``gate:`` reads the control and treatment runs on its
    window (paired when both exist, ``power.window_power_estimate``). A
    proposal whose primary metric has a per-GW series reads the base model's
    runs on its primary window (``validate.proposal_power_check``). Anything
    else reads nothing.

    Args:
        ref: EvalSpec or proposal stem / path, as passed to ``fplt exp run``.
        evals_dir: Override ``configs/evals``.
        proposals_dir: Override ``configs/experiments/proposals``.

    Returns:
        ``PowerRunTargets`` (empty when no estimate is read).

    Raises:
        FileNotFoundError: The spec or the proposal's base is missing.
        KeyError: An unknown base pipeline.
        ValueError: The spec does not parse.
    """
    from fplt.loop.proposal_run import is_proposal_ref, resolve_proposal_path

    if is_proposal_ref(ref, proposals_dir=proposals_dir):
        from fplt.backtest.component_experiment import (
            load_base_pipeline,
            parse_component_window,
        )
        from fplt.loop.ideas import load_proposal_spec
        from fplt.loop.validate import proposal_power_metric

        proposal = load_proposal_spec(
            resolve_proposal_path(ref, proposals_dir=proposals_dir)
        )
        if proposal_power_metric(proposal) is None:
            return PowerRunTargets()
        base = load_base_pipeline(proposal.base)
        model = base.model if isinstance(base.model, str) else base.model.name
        window = parse_component_window(proposal.windows.primary)
        return PowerRunTargets((model,), tuple(window.seasons))
    from fplt.store.experiment_submit import load_eval_ref

    spec = load_eval_ref(ref, evals_dir=evals_dir)
    if spec.gate is None:
        return PowerRunTargets()
    labels = tuple(dict.fromkeys((spec.control, spec.treatment)))
    return PowerRunTargets(labels, tuple(spec.window.seasons))


def pull_control_runs(
    data_dir: Path, lab: Remote, targets: PowerRunTargets
) -> tuple[str, ...]:
    """Mirror the lab backtest runs ``targets`` names, with their catalog rows.

    Selects succeeded ``backtest`` predict runs labelled with one of
    ``targets.spec_labels`` on one of ``targets.seasons`` from the lab catalog
    (read from a scratch copy, since ``catalog/`` is rewritten), the same
    filter ``prior_window_losses`` applies. Each is pulled whole into
    ``runs/run=<id>/`` and gets a local ``catalog/inbox/`` row (the remote
    inbox file when there is one, else one written from the pulled manifest).
    A listed run missing remotely is skipped with a WARNING. Idempotent.

    Args:
        data_dir: Local data root.
        lab: Lab-bucket remote (read only).
        targets: What the power estimate reads (``power_run_targets``).

    Returns:
        Run ids now complete locally and listed in the local catalog.

    Raises:
        RemoteError: A transfer failed (other than a missing prefix).
    """
    if not targets.spec_labels or not targets.seasons:
        return ()
    run_ids: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        if not _pull_if_present(lab, "catalog", scratch / "catalog"):
            return ()
        wanted = read_runs_catalog(scratch).filter(
            pl.col("spec_label").is_in(list(targets.spec_labels))
            & (pl.col("run_type") == "predict")
            & (pl.col("status") == "succeeded")
            & (pl.col("mode") == "backtest")
            & pl.col("as_of_season").is_in(list(targets.seasons))
        )
        for run_id in wanted["run_id"].to_list():
            dest = run_dir(data_dir, run_id)
            if not _pull_if_present(lab, f"runs/run={run_id}", dest):
                logger.warning("run %s is in the lab catalog but not in runs/", run_id)
                continue
            if not (dest / "_SUCCESS").is_file():
                logger.warning("run %s has no _SUCCESS in the lab; skipped", run_id)
                continue
            inbox = catalog_inbox_dir(scratch) / f"run={run_id}.parquet"
            if inbox.is_file():
                local = catalog_inbox_dir(data_dir) / inbox.name
                local.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(inbox, local)
            else:
                write_run_inbox_row(data_dir, load_run_manifest(data_dir, run_id))
            run_ids.append(run_id)
    logger.info(
        "pulled control runs %s: %d", ",".join(targets.spec_labels), len(run_ids)
    )
    return tuple(run_ids)


def _pull_if_present(remote: Remote, prefix: str, dest: Path) -> bool:
    """Pull ``prefix``; return False when the remote has no such prefix."""
    try:
        pull(remote, prefix, dest)
    except RemoteError as exc:
        if "not found" not in str(exc).lower():
            raise
        if not any(dest.iterdir()):
            dest.rmdir()  # pull() created it; leave no empty run folder behind
        return False
    return True


__all__ = [
    "PowerRunTargets",
    "power_run_targets",
    "pull_control_runs",
]
