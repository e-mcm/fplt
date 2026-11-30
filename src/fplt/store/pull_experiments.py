"""Pull experiment results (lab) and GW briefs (data) to the laptop (#449).

Spec: ``docs/proposals/experiment-loop.md`` §6. Experiments live in the
``fplt-lab`` bucket; post-GW briefs and curated builds live in ``fplt-data``.
Every call here is read-only against R2 (``rclone copy --immutable`` into the
local mirror); nothing is ever pushed.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.data.remote import Remote, RemoteError, lsf, pull, r2_credentials_complete
from fplt.loop.runner import REGISTER_UPDATES_KEY
from fplt.schemas.manifests import CuratedLatestPointer, ExperimentManifest
from fplt.settings import Settings, get_settings
from fplt.store.builds import (
    build_manifest_path,
    hydrate_staged_from_build,
    load_build_manifest,
    table_sha_path,
)
from fplt.store.catalog import read_runs_catalog
from fplt.store.experiments import experiment_dir
from fplt.store.pull_official import OfficialPullError, pull_build
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)

_MANIFEST = "manifest.json"
_BRIEF_FILES = ("brief.json", "brief.md", "context.json", "context.md")
_POST_GW_PURPOSE = "post_gw"
_LAB_CRED_MSG = (
    "fplt data pull --experiments requires FPLT_LAB_BUCKET and "
    "FPLT_R2_ACCOUNT_ID, FPLT_R2_ACCESS_KEY_ID, FPLT_R2_SECRET_ACCESS_KEY"
)


@dataclass(frozen=True)
class ExperimentPullResult:
    """Summary of one ``pull_experiments`` call.

    Attributes:
        experiment_ids: Experiments (within ``since``) mirrored locally.
        run_ids: Post-GW run ids whose briefs were mirrored.
        n_written: New local files across experiments and briefs.
        register_updates: True when ``register_updates.jsonl`` was mirrored.
    """

    experiment_ids: tuple[str, ...]
    run_ids: tuple[str, ...]
    n_written: int
    register_updates: bool = False


def require_lab_remote(settings: Settings | None = None) -> Remote:
    """Build the lab remote; raise naming ``FPLT_LAB_BUCKET`` / ``FPLT_R2_*``."""
    cfg = settings if settings is not None else get_settings()
    if not cfg.lab_bucket or not r2_credentials_complete(cfg):
        raise RemoteError(_LAB_CRED_MSG)
    remote = Remote.from_settings(cfg, bucket=cfg.lab_bucket)
    if remote is None:  # pragma: no cover - guarded by the checks above
        raise RemoteError(_LAB_CRED_MSG)
    return remote


def pull_experiments(
    data_dir: Path,
    lab: Remote,
    data: Remote,
    *,
    since: datetime,
) -> ExperimentPullResult:
    """Mirror recent experiments from ``lab`` and GW briefs from ``data``.

    Experiments whose manifest ``submitted_at`` is at or after ``since`` are
    pulled whole (manifest, events, measure tables, verdict, summary). Briefs
    are the ``brief.json`` / ``brief.md`` of ``purpose=post_gw`` runs in the
    data catalog that finished at or after ``since``. Also replaces
    ``register_updates.jsonl`` (see ``pull_register_updates``). Idempotent:
    existing experiment and brief files are never rewritten.

    Args:
        data_dir: Local data root.
        lab: Lab-bucket remote (read only).
        data: Data-bucket remote (read only).
        since: Timezone-aware lower bound.

    Returns:
        ``ExperimentPullResult``.

    Raises:
        RemoteError: A transfer failed.
    """
    written = 0
    exp_ids: list[str] = []
    for exp_id in _remote_experiment_ids(lab):
        if not _within_since(lab, exp_id, since):
            continue
        written += len(
            pull(lab, f"experiments/exp={exp_id}", experiment_dir(data_dir, exp_id))
        )
        exp_ids.append(exp_id)
    run_ids, n_briefs = _pull_briefs(data_dir, data, since=since)
    result = ExperimentPullResult(
        experiment_ids=tuple(exp_ids),
        run_ids=tuple(run_ids),
        n_written=written + n_briefs,
        register_updates=pull_register_updates(data_dir, lab),
    )
    logger.info(
        "pulled experiments=%d briefs=%d new=%d",
        len(exp_ids),
        len(run_ids),
        result.n_written,
    )
    return result


def pull_register_updates(data_dir: Path, lab: Remote) -> bool:
    """Replace the local ``register_updates.jsonl`` with the ``fplt-lab`` copy.

    The file is appended to by ``fplt exp publish``, so an ``--immutable`` pull
    would fail or go stale; it is fetched to a scratch dir and swapped in.

    Args:
        data_dir: Local data root.
        lab: Lab-bucket remote (read only).

    Returns:
        True when the file exists remotely and the local copy was replaced.

    Raises:
        RemoteError: A transfer failed (other than the file being absent).
    """
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        try:
            pull(lab, REGISTER_UPDATES_KEY, scratch)
        except RemoteError as exc:
            if "not found" in str(exc).lower():
                return False
            raise
        fetched = scratch / Path(REGISTER_UPDATES_KEY).name
        if not fetched.is_file():
            return False
        dest = data_dir / REGISTER_UPDATES_KEY
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(fetched.read_bytes())
    return True


def _remote_experiment_ids(lab: Remote) -> list[str]:
    """Ids of lab experiments that have a ``manifest.json``."""
    ids: set[str] = set()
    for rel in lsf(lab, "experiments", recursive=True):
        parts = rel.split("/")
        if len(parts) == 2 and parts[1] == _MANIFEST and parts[0].startswith("exp="):
            ids.add(parts[0].removeprefix("exp="))
    return sorted(ids)


def _within_since(lab: Remote, exp_id: str, since: datetime) -> bool:
    """Read one remote manifest (to a scratch dir) and compare ``submitted_at``."""
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        pull(lab, f"experiments/exp={exp_id}/{_MANIFEST}", scratch)
        path = scratch / _MANIFEST
        try:
            manifest = ExperimentManifest.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError) as exc:
            logger.warning("skip experiment %s: unreadable manifest (%s)", exp_id, exc)
            return False
    return manifest.submitted_at >= since


def _pull_briefs(
    data_dir: Path, data: Remote, *, since: datetime
) -> tuple[list[str], int]:
    """Pull brief files of recent ``post_gw`` runs; returns ids and new-file count."""
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        # catalog/ is rewritten in place, so it is read from a scratch copy
        # rather than mirrored with --immutable.
        try:
            pull(data, "catalog", scratch / "catalog")
        except RemoteError as exc:
            if "not found" in str(exc).lower():
                return [], 0
            raise
        catalog = read_runs_catalog(scratch)
    # Catalog stamps are UTC but round-trip through parquet naive; compare naive.
    bound = since.astimezone(UTC).replace(tzinfo=None)
    rows = catalog.filter(
        (pl.col("purpose") == _POST_GW_PURPOSE)
        & (pl.col("finished_at").dt.replace_time_zone(None) >= bound)
    ).sort("run_id")
    run_ids: list[str] = []
    written = 0
    for run_id in rows["run_id"].to_list():
        for name in _BRIEF_FILES:
            try:
                written += len(
                    pull(data, f"runs/run={run_id}/{name}", run_dir(data_dir, run_id))
                )
            except RemoteError as exc:
                if "not found" not in str(exc).lower():
                    raise
        run_ids.append(run_id)
    return run_ids, written


def pull_build_latest(
    data_dir: Path, data: Remote, *, hydrate_staged: bool = False
) -> str:
    """Make the latest curated build (every table) available locally.

    Reads ``status/curated/latest.json`` from the data bucket (it is mutable, so
    it is fetched to a scratch dir and the local copy is replaced), then pulls
    the build manifest and table files only when something is missing.

    Args:
        data_dir: Local data root.
        data: Data-bucket remote (read only).
        hydrate_staged: Also copy every build table into ``staged/``. Models and
            the experiment harness read ``staged/`` through ``DataStore`` /
            ``PITData``, not ``curated/``; without this a fresh runner has no
            staged data. It replaces the local staged copy of each build table.

    Returns:
        The latest ``build_id``.

    Raises:
        OfficialPullError: No curated pointer, or a build file is missing.
        RemoteError: A transfer failed.
    """
    from fplt.automation.curate import write_curated_latest

    pointer = _fetch_latest_pointer(data)
    if pointer is None:
        raise OfficialPullError(
            "no status/curated/latest.json in the data bucket; run curate first"
        )
    write_curated_latest(data_dir, pointer)
    if not _build_complete(data_dir, pointer.build_id):
        pull_build(data_dir, data, pointer.build_id)
    if hydrate_staged:
        hydrate_staged_from_build(data_dir, pointer.build_id)
    return pointer.build_id


def _fetch_latest_pointer(data: Remote) -> CuratedLatestPointer | None:
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        try:
            pull(data, "status/curated/latest.json", scratch)
        except RemoteError as exc:
            if "not found" in str(exc).lower():
                return None
            raise
        path = scratch / "latest.json"
        if not path.is_file():
            return None
        try:
            return CuratedLatestPointer.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        except ValueError as exc:
            raise OfficialPullError(f"invalid curated latest pointer: {exc}") from exc


def _build_complete(data_dir: Path, build_id: str) -> bool:
    """True when the manifest and every table file are already local."""
    if not build_manifest_path(data_dir, build_id).is_file():
        return False
    manifest = load_build_manifest(data_dir, build_id)
    return all(
        table_sha_path(data_dir, table, entry.sha).is_file()
        for table, entry in manifest.tables.items()
    )
