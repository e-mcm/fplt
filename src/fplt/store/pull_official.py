"""Pull official pointers, runs, and curated UI tables (weekly-ui §3.2 / #280)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.data.remote import (
    Remote,
    RemoteError,
    grouped_transfers,
    pull,
    pull_files,
    r2_credentials_complete,
)
from fplt.schemas.manifests import BuildManifest, OfficialPointer, PlanCheckpointMarker
from fplt.settings import Settings, get_settings
from fplt.store.builds import (
    build_manifest_path,
    curated_root,
    load_build_manifest,
    table_sha_path,
)
from fplt.store.push import load_run_manifest
from fplt.store.runs import run_dir

logger = logging.getLogger(__name__)

_DEFAULT_CHECKPOINT = "T-90m"
_CHECKPOINT_ALIASES = frozenset({"manual", "latest"})
_MANUAL_PREFIX = "manual-"
_UI_TABLES = frozenset({"players", "teams", "fixtures", "gameweeks", "player_status"})
_GW_RE = re.compile(r"^gw=(\d+)$")
RESOLVED_PREFIX = "resolved_"
_CRED_MSG = (
    "fplt data pull --official requires FPLT_DATA_BUCKET and "
    "FPLT_R2_ACCOUNT_ID, FPLT_R2_ACCESS_KEY_ID, FPLT_R2_SECRET_ACCESS_KEY"
)
_RUN_CRED_MSG = (
    "fplt data pull --run requires FPLT_DATA_BUCKET and "
    "FPLT_R2_ACCOUNT_ID, FPLT_R2_ACCESS_KEY_ID, FPLT_R2_SECRET_ACCESS_KEY"
)


class OfficialPullError(RuntimeError):
    """Official pointer resolution or pull failed."""


class RunPullError(RuntimeError):
    """Ad-hoc / by-id run pull failed (missing, incomplete, or missing deps)."""


@dataclass(frozen=True)
class OfficialPullResult:
    """Summary of one ``pull_official`` invocation."""

    season: str
    gw: int
    checkpoint: str
    line: str | None
    predict_run_ids: tuple[str, ...]
    plan_run_ids: tuple[str, ...]
    build_ids: tuple[str, ...]
    n_written: int


@dataclass(frozen=True)
class RunPullResult:
    """Summary of one ``pull_run`` invocation."""

    run_id: str
    parent_run_id: str | None
    build_ids: tuple[str, ...]
    n_written: int


def require_data_remote(settings: Settings | None = None) -> Remote:
    """Build the data remote; raise naming ``FPLT_R2_*`` when incomplete."""
    cfg = settings if settings is not None else get_settings()
    if not cfg.data_bucket or not r2_credentials_complete(cfg):
        raise RemoteError(_CRED_MSG)
    remote = Remote.from_settings(cfg)
    if remote is None:
        raise RemoteError(_CRED_MSG)
    return remote


def require_run_pull_remotes(
    settings: Settings | None = None,
) -> tuple[Remote, list[Remote]]:
    """Build data then lab remotes for ``fplt data pull --run``.

    Credentials fail the same way as ``--official`` (no soft skip). Lab is
    included when ``FPLT_LAB_BUCKET`` is set so ad-hoc runs can be found.

    Args:
        settings: Process settings; defaults to ``get_settings()``.

    Returns:
        ``(data_remote, [data, lab?])`` — data first for run lookup and builds.

    Raises:
        RemoteError: ``FPLT_DATA_BUCKET`` or ``FPLT_R2_*`` incomplete.
    """
    cfg = settings if settings is not None else get_settings()
    if not cfg.data_bucket or not r2_credentials_complete(cfg):
        raise RemoteError(_RUN_CRED_MSG)
    data = Remote.from_settings(cfg)
    if data is None:  # pragma: no cover - guarded by the checks above
        raise RemoteError(_RUN_CRED_MSG)
    remotes: list[Remote] = [data]
    if cfg.lab_bucket and cfg.lab_bucket != cfg.data_bucket:
        lab = Remote.from_settings(cfg, bucket=cfg.lab_bucket)
        if lab is not None:
            remotes.append(lab)
    return data, remotes


def list_official_availability(official_root: Path, *, season: str) -> list[str]:
    """Return sorted ``gw=N checkpoint=C`` labels under one season."""
    season_dir = official_root / f"season={season}"
    found: set[str] = set()
    if season_dir.is_dir():
        for gw_dir in season_dir.glob("gw=*"):
            m = _GW_RE.match(gw_dir.name)
            if not m or not gw_dir.is_dir():
                continue
            for cp in gw_dir.glob("checkpoint=*"):
                if cp.is_dir():
                    cp_id = cp.name.removeprefix("checkpoint=")
                    found.add(f"gw={m.group(1)} checkpoint={cp_id}")
    return sorted(found, key=lambda s: (int(s.split()[0][3:]), s))


def resolve_latest_gw(
    official_root: Path,
    *,
    season: str,
    checkpoint: str = _DEFAULT_CHECKPOINT,
    primary_line: str | None = None,
) -> int:
    """Highest GW with a primary-line pointer at ``checkpoint``.

    ``checkpoint`` may be a concrete id (``T-90m``, ``manual-…``) or an alias
    (``manual`` / ``latest``); aliases resolve via ``resolve_checkpoint_target``.
    """
    if checkpoint in _CHECKPOINT_ALIASES:
        gw, _ = resolve_checkpoint_target(
            official_root,
            season=season,
            checkpoint=checkpoint,
            primary_line=primary_line,
        )
        return gw
    line = primary_line or _primary_line_name()
    best: int | None = None
    season_dir = official_root / f"season={season}"
    if season_dir.is_dir():
        for gw_dir in season_dir.glob("gw=*"):
            m = _GW_RE.match(gw_dir.name)
            if not m or not gw_dir.is_dir():
                continue
            gw = int(m.group(1))
            if (gw_dir / f"checkpoint={checkpoint}" / f"line={line}.json").is_file():
                best = gw if best is None else max(best, gw)
    if best is not None:
        return best
    avail = list_official_availability(official_root, season=season)
    raise OfficialPullError(
        f"no official pointer for season={season} checkpoint={checkpoint} "
        f"line={line}; available: {', '.join(avail) if avail else '(none)'}"
    )


def resolve_checkpoint_target(
    official_root: Path,
    *,
    season: str,
    checkpoint: str,
    gw: int | None = None,
    primary_line: str | None = None,
) -> tuple[int, str]:
    """Resolve ``checkpoint`` alias / concrete id to ``(gw, concrete_id)``.

    Aliases (#364):
    - ``manual``: newest ``manual-*`` on the highest GW that has one.
    - ``latest``: newest pointer of any checkpoint (by ``written_at``, then
      checkpoint id) for the primary line.

    A concrete checkpoint id with ``gw=None`` picks the highest GW that has
    that checkpoint (same as ``resolve_latest_gw``).
    """
    line = primary_line or _primary_line_name()
    if checkpoint == "manual":
        return _resolve_manual_alias(official_root, season=season, line=line, gw=gw)
    if checkpoint == "latest":
        return _resolve_latest_alias(official_root, season=season, line=line, gw=gw)
    if gw is not None:
        path = (
            official_root
            / f"season={season}"
            / f"gw={gw}"
            / f"checkpoint={checkpoint}"
            / f"line={line}.json"
        )
        if path.is_file():
            return gw, checkpoint
        avail = list_official_availability(official_root, season=season)
        raise OfficialPullError(
            f"no official pointer for season={season} gw={gw} "
            f"checkpoint={checkpoint} line={line}; available: "
            f"{', '.join(avail) if avail else '(none)'}"
        )
    resolved_gw = resolve_latest_gw(
        official_root, season=season, checkpoint=checkpoint, primary_line=line
    )
    return resolved_gw, checkpoint


def _resolve_manual_alias(
    official_root: Path, *, season: str, line: str, gw: int | None
) -> tuple[int, str]:
    """Newest ``manual-*`` checkpoint for ``line`` (optionally pinned GW)."""
    candidates = _primary_pointer_candidates(
        official_root, season=season, line=line, gw=gw
    )
    manuals = [
        item for item in candidates if item.checkpoint.startswith(_MANUAL_PREFIX)
    ]
    if not manuals:
        avail = list_official_availability(official_root, season=season)
        raise OfficialPullError(
            f"no manual-* official pointer for season={season} line={line}"
            + (f" gw={gw}" if gw is not None else "")
            + f"; available: {', '.join(avail) if avail else '(none)'}"
        )
    # Prefer highest GW, then lexicographic stamp (second-resolution ids).
    best = max(manuals, key=lambda item: (item.gw, item.checkpoint, item.written_at))
    return best.gw, best.checkpoint


def _resolve_latest_alias(
    official_root: Path, *, season: str, line: str, gw: int | None
) -> tuple[int, str]:
    """Newest pointer of any checkpoint for ``line`` (by written_at)."""
    candidates = _primary_pointer_candidates(
        official_root, season=season, line=line, gw=gw
    )
    if not candidates:
        avail = list_official_availability(official_root, season=season)
        raise OfficialPullError(
            f"no official pointer for season={season} line={line}"
            + (f" gw={gw}" if gw is not None else "")
            + f"; available: {', '.join(avail) if avail else '(none)'}"
        )
    best = max(candidates, key=lambda item: (item.written_at, item.gw, item.checkpoint))
    return best.gw, best.checkpoint


@dataclass(frozen=True)
class _PointerCandidate:
    """One primary-line pointer under ``official/`` for alias resolution."""

    gw: int
    checkpoint: str
    written_at: datetime


def _primary_pointer_candidates(
    official_root: Path, *, season: str, line: str, gw: int | None
) -> list[_PointerCandidate]:
    """List primary-line pointers, optionally filtered to one GW."""
    season_dir = official_root / f"season={season}"
    if not season_dir.is_dir():
        return []
    out: list[_PointerCandidate] = []
    for gw_dir in season_dir.glob("gw=*"):
        m = _GW_RE.match(gw_dir.name)
        if not m or not gw_dir.is_dir():
            continue
        gw_n = int(m.group(1))
        if gw is not None and gw_n != gw:
            continue
        for cp_dir in gw_dir.glob("checkpoint=*"):
            if not cp_dir.is_dir():
                continue
            path = cp_dir / f"line={line}.json"
            if not path.is_file():
                continue
            try:
                pointer = OfficialPointer.model_validate_json(
                    path.read_text(encoding="utf-8")
                )
            except ValueError:
                continue
            out.append(
                _PointerCandidate(
                    gw=gw_n,
                    checkpoint=cp_dir.name.removeprefix("checkpoint="),
                    written_at=pointer.written_at,
                )
            )
    return out


def _primary_line_name() -> str:
    """Lazy load of the production primary line (avoids import cycle with ops)."""
    from fplt.automation.production import load_production_ops

    return load_production_ops().primary_line().line


def mirror_official_index(data_dir: Path, remote: Remote) -> Path:
    """Pull ``official/`` into ``data_dir`` (small JSON index)."""
    dest = data_dir / "official"
    try:
        pull(remote, "official", dest)
    except RemoteError as exc:
        if "directory not found" in str(exc).lower():
            raise OfficialPullError(
                "no official/ prefix in the data bucket yet; available: (none)"
            ) from exc
        raise
    return dest


def infer_official_season(official_root: Path, season: str | None) -> str:
    """Return ``season`` or the max ``season=*`` under ``official_root``."""
    if season is not None:
        return season
    seasons = sorted(
        p.name.removeprefix("season=")
        for p in official_root.glob("season=*")
        if p.is_dir()
    )
    if not seasons:
        raise OfficialPullError("no official/season=* directories found; pass --season")
    return seasons[-1]


@grouped_transfers("pull_official")
def pull_official(
    data_dir: Path,
    remote: Remote,
    *,
    season: str,
    gw: int,
    checkpoint: str = _DEFAULT_CHECKPOINT,
    line: str | None = None,
    run_remotes: Sequence[Remote] = (),
    catalog_loader: Callable[[], pl.DataFrame] | None = None,
) -> OfficialPullResult:
    """Pull one GW's official pointers, runs, and curated UI tables.

    Plan checkpoints (T−24h / T−6h / T−30m) leave a ``PlanCheckpointMarker``
    that names no run. Each is resolved to the newest succeeded plan for the
    line's spec and horizon that finished before the marker was written
    (``resolve_marker_pointer``), and a local ``resolved_line=<line>.json``
    pointer is written beside it so the UI can open that plan.

    Args:
        data_dir: Local data root.
        remote: Data-bucket remote (official index, builds, official runs).
        season: Season label.
        gw: Gameweek.
        checkpoint: Concrete checkpoint id.
        line: Optional single line.
        run_remotes: Extra remotes tried for runs missing from ``remote``
            (the lab bucket holds ad hoc plans a marker may resolve to).
        catalog_loader: Returns ``CatalogRunSchema`` rows; called only when
            a marker needs resolving. Defaults to the remote plan catalog.

    Returns:
        Pull summary.

    Raises:
        OfficialPullError: No pointer, unresolvable marker, or missing run.
    """
    prefix = f"official/season={season}/gw={gw}"
    gw_dir = data_dir / "official" / f"season={season}" / f"gw={gw}"
    written = _safe_pull(remote, prefix, gw_dir)
    remotes = [remote, *run_remotes]
    pointers = _load_pointers(
        gw_dir,
        checkpoint=checkpoint,
        line=line,
        resolve=_MarkerResolver(
            season=season,
            gw=gw,
            loader=catalog_loader or (lambda: _remote_plan_catalog(remotes)),
        ),
    )
    if not pointers:
        raise OfficialPullError(
            f"no official line pointers under {prefix}/checkpoint={checkpoint}"
            + (f"/line={line}" if line else "")
        )
    predict_ids: list[str] = []
    plan_ids: list[str] = []
    for pointer in pointers:
        for run_id in (pointer.predict_run_id, pointer.plan_run_id):
            written += _pull_run(data_dir, remotes, run_id)
        predict_ids.append(pointer.predict_run_id)
        plan_ids.append(pointer.plan_run_id)
    build_ids: list[str] = []
    for predict_id in dict.fromkeys(predict_ids):
        build_id = load_run_manifest(data_dir, predict_id).build_id
        if build_id:
            build_ids.append(build_id)
            written += pull_build(data_dir, remote, build_id, tables=_UI_TABLES)
    result = OfficialPullResult(
        season=season,
        gw=gw,
        checkpoint=checkpoint,
        line=line,
        predict_run_ids=tuple(dict.fromkeys(predict_ids)),
        plan_run_ids=tuple(dict.fromkeys(plan_ids)),
        build_ids=tuple(dict.fromkeys(build_ids)),
        n_written=written,
    )
    logger.info(
        "pulled official season=%s gw=%s predict=%s plan=%s new=%d",
        season,
        gw,
        result.predict_run_ids,
        result.plan_run_ids,
        written,
    )
    return result


def _safe_pull(remote: Remote, prefix: str, dest: Path) -> int:
    try:
        return len(pull(remote, prefix, dest))
    except RemoteError as exc:
        if "directory not found" in str(exc).lower():
            return 0
        raise


def _pull_run(
    data_dir: Path,
    remotes: Sequence[Remote],
    run_id: str,
    *,
    error: type[Exception] = OfficialPullError,
    missing_msg: str | None = None,
) -> int:
    """Pull ``runs/run=<id>`` from the first remote that has it complete.

    Args:
        data_dir: Local data root.
        remotes: Remotes to try in order.
        run_id: Run folder id.
        error: Exception type raised when the run is missing or incomplete.
        missing_msg: Override for the missing-run message.

    Returns:
        Count of newly written local objects.

    Raises:
        error: Run missing from every remote, or present without ``_SUCCESS``.
    """
    dest = run_dir(data_dir, run_id)
    n = 0
    found_incomplete = False
    for remote in remotes:
        try:
            n += len(pull(remote, f"runs/run={run_id}", dest))
        except RemoteError as exc:
            if "directory not found" not in str(exc).lower():
                raise
            continue
        if (dest / "_SUCCESS").is_file():
            return n
        found_incomplete = True
    if found_incomplete:
        raise error(f"run {run_id} is incomplete (missing _SUCCESS)")
    raise error(
        missing_msg
        or (
            f"run {run_id} missing in the data bucket "
            "(referenced by an official pointer)"
        )
    )


@grouped_transfers("pull_run")
def pull_run(
    data_dir: Path,
    remotes: Sequence[Remote],
    run_id: str,
    *,
    with_parent: bool | None = None,
    with_build: bool = True,
    build_remote: Remote | None = None,
) -> RunPullResult:
    """Pull one complete run, optionally its parent predict run and UI tables.

    Tries ``remotes`` in order (data then lab). Only a run with ``_SUCCESS``
    is accepted. ``with_parent`` defaults to on when the pulled run's
    ``run_type`` is ``plan``. Curated builds always come from the data
    bucket (``build_remote`` or the first ``kind="data"`` remote).

    Args:
        data_dir: Local data root.
        remotes: Remotes to try for run folders.
        run_id: Run id under ``runs/run=<id>/``.
        with_parent: Also pull ``parent_run_id``. ``None`` → on for plans.
        with_build: Pull curated manifest + UI tables for each run's
            ``build_id``.
        build_remote: Data-bucket remote for curated tables.

    Returns:
        Pull summary.

    Raises:
        RunPullError: Missing / incomplete run, missing parent, or no data
            remote when ``with_build`` needs curated tables.
        OfficialPullError: Curated build / table missing (via ``pull_build``).
    """
    written = _pull_run(
        data_dir,
        remotes,
        run_id,
        error=RunPullError,
        missing_msg=(
            f"run {run_id} missing in data and lab buckets "
            "(no complete runs/run=<id>/ with _SUCCESS)"
        ),
    )
    manifest = load_run_manifest(data_dir, run_id)
    parent_id: str | None = None
    pull_parent = (
        with_parent if with_parent is not None else manifest.run_type == "plan"
    )
    if pull_parent:
        parent_id = manifest.parent_run_id
        if not parent_id:
            raise RunPullError(
                f"run {run_id} has run_type={manifest.run_type} but no "
                "parent_run_id; cannot --with-parent"
            )
        written += _pull_run(
            data_dir,
            remotes,
            parent_id,
            error=RunPullError,
            missing_msg=(
                f"parent run {parent_id} of {run_id} missing in data and "
                "lab buckets (no complete runs/run=<id>/ with _SUCCESS)"
            ),
        )

    build_ids: list[str] = []
    if with_build:
        data = build_remote or next((r for r in remotes if r.kind == "data"), None)
        if data is None:
            raise RunPullError(
                f"run {run_id}: --with-build needs a data-bucket remote "
                "for curated tables"
            )
        ids_for_build = [run_id]
        if parent_id is not None:
            ids_for_build.append(parent_id)
        for rid in dict.fromkeys(ids_for_build):
            build_id = load_run_manifest(data_dir, rid).build_id
            if build_id:
                build_ids.append(build_id)
                written += pull_build(data_dir, data, build_id, tables=_UI_TABLES)

    result = RunPullResult(
        run_id=run_id,
        parent_run_id=parent_id,
        build_ids=tuple(dict.fromkeys(build_ids)),
        n_written=written,
    )
    logger.info(
        "pulled run=%s parent=%s builds=%s new=%d",
        result.run_id,
        result.parent_run_id,
        result.build_ids,
        written,
    )
    return result


@grouped_transfers("pull_build")
def pull_build(
    data_dir: Path,
    remote: Remote,
    build_id: str,
    *,
    tables: frozenset[str] | None = None,
) -> int:
    """Pull one curated build manifest and its table sha files.

    The manifest and the selected sha files are one ``rclone copy``. When
    the manifest is not already local and the remote is not a local
    directory, the manifest is fetched first so the sha list is known; the
    sha files still go in that one copy, not one copy per table.

    Args:
        data_dir: Local data root.
        remote: Data-bucket remote.
        build_id: Curated build id.
        tables: Optional allow-list of table names. ``None`` pulls every table
            named in the manifest (incremental curate / #345). Official UI
            pulls pass the UI subset.

    Returns:
        Count of newly written local objects.

    Raises:
        OfficialPullError: Manifest or a required table sha is missing remotely.
        RemoteError: rclone failed for a reason other than a missing object
            (including an immutable local/remote mismatch).
    """
    curated = curated_root(data_dir)
    manifest_path = build_manifest_path(data_dir, build_id)
    manifest_rel = manifest_path.relative_to(curated).as_posix()
    had_manifest = manifest_path.is_file()
    manifest = _peek_build_manifest(data_dir, remote, build_id)
    fetched_manifest = False
    if manifest is None:
        pull_files(remote, "curated", curated, [manifest_rel])
        if not manifest_path.is_file():
            raise OfficialPullError(
                f"curated build {build_id} missing in the data bucket"
            )
        manifest = load_build_manifest(data_dir, build_id)
        fetched_manifest = True
    selected = [
        (name, entry.sha)
        for name, entry in manifest.tables.items()
        if tables is None or name in tables
    ]
    if fetched_manifest and not selected:
        return int(not had_manifest)
    rels = [
        manifest_rel,
        *(
            table_sha_path(data_dir, name, sha).relative_to(curated).as_posix()
            for name, sha in selected
        ),
    ]
    had_table = {
        (name, sha): table_sha_path(data_dir, name, sha).is_file()
        for name, sha in selected
    }
    try:
        pull_files(remote, "curated", curated, rels)
    except RemoteError as exc:
        _raise_if_build_incomplete(data_dir, build_id, selected, exc)
        raise
    _raise_if_build_incomplete(data_dir, build_id, selected, None)
    n = int(not had_manifest)
    n += sum(1 for present in had_table.values() if not present)
    return n


def _local_bucket_dir(remote: Remote) -> Path | None:
    """Return the bucket root when ``remote.target`` is a local directory."""
    target = remote.target
    # rclone remote syntax is ``name:path``. A local path has no such prefix.
    if not target.startswith("/") and ":" in target.split("/", 1)[0]:
        return None
    path = Path(target)
    return path if path.is_dir() else None


def _peek_build_manifest(
    data_dir: Path, remote: Remote, build_id: str
) -> BuildManifest | None:
    """Read a build manifest already on disk, without starting rclone.

    Prefers the local mirror. Otherwise reads it from a local-directory
    bucket (the e2e stand-in for R2) so the sha list is known before the
    single copy. An object remote (``fplt:bucket``) returns ``None``.
    """
    local = build_manifest_path(data_dir, build_id)
    if local.is_file():
        return BuildManifest.model_validate_json(local.read_text(encoding="utf-8"))
    root = _local_bucket_dir(remote)
    if root is None:
        return None
    remote_path = root / "curated" / "builds" / f"build={build_id}.json"
    if not remote_path.is_file():
        return None
    return BuildManifest.model_validate_json(remote_path.read_text(encoding="utf-8"))


def _raise_if_build_incomplete(
    data_dir: Path,
    build_id: str,
    selected: list[tuple[str, str]],
    exc: RemoteError | None,
) -> None:
    """Raise ``OfficialPullError`` when a required build object is absent.

    A present file with ``exc`` set is left for the caller to re-raise
    (immutable mismatch and other rclone failures).
    """
    if not build_manifest_path(data_dir, build_id).is_file():
        err = OfficialPullError(f"curated build {build_id} missing in the data bucket")
        if exc is not None:
            raise err from exc
        raise err
    for name, sha in selected:
        if not table_sha_path(data_dir, name, sha).is_file():
            err = OfficialPullError(
                f"curated table {name} sha={sha} missing for build {build_id}"
            )
            if exc is not None:
                raise err from exc
            raise err


def _load_pointers(
    gw_dir: Path,
    *,
    checkpoint: str,
    line: str | None,
    resolve: Callable[[PlanCheckpointMarker], OfficialPointer],
) -> list[OfficialPointer]:
    """Read line pointers; resolve plan-checkpoint markers and cache them."""
    cp_dir = gw_dir / f"checkpoint={checkpoint}"
    if not cp_dir.is_dir():
        return []
    paths = (
        [cp_dir / f"line={line}.json"]
        if line is not None
        else sorted(cp_dir.glob("line=*.json"))
    )
    out: list[OfficialPointer] = []
    for path in paths:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        try:
            out.append(OfficialPointer.model_validate_json(text))
            continue
        except ValueError:
            pass
        try:
            marker = PlanCheckpointMarker.model_validate_json(text)
        except ValueError as exc:
            raise OfficialPullError(
                f"{path} is neither an official pointer nor a plan-checkpoint "
                f"marker: {exc}"
            ) from exc
        pointer = resolve(marker)
        resolved_pointer_path(path).write_text(
            pointer.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        out.append(pointer)
    return out


def resolved_pointer_path(marker_path: Path) -> Path:
    """Local path of the resolved pointer cached beside a plan-checkpoint marker."""
    return marker_path.with_name(RESOLVED_PREFIX + marker_path.name)


def resolve_marker_pointer(
    catalog: pl.DataFrame,
    marker: PlanCheckpointMarker,
    *,
    season: str,
    gw: int,
    spec: str,
    horizon: int,
    role: str,
    squad_mode: str,
) -> OfficialPointer:
    """Name the plan a plan-checkpoint marker stood for.

    ``plan_deadline`` marks the checkpoint done when any plan for the
    deadline exists, so the plan it stood for is the newest succeeded plan
    for the marker's line at ``horizon`` that finished before the marker was
    written. Matching is on ``line``, not ``spec``: a production flip keeps
    the line name but changes its spec, and a marker written before the flip
    stood for the old spec's plan. Rows without a ``line`` fall back to
    ``spec``. The predict run is the plan's ``parent_run_id``.

    Args:
        catalog: ``CatalogRunSchema`` rows (both buckets).
        marker: The marker to resolve.
        season: Season label.
        gw: Gameweek.
        spec: The line's current spec name (fallback for rows with no line).
        horizon: The line's plan horizon.
        role: The line's role, copied onto the pointer.
        squad_mode: The line's squad mode, copied onto the pointer.

    Returns:
        A pointer with the marker's ``written_at``.

    Raises:
        OfficialPullError: No matching plan with a predict parent.
    """
    cutoff = marker.written_at.astimezone(UTC)
    if catalog.is_empty():
        plans = catalog
    else:
        dtype = catalog.schema["finished_at"]
        naive = isinstance(dtype, pl.Datetime) and dtype.time_zone is None
        finished = (
            pl.col("finished_at").dt.replace_time_zone("UTC")
            if naive
            else pl.col("finished_at").dt.convert_time_zone("UTC")
        )
        plans = catalog.filter(
            (pl.col("run_type") == "plan")
            & (pl.col("status") == "succeeded")
            & (
                (pl.col("line") == marker.line)
                | (pl.col("line").is_null() & (pl.col("spec_label") == spec))
            )
            & (pl.col("as_of_season") == season)
            & (pl.col("as_of_gw") == gw)
            & (pl.coalesce("plan_horizon", "horizon") == horizon)
            & pl.col("parent_run_id").is_not_null()
            & (finished <= pl.lit(cutoff))
        ).sort("finished_at", "run_id")
    if plans.is_empty():
        raise OfficialPullError(
            f"cannot resolve {marker.checkpoint} marker for line={marker.line}: "
            f"no succeeded h{horizon} plan for that line for {season} GW{gw} finished "
            f"before {cutoff.isoformat()} in the run catalog"
        )
    row = plans.row(-1, named=True)
    return OfficialPointer(
        predict_run_id=str(row["parent_run_id"]),
        plan_run_id=str(row["run_id"]),
        role=role,  # type: ignore[arg-type]
        squad_mode=squad_mode,  # type: ignore[arg-type]
        written_at=marker.written_at,
    )


@dataclass
class _MarkerResolver:
    """Resolve markers against the production lines and a lazily loaded catalog."""

    season: str
    gw: int
    loader: Callable[[], pl.DataFrame]
    _catalog: pl.DataFrame | None = None

    def __call__(self, marker: PlanCheckpointMarker) -> OfficialPointer:
        from fplt.automation.production import load_production_ops

        lines = {entry.line: entry for entry in load_production_ops().lines}
        entry = lines.get(marker.line)
        if entry is None:
            raise OfficialPullError(
                f"cannot resolve {marker.checkpoint} marker: line={marker.line} "
                "is not in configs/ops/production.yaml"
            )
        if self._catalog is None:
            self._catalog = self.loader()
        return resolve_marker_pointer(
            self._catalog,
            marker,
            season=self.season,
            gw=self.gw,
            spec=entry.spec,
            horizon=entry.horizon,
            role=entry.role,
            squad_mode=entry.squad_mode,
        )


def _remote_plan_catalog(remotes: Sequence[Remote]) -> pl.DataFrame:
    """Union the run catalogs of ``remotes`` (lazy import: avoids a cycle)."""
    from fplt.automation.plan_index import fetch_remote_plan_catalog

    return fetch_remote_plan_catalog(remotes=remotes)
