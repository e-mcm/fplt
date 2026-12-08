"""Write-once analytic runs under ``runs/run=<run_id>/``.

``RunWriter`` mints a sortable ``run_id``, writes ``manifest.json`` first with
``status=running``, accepts parquet tables, then finishes with the final
manifest and ``_SUCCESS`` (or ``status=failed`` without the marker). When a
curated build is present locally, the manifest records its ``build_id``;
``raw_manifest_hash`` and staged digests remain for migration / debug.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import secrets
import shutil
import subprocess
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Self, cast

import polars as pl

from fplt.backtest.produce_ledger import hash_staged_data, uv_lock_sha256
from fplt.models.spec import ModelSpec, git_sha
from fplt.models.spec_identity import spec_hash, write_resolved_spec
from fplt.schemas.manifests import (
    AsOfDeadline,
    RunKind,
    RunManifest,
    RunMode,
    RunStatus,
    RunType,
    SquadMode,
)
from fplt.types import GWKey
from fplt.utils.frames import require_not_none
from fplt.utils.process import run_command

logger = logging.getLogger(__name__)

# Manifest tag naming required inputs absent from the run's build (B1).
MISSING_INPUTS_TAG = "missing_inputs"
# Manifest tag marking where a run's rows come from (#40). ``replay`` runs
# re-predict a past GW from a PIT view after the fact; readers must never
# count them as live. A tag, not a field: ``RunManifest`` is ``extra="forbid"``.
SOURCE_TAG = "source"
REPLAY_SOURCE = "replay"
# Inputs present but less informed than live (e.g. replay player_status
# without FPL news / chance flags, #40).
DEGRADED_INPUTS_TAG = "degraded_inputs"

_SUCCESS = "_SUCCESS"
_MANIFEST = "manifest.json"
_RUN_ID_RE_PREFIX = "r_"


class RunExistsError(FileExistsError):
    """Raised when a run directory already exists (write-once)."""


def mint_run_id(*, when: datetime | None = None, suffix: str | None = None) -> str:
    """Mint a time-sortable globally unique run id.

    Format: ``r_<YYYYMMDDTHHMMSSZ>_<6 hex>`` (UTC timestamp + random entropy).

    Args:
        when: Timestamp embedded in the id. Defaults to now (UTC).
        suffix: Optional 6-character hex. Drawn randomly when omitted.

    Returns:
        A new ``run_id`` string.
    """
    moment = when if when is not None else datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    else:
        moment = moment.astimezone(UTC)
    stamp = moment.strftime("%Y%m%dT%H%M%SZ")
    entropy = suffix if suffix is not None else secrets.token_hex(3)
    if len(entropy) != 6 or any(c not in "0123456789abcdef" for c in entropy):
        raise ValueError(
            f"run_id suffix must be 6 lowercase hex chars, got {entropy!r}"
        )
    return f"{_RUN_ID_RE_PREFIX}{stamp}_{entropy}"


def run_dir(data_dir: Path, run_id: str) -> Path:
    """Local path for one run folder: ``data_dir/runs/run=<run_id>/``."""
    return data_dir / "runs" / f"run={run_id}"


def list_succeeded_predict_run_ids(data_dir: Path) -> list[str]:
    """Sorted run ids with ``_SUCCESS`` and a player-fixture predictions table.

    Args:
        data_dir: Local data root containing ``runs/``.

    Returns:
        Run ids in directory order (sortable ``run_id`` ascending).
    """
    root = data_dir / "runs"
    if not root.is_dir():
        return []
    ids: list[str] = []
    for path in sorted(root.glob("run=*")):
        if not path.is_dir():
            continue
        if not (path / _SUCCESS).is_file():
            continue
        pred = path / "predictions" / "player_fixture.parquet"
        if not pred.is_file():
            continue
        ids.append(path.name.removeprefix("run="))
    return ids


def hash_raw_manifest(data_dir: Path) -> str:
    """SHA-256 of the sorted ``(relpath, size)`` list under ``data_dir/raw/``.

    Matches the build-manifest convention in ``fplt-data-model.md`` §3.2:
    raw is write-once, so path plus size identifies each capture. An empty or
    missing ``raw/`` hashes the empty list.
    """
    raw_root = data_dir / "raw"
    lines: list[str] = []
    if raw_root.is_dir():
        for path in sorted(p for p in raw_root.rglob("*") if p.is_file()):
            rel = path.relative_to(raw_root).as_posix()
            lines.append(f"{rel}\t{path.stat().st_size}")
    payload = "\n".join(lines).encode()
    return hashlib.sha256(payload).hexdigest()


def detect_host() -> str:
    """Host label for the run manifest (``FPLT_HOST`` or ``unknown``)."""
    return os.environ.get("FPLT_HOST", "").strip() or "unknown"


def fplt_mc_version() -> str | None:
    """Installed ``fplt-mc`` version, or ``None`` when the package is absent."""
    try:
        return version("fplt-mc")
    except PackageNotFoundError:
        return None


def _git_is_dirty(*, cwd: Path | None = None) -> bool:
    """Return whether the working tree has uncommitted changes."""
    try:
        completed = run_command(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
            cwd=cwd,
        )
    except (OSError, subprocess.CalledProcessError):
        return False
    return bool(completed.stdout.strip())


def _aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


class RunWriter:
    """Context manager that writes one immutable run folder.

    On enter: refuse an existing ``run=<id>/``, create the directory, write
    ``manifest.json`` with ``status=running``. On clean exit: rewrite the
    manifest as ``succeeded`` and touch ``_SUCCESS``. On exception: rewrite as
    ``failed`` without ``_SUCCESS``. Tables are write-once inside the folder.
    """

    def __init__(
        self,
        data_dir: Path,
        *,
        kind: RunKind,
        mode: RunMode,
        run_type: RunType,
        spec_hash: str,
        spec_label: str,
        model_id: str,
        as_of: list[AsOfDeadline],
        horizon: int,
        purpose: str = "",
        plan_horizon: int | None = None,
        parent_run_id: str | None = None,
        seeds: dict[str, int] | None = None,
        config_hashes: dict[str, str] | None = None,
        tags: dict[str, str] | None = None,
        run_id: str | None = None,
        code_sha: str | None = None,
        code_dirty: bool | None = None,
        lockfile_hash: str | None = None,
        host: str | None = None,
        raw_manifest_hash: str | None = None,
        staged_digests: dict[str, str] | None = None,
        build_id: str | None = None,
        fp: str | None = None,
        started_at: datetime | None = None,
        experiment_id: str | None = None,
        arm: str | None = None,
        auto_build_id: bool = True,
        line: str | None = None,
        squad_mode: SquadMode | None = None,
        prev_run_id: str | None = None,
        checkpoint: str | None = None,
        prod_tag: str | None = None,
    ) -> None:
        """Build a writer; the folder is created only on ``__enter__``.

        Args:
            data_dir: Local data root (``$FPLT_DATA_DIR``).
            kind: Official / adhoc / experiment / benchmark.
            mode: Live or backtest.
            run_type: Predict, plan, eval, or component (#405).
            spec_hash: ``fplt.models.spec_identity.spec_hash`` digest.
            spec_label: Human label (usually the ModelSpec name).
            model_id: Existing model id (compatibility).
            as_of: Deadlines this run covers.
            horizon: Prediction / plan horizon length.
            purpose: Free-text purpose.
            plan_horizon: Required when ``run_type="plan"``.
            parent_run_id: Predict run a plan reads, when known.
            seeds: Recorded RNG seeds.
            config_hashes: Extra config digests (scoring, ops, …).
            tags: Arbitrary string tags.
            run_id: Optional fixed id (tests). Minted when omitted.
            code_sha: Git HEAD; defaults to ``git_sha()``.
            code_dirty: Working-tree dirty flag; defaults to ``_git_is_dirty()``.
            lockfile_hash: ``uv.lock`` digest; defaults to ``uv_lock_sha256()``.
            host: Manifest host label; defaults to ``detect_host()``.
            raw_manifest_hash: Override; defaults to ``hash_raw_manifest``.
            staged_digests: Override; defaults to ``hash_staged_data``.
            build_id: Curated build id. When ``auto_build_id`` is true and this
                is ``None``, defaults to ``latest_build_id``; when
                ``auto_build_id`` is false, ``None`` is stored as-is.
            fp: Run identity fingerprint (#346). Written to the manifest and,
                on success, to ``runs/by_fp/fp=<fp>.json``.
            started_at: Manifest start time; defaults to now (UTC).
            experiment_id: Owning experiment when ``kind="experiment"``.
            arm: Arm name within that experiment (control / treatment / …).
            auto_build_id: Resolve ``latest_build_id`` when ``build_id`` is None.
            line: Official line name (B12), or ``None``.
            squad_mode: ``real`` / ``virtual`` for official plan runs.
            prev_run_id: Prior virtual-line plan run, when chaining.
            checkpoint: Ops checkpoint label (e.g. ``T-90m``).
            prod_tag: Moving ops tag label when running from ``prod``; defaults
                to ``FPLT_PROD_TAG`` when set (ops-04).
        """
        self.data_dir = data_dir
        self.run_id = run_id if run_id is not None else mint_run_id()
        self._kind: RunKind = kind
        self._mode: RunMode = mode
        self._run_type: RunType = run_type
        self._spec_hash = spec_hash
        self._spec_label = spec_label
        self._model_id = model_id
        self._as_of = list(as_of)
        self._horizon = horizon
        self._purpose = purpose
        self._plan_horizon = plan_horizon
        self._parent_run_id = parent_run_id
        self._seeds = dict(seeds or {})
        self._config_hashes = dict(config_hashes or {})
        self._tags = dict(tags or {})
        self._code_sha = code_sha if code_sha is not None else git_sha()
        self._code_dirty = code_dirty if code_dirty is not None else _git_is_dirty()
        self._lockfile_hash = (
            lockfile_hash if lockfile_hash is not None else uv_lock_sha256()
        )
        self._host = host if host is not None else detect_host()
        self._raw_manifest_hash = (
            raw_manifest_hash
            if raw_manifest_hash is not None
            else hash_raw_manifest(data_dir)
        )
        self._staged_digests = (
            dict(staged_digests)
            if staged_digests is not None
            else hash_staged_data(data_dir)
        )
        if build_id is not None:
            self._build_id: str | None = build_id
        elif auto_build_id:
            # Lazy import avoids a circular import at module load
            # (builds → runs.hash_raw_manifest).
            from fplt.store.builds import latest_build_id

            self._build_id = latest_build_id(data_dir)
        else:
            self._build_id = None
        self._fp = fp
        self._started_at = _aware(
            started_at if started_at is not None else datetime.now(UTC)
        )
        self._experiment_id = experiment_id
        self._arm = arm
        self._line = line
        self._squad_mode: SquadMode | None = squad_mode
        self._prev_run_id = prev_run_id
        self._checkpoint = checkpoint
        if prod_tag is not None:
            self._prod_tag: str | None = prod_tag
        else:
            from fplt.automation.release import resolve_prod_tag_label

            self._prod_tag = resolve_prod_tag_label()
        self._fplt_mc_version = fplt_mc_version()
        self._manifest: RunManifest | None = None
        self._finalized = False
        self._entered = False
        self._log_context_token: object | None = None
        self._run_log_handler: object | None = None

    @property
    def path(self) -> Path:
        """Directory for this run."""
        return run_dir(self.data_dir, self.run_id)

    @property
    def manifest(self) -> RunManifest:
        """Current on-disk manifest (running or final)."""
        if self._manifest is None:
            raise RuntimeError("RunWriter has not been entered")
        return self._manifest

    def __enter__(self) -> Self:
        """Create the run folder and write the running manifest."""
        if self.path.exists():
            raise RunExistsError(f"run already exists: {self.path}")
        self.path.mkdir(parents=True, exist_ok=False)
        self._manifest = self._build_manifest(status="running", finished_at=None)
        self._write_manifest(self._manifest)
        self._entered = True
        self._bind_log_context()
        logger.info(
            "run started run_id=%s kind=%s run_type=%s path=%s",
            self.run_id,
            self._kind,
            self._run_type,
            self.path,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: object,
    ) -> None:
        """Finalize as succeeded or failed; never suppress the exception."""
        del tb
        try:
            if not self._entered or self._finalized:
                return None
            if exc_type is not None:
                self._finalize("failed")
            else:
                self._finalize("succeeded")
            return None
        finally:
            self._unbind_log_context()

    def write_parquet(self, relative: str, frame: pl.DataFrame) -> Path:
        """Write ``frame`` once under the run directory.

        Args:
            relative: Path relative to the run folder (e.g.
                ``predictions/player_fixture.parquet``).
            frame: Table to persist.

        Returns:
            Absolute path written.

        Raises:
            RuntimeError: The writer is not open or already finalized.
            FileExistsError: That relative path was already written.
            ValueError: ``relative`` escapes the run directory.
        """
        self._require_open()
        dest = self._resolve(relative)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(dest)
        return dest

    def write_text(self, relative: str, text: str) -> Path:
        """Write a UTF-8 text file (e.g. ``report.md``) once under the run.

        Args:
            relative: Path relative to the run folder.
            text: File contents.

        Returns:
            Absolute path written.

        Raises:
            RuntimeError: The writer is not open or already finalized.
            FileExistsError: That relative path was already written.
            ValueError: ``relative`` escapes the run directory.
        """
        self._require_open()
        dest = self._resolve(relative)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text, encoding="utf-8")
        return dest

    def write_json(self, relative: str, payload: object) -> Path:
        """Write a JSON document once under the run directory.

        Args:
            relative: Path relative to the run folder.
            payload: JSON-serialisable value.

        Returns:
            Absolute path written.
        """
        self._require_open()
        dest = self._resolve(relative)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(payload, sort_keys=True, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        return dest

    def copy_file(self, relative: str, source: Path) -> Path:
        """Copy ``source`` once under the run directory.

        Args:
            relative: Path relative to the run folder.
            source: Existing file to copy.

        Returns:
            Absolute path written.

        Raises:
            FileNotFoundError: ``source`` is missing.
            FileExistsError: That relative path was already written.
        """
        self._require_open()
        if not source.is_file():
            raise FileNotFoundError(source)
        dest = self._resolve(relative)
        if dest.exists():
            raise FileExistsError(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        return dest

    def succeed(self) -> RunManifest:
        """Mark the run succeeded and write ``_SUCCESS`` (idempotent)."""
        return self._finalize("succeeded")

    def fail(self) -> RunManifest:
        """Mark the run failed without writing ``_SUCCESS`` (idempotent)."""
        return self._finalize("failed")

    def _finalize(self, status: RunStatus) -> RunManifest:
        if self._finalized:
            return require_not_none(self._manifest, what="manifest")
        self._require_open()
        finished = datetime.now(UTC)
        self._manifest = self._build_manifest(status=status, finished_at=finished)
        self._write_manifest(self._manifest)
        if status == "succeeded":
            (self.path / _SUCCESS).write_text("", encoding="utf-8")
            # Lazy import: catalog depends on run paths; avoid a cycle.
            from fplt.store.catalog import write_run_inbox_row

            write_run_inbox_row(self.data_dir, self._manifest)
            if self._fp is not None:
                from fplt.store.fingerprint import write_fp_index

                try:
                    write_fp_index(self.data_dir, self._fp, self.run_id)
                except FileExistsError:
                    logger.info(
                        "by_fp already present for fp=%s run_id=%s",
                        self._fp[:12],
                        self.run_id,
                    )
        self._finalized = True
        logger.info(
            "run finished run_id=%s status=%s",
            self.run_id,
            status,
        )
        return self._manifest

    def _bind_log_context(self) -> None:
        """Set contextvars identity and tee INFO+ into ``logs/run.log.jsonl``."""
        from fplt.utils.logging import RUN_LOG_RELATIVE, attach_run_log, set_log_context

        season: str | None = None
        gw: int | None = None
        if self._as_of:
            season = self._as_of[0].season
            gw = self._as_of[0].gw
        self._log_context_token = set_log_context(
            run_id=self.run_id,
            experiment_id=self._experiment_id,
            checkpoint=self._checkpoint,
            line=self._line,
            spec=self._spec_label,
            season=season,
            gw=gw,
        )
        self._run_log_handler = attach_run_log(self.path / RUN_LOG_RELATIVE)

    def _unbind_log_context(self) -> None:
        """Detach the run log tee and restore the prior log context."""
        from fplt.utils.logging import detach_run_log, reset_log_context

        handler = self._run_log_handler
        self._run_log_handler = None
        detach_run_log(handler)  # type: ignore[arg-type]
        token = self._log_context_token
        self._log_context_token = None
        if token is not None:
            reset_log_context(token)  # type: ignore[arg-type]

    def _build_manifest(
        self,
        *,
        status: RunStatus,
        finished_at: datetime | None,
    ) -> RunManifest:
        return RunManifest(
            run_id=self.run_id,
            kind=self._kind,
            mode=self._mode,
            purpose=self._purpose,
            experiment_id=self._experiment_id,
            arm=self._arm,
            run_type=self._run_type,
            spec_hash=self._spec_hash,
            spec_label=self._spec_label,
            model_id=self._model_id,
            config_hashes=self._config_hashes,
            line=self._line,
            plan_horizon=self._plan_horizon,
            squad_mode=self._squad_mode,
            prev_run_id=self._prev_run_id,
            code_sha=self._code_sha,
            code_dirty=self._code_dirty,
            prod_tag=self._prod_tag,
            fplt_mc_version=self._fplt_mc_version,
            lockfile_hash=self._lockfile_hash,
            build_id=self._build_id,
            fp=self._fp,
            raw_manifest_hash=self._raw_manifest_hash,
            staged_digests=self._staged_digests,
            as_of=self._as_of,
            horizon=self._horizon,
            checkpoint=self._checkpoint,
            seeds=self._seeds,
            host=self._host,
            started_at=self._started_at,
            finished_at=finished_at,
            status=status,
            parent_run_id=self._parent_run_id,
            tags=self._tags,
        )

    def _write_manifest(self, manifest: RunManifest) -> None:
        path = self.path / _MANIFEST
        path.write_text(
            manifest.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )

    def _resolve(self, relative: str) -> Path:
        cleaned = relative.strip().lstrip("/")
        if not cleaned or cleaned == _MANIFEST or cleaned == _SUCCESS:
            raise ValueError(f"reserved or empty run path: {relative!r}")
        dest = (self.path / cleaned).resolve()
        if not dest.is_relative_to(self.path.resolve()):
            raise ValueError(f"path escapes run directory: {relative!r}")
        return dest

    def _require_open(self) -> None:
        if not self._entered:
            raise RuntimeError("RunWriter must be entered before writing")
        if self._finalized:
            raise RuntimeError(f"run {self.run_id} is already finalized")


def _seed_from_spec(spec: ModelSpec) -> dict[str, int]:
    raw = spec.params.get("seed", 0)
    try:
        return {"base": int(raw)}
    except (TypeError, ValueError):
        return {"base": 0}


def missing_build_inputs(
    data_dir: Path, spec: ModelSpec, build_id: str | None
) -> list[str]:
    """Return ``required_tables(spec)`` absent from a curated build, sorted.

    A run still goes ahead when inputs are missing (features see empty
    tables and degrade); this only makes the gap visible on its manifest.

    Args:
        data_dir: Local data root.
        spec: Model the run uses.
        build_id: Build the run reads; ``None`` means ``latest_build_id``.

    Returns:
        Missing table names; empty when no build (or its manifest) is local.
    """
    from fplt.store.builds import latest_build_id, load_build_manifest
    from fplt.store.fingerprint import required_tables

    resolved = build_id if build_id is not None else latest_build_id(data_dir)
    if resolved is None:
        return []
    try:
        manifest = load_build_manifest(data_dir, resolved)
    except FileNotFoundError:
        return []
    return sorted(required_tables(spec) - set(manifest.tables))


def _with_missing_inputs(
    data_dir: Path,
    spec: ModelSpec,
    build_id: str | None,
    tags: dict[str, str] | None,
    kind: RunKind,
) -> dict[str, str]:
    """Return ``tags`` plus ``missing_inputs`` when the build lacks inputs.

    Official runs never get it: the F6 slate gate (design §5.2) fails a
    missing declared source instead of running degraded.
    """
    out = dict(tags or {})
    if kind == "official":
        return out
    missing = missing_build_inputs(data_dir, spec, build_id)
    if missing:
        logger.warning(
            "spec %s: required inputs missing from build: %s",
            spec.name,
            ", ".join(missing),
        )
        out[MISSING_INPUTS_TAG] = ",".join(missing)
    return out


def write_predict_run(
    data_dir: Path,
    *,
    spec: ModelSpec,
    as_of: GWKey,
    deadline_utc: datetime,
    horizon: int,
    frame: pl.DataFrame,
    kind: RunKind = "adhoc",
    purpose: str = "",
    checkpoint: str | None = None,
    components_for_run_id: object | None = None,
    points_pmf_for_run_id: object | None = None,
    build_id: str | None = None,
    fp: str | None = None,
    prod_tag: str | None = None,
    mode: RunMode = "live",
    tags: dict[str, str] | None = None,
) -> RunManifest:
    """Write a predict table into a new run folder under ``runs/``.

    Persists the resolved spec under ``specs/sha=<spec_hash>.json``. When
    ``components_for_run_id`` is a callable ``(run_id) -> RunComponentTables |
    None``, layered §3.1 tables are written after the run id is minted;
    opaque models pass ``None``. When ``points_pmf_for_run_id`` is a callable
    ``(run_id) -> (points_pmf, points_pmf_gw)``, official points distributions
    are written (data model §3.3).

    Args:
        data_dir: Local data root.
        spec: Model that produced ``frame``.
        as_of: Deadline predicted from.
        deadline_utc: That deadline's UTC timestamp.
        horizon: Horizon length passed to predict.
        frame: ``PredictionSchema`` rows.
        kind: Run kind (default adhoc for local CLI).
        purpose: Free-text purpose.
        checkpoint: Ops checkpoint label (e.g. ``T-90m``) for official runs.
        components_for_run_id: Optional builder stamped with ``writer.run_id``.
        points_pmf_for_run_id: Optional official PMF builder.
        build_id: Curated build id for the manifest (#346).
        fp: Run fingerprint for skip-if-done (#346).
        prod_tag: Moving ops tag label when known.
        mode: ``live`` (default) or ``backtest`` for a post-GW replay (#40).
        tags: Optional manifest tags (e.g. ``source=replay``).

    Returns:
        The succeeded ``RunManifest``; unless ``kind="official"``, its
        ``missing_inputs`` tag lists required tables absent from the build
        (``missing_build_inputs``).
    """
    digest = spec_hash(spec)
    write_resolved_spec(data_dir, spec)
    deadline = AsOfDeadline(
        season=as_of.season, gw=as_of.gw, deadline_utc=_aware(deadline_utc)
    )
    with RunWriter(
        data_dir,
        kind=kind,
        mode=mode,
        run_type="predict",
        spec_hash=digest,
        spec_label=spec.name,
        model_id=spec.model_id,
        as_of=[deadline],
        horizon=horizon,
        purpose=purpose or f"predict {spec.name} {as_of.season} gw{as_of.gw}",
        seeds=_seed_from_spec(spec),
        checkpoint=checkpoint,
        build_id=build_id,
        fp=fp,
        prod_tag=prod_tag,
        auto_build_id=build_id is None,
        tags=_with_missing_inputs(data_dir, spec, build_id, tags, kind),
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", frame)
        _write_component_tables(writer, components_for_run_id)
        _write_points_pmf_tables(writer, points_pmf_for_run_id)
    _push_if_configured(data_dir, writer.run_id)
    return writer.manifest


def is_replay_run(manifest: RunManifest) -> bool:
    """Return True when ``manifest`` is a post-GW replay run (#40).

    Replay runs carry the ``source=replay`` tag; readers use this to keep
    them out of live-only aggregates (line comparison, scorecard).
    """
    return manifest.tags.get(SOURCE_TAG) == REPLAY_SOURCE


def _write_component_tables(
    writer: RunWriter, components_for_run_id: object | None
) -> None:
    """Persist §3.1 component parquets from an optional ``run_id`` builder."""
    if components_for_run_id is None or not callable(components_for_run_id):
        return
    components = components_for_run_id(writer.run_id)
    if components is None:
        return
    minutes = getattr(components, "minutes", None)
    scoreline = getattr(components, "scoreline", None)
    involvement = getattr(components, "involvement", None)
    if minutes is None or scoreline is None or involvement is None:
        return
    writer.write_parquet("predictions/components/minutes.parquet", minutes)
    writer.write_parquet("predictions/components/scoreline.parquet", scoreline)
    writer.write_parquet("predictions/components/involvement.parquet", involvement)
    _write_full_component_outputs(writer, components)


_FULL_OUTPUT_TABLES: tuple[tuple[str, str], ...] = (
    ("scoreline_pmf", "predictions/components/scoreline_pmf.parquet"),
    ("minutes_pmf", "predictions/components/minutes_pmf.parquet"),
    ("other", "predictions/components/other.parquet"),
)


def _write_full_component_outputs(writer: RunWriter, components: object) -> None:
    """Persist the full-fidelity component outputs (#523), never raising.

    Strictly additive: any failure is logged at WARNING and swallowed so the
    official slate never fails or waits on these tables.
    """
    for attr, rel in _FULL_OUTPUT_TABLES:
        frame = getattr(components, attr, None)
        if not isinstance(frame, pl.DataFrame):
            continue
        try:
            writer.write_parquet(rel, frame)
        except Exception:  # noqa: BLE001 - additive tables must not fail a run
            logger.warning("could not write %s for run %s", rel, writer.run_id)


def _write_points_pmf_tables(
    writer: RunWriter, points_pmf_for_run_id: object | None
) -> None:
    """Persist official ``points_pmf`` / ``points_pmf_gw`` from a run_id builder."""
    if points_pmf_for_run_id is None or not callable(points_pmf_for_run_id):
        return
    raw: object = points_pmf_for_run_id(writer.run_id)
    if not isinstance(raw, tuple):
        return
    typed = cast(tuple[object, ...], raw)
    if len(typed) != 2:
        return
    fixture_pmf = typed[0]
    gw_pmf = typed[1]
    if not isinstance(fixture_pmf, pl.DataFrame) or not isinstance(
        gw_pmf, pl.DataFrame
    ):
        return
    writer.write_parquet("predictions/points_pmf.parquet", fixture_pmf)
    writer.write_parquet("predictions/points_pmf_gw.parquet", gw_pmf)


def write_plan_run(
    data_dir: Path,
    *,
    spec: ModelSpec,
    as_of: GWKey,
    deadline_utc: datetime,
    horizon: int,
    frame: pl.DataFrame,
    kind: RunKind = "adhoc",
    purpose: str = "",
    parent_run_id: str | None = None,
    checkpoint: str | None = None,
    line: str | None = None,
    squad_mode: SquadMode | None = None,
    build_id: str | None = None,
    fp: str | None = None,
    prod_tag: str | None = None,
    tags: dict[str, str] | None = None,
    report_md: str | None = None,
) -> RunManifest:
    """Write a plan table into a new run folder under ``runs/``.

    Args:
        data_dir: Local data root.
        spec: Model whose predictions fed the plan.
        as_of: Deadline planned from.
        deadline_utc: That deadline's UTC timestamp.
        horizon: Plan horizon (also ``plan_horizon`` on the manifest).
        frame: ``PlanSchema`` rows.
        kind: Run kind (default adhoc).
        purpose: Free-text purpose.
        parent_run_id: Optional predict run this plan reads.
        checkpoint: Ops checkpoint label for official runs.
        line: Official line name when ``kind="official"``.
        squad_mode: ``real`` / ``virtual`` for official plan runs.
        build_id: Curated build id for the manifest (#346).
        fp: Run fingerprint for skip-if-done (#346).
        prod_tag: Moving ops tag label when known.
        tags: Optional manifest tags (e.g. ``squad_source=public``).
        report_md: Optional plan report, written as ``report.md`` in the run
            (readers use ``fplt.store.plan_runs``, not ``plans/``).

    Returns:
        The succeeded ``RunManifest``; unless ``kind="official"``, its
        ``missing_inputs`` tag lists required tables absent from the build
        (``missing_build_inputs``).
    """
    digest = spec_hash(spec)
    write_resolved_spec(data_dir, spec)
    deadline = AsOfDeadline(
        season=as_of.season, gw=as_of.gw, deadline_utc=_aware(deadline_utc)
    )
    with RunWriter(
        data_dir,
        kind=kind,
        mode="live",
        run_type="plan",
        spec_hash=digest,
        spec_label=spec.name,
        model_id=spec.model_id,
        as_of=[deadline],
        horizon=horizon,
        plan_horizon=horizon,
        parent_run_id=parent_run_id,
        purpose=purpose or f"plan {spec.name} {as_of.season} gw{as_of.gw} h{horizon}",
        seeds=_seed_from_spec(spec),
        checkpoint=checkpoint,
        line=line,
        squad_mode=squad_mode,
        build_id=build_id,
        fp=fp,
        prod_tag=prod_tag,
        auto_build_id=build_id is None,
        tags=_with_missing_inputs(data_dir, spec, build_id, tags, kind),
    ) as writer:
        writer.write_parquet("plans/plan.parquet", frame)
        if report_md is not None:
            writer.write_text("report.md", report_md)
    _push_if_configured(data_dir, writer.run_id)
    return writer.manifest


def write_backtest_run(
    data_dir: Path,
    *,
    spec: ModelSpec,
    as_ofs: list[tuple[GWKey, datetime]],
    horizon: int,
    frame: pl.DataFrame,
    kind: RunKind = "adhoc",
    purpose: str = "",
) -> RunManifest:
    """Write a backtest prediction window into a new run folder.

    Args:
        data_dir: Local data root.
        spec: Model that produced ``frame``.
        as_ofs: ``(GWKey, deadline_utc)`` pairs covered by the window.
        horizon: Walk-forward steps.
        frame: Ledger-shaped prediction rows from ``walk_forward``.
        kind: Run kind (default adhoc).
        purpose: Free-text purpose.

    Returns:
        The succeeded ``RunManifest``.

    Raises:
        ValueError: ``as_ofs`` is empty.
    """
    if not as_ofs:
        raise ValueError("backtest runs require at least one as_of deadline")
    digest = spec_hash(spec)
    write_resolved_spec(data_dir, spec)
    deadlines = [
        AsOfDeadline(season=key.season, gw=key.gw, deadline_utc=_aware(deadline))
        for key, deadline in as_ofs
    ]
    first, last = as_ofs[0][0], as_ofs[-1][0]
    with RunWriter(
        data_dir,
        kind=kind,
        mode="backtest",
        run_type="predict",
        spec_hash=digest,
        spec_label=spec.name,
        model_id=spec.model_id,
        as_of=deadlines,
        horizon=horizon,
        purpose=purpose
        or (f"backtest {spec.name} {first.season} gw{first.gw}-{last.gw}"),
        seeds=_seed_from_spec(spec),
    ) as writer:
        writer.write_parquet("predictions/player_fixture.parquet", frame)
    _push_if_configured(data_dir, writer.run_id)
    return writer.manifest


def _push_if_configured(data_dir: Path, run_id: str) -> None:
    """Push when the destination bucket is set; keep dual-write offline-safe."""
    # Imported lazily so ``fplt.store.runs`` stays importable without remote
    # settings during model-only imports.
    from fplt.store.push import maybe_push_run

    maybe_push_run(data_dir, run_id)
