"""rclone transfers against the fplt R2 data and lab buckets.

Credentials travel only in the process environment (``RCLONE_CONFIG_FPLT_*``),
never on the argv. Library and feature code still read a local
``$FPLT_DATA_DIR``; this module is the edge that pulls and pushes.

Each successful ``pull`` / ``push`` / ``check_one_way`` records wall-clock
seconds (and bytes / object counts when known) into the active timing
session when one is bound, and writes a ``kind=remote`` JSON artifact under
``$FPLT_DATA_DIR/timing/`` for ``fplt perf-report``.
"""

from __future__ import annotations

import functools
import json
import logging
import os
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from fplt.settings import Settings, get_settings, secret_value
from fplt.utils.process import run_command
from fplt.utils.timing import (
    TimingSession,
    active_timing_dir,
    timed_phase,
    write_timing_record,
)

logger = logging.getLogger(__name__)

_RCLONE_INSTALL_HINT = (
    "rclone is not installed; install with "
    "`brew install rclone` or `sudo apt-get install -y rclone`"
)

_RemoteOp = Literal["pull", "push", "check", "lsf", "lsjson"]


@dataclass
class _TransferTotals:
    """Running totals for one logical transfer group."""

    calls: int = 0
    objects: int = 0
    nbytes: int = 0
    seconds: float = 0.0


_group: ContextVar[_TransferTotals | None] = ContextVar("fplt_transfer", default=None)


@contextmanager
def transfer_group(label: str) -> Iterator[None]:
    """Collapse per-call remote lines into one INFO summary for the block.

    Inside the group each rclone call logs at DEBUG only; on exit one INFO line
    reports calls, objects, bytes and summed rclone seconds (even when the
    block raises). Nested groups fold into the outermost one. Logging here
    never raises.

    Args:
        label: Short name of the logical transfer (e.g. ``pull_build``).
    """
    if _group.get() is not None:
        yield
        return
    totals = _TransferTotals()
    token = _group.set(totals)
    try:
        yield
    finally:
        _group.reset(token)
        with suppress(Exception):  # logging must never fail a run
            logger.info(
                "remote transfer %s: calls=%d objects=%d bytes=%d elapsed=%.1fs",
                label,
                totals.calls,
                totals.objects,
                totals.nbytes,
                totals.seconds,
            )


def grouped_transfers[**P, R](label: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate a function so its remote calls log as one ``transfer_group``."""

    def wrap(func: Callable[P, R]) -> Callable[P, R]:
        @functools.wraps(func)
        def inner(*args: P.args, **kwargs: P.kwargs) -> R:
            with transfer_group(label):
                return func(*args, **kwargs)

        return inner

    return wrap


@dataclass(frozen=True)
class RemoteObject:
    """One object listed by ``rclone lsjson`` (path relative to the prefix)."""

    path: str
    size: int


PUSHABLE: dict[str, frozenset[str]] = {
    "data": frozenset(
        {"raw", "curated", "specs", "runs", "official", "catalog", "status"}
    ),
    "lab": frozenset(
        {"runs", "experiments", "batches", "specs", "catalog", "bench", "status"}
    ),
}


# Rewritable (``copyto`` without ``--immutable``) roots per bucket kind.
_MUTABLE_ROOTS: dict[str, frozenset[str]] = {
    "data": frozenset({"status", "catalog"}),
    "lab": frozenset({"status"}),
}


class RemoteError(RuntimeError):
    """An rclone transfer against the bucket failed."""


@dataclass(frozen=True)
class Remote:
    """An rclone target plus the env that configures it (credentials never in argv)."""

    target: str  # "fplt:fplt-data", or a local dir in tests
    kind: Literal["data", "lab"]
    env: dict[str, str]

    @classmethod
    def from_settings(cls, s: Settings, bucket: str | None = None) -> Remote | None:
        """Build the R2 remote from settings; ``None`` when not usable.

        Returns ``None`` when the chosen bucket is unset. When the bucket is set
        but R2 credentials are incomplete, soft-skips (returns ``None``) **off
        main** so PR / feature-branch GHA stays green; on ``refs/heads/main``
        (and not a ``pull_request`` event) raises so missing environment
        secrets fail the job (#278).

        Args:
            s: Process settings with R2 credentials and bucket names.
            bucket: Bucket name to target. Defaults to ``s.data_bucket``.
                Must equal ``s.data_bucket`` or ``s.lab_bucket``.

        Returns:
            A configured remote, or ``None`` when the bucket is unset or
            credentials are incomplete off main.

        Raises:
            ValueError: ``bucket`` is set but matches neither configured name.
            RemoteError: Credentials incomplete while ``github_requires_r2()``.
        """
        name = s.data_bucket if bucket is None else bucket
        if not name:
            return None
        if name == s.data_bucket:
            kind: Literal["data", "lab"] = "data"
        elif name == s.lab_bucket:
            kind = "lab"
        else:
            raise ValueError(
                f"unknown bucket {name!r}; expected "
                f"data_bucket={s.data_bucket!r} or lab_bucket={s.lab_bucket!r}"
            )
        if not r2_credentials_complete(s):
            if github_requires_r2():
                raise RemoteError(
                    "R2 credentials incomplete on main "
                    "(need r2_account_id, r2_access_key_id, "
                    "r2_secret_access_key); soft skip is only allowed "
                    "off main / on pull_request"
                )
            logger.info(
                "soft skip: R2 credentials incomplete for bucket=%s "
                "(need r2_account_id, r2_access_key_id, r2_secret_access_key)",
                name,
            )
            return None
        return cls(target=f"fplt:{name}", kind=kind, env=_rclone_env(s))


def github_requires_r2() -> bool:
    """Return True when GHA is on ``main`` and must have R2 credentials.

    Soft-skip is allowed on ``pull_request`` events and non-main refs.
    Outside GitHub Actions (no ``GITHUB_REF``) this returns False so local
    and unit-test runs keep soft-skip behaviour.

    Returns:
        Whether missing R2 credentials must fail rather than soft-skip.
    """
    if os.environ.get("GITHUB_EVENT_NAME") == "pull_request":
        return False
    return os.environ.get("GITHUB_REF") == "refs/heads/main"


def r2_credentials_complete(settings: Settings) -> bool:
    """Return True when account id, access key, and secret are all set."""
    if not settings.r2_account_id:
        return False
    if secret_value(settings.r2_access_key_id) is None:
        return False
    return secret_value(settings.r2_secret_access_key) is not None


def _rclone_env(settings: Settings) -> dict[str, str]:
    """Map settings onto ``RCLONE_CONFIG_FPLT_*`` env vars for the ``fplt`` remote."""
    env: dict[str, str] = {
        "RCLONE_CONFIG_FPLT_TYPE": "s3",
        "RCLONE_CONFIG_FPLT_PROVIDER": "Cloudflare",
        "RCLONE_CONFIG_FPLT_NO_CHECK_BUCKET": "true",
    }
    if settings.r2_account_id:
        env["RCLONE_CONFIG_FPLT_ENDPOINT"] = (
            f"https://{settings.r2_account_id}.r2.cloudflarestorage.com"
        )
    access_key = secret_value(settings.r2_access_key_id)
    if access_key is not None:
        env["RCLONE_CONFIG_FPLT_ACCESS_KEY_ID"] = access_key
    secret_key = secret_value(settings.r2_secret_access_key)
    if secret_key is not None:
        env["RCLONE_CONFIG_FPLT_SECRET_ACCESS_KEY"] = secret_key
    return env


def pull(
    remote: Remote, prefix: str, dest: Path, *, include: Sequence[str] = ()
) -> list[Path]:
    """Copy new objects under ``prefix`` into ``dest``; never overwrite local files.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        prefix: Object prefix under the bucket (e.g. ``raw``).
        dest: Local directory that receives the prefix contents.
        include: Optional rclone ``--include`` patterns, relative to ``prefix``
            (e.g. ``gw=13/checkpoint=T-90m/**``). Empty copies everything.

    Returns:
        Newly written local paths (diff of the file set before and after).

    Raises:
        RemoteError: rclone failed, including a local/remote content mismatch.
    """
    dest.mkdir(parents=True, exist_ok=True)
    before = _file_set(dest)
    source = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    start = time.perf_counter()
    with timed_phase("remote/pull"):
        _rclone(
            [
                "copy",
                source,
                str(dest),
                "--immutable",
                "--fast-list",
                "--transfers",
                "16",
                *(arg for pattern in include for arg in ("--include", pattern)),
            ],
            env=remote.env,
        )
    elapsed = time.perf_counter() - start
    after = _file_set(dest)
    written = sorted(after - before)
    nbytes = _total_size(written)
    _emit_remote_timing(
        "pull",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(written),
        nbytes=nbytes,
    )
    return written


def push(remote: Remote, src: Path, prefix: str) -> None:
    """Upload new files under ``src`` to ``prefix``; refuse non-whitelisted prefixes.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        src: Local directory whose contents are copied.
        prefix: Destination prefix under the bucket (e.g. ``raw`` or ``runs/…``).

    Raises:
        ValueError: The prefix root is not in ``PUSHABLE`` for ``remote.kind``.
        RemoteError: rclone failed, including an immutable overwrite attempt.
    """
    _require_pushable(remote, prefix)
    dest = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    files = sorted(_file_set(src))
    nbytes = _total_size(files)
    start = time.perf_counter()
    with timed_phase("remote/push"):
        _rclone(
            ["copy", str(src), dest, "--immutable", "--fast-list"],
            env=remote.env,
        )
    elapsed = time.perf_counter() - start
    _emit_remote_timing(
        "push",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(files),
        nbytes=nbytes,
    )


def pull_files(
    remote: Remote,
    prefix: str,
    dest: Path,
    rel_paths: Sequence[str],
) -> list[Path]:
    """Copy named objects under ``prefix`` into ``dest`` in one rclone process.

    ``rel_paths`` are relative to ``prefix`` (``builds/build=<id>.json``).
    rclone skips a listed name that is not on the source and still exits 0;
    callers check the paths they required. ``--immutable`` rejects a local
    file whose bytes differ. ``--no-traverse`` does not list the rest of
    ``dest`` or the source.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        prefix: Object prefix under the bucket (e.g. ``curated``).
        dest: Local directory that receives the prefix contents.
        rel_paths: Source paths relative to ``prefix``. Empty copies nothing.

    Returns:
        Newly written local paths (diff of the file set before and after).

    Raises:
        RemoteError: rclone failed, including a local/remote content mismatch.
    """
    if not rel_paths:
        return []
    dest.mkdir(parents=True, exist_ok=True)
    before = _file_set(dest)
    source = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    start = time.perf_counter()
    with timed_phase("remote/pull"):
        _rclone_copy_named(
            source,
            str(dest),
            rel_paths,
            env=remote.env,
            extra=("--transfers", "16"),
        )
    elapsed = time.perf_counter() - start
    written = sorted(_file_set(dest) - before)
    _emit_remote_timing(
        "pull",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(written),
        nbytes=_total_size(written),
    )
    return written


def push_files(
    remote: Remote,
    src: Path,
    prefix: str,
    rel_paths: Sequence[str],
) -> None:
    """Upload named files under ``src`` to ``prefix`` in one rclone process.

    Same write-once rule as ``push``. ``--no-traverse`` stats each named
    object instead of listing the rest of ``prefix``.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        src: Local directory that contains ``rel_paths``.
        prefix: Destination prefix under the bucket (e.g. ``curated``).
        rel_paths: Paths relative to ``src``.

    Raises:
        ValueError: ``rel_paths`` is empty, or the prefix root is not in
            ``PUSHABLE`` for ``remote.kind``.
        RemoteError: rclone failed, including an immutable overwrite attempt.
    """
    _require_pushable(remote, prefix)
    if not rel_paths:
        raise ValueError("push_files requires at least one relative path")
    dest = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    files = [src / rel for rel in rel_paths]
    nbytes = _total_size(files)
    start = time.perf_counter()
    with timed_phase("remote/push"):
        _rclone_copy_named(str(src), dest, rel_paths, env=remote.env)
    elapsed = time.perf_counter() - start
    _emit_remote_timing(
        "push",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(rel_paths),
        nbytes=nbytes,
    )


def _require_pushable(remote: Remote, prefix: str) -> None:
    """Raise when ``prefix`` is outside ``PUSHABLE`` for ``remote.kind``."""
    root = prefix.strip("/").split("/", 1)[0]
    allowed = PUSHABLE[remote.kind]
    if root not in allowed:
        raise ValueError(
            f"prefix {prefix!r} is not pushable to the {remote.kind} bucket; "
            f"allowed roots: {sorted(allowed)}"
        )


def _rclone_copy_named(
    src: str,
    dest: str,
    rel_paths: Sequence[str],
    *,
    env: dict[str, str],
    extra: Sequence[str] = (),
) -> None:
    """One ``rclone copy --files-from`` of ``rel_paths`` from ``src`` to ``dest``."""
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        prefix="fplt-rclone-",
        suffix=".txt",
        delete=False,
    )
    list_path = Path(handle.name)
    try:
        handle.write("\n".join(rel_paths))
        handle.write("\n")
        handle.close()
        _rclone(
            [
                "copy",
                src,
                dest,
                "--immutable",
                "--fast-list",
                "--files-from",
                str(list_path),
                "--no-traverse",
                *extra,
            ],
            env=env,
        )
    finally:
        list_path.unlink(missing_ok=True)


def copy_mutable(remote: Remote, source: str, dest: str) -> None:
    """rclone ``copy`` without ``--immutable`` for rewritten prefixes (``status/``).

    Args:
        remote: rclone target (credentials via ``remote.env``).
        source: Local path or ``fplt:bucket/prefix`` source.
        dest: Local path or ``fplt:bucket/prefix`` destination.

    Raises:
        RemoteError: rclone failed.
    """
    _rclone(["copy", source, dest, "--fast-list"], env=remote.env)


def push_replace(remote: Remote, src: Path, object_key: str) -> None:
    """Upload one file with overwrite allowed (mutable ``status/`` / ``catalog/``).

    Uses ``rclone copyto`` without ``--immutable`` so ops can rewrite
    ``status/status.json`` each tick. Only ``status`` and ``catalog`` roots are
    accepted on the data bucket, and only ``status`` (experiment budget ledger,
    loop #447) on the lab bucket.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        src: Local file to upload.
        object_key: Destination key under the bucket (e.g. ``status/status.json``).

    Raises:
        ValueError: The key root is not a mutable rewrite prefix, or ``src`` is
            not a file.
        RemoteError: rclone failed.
    """
    if not src.is_file():
        raise ValueError(f"push_replace requires a file; got {src}")
    key = object_key.strip("/")
    root = key.split("/", 1)[0]
    mutable = _MUTABLE_ROOTS[remote.kind]
    if root not in mutable:
        raise ValueError(
            f"object key {object_key!r} is not a mutable rewrite on the "
            f"{remote.kind} bucket; allowed roots: {sorted(mutable)}"
        )
    if root not in PUSHABLE[remote.kind]:
        raise ValueError(
            f"prefix root {root!r} is not pushable to the {remote.kind} bucket"
        )
    dest = f"{remote.target.rstrip('/')}/{key}"
    nbytes = src.stat().st_size
    start = time.perf_counter()
    with timed_phase("remote/push"):
        _rclone(
            ["copyto", str(src), dest, "--fast-list"],
            env=remote.env,
        )
    elapsed = time.perf_counter() - start
    _emit_remote_timing(
        "push",
        remote=remote,
        prefix=key,
        elapsed=elapsed,
        n_objects=1,
        nbytes=nbytes,
    )


MAX_PRESIGN = timedelta(days=7)  # SigV4 query-string signatures cap at 7 days


def presign_get(remote: Remote, object_key: str, *, expire: timedelta) -> str:
    """Return a time-limited pre-signed GET URL for one lab object.

    Uses ``rclone link --expire``, which signs locally (SigV4 query string) from
    the credentials already in ``remote.env``; nothing is uploaded or changed.
    The URL is a bearer link to exactly that object: treat it as a secret and
    never log it (callers log only that a link was made).

    Args:
        remote: The ``fplt-lab`` remote (a data remote is refused).
        object_key: Key under the bucket; must be under ``experiments/``.
        expire: Link lifetime, at most ``MAX_PRESIGN`` and at least one minute.

    Returns:
        The pre-signed ``https://`` URL.

    Raises:
        ValueError: Non-lab remote, key outside ``experiments/``, or ``expire``
            out of bounds.
        RemoteError: rclone failed or printed no ``https://`` URL.
    """
    key = object_key.strip("/")
    if remote.kind != "lab":
        raise ValueError("pre-signed links are only made for the lab bucket")
    if key.split("/", 1)[0] != "experiments":
        raise ValueError(f"cannot presign {key!r}; only experiments/ objects")
    if not timedelta(minutes=1) <= expire <= MAX_PRESIGN:
        raise ValueError(f"expire must be 1 minute to 7 days, got {expire}")
    out = _rclone_stdout(
        [
            "link",
            f"{remote.target.rstrip('/')}/{key}",
            "--expire",
            f"{int(expire.total_seconds())}s",
        ],
        env=remote.env,
    )
    url = out.strip().splitlines()[-1].strip() if out.strip() else ""
    if not url.startswith("https://"):
        raise RemoteError("rclone link returned no https URL")
    return url


def lsf(
    remote: Remote,
    prefix: str,
    *,
    recursive: bool = True,
    dirs_only: bool = False,
) -> list[str]:
    """List relative object paths under ``prefix`` via ``rclone lsf``.

    Args:
        remote: rclone target (R2 or a local directory in tests).
        prefix: Object prefix under the bucket (e.g. ``official/season=…/gw=…``).
        recursive: When True, pass ``-R`` so nested keys are returned.
        dirs_only: When True, list immediate sub-directories instead of files
            (pass ``--dirs-only``; ignores ``recursive``).

    Returns:
        Relative paths (files only, or directory names when ``dirs_only``),
        sorted. Empty when the prefix is missing.

    Raises:
        RemoteError: rclone failed for a reason other than a missing prefix.
    """
    source = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    args = ["lsf", source]
    if dirs_only:
        args.append("--dirs-only")
    elif recursive:
        args.append("-R")
    start = time.perf_counter()
    try:
        with timed_phase("remote/lsf"):
            stdout = _rclone_stdout(args, env=remote.env)
    except RemoteError as exc:
        detail = str(exc).lower()
        if "directory not found" in detail or "not found" in detail:
            return []
        raise
    elapsed = time.perf_counter() - start
    paths = sorted(
        line.strip().rstrip("/")
        for line in stdout.splitlines()
        if line.strip() and (dirs_only or not line.strip().endswith("/"))
    )
    _emit_remote_timing(
        "lsf",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(paths),
        nbytes=0,
    )
    return paths


def lsjson(remote: Remote, prefix: str) -> list[RemoteObject]:
    """List objects under ``prefix`` via ``rclone lsjson`` (metadata only).

    Args:
        remote: rclone target (R2 or a local directory in tests).
        prefix: Object prefix under the bucket (e.g. ``raw``).

    Returns:
        File objects with paths relative to ``prefix``, sorted by path. Empty
        when the prefix is missing. Directory entries are omitted.

    Raises:
        RemoteError: rclone failed for a reason other than a missing prefix.
    """
    source = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    # --fast-list: one paginated recursive listing instead of one request per
    # directory. raw/vaastav captures have ~8k player dirs each; without it,
    # listing raw/ took >60 min and timed out every curate run.
    # --no-modtime / --no-mimetype: callers only use path + size. R2 has no
    # cheap modtime, so rclone issues one HEAD per object (25k objects took
    # 7004 s on 2026-11-29 and curate hit its 120-min timeout).
    args = [
        "lsjson",
        source,
        "-R",
        "--files-only",
        "--fast-list",
        "--no-modtime",
        "--no-mimetype",
    ]
    start = time.perf_counter()
    try:
        with timed_phase("remote/lsjson"):
            stdout = _rclone_stdout(args, env=remote.env)
    except RemoteError as exc:
        detail = str(exc).lower()
        if "directory not found" in detail or "not found" in detail:
            return []
        raise
    elapsed = time.perf_counter() - start
    try:
        payload: list[dict[str, Any]] = json.loads(stdout) if stdout.strip() else []
    except json.JSONDecodeError as exc:
        raise RemoteError(f"rclone lsjson returned invalid JSON: {exc}") from exc
    objects = sorted(
        (
            RemoteObject(
                path=str(item.get("Path") or item.get("Name") or "").strip("/"),
                size=int(item.get("Size") or 0),
            )
            for item in payload
            if not item.get("IsDir")
        ),
        key=lambda obj: obj.path,
    )
    objects = [obj for obj in objects if obj.path]
    _emit_remote_timing(
        "lsjson",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(objects),
        nbytes=sum(obj.size for obj in objects),
    )
    return objects


def check_one_way(src: Path, remote: Remote, prefix: str) -> None:
    """Assert every file under ``src`` exists under ``prefix`` with the same size.

    Uses ``rclone check --one-way`` (source → dest). Extra objects under the
    prefix are ignored — the source tree must be present in the bucket.

    Args:
        src: Local directory to treat as the source of truth for the check.
        remote: rclone target (R2 or a local directory in tests).
        prefix: Object prefix under the bucket (e.g. ``raw``).

    Raises:
        RemoteError: rclone reported missing or different files, or failed.
    """
    dest = f"{remote.target.rstrip('/')}/{prefix.strip('/')}"
    files = sorted(_file_set(src))
    nbytes = _total_size(files)
    start = time.perf_counter()
    with timed_phase("remote/check"):
        _rclone(
            ["check", "--one-way", "--fast-list", str(src), dest],
            env=remote.env,
        )
    elapsed = time.perf_counter() - start
    _emit_remote_timing(
        "check",
        remote=remote,
        prefix=prefix,
        elapsed=elapsed,
        n_objects=len(files),
        nbytes=nbytes,
    )


def _file_set(root: Path) -> set[Path]:
    if not root.exists():
        return set()
    return {path for path in root.rglob("*") if path.is_file()}


def _total_size(paths: list[Path]) -> int:
    """Sum on-disk sizes; missing paths contribute 0."""
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except OSError:
            continue
    return total


def _timing_data_dir() -> Path | None:
    """Prefer the active timing ContextVar; else ``Settings.data_dir``.

    Under pytest, skip the implicit ``./data`` default unless the test set
    ``FPLT_DATA_DIR`` (or installed ``timing_artifacts``), so unit suites do
    not litter the checkout.
    """
    active = active_timing_dir()
    if active is not None:
        return active
    if os.environ.get("PYTEST_CURRENT_TEST") and "FPLT_DATA_DIR" not in os.environ:
        return None
    return get_settings().data_dir


def _emit_remote_timing(
    op: _RemoteOp,
    *,
    remote: Remote,
    prefix: str,
    elapsed: float,
    n_objects: int,
    nbytes: int,
) -> None:
    """Log and persist a ``kind=remote`` timing artifact for one rclone call.

    ``n_objects`` / ``nbytes`` are newly written files for pull, and the local
    source tree for push/check (rclone may skip identical remote objects).
    """
    # Floor so near-instant mocks still produce a positive phase for reports.
    seconds = elapsed if elapsed > 0 else 1e-6
    phase = f"remote/{op}"
    meta = {
        "op": op,
        "prefix": prefix.strip("/"),
        "bucket_kind": remote.kind,
        "target": remote.target,
        "n_objects": n_objects,
        "bytes": nbytes,
    }
    totals = _group.get()
    if totals is not None:
        totals.calls += 1
        totals.objects += n_objects
        totals.nbytes += nbytes
        totals.seconds += seconds
    # Inside a transfer_group the per-call line is DEBUG; the group logs INFO.
    logger.log(
        logging.INFO if totals is None else logging.DEBUG,
        "remote %s prefix=%s kind=%s objects=%d bytes=%d elapsed=%.3fs",
        op,
        meta["prefix"],
        remote.kind,
        n_objects,
        nbytes,
        seconds,
    )
    session = TimingSession()
    session.add(phase, seconds)
    write_timing_record("remote", session, meta=meta, data_dir=_timing_data_dir())


def _rclone(args: list[str], *, env: dict[str, str]) -> None:
    """Run ``rclone`` with ``args``; credentials stay in ``env``, never argv.

    Raises:
        RemoteError: The binary is missing or exits non-zero.
    """
    _rclone_stdout(args, env=env)


def _rclone_stdout(args: list[str], *, env: dict[str, str]) -> str:
    """Run ``rclone`` and return stdout text.

    Raises:
        RemoteError: The binary is missing or exits non-zero.
    """
    merged = {**os.environ, **env}
    try:
        completed = run_command(
            ["rclone", *args],
            check=True,
            capture_output=True,
            text=True,
            env=merged,
        )
    except FileNotFoundError as exc:
        raise RemoteError(_RCLONE_INSTALL_HINT) from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        raise RemoteError(detail or f"rclone {' '.join(args)} failed") from exc
    return str(completed.stdout or "")
