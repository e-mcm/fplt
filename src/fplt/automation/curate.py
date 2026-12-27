"""Incremental curated builds and weekly full-rebuild parity (#345).

``fplt data curate`` (and the snapshot ``curate`` job) processes only raw
captures newer than ``status/curated/latest.json``'s ``raw_cutoff``, hydrating
``staged/`` from the previous build. ``fplt data curate --full`` restages from
all of ``raw/`` and fails (ntfy) when table shas diverge from the pointer.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.request import Request

import polars as pl

from fplt.automation.input_coverage import check_build_inputs
from fplt.automation.notify import notify
from fplt.automation.runbook import CURATE_PARITY, CURATE_SIDE_INGEST
from fplt.data.api_football import (
    default_id_maps_path as api_football_id_maps_path,
)
from fplt.data.api_football import (
    ingest_api_football,
)
from fplt.data.api_football import (
    load_id_maps as load_api_football_id_maps,
)
from fplt.data.audit import raw_event_live_stamps, write_raw_event_live
from fplt.data.football_data import (
    default_team_map_path as football_data_team_map_path,
)
from fplt.data.football_data import ingest_football_data, load_team_names
from fplt.data.outcomes import stage_outcomes
from fplt.data.predicted_lineups import ingest_predicted_lineups
from fplt.data.quarantine import pull_quarantine, quarantined_capture_paths
from fplt.data.raw import ingest_raw, iter_snapshots
from fplt.data.remote import Remote, RemoteObject, lsf, lsjson, pull, push_replace
from fplt.data.snapshots import RawSource, fetch_raw
from fplt.data.store import DataStore
from fplt.data.the_odds_api import ingest_the_odds_api, load_odds_api_team_names
from fplt.data.understat import default_id_maps_path, ingest_understat, load_id_maps
from fplt.data.vaastav import import_available
from fplt.schemas.manifests import BuildManifest, CuratedLatestPointer
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.settings import Settings, get_settings, secret_value
from fplt.store.builds import (
    STAGING_VERSION,
    build_from_staged,
    clear_staged,
    hydrate_staged_from_build,
    load_build_manifest,
    raw_cutoff,
    table_sha_path,
)
from fplt.store.pull_official import OfficialPullError, pull_build
from fplt.utils.timing import (
    format_kind_summary,
    timed_phase,
    timing_artifacts,
    timing_session,
    write_timing_record,
)

logger = logging.getLogger(__name__)

CURATED_LATEST_RELATIVE = "status/curated/latest.json"
#: Alert-once state for degraded side-ingest steps (pulled with the pointer).
SIDE_INGEST_STATUS_RELATIVE = "status/curated/side_ingest.json"
_REMOTE_POINTER_KEY = "status/curated/latest.json"
#: ``captured_at=`` folder stamp: a full UTC ``YYYY-MM-DDTHH-MM-SSZ`` (fpl_api,
#: understat dates/teams, api_football) or a bare ``YYYY-MM-DD`` day
#: (football_data monthly E0 captures).
_CAPTURED_AT_RE = re.compile(
    r"captured_at=([0-9]{4}-[0-9]{2}-[0-9]{2})(?:T([0-9]{2}-[0-9]{2}-[0-9]{2})Z)?"
)
#: Understat match rosters are keyed by match, not by capture time.
_UNDERSTAT_MATCH_RE = re.compile(r"match_id=([0-9]+)")
_UNDERSTAT_MATCH_TABLE = "understat_player_matches"


class CurateParityError(RuntimeError):
    """Weekly full rebuild table shas diverged from the latest pointer."""


@dataclass(frozen=True)
class CurateResult:
    """Outcome of one ``run_curate`` call.

    Attributes:
        manifest: Curated build when one was produced or compared; ``None``
            when incremental found no new raw and exited early.
        pointer: Local pointer after this run (``None`` when unchanged/absent).
        pointer_updated: True when ``status/curated/latest.json`` was rewritten.
        full: True when ``--full`` / bootstrap full rebuild ran.
        new_capture_dirs: Capture dirs pulled (incremental) or empty for full.
        skipped_no_new: True when incremental exited because nothing was new.
        parity_ok: For full rebuilds, whether table shas matched the pointer
            (``None`` when no prior pointer to compare).
        degraded: One line per side-ingest file that was skipped (e.g. a
            football_data capture naming an unmapped team); empty when clean.
    """

    manifest: BuildManifest | None
    pointer: CuratedLatestPointer | None
    pointer_updated: bool
    full: bool
    new_capture_dirs: tuple[str, ...]
    skipped_no_new: bool
    parity_ok: bool | None
    degraded: tuple[str, ...] = ()


def curated_latest_path(data_dir: Path) -> Path:
    """Return ``data_dir/status/curated/latest.json``."""
    return data_dir / CURATED_LATEST_RELATIVE


def load_curated_latest(data_dir: Path) -> CuratedLatestPointer | None:
    """Load the local latest-curated pointer, or ``None`` when missing."""
    path = curated_latest_path(data_dir)
    if not path.is_file():
        return None
    return CuratedLatestPointer.model_validate_json(path.read_text(encoding="utf-8"))


def write_curated_latest(data_dir: Path, pointer: CuratedLatestPointer) -> Path:
    """Write ``status/curated/latest.json`` locally (mutable overwrite)."""
    path = curated_latest_path(data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        pointer.model_dump_json(indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def push_curated_latest(
    data_dir: Path,
    *,
    settings: Settings | None = None,
    remote: Remote | None = None,
) -> Remote | None:
    """Upload ``status/curated/latest.json`` to the data bucket (mutable)."""
    path = curated_latest_path(data_dir)
    if not path.is_file():
        raise FileNotFoundError(path)
    cfg = get_settings() if settings is None else settings
    target = remote if remote is not None else Remote.from_settings(cfg)
    if target is None:
        logger.info("curated latest push skipped: data bucket unset")
        return None
    if target.kind != "data":
        raise ValueError(
            f"curated latest must push to the data bucket; got kind={target.kind!r}"
        )
    logger.info(
        "pushing curated latest → %s/%s",
        target.target,
        _REMOTE_POINTER_KEY,
    )
    push_replace(target, path, _REMOTE_POINTER_KEY)
    return target


def pull_curated_latest(
    data_dir: Path,
    remote: Remote,
) -> CuratedLatestPointer | None:
    """Pull ``status/curated/latest.json`` from the data bucket when present."""
    from fplt.data.remote import RemoteError

    dest = curated_latest_path(data_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        pull(remote, "status/curated", dest.parent)
    except RemoteError as exc:
        detail = str(exc).lower()
        if "directory not found" in detail or "not found" in detail:
            return load_curated_latest(data_dir)
        raise
    return load_curated_latest(data_dir)


def pointer_for_build(
    manifest: BuildManifest,
    *,
    cutoff: datetime,
) -> CuratedLatestPointer:
    """Build a latest pointer; ``cutoff`` is the incremental watermark."""
    return CuratedLatestPointer(
        build_id=manifest.build_id,
        created_at=manifest.created_at,
        raw_cutoff=cutoff,
        code_sha=manifest.code_sha,
    )


#: Live-capture sources under ``raw/`` that incremental curate lists. Seasoned
#: sources are narrowed to the current season. ``vaastav`` (~8k player dirs per
#: capture) is never listed object by object: only its top-level
#: ``captured_at=`` directories are (see ``_list_live_raw``), so a new capture
#: still reaches the incremental build and weekly ``--full`` parity holds (#345).
_SEASONED_LIVE_SOURCES = ("fpl_api", "football_data", "understat", "the_odds_api")
_UNSEASONED_LIVE_SOURCES = ("api_football", "touchline", "fpl_review")


def live_raw_prefixes(remote: Remote) -> list[str]:
    """Return the ``raw/``-relative prefixes incremental curate should list.

    Listing all of ``raw/`` (25k+ objects incl. vaastav history) exceeded the
    120-min curate timeout. Seasoned sources are narrowed to the newest
    ``season=`` directory under ``raw/fpl_api``.

    Args:
        remote: Data-bucket remote.

    Returns:
        Prefixes relative to ``raw/`` (e.g. ``fpl_api/season=2025-26``). Empty
        seasoned entries are dropped when no season exists yet.
    """
    seasons = sorted(
        d.rstrip("/")
        for d in lsf(remote, "raw/fpl_api", dirs_only=True)
        if d.startswith("season=")
    )
    prefixes: list[str] = []
    if seasons:
        prefixes = [f"{src}/{seasons[-1]}" for src in _SEASONED_LIVE_SOURCES]
    return [*prefixes, *_UNSEASONED_LIVE_SOURCES]


def _list_live_raw(remote: Remote) -> list[RemoteObject]:
    """List live raw objects with paths relative to ``raw/``."""
    objects: list[RemoteObject] = []
    for prefix in live_raw_prefixes(remote):
        objects.extend(
            RemoteObject(path=f"{prefix}/{obj.path}", size=obj.size)
            for obj in lsjson(remote, f"raw/{prefix}")
        )
    # One dir listing (no per-object requests): each capture dir is pulled whole
    # by ``pull_capture_dirs`` when newer than ``raw_cutoff``.
    objects.extend(
        RemoteObject(path=f"vaastav/{name}", size=0)
        for name in lsf(remote, "raw/vaastav", dirs_only=True)
    )
    return objects


def capture_stamp(part: str) -> datetime | None:
    """Return the UTC capture time a ``captured_at=`` path component names.

    A date-only stamp (``captured_at=YYYY-MM-DD``, football_data) maps to the
    last second of that UTC day. The capture could have run at any time that
    day, and the incremental watermark (``raw_cutoff``) is an fpl_api stamp
    that may already be later the same day. Reading the day as midnight would
    skip such a capture for ever; reading it as the end of the day pulls it on
    every incremental run that day. Re-staging the same file is idempotent
    (``DataStore.write`` keeps one row per key). Date-only stamps never move
    ``raw_cutoff`` (``fplt.store.builds.raw_cutoff`` reads full stamps only).

    Args:
        part: One path component, e.g. ``captured_at=2026-12-02``.

    Returns:
        The stamp as an aware UTC datetime, or ``None`` when ``part`` is not a
        ``captured_at=`` component.
    """
    match = _CAPTURED_AT_RE.fullmatch(part)
    if match is None:
        return None
    day, clock = match.groups()
    if clock is None:
        start = datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=UTC)
        return start + timedelta(days=1) - timedelta(seconds=1)
    return datetime.strptime(f"{day}T{clock}", "%Y-%m-%dT%H-%M-%S").replace(tzinfo=UTC)


def capture_dirs_after(
    objects: list[RemoteObject] | list[str],
    after: datetime,
) -> list[str]:
    """Unique capture-dir prefixes with ``captured_at`` strictly after ``after``.

    Drops any path with a ``.``-prefixed component (#339). Paths may be
    ``RemoteObject.path`` values relative to ``raw/`` or bare strings. Both
    full and date-only stamps match (see ``capture_stamp``).

    Args:
        objects: Listed raw object paths (or ``RemoteObject`` rows).
        after: Exclusive lower bound on ``captured_at``.

    Returns:
        Sorted capture directory prefixes (posix, relative to ``raw/``).
    """
    after_utc = after if after.tzinfo is not None else after.replace(tzinfo=UTC)
    after_utc = after_utc.astimezone(UTC)
    dirs: set[str] = set()
    for item in objects:
        path = item.path if isinstance(item, RemoteObject) else item
        parts = Path(path).parts
        if any(part.startswith(".") for part in parts):
            continue
        stamp: datetime | None = None
        stamp_idx: int | None = None
        for idx, part in enumerate(parts):
            stamp = capture_stamp(part)
            if stamp is not None:
                stamp_idx = idx
                break
        if stamp is None or stamp_idx is None or stamp <= after_utc:
            continue
        dirs.add("/".join(parts[: stamp_idx + 1]))
    return sorted(dirs)


def understat_match_dirs_missing(
    objects: Sequence[RemoteObject] | Sequence[str],
    staged: set[tuple[str, int]],
) -> list[str]:
    """Understat ``match_id=`` dirs whose match is not yet staged.

    Understat rosters live at ``understat/season=S/match_id=N/match.json.gz``
    with no ``captured_at`` folder, so ``capture_dirs_after`` never selects
    them. Each file is write-once per match, so "not in the previous build"
    is the incremental rule instead of "newer than ``raw_cutoff``".

    Args:
        objects: Listed raw paths relative to ``raw/``.
        staged: ``(season, match_id)`` pairs already in the previous build's
            ``understat_player_matches``.

    Returns:
        Sorted dir prefixes (relative to ``raw/``) to pull.
    """
    dirs: set[str] = set()
    for item in objects:
        path = item.path if isinstance(item, RemoteObject) else item
        parts = Path(path).parts
        if len(parts) < 3 or parts[0] != "understat":
            continue
        if any(part.startswith(".") for part in parts):
            continue
        season_part, match_part = parts[1], parts[2]
        match = _UNDERSTAT_MATCH_RE.fullmatch(match_part)
        if not season_part.startswith("season=") or match is None:
            continue
        key = (season_part.removeprefix("season="), int(match.group(1)))
        if key not in staged:
            dirs.add("/".join(parts[:3]))
    return sorted(dirs)


def staged_understat_matches(data_dir: Path, build_id: str) -> set[tuple[str, int]]:
    """``(season, match_id)`` pairs in a local build's ``understat_player_matches``.

    Returns an empty set when the build manifest is not local or the build
    has no Understat rows (then every listed match dir is pulled).
    """
    try:
        manifest = load_build_manifest(data_dir, build_id)
    except FileNotFoundError:
        return set()
    entry = manifest.tables.get(_UNDERSTAT_MATCH_TABLE)
    if entry is None:
        return set()
    path = table_sha_path(data_dir, _UNDERSTAT_MATCH_TABLE, entry.sha)
    if not path.is_file():
        return set()
    frame = pl.read_parquet(path, columns=["season", "match_id"]).unique()
    return {(str(season), int(match_id)) for season, match_id in frame.iter_rows()}


def prior_staging_version(data_dir: Path, build_id: str) -> int | None:
    """``staging_version`` of a local build manifest, or ``None`` if absent."""
    try:
        return load_build_manifest(data_dir, build_id).staging_version
    except FileNotFoundError:
        return None


def _staging_changed(data_dir: Path, build_id: str) -> bool:
    """True (and WARN) when the pointer build used other staging transforms.

    A missing local manifest is not a change: the caller's existing handling
    (``OfficialPullError`` / parity "manifest is missing") applies.
    """
    prior = prior_staging_version(data_dir, build_id)
    if prior is None or prior == STAGING_VERSION:
        return False
    logger.warning(
        "curate: pointer build %s has staging_version=%d, code has %d; "
        "full restage of raw/ without parity",
        build_id,
        prior,
        STAGING_VERSION,
    )
    return True


def pull_capture_dirs(
    data_dir: Path,
    remote: Remote,
    capture_dirs: list[str],
) -> list[str]:
    """Pull selected ``raw/`` capture directories into ``data_dir/raw``.

    Args:
        data_dir: Local data root.
        remote: Data-bucket remote.
        capture_dirs: Prefixes relative to ``raw/`` (from ``capture_dirs_after``).

    Returns:
        The capture dirs that were requested (for logging / tests).
    """
    raw_root = data_dir / "raw"
    for rel in capture_dirs:
        dest = raw_root / rel
        dest.mkdir(parents=True, exist_ok=True)
        pull(remote, f"raw/{rel}", dest)
    return list(capture_dirs)


_RAW_SOURCES = (
    "fpl_api",
    "football_data",
    "the_odds_api",
    "understat",
    "api_football",
    "touchline",
    "fpl_review",
    "vaastav",
)


def staged_inventory(root: Path) -> dict[str, int]:
    """Return ``{table: rows}`` for staged parquet files under ``root`` (sorted)."""
    store = DataStore(root)
    out: dict[str, int] = {}
    for name in sorted(STAGED_SCHEMAS):
        path = store.path(name)
        if path.is_file():
            out[name] = int(pl.scan_parquet(path).select(pl.len()).collect().item())
    return out


def _log_tables(stage: str, tables: Mapping[str, int]) -> None:
    """INFO the sorted table names with row counts (why a build lacks tables)."""
    logger.info(
        "curate: tables after %s n=%d %s",
        stage,
        len(tables),
        " ".join(f"{name}={rows}" for name, rows in sorted(tables.items())),
    )


def _log_source_counts(
    objects: Sequence[RemoteObject], pulled: Sequence[str]
) -> dict[str, tuple[int, int, int]]:
    """INFO per raw source: listed objects, ``captured_at`` matches, dirs pulled.

    A source that lists objects but matches none can never be picked up by
    ``capture_dirs_after``; the zero is visible here. Understat match files
    have no ``captured_at`` folder and are picked up by
    ``understat_match_dirs_missing`` instead (counted under ``pulled``).

    Returns:
        ``{source: (listed, matched, pulled)}`` for every raw source.
    """
    listed: Counter[str] = Counter()
    matched: Counter[str] = Counter()
    for obj in objects:
        parts = Path(obj.path).parts
        source = parts[0] if parts else ""
        listed[source] += 1
        if any(capture_stamp(part) is not None for part in parts):
            matched[source] += 1
    pulled_by: Counter[str] = Counter(Path(rel).parts[0] for rel in pulled)
    counts: dict[str, tuple[int, int, int]] = {}
    for source in _RAW_SOURCES:
        counts[source] = (listed[source], matched[source], pulled_by[source])
        logger.info(
            "curate: raw source=%s objects=%d captured_at_matches=%d pulled_dirs=%d",
            source,
            *counts[source],
        )
    return counts


def _side_ingest(
    store: DataStore, raw_root: Path, *, until: datetime | None = None
) -> tuple[str, ...]:
    """Stage vaastav / understat / api-football / touchline / odds sources.

    ``until`` bounds the vaastav capture choice, Touchline ``captured_at``
    stamps and the football_data ``captured_at`` day (a day counts when it
    starts on or before ``until``). understat / api-football ingest has no
    capture bound. Touchline predicted XIs stage into ``predicted_lineups``
    after fpl_api so element / team ids map to keys and each capture links to
    the fixtures visible then (before this, curate listed and pulled
    ``raw/touchline`` but never staged it, so builds had no
    ``predicted_lineups``). The Odds API and football_data run last so their
    ``fixture_id`` joins see fixtures staged by vaastav and fpl_api.

    An odds file (football_data or the_odds_api) naming an unmapped team, or
    a Touchline file that
    fails to parse, is skipped, not fatal: that table degrades and every other
    table still builds.

    Returns:
        One line per skipped side-ingest file (empty when clean).
    """
    import_available(store, store.root, until=until)
    player_keys, team_keys = load_id_maps(default_id_maps_path())
    ingest_understat(store, raw_root, player_keys, team_keys)
    af_players, af_teams = load_api_football_id_maps(api_football_id_maps_path())
    ingest_api_football(store, raw_root, af_players, af_teams)
    bad_lineups: list[tuple[Path, str]] = []
    lineup_files = ingest_predicted_lineups(
        store, raw_root, until=until, skipped=bad_lineups
    )
    logger.info("curate: staged predicted_lineups from %d raw file(s)", lineup_files)
    api_skipped: list[tuple[Path, str]] = []
    ingest_the_odds_api(
        store, raw_root, load_odds_api_team_names(), until=until, skipped=api_skipped
    )
    fd_teams = load_team_names(football_data_team_map_path())
    skipped: list[tuple[Path, str]] = []
    ingest_football_data(store, raw_root, fd_teams, until=until, skipped=skipped)
    lineups_degraded = tuple(
        f"touchline: unreadable {path.relative_to(raw_root).as_posix()} ({reason})"
        for path, reason in bad_lineups
    )
    if lineups_degraded:
        logger.error(
            "curate: skipped %d touchline file(s); predicted_lineups degraded: %s",
            len(lineups_degraded),
            "; ".join(lineups_degraded),
        )
    odds_degraded = tuple(
        f"{source}: unmapped team {team!r} in {path.relative_to(raw_root).as_posix()}"
        for source, files in (("the_odds_api", api_skipped), ("football_data", skipped))
        for path, team in files
    )
    if odds_degraded:
        logger.error(
            "curate: skipped %d odds file(s); match_odds degraded: %s",
            len(odds_degraded),
            "; ".join(odds_degraded),
        )
    return (*lineups_degraded, *odds_degraded)


def check_side_ingest(
    data_dir: Path,
    degraded: Sequence[str],
    *,
    ntfy_url: str | None,
    remote: Remote | None = None,
    post: Callable[[Request], object] | None = None,
) -> bool:
    """Alert once per new set of degraded side-ingest files.

    ``status/curated/side_ingest.json`` (pulled with the pointer) is the
    alert-once state, so a skipped capture alerts once, not on every
    15-minute curate run. A clean run clears the state.

    Args:
        data_dir: Local data root.
        degraded: ``CurateResult.degraded`` lines from this run.
        ntfy_url: ntfy topic (``None`` sends nothing).
        remote: Data-bucket remote to push the state file to.
        post: HTTP fake for tests.

    Returns:
        True when an alert was sent.
    """
    path = data_dir / SIDE_INGEST_STATUS_RELATIVE
    current = sorted(degraded)
    previous: list[str] = []
    if path.is_file():
        previous = list(
            json.loads(path.read_text(encoding="utf-8")).get("degraded", [])
        )
    if current == previous:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"degraded": current}, indent=2) + "\n", "utf-8")
    if remote is not None and remote.kind == "data":
        push_replace(remote, path, SIDE_INGEST_STATUS_RELATIVE)
    if not current:
        return False
    message = "\n".join(
        [f"curate skipped {len(current)} side-ingest file(s); other tables built:"]
        + [f"- {line}" for line in current]
    )
    return notify(
        ntfy_url,
        "fplt curate side ingest degraded",
        message,
        post=post,
        runbook_anchor=CURATE_SIDE_INGEST,
    )


def _stage_derived(store: DataStore) -> None:
    """Stage tables derived from other staged tables.

    ``player_fixture_outcomes`` / ``fixture_outcomes`` come from the staged
    stats and fixtures of data-checked gameweeks. No raw source feeds them, so
    curate has to derive them or builds never carry them (#538). Both the
    incremental and the full path call this after ingest, so the weekly parity
    check compares like with like. ``DataStore.write`` collapses exact key
    duplicates, so re-deriving over hydrated tables is idempotent.
    """
    stage_outcomes(store)


def _publish_pointer(
    data_dir: Path,
    manifest: BuildManifest,
    *,
    cutoff: datetime,
    settings: Settings,
    push_remote: Remote | None,
) -> tuple[CuratedLatestPointer, bool]:
    """Write + push the latest pointer; return ``(pointer, updated)``."""
    previous = load_curated_latest(data_dir)
    pointer = pointer_for_build(manifest, cutoff=cutoff)
    if (
        previous is not None
        and previous.build_id == pointer.build_id
        and previous.raw_cutoff == pointer.raw_cutoff
        and previous.code_sha == pointer.code_sha
    ):
        return previous, False
    with timed_phase("curate/pointer push", log=True, record=False):
        write_curated_latest(data_dir, pointer)
        push_curated_latest(data_dir, settings=settings, remote=push_remote)
    return pointer, True


def _parity_diff(
    full: BuildManifest,
    previous: CuratedLatestPointer,
    data_dir: Path,
) -> list[str]:
    """Describe how ``full`` differs from the pointer's build (empty = parity).

    One line per table whose sha differs (or that exists on one side only),
    with both row counts, so a failed weekly run says *which* tables moved.
    """
    try:
        prior = load_build_manifest(data_dir, previous.build_id)
    except FileNotFoundError:
        return [f"pointer build {previous.build_id} manifest is missing"]
    lines: list[str] = []
    for name in sorted(set(full.tables) | set(prior.tables)):
        mine, theirs = full.tables.get(name), prior.tables.get(name)
        if mine is None:
            lines.append(f"{name}: only in pointer build")
        elif theirs is None:
            lines.append(f"{name}: only in full build")
        elif mine.sha != theirs.sha:
            lines.append(
                f"{name}: sha differs full_rows={mine.rows} pointer_rows={theirs.rows}"
            )
    return lines


def run_curate(
    data_dir: Path | None = None,
    *,
    full: bool = False,
    source: RawSource = "auto",
    settings: Settings | None = None,
    code_sha: str | None = None,
    push_remote: Remote | None = None,
    data_remote: Remote | None = None,
    notify_parity: bool = True,
) -> CurateResult:
    """Build a curated snapshot incrementally or via full rebuild.

    Incremental (default): read / pull ``status/curated/latest.json``, hydrate
    ``staged/`` from that build, pull only raw capture dirs newer than
    ``raw_cutoff``, stage those captures, build, and rewrite the pointer.
    Missing pointer bootstraps via the full path. No new captures → exit
    without changing the pointer.

    Full (``full=True``): pull all raw, stage from scratch, build, and compare
    table shas to the previous pointer (ntfy + raise on mismatch).

    Args:
        data_dir: Local data root. Defaults to ``Settings.data_dir``.
        full: Force weekly full-rebuild parity path.
        source: Raw fetch mode for the full / bootstrap path (``auto`` ≡
            ``bucket``; R2 only).
        settings: Process settings.
        code_sha: Override git HEAD on the build manifest (tests).
        push_remote: Optional remote for pointer / build push (tests).
        data_remote: Optional data-bucket remote for listing/pulling (tests).
        notify_parity: When True, ntfy on full-rebuild sha mismatch and on a
            build that newly lacks production inputs (``check_build_inputs``).

    Returns:
        ``CurateResult`` summarizing the run.

    Raises:
        CurateParityError: Full rebuild table shas diverged from the pointer.
        InputCoverageError: Production inputs missing and ``on_missing: fail``.
        OfficialPullError: Previous curated build missing from the bucket.
        RemoteError: rclone failed.
        ValueError: No staged tables to build.
    """
    cfg = get_settings() if settings is None else settings
    root = cfg.data_dir if data_dir is None else data_dir
    bucket = data_remote if data_remote is not None else Remote.from_settings(cfg)

    with timing_artifacts(root):
        with timing_session() as session:
            if full:
                result = _run_full(
                    root,
                    cfg=cfg,
                    source=source,
                    code_sha=code_sha,
                    push_remote=push_remote,
                    data_remote=bucket,
                    notify_parity=notify_parity,
                )
            else:
                result = _run_incremental(
                    root,
                    cfg=cfg,
                    source=source,
                    code_sha=code_sha,
                    push_remote=push_remote,
                    data_remote=bucket,
                    notify_parity=notify_parity,
                )
            meta = {
                "full": result.full,
                "pointer_updated": result.pointer_updated,
                "skipped_no_new": result.skipped_no_new,
                "new_captures": len(result.new_capture_dirs),
                "build_id": result.manifest.build_id if result.manifest else None,
                "parity_ok": result.parity_ok,
            }
            coverage = None
            if result.manifest is not None:
                coverage = check_build_inputs(
                    root,
                    result.manifest,
                    ntfy_url=secret_value(cfg.ntfy_url) if notify_parity else None,
                    remote=push_remote if push_remote is not None else bucket,
                )
            if not result.skipped_no_new:
                check_side_ingest(
                    root,
                    result.degraded,
                    ntfy_url=secret_value(cfg.ntfy_url) if notify_parity else None,
                    remote=push_remote if push_remote is not None else bucket,
                )
            missing = len(coverage.coverage.missing) if coverage is not None else 0
            meta["missing_tables"] = missing
            logger.info(
                "%s missing_tables=%d",
                format_kind_summary("curate", session, meta=meta),
                missing,
            )
            write_timing_record("curate", session, meta=meta)
    return result


def _run_incremental(
    root: Path,
    *,
    cfg: Settings,
    source: RawSource,
    code_sha: str | None,
    push_remote: Remote | None,
    data_remote: Remote | None,
    notify_parity: bool,
) -> CurateResult:
    previous = load_curated_latest(root)
    if previous is None and data_remote is not None:
        with timed_phase("remote/pull", log=True):
            previous = pull_curated_latest(root, data_remote)

    if previous is None:
        logger.info("curate: no latest pointer; bootstrapping full rebuild")
        return _run_full(
            root,
            cfg=cfg,
            source=source,
            code_sha=code_sha,
            push_remote=push_remote,
            data_remote=data_remote,
            notify_parity=notify_parity,
            bootstrap=True,
        )

    if data_remote is None:
        raise ValueError(
            "incremental curate requires a data bucket remote "
            "(FPLT_DATA_BUCKET + R2 credentials)"
        )

    restage = False
    new_dirs: list[str] = []
    with timed_phase("remote/pull", log=True):
        with timed_phase("remote/pull previous build", log=True, record=False):
            pull_quarantine(root, cfg)
            pull_build(root, data_remote, previous.build_id)
        restage = _staging_changed(root, previous.build_id)
        if not restage:
            with timed_phase("remote/lsjson", log=True, record=False):
                objects = _list_live_raw(data_remote)
                logger.info("curate: listed %d live raw objects", len(objects))
            # For ``fplt data audit``: staged stamps hide collapsed copies (D2).
            write_raw_event_live(root, raw_event_live_stamps(o.path for o in objects))
            new_dirs = sorted(
                {
                    *capture_dirs_after(objects, previous.raw_cutoff),
                    *understat_match_dirs_missing(
                        objects, staged_understat_matches(root, previous.build_id)
                    ),
                }
            )
            _log_source_counts(objects, new_dirs)
            if not new_dirs:
                logger.info(
                    "curate: no raw captures after raw_cutoff=%s; unchanged",
                    previous.raw_cutoff.isoformat(),
                )
                return CurateResult(
                    manifest=None,
                    pointer=previous,
                    pointer_updated=False,
                    full=False,
                    new_capture_dirs=(),
                    skipped_no_new=True,
                    parity_ok=None,
                )
            with timed_phase("remote/pull capture dirs", log=True, record=False):
                logger.info("curate: pulling %d capture dirs", len(new_dirs))
                pull_capture_dirs(root, data_remote, new_dirs)
    if restage:
        # Hydrating would mix tables staged by the old transforms with new
        # captures staged by the new ones; restage all of raw/ instead.
        return _run_full(
            root,
            cfg=cfg,
            source=source,
            code_sha=code_sha,
            push_remote=push_remote,
            data_remote=data_remote,
            notify_parity=notify_parity,
        )

    clear_staged(root)
    with timed_phase("curate/hydrate", log=True):
        hydrate_staged_from_build(root, previous.build_id)
    _log_tables("hydrate", staged_inventory(root))

    store = DataStore(root)
    raw_root = root / "raw"
    snaps = [
        snap
        for snap in iter_snapshots(raw_root)
        if snap.captured_at > previous.raw_cutoff
    ]
    with timed_phase("curate/ingest", log=True, record=False):
        ingest_raw(
            store,
            raw_root,
            snapshots=snaps,
            event_live_after=previous.raw_cutoff,
        )
        degraded = _side_ingest(store, raw_root)
        _stage_derived(store)
    _log_tables("ingest", staged_inventory(root))

    quarantined = sorted(quarantined_capture_paths(root))
    with timed_phase("curate/build", log=True):
        manifest = build_from_staged(
            root,
            quarantined_captures=quarantined,
            code_sha=code_sha,
        )
    _log_tables("build", {n: e.rows for n, e in manifest.tables.items()})
    cutoff = max(previous.raw_cutoff, raw_cutoff(root))
    pointer, updated = _publish_pointer(
        root,
        manifest,
        cutoff=cutoff,
        settings=cfg,
        push_remote=push_remote if push_remote is not None else data_remote,
    )
    return CurateResult(
        manifest=manifest,
        pointer=pointer,
        pointer_updated=updated,
        full=False,
        new_capture_dirs=tuple(new_dirs),
        skipped_no_new=False,
        parity_ok=None,
        degraded=degraded,
    )


def _run_full(
    root: Path,
    *,
    cfg: Settings,
    source: RawSource,
    code_sha: str | None,
    push_remote: Remote | None,
    data_remote: Remote | None,
    notify_parity: bool,
    bootstrap: bool = False,
) -> CurateResult:
    previous = load_curated_latest(root)
    if previous is None and data_remote is not None and not bootstrap:
        with timed_phase("remote/pull", log=True):
            previous = pull_curated_latest(root, data_remote)
            if previous is not None:
                try:
                    pull_build(root, data_remote, previous.build_id)
                except OfficialPullError:
                    logger.warning(
                        "curate full: prior build %s missing; parity skipped",
                        previous.build_id,
                    )
                    previous = None

    if previous is not None and _staging_changed(root, previous.build_id):
        # Parity only holds between builds of the same staging transforms, and
        # the pointer's cutoff must not bound a restage (#345 bootstrap rule).
        previous = None

    with timed_phase("remote/pull", log=True):
        pull_quarantine(root, cfg)
        if data_remote is not None:
            # Full rebuild is the only path that copies all of raw (#345).
            raw_dest = root / "raw"
            if raw_dest.exists():
                shutil.rmtree(raw_dest)
            raw_dest.mkdir(parents=True, exist_ok=True)
            pull(data_remote, "raw", raw_dest)
        else:
            fetch_raw(root / "raw", cfg, source=source)

    clear_staged(root)
    store = DataStore(root)
    raw_root = root / "raw"
    with timed_phase("curate/ingest", log=True, record=False):
        # Capture keeps writing while the full path copies raw/, so with a
        # pointer only stage what the pointer's build could have seen.
        until = previous.raw_cutoff if previous is not None else None
        if until is None:
            ingest_raw(store, raw_root)
        else:
            snaps = [s for s in iter_snapshots(raw_root) if s.captured_at <= until]
            ingest_raw(store, raw_root, snapshots=snaps, event_live_until=until)
        degraded = _side_ingest(store, raw_root, until=until)
        _stage_derived(store)
    _log_tables("ingest", staged_inventory(root))

    quarantined = sorted(quarantined_capture_paths(root))
    with timed_phase("curate/build", log=True):
        manifest = build_from_staged(
            root,
            quarantined_captures=quarantined,
            code_sha=code_sha,
            # With a pointer the build must match it before anything is pushed;
            # a parity-ok build is the pointer's build, already in the bucket.
            push=previous is None,
        )
    _log_tables("build", {n: e.rows for n, e in manifest.tables.items()})

    parity_ok: bool | None = None
    if previous is not None:
        diff = _parity_diff(manifest, previous, root)
        parity_ok = not diff
        if diff:
            msg = (
                f"curate full parity failed: build_id={manifest.build_id} "
                f"vs pointer={previous.build_id}: {'; '.join(diff)}"
            )
            logger.error(msg)
            if notify_parity:
                notify(
                    secret_value(cfg.ntfy_url),
                    "fplt curate parity",
                    msg,
                    runbook_anchor=CURATE_PARITY,
                )
            raise CurateParityError(msg)

    cutoff = raw_cutoff(root)
    if previous is not None:
        # Staging stopped at the pointer's cutoff; local raw may hold newer dirs.
        cutoff = previous.raw_cutoff
    pointer, updated = _publish_pointer(
        root,
        manifest,
        cutoff=cutoff,
        settings=cfg,
        push_remote=push_remote if push_remote is not None else data_remote,
    )
    return CurateResult(
        manifest=manifest,
        pointer=pointer,
        pointer_updated=updated,
        full=True,
        new_capture_dirs=(),
        skipped_no_new=False,
        parity_ok=parity_ok,
        degraded=degraded,
    )
