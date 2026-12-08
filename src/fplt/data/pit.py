"""Point-in-time views over staged or curated tables.

Models receive a ``PITView`` and never a store. Rows with ``available_at``
after the gameweek deadline are invisible. Stage B6: construct a view from a
content-addressed curated build via ``PITView.from_build`` /
``PITData.from_build``.
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Collection, Hashable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Protocol, cast

import polars as pl

from fplt.schemas.staged import TABLE_KEYS
from fplt.types import GWKey

logger = logging.getLogger(__name__)


class UndeclaredTableError(RuntimeError):
    """A scoped view was asked for a table its owner does not declare (F3).

    A ``RuntimeError``, not a ``ValueError`` / ``KeyError``, so broad error
    handlers in model code cannot swallow it (design §4.4).

    Attributes:
        table: Staged table that was read.
        owner: Spec name or ``feature@version`` the view is scoped to.
    """

    def __init__(self, table: str, owner: str) -> None:
        super().__init__(
            f"{owner} read table {table!r}, which it does not declare "
            "(ModelSpec.data_sources / @feature inputs)"
        )
        self.table = table
        self.owner = owner


@functools.lru_cache(maxsize=1024, typed=True)
def _literal(cutoff: datetime, zone: tzinfo | None, fold: int) -> pl.Expr:
    """Build the polars literal for ``cutoff``; ``zone`` and ``fold`` are keys only."""
    return pl.lit(cutoff)


def _cutoff_literal(cutoff: datetime) -> pl.Expr:
    """Return the polars literal for a PIT cutoff, built once per cutoff.

    Building a time-zone-aware datetime literal costs about 0.15 ms, and
    ``PITView.table`` runs about 50 times per fit and predict on the test league
    (more at production scale, where reads repeat per fixture). The cache is
    module-level so ``PITView`` gains no state (equality, hash, pickling and
    ``cache_identity`` are unchanged). The key adds ``tzinfo`` and ``fold``
    because datetimes that compare equal can still build different literals:
    the same instant in another zone gives another dtype, and ``fold`` picks
    a different instant in a repeated wall-clock hour.
    """
    return _literal(cutoff, cutoff.tzinfo, cutoff.fold)


class TableSource(Protocol):
    """Anything that can hand back a staged table by name."""

    def table(self, name: str) -> pl.LazyFrame: ...

    def deadline(self, gw: GWKey) -> datetime: ...


@dataclass(frozen=True)
class _SeasonWindow:
    """Hide rows from seasons outside a training window."""

    inner: TableSource
    seasons: frozenset[str]

    def table(self, name: str) -> pl.LazyFrame:
        frame = self.inner.table(name)
        if "season" not in frame.collect_schema().names():
            return frame
        return frame.filter(pl.col("season").is_in(sorted(self.seasons)))

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


@dataclass(frozen=True)
class _Scope:
    """Expose only declared tables, each projected to its declared columns.

    ``columns`` holds ``(table, kept columns)`` pairs sorted by table; ``None``
    keeps every column the inner source exposes (a feature view narrows
    tables only). Grain-key columns are always kept. Stacked scopes compose:
    the outer one checks first, then the inner one, so a nested view sees the
    intersection.
    """

    inner: TableSource
    owner: str
    columns: tuple[tuple[str, frozenset[str] | None], ...]

    def table(self, name: str) -> pl.LazyFrame:
        allowed = dict(self.columns)
        if name not in allowed:
            raise UndeclaredTableError(name, self.owner)
        frame = self.inner.table(name)
        declared = allowed[name]
        if declared is None:
            return frame
        keep = declared | {"season", "available_at", *TABLE_KEYS.get(name, ())}
        return frame.select(
            [column for column in frame.collect_schema().names() if column in keep]
        )

    def deadline(self, gw: GWKey) -> datetime:
        return self.inner.deadline(gw)


@dataclass(frozen=True)
class PITView:
    """Rows visible at one gameweek deadline.

    Optional ``build_id`` records which curated build backed the view
    (``None`` when reading the migration ``staged/`` tree via ``DataStore``).
    """

    as_of: GWKey
    cutoff: datetime
    _source: TableSource
    build_id: str | None = None

    @classmethod
    def from_build(
        cls,
        data_dir: Path,
        build_id: str,
        *,
        deadline: datetime,
        as_of: GWKey,
    ) -> PITView:
        """Construct a view over a curated build at an explicit deadline.

        Args:
            data_dir: Local data root holding ``curated/``.
            build_id: Curated build id (``builds/build=<id>.json``).
            deadline: PIT cutoff (usually the FPL deadline for ``as_of``).
            as_of: Gameweek key models use for horizon / season context.

        Returns:
            A ``PITView`` whose tables come from the build's content-addressed
            parquet files.
        """
        from fplt.store.builds import CuratedBuildSource

        source = CuratedBuildSource.load(data_dir, build_id)
        return cls(
            as_of=as_of,
            cutoff=deadline,
            _source=source,
            build_id=build_id,
        )

    def within_seasons(self, seasons: set[str]) -> PITView:
        """A view that also hides rows from other seasons."""
        window = _SeasonWindow(self._source, frozenset(seasons))
        return PITView(
            as_of=self.as_of,
            cutoff=self.cutoff,
            _source=window,
            build_id=self.build_id,
        )

    def scoped(
        self, sources: Mapping[str, Collection[str] | None], owner: str
    ) -> PITView:
        """A view that exposes only ``sources`` (F3 scoped view, design §4.4).

        Reading any other table (``table``, ``latest`` or
        ``closing_proxy_match_odds`` without ``match_odds``) raises
        ``UndeclaredTableError``. Frames are projected to the declared columns
        plus the grain-key columns (``season``, the entity key,
        ``available_at``), so an undeclared column is not there to read.
        ``rewind`` and ``within_seasons`` keep the scope. Scoping a scoped view
        narrows it further; repeating the same scope returns this view.

        Args:
            sources: Declared columns per staged table; ``None`` keeps every
                column the view already exposes (tables-only narrowing).
            owner: Spec name or ``feature@version``, named in the error.

        Returns:
            The scoped view (same cutoff, season window and build).
        """
        columns = tuple(
            sorted(
                (table, None if cols is None else frozenset(cols))
                for table, cols in sources.items()
            )
        )
        source = self._source
        if (
            isinstance(source, _Scope)
            and source.owner == owner
            and source.columns == columns
        ):
            return self
        return PITView(
            as_of=self.as_of,
            cutoff=self.cutoff,
            _source=_Scope(source, owner, columns),
            build_id=self.build_id,
        )

    def rewind(self, as_of: GWKey, cutoff: datetime | None = None) -> PITView:
        """The same source (and season window) seen at an earlier deadline.

        Used by components that need genuinely out-of-sample predictions on
        past deadlines (e.g. ``isotonic_minutes`` fits its calibration maps on
        prior-season refits; ``stacked_gbm`` trains on out-of-sample layered
        forecasts). A rewound view can only hide more rows, never reveal any,
        so it cannot leak past ``self.cutoff``.

        Args:
            as_of: Gameweek key for the earlier deadline.
            cutoff: The earlier PIT cutoff. Defaults to ``as_of``'s deadline.

        Returns:
            A ``PITView`` with ``cutoff`` and ``as_of`` replaced.

        Raises:
            ValueError: ``cutoff`` is after this view's cutoff.
        """
        if cutoff is None:
            cutoff = self._source.deadline(as_of)
        if cutoff > self.cutoff:
            raise ValueError(
                f"cannot rewind forward: {cutoff.isoformat()} is after "
                f"{self.cutoff.isoformat()}"
            )
        return PITView(
            as_of=as_of, cutoff=cutoff, _source=self._source, build_id=self.build_id
        )

    @property
    def is_scoped(self) -> bool:
        """Whether a scope (``scoped``) narrows this view, under any season window.

        ``scope_view`` runs the F4 coverage check only on a view that is not
        scoped yet: the outermost model call (design §5.2).
        """
        source = self._source
        while isinstance(source, _SeasonWindow | _Scope):
            if isinstance(source, _Scope):
                return True
            source = source.inner
        return False

    @property
    def cache_identity(self) -> Hashable:
        """Opaque, hashable identity of the backing source (and season window).

        Two views over the same store, season window and scope compare equal
        (a differently scoped view never shares a cache entry), so an
        in-process cache of results that do not depend on the cutoff can be
        shared across deadlines. The returned object keeps the source alive
        while a cache holds it. Never read tables through it.
        """
        return (self.build_id, cast(Hashable, self._source))

    def table(self, name: str) -> pl.LazyFrame:
        """Rows of ``name`` with ``available_at`` at or before the cutoff."""
        frame = self._source.table(name)
        if "available_at" not in frame.collect_schema().names():
            return frame
        return frame.filter(pl.col("available_at") <= _cutoff_literal(self.cutoff))

    def latest(self, name: str, by: list[str]) -> pl.LazyFrame:
        """Last visible row for each key in ``by``."""
        return self.table(name).sort("available_at").unique(subset=by, keep="last")

    def closing_proxy_match_odds(self) -> pl.LazyFrame:
        """``match_odds`` rows with ``odds_kind=closing_proxy``, ignoring cutoff.

        Closing lines are staged with ``available_at = kickoff`` (after the FPL
        deadline). This escape hatch is for the labelled closing-proxy scoreline
        baseline and DC market prior only — never claim deadline-safe PIT.
        Season windows from ``within_seasons`` still apply, and a scoped view
        raises ``UndeclaredTableError`` unless it declares ``match_odds``.
        """
        frame = self._source.table("match_odds")
        return frame.filter(pl.col("odds_kind") == "closing_proxy")


def staged_as_ofs(source: TableSource, as_ofs: Iterable[GWKey]) -> list[GWKey]:
    """Keep only deadlines that have a staged ``gameweeks`` row, in order.

    A whole gameweek can vanish from history: every 2022-23 GW7 fixture was
    postponed (rescheduled into later events), so the staged ``gameweeks``
    table has no GW7 and ``deadline`` raises ``KeyError``. A blank gameweek
    has no deadline, so it has no PIT cutoff and nothing to predict *from*;
    skipping it (with a warning) is the only correct behaviour. Every GW
    window expansion goes through here or ``gameweek_window`` (enforced by
    ``tests/unit/test_gameweek_window_guard.py``).

    Args:
        source: Store or curated build exposing the ``gameweeks`` table.
        as_ofs: Candidate deadlines.

    Returns:
        ``as_ofs`` minus keys with no staged gameweek, order preserved.
    """
    keys = list(as_ofs)
    if not keys:
        return []
    staged = {
        (str(season), int(gw))
        for season, gw in source.table("gameweeks")
        .select("season", "gw")
        .unique()
        .collect()
        .iter_rows()
    }
    kept = [key for key in keys if (key.season, key.gw) in staged]
    missing = [f"{k.season} gw{k.gw}" for k in keys if (k.season, k.gw) not in staged]
    if missing:
        logger.warning(
            "skipping %d deadline(s) with no staged gameweek: %s",
            len(missing),
            ", ".join(missing),
        )
    return kept


def gameweek_window(
    source: TableSource, seasons: str | Iterable[str], from_gw: int, to_gw: int
) -> list[GWKey]:
    """Expand ``from_gw``..``to_gw`` (inclusive) per season into staged deadlines.

    Use this instead of ``[GWKey(s, gw) for gw in range(...)]``: blank
    gameweeks (no staged row) are skipped with a warning. See
    ``staged_as_ofs``.

    Args:
        source: Store or curated build exposing the ``gameweeks`` table.
        seasons: One season label or several, expanded in the given order.
        from_gw: First gameweek inclusive.
        to_gw: Last gameweek inclusive.

    Returns:
        ``GWKey`` deadlines season by season, blank gameweeks omitted.

    Raises:
        KeyError: A season has no staged gameweeks at all. That is missing
            data or a typo, not a blank gameweek, so it is not skipped.
    """
    labels = [seasons] if isinstance(seasons, str) else list(seasons)
    known = set(
        source.table("gameweeks")
        .select(pl.col("season").cast(pl.String))
        .unique()
        .collect()
        .get_column("season")
        .to_list()
    )
    unknown = [season for season in labels if season not in known]
    if unknown:
        raise KeyError(f"no staged gameweeks for season(s) {', '.join(unknown)}")
    return staged_as_ofs(
        source,
        (GWKey(season, gw) for season in labels for gw in range(from_gw, to_gw + 1)),
    )


def horizon_gameweeks(gw: int, horizon: int) -> list[int]:
    """Target gameweeks of a ``horizon``-week forecast or plan made at ``gw``.

    The horizon counts calendar gameweeks from the deadline itself, capped
    at 38: H=3 at GW3 is ``[3, 4, 5]`` even when GW4 is blank. Predictions
    (``horizon_for``), the planner's steps (``run_plan``, the season sim),
    the stored plan ``horizon`` and ``covered_horizon`` all use this, so they
    agree. A blank target is not dropped: it has no fixtures, so it gets no
    prediction rows and the planner treats it as a step where everyone
    scores zero (free transfers still bank, as in the season sim). Targets
    are never used as deadlines, so a blank target never reaches
    ``PITData.deadline``; expand *deadlines* with ``gameweek_window``.

    Args:
        gw: Deadline gameweek the forecast or plan is made at.
        horizon: Weeks requested, including ``gw``.

    Returns:
        Target gameweeks in step order; empty when ``horizon < 1`` or
        ``gw > 38``.
    """
    return [gw + offset for offset in range(horizon) if gw + offset <= 38]


class PITData:
    """Build a view of a store (or curated build) as of a gameweek deadline."""

    def __init__(self, source: TableSource, *, build_id: str | None = None) -> None:
        self._source = source
        self.build_id = build_id

    @classmethod
    def from_build(cls, data_dir: Path, build_id: str) -> PITData:
        """PIT accessor over one curated build.

        Args:
            data_dir: Local data root holding ``curated/``.
            build_id: Curated build id.

        Returns:
            ``PITData`` whose ``view`` / ``deadline`` read the build's tables.
        """
        from fplt.store.builds import CuratedBuildSource

        return cls(CuratedBuildSource.load(data_dir, build_id), build_id=build_id)

    def deadline(self, gw: GWKey) -> datetime:
        """Deadline of ``gw`` according to the store."""
        return self._source.deadline(gw)

    def staged(self, as_ofs: Iterable[GWKey]) -> list[GWKey]:
        """``as_ofs`` minus blank gameweeks (see ``staged_as_ofs``)."""
        return staged_as_ofs(self._source, as_ofs)

    def window(
        self, seasons: str | Iterable[str], from_gw: int, to_gw: int
    ) -> list[GWKey]:
        """Staged deadlines for a GW range (see ``gameweek_window``)."""
        return gameweek_window(self._source, seasons, from_gw, to_gw)

    def view(self, as_of: GWKey) -> PITView:
        """A view that hides anything published after ``as_of``'s deadline."""
        return PITView(
            as_of=as_of,
            cutoff=self.deadline(as_of),
            _source=self._source,
            build_id=self.build_id,
        )
