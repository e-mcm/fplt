"""F4 coverage contract: measure declared sources, raise when short (§5.2).

``check_coverage`` measures each effective source of a spec against the
coverage universe its staged table declares (``fplt.schemas.coverage``) and
raises ``MissingDataError`` below the floor. It reads the schedule
(``gameweeks``, ``fixtures``, ``players``), so it takes the unscoped view.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field

from fplt.data.pit import PITView
from fplt.schemas.coverage import CoverageUniverse
from fplt.schemas.staged import NULL_IS_VALUE, coverage_universe, entity_key
from fplt.types import GWKey

if TYPE_CHECKING:  # pragma: no cover - import for annotations only
    from fplt.models.spec import ModelSpec

logger = logging.getLogger(__name__)

_WAIVER_PATH = (
    Path(__file__).resolve().parents[3] / "configs" / "ops" / "coverage_waivers.yaml"
)


class MissingDataError(RuntimeError):
    """A staged column has too few non-null values at the cutoff.

    A ``RuntimeError``, not a ``ValueError``, so broad error handlers in model
    code cannot swallow it (design §5.2, F4).

    Attributes:
        table: Staged table that was read.
        column: Column whose values are missing.
        season: Season checked.
        gw: Target gameweek, or ``None`` for a training-season check.
        coverage: Share of expected entities with a non-null value.
        required: Floor the coverage had to reach.
    """

    def __init__(
        self,
        table: str,
        column: str,
        season: str,
        gw: int | None,
        coverage: float,
        required: float,
    ) -> None:
        where = f"season {season}" if gw is None else f"{season} GW{gw}"
        super().__init__(
            f"{table}.{column} covers {coverage:.1%} of expected entities in "
            f"{where}, below the required {required:.1%}"
        )
        self.table = table
        self.column = column
        self.season = season
        self.gw = gw
        self.coverage = coverage
        self.required = required


class CoverageWaivers(BaseModel):
    """Seasons excused from one F4 floor (``configs/ops/coverage_waivers.yaml``).

    ``match_odds_predict_skip_seasons`` skips the predict-time ``match_odds``
    floor only. Fit, other tables, and seasons not listed still raise.
    """

    model_config = ConfigDict(extra="forbid")

    match_odds_predict_skip_seasons: list[str] = Field(default_factory=list)


def coverage_waivers_path() -> Path:
    """Return the repo path of ``configs/ops/coverage_waivers.yaml``."""
    return _WAIVER_PATH


@lru_cache(maxsize=1)
def load_coverage_waivers(path: str | None = None) -> CoverageWaivers:
    """Load the F4 waiver file.

    Args:
        path: Override path. ``None`` reads the repo file. Cached for the
            default path only.

    Raises:
        FileNotFoundError: The file is missing.
        ValueError: The file is not a mapping.
        pydantic.ValidationError: A field is invalid.
    """
    source = coverage_waivers_path() if path is None else Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"coverage waivers not found: {source}")
    loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return CoverageWaivers.model_validate(cast(dict[str, Any], loaded))


def match_odds_predict_skip_seasons() -> frozenset[str]:
    """Seasons whose ``match_odds`` predict floor is waived."""
    return frozenset(load_coverage_waivers().match_odds_predict_skip_seasons)


Phase = Literal["fit", "predict"]

# Column label of the row-presence measure (an entity with any visible row).
ROWS = "(rows)"


@dataclass(frozen=True)
class CoverageScope:
    """The gameweeks one coverage check measures.

    Attributes:
        season: Season measured.
        gws: Scope gameweeks.
        report_gw: GW named in ``MissingDataError``: ``None`` at fit, the
            target GW for a snapshot table, the as-of GW for a result table.
    """

    season: str
    gws: tuple[int, ...]
    report_gw: int | None


def train_seasons(as_of: GWKey, seasons_back: int) -> list[str]:
    """Seasons of a training window, oldest first (as ``allowed_seasons``)."""
    start = int(as_of.season.split("-")[0])
    first = start - max(seasons_back, 1) + 1
    return [f"{year}-{(year + 1) % 100:02d}" for year in range(first, start + 1)]


def fit_scopes(
    view: PITView,
    seasons: Sequence[str],
    *,
    gameweeks: pl.DataFrame | None = None,
) -> list[CoverageScope]:
    """Each season's finished GWs visible at the cutoff.

    "Finished" means ``data_checked`` and before the as-of GW: results are
    final only once checked (AGENTS.md §6), so a GW played but not yet checked
    has no stats to measure. The as-of condition matters for a past-season
    replay, where staging marks every GW of the season checked at once: at GW
    N only GW1..N-1 of that season had results at the deadline. A season
    with no finished GW is skipped (design §5.2), whether it has not started
    yet or is absent from the build. A season that has a schedule but lacks a
    declared source still measures 0 and raises (decision 4).

    ``gameweeks`` is the latest ``gameweeks`` rows at the cutoff (``season``,
    ``gw``, ``data_checked``) when the caller has read them already; it is
    read from ``view`` otherwise.
    """
    if gameweeks is None:
        gameweeks = _gameweeks(view)
    as_of = view.as_of
    before_as_of = (pl.col("season") < as_of.season) | (
        (pl.col("season") == as_of.season) & (pl.col("gw") < as_of.gw)
    )
    finished = gameweeks.filter(pl.col("data_checked") & before_as_of)
    scopes: list[CoverageScope] = []
    for season in seasons:
        gws = finished.filter(pl.col("season") == season)["gw"].sort().to_list()
        if gws:
            scopes.append(CoverageScope(season, tuple(gws), None))
    return scopes


def predict_scopes(
    view: PITView,
    horizon: Sequence[GWKey],
    universe: CoverageUniverse,
    *,
    gameweeks: pl.DataFrame | None = None,
) -> list[CoverageScope]:
    """Scopes of one table at predict (``CoverageUniverse`` timing rules).

    A ``result`` table is measured over the as-of season's finished GWs. A
    ``snapshot`` table is measured per target GW (only the first one when
    ``first_target_only``); a blank target (no ``gameweeks`` row) is skipped.
    ``gameweeks`` is as in ``fit_scopes``.
    """
    if gameweeks is None:
        gameweeks = _gameweeks(view)
    if universe.timing == "result":
        return [
            CoverageScope(scope.season, scope.gws, view.as_of.gw)
            for scope in fit_scopes(view, [view.as_of.season], gameweeks=gameweeks)
        ]
    targets = sorted(horizon)[:1] if universe.first_target_only else sorted(horizon)
    known = set(gameweeks.select("season", "gw").iter_rows())
    return [
        CoverageScope(key.season, (key.gw,), key.gw)
        for key in targets
        if (key.season, key.gw) in known
    ]


def check_call_coverage(
    view: PITView, spec: ModelSpec, phase: Phase, asked: object = None
) -> None:
    """Run ``check_coverage`` for one wrapped ``fit`` / ``predict`` / ``sample``.

    ``scope_view`` calls this on the outermost (unscoped) view. At predict,
    the targeted GWs come from ``asked`` (``target_gws``).

    Raises:
        MissingDataError: As ``check_coverage``.
    """
    gws = target_gws(view, asked) if phase == "predict" else []
    check_coverage(view, spec, phase, gws)


def target_gws(view: PITView, asked: object) -> list[GWKey]:
    """The GWs a ``predict`` / ``sample`` call targets.

    Args:
        view: The view the call reads.
        asked: Its second argument: a horizon (``list[GWKey]``) for a points
            predictor, or the fixtures / player-fixtures frame a component is
            given. A frame without ``gw`` takes it from the fixtures visible
            in the as-of season.

    Returns:
        The targeted GWs, sorted.
    """
    if not isinstance(asked, pl.DataFrame):
        return sorted(cast(Sequence[GWKey], asked))
    frame = asked
    if "gw" not in frame.columns:
        fixtures = (
            view.latest("fixtures", by=["season", "fixture_id"])
            .filter(pl.col("season") == view.as_of.season)
            .select("fixture_id", "gw")
            .collect()
        )
        frame = (
            frame.select("fixture_id")
            .unique()
            .join(fixtures, on="fixture_id", how="inner", validate="1:1")
        )
    if "season" not in frame.columns:
        frame = frame.with_columns(pl.lit(view.as_of.season).alias("season"))
    pairs = frame.select("season", "gw").unique().iter_rows()
    return sorted(GWKey(season, gw) for season, gw in pairs)


def measure_coverage(
    view: PITView, table: str, columns: Collection[str], scope: CoverageScope
) -> dict[str, float]:
    """Measure one declared source in one scope (F4, design §5.2).

    Args:
        view: Unscoped view at the cutoff (the schedule must be readable).
        table: Staged table.
        columns: Declared columns. ``NULL_IS_VALUE`` and universe key
            columns are not counted.
        scope: Season and GWs measured.

    Returns:
        ``ROWS`` (share of expected entities with a visible row), then each
        counted column (share whose latest rows are all non-null), sorted.
        For a ``season`` universe, ``ROWS`` is 1 or 0 and a column's value is
        its non-null share of the season's rows.
    """
    return _measure(_Reads(view), table, columns, scope)


def _measure(
    reads: _Reads, table: str, columns: Collection[str], scope: CoverageScope
) -> dict[str, float]:
    """``measure_coverage`` over one check's shared reads."""
    universe = coverage_universe(table)
    counted = sorted(
        set(columns)
        - NULL_IS_VALUE.get(table, frozenset())
        - {*universe.key, *universe.fallback_key}
    )
    rows = reads.season(
        table, scope.season, [*universe.key, *universe.fallback_key, *counted]
    )
    if universe.entity == "season":
        if rows.is_empty():
            return dict.fromkeys([ROWS, *counted], 0.0)
        shares = {c: int(rows[c].is_not_null().sum()) / rows.height for c in counted}
        return {ROWS: 1.0, **shares}
    expected = _expected(reads, universe.entity, scope)
    if expected.is_empty():
        return dict.fromkeys([ROWS, *counted], 0.0)
    matched = _match(expected, rows, list(universe.key), counted)
    if universe.fallback_key:
        date = pl.col("kickoff_time").dt.date().alias("_date")
        by_date = _match(
            expected.with_columns(date),
            rows.with_columns(date),
            ["team_h_key", "team_a_key", "_date"],
            counted,
        )
        # A fixture with no row on its id takes the rows on its teams + date.
        measures = ["_n", *counted]
        fallback = by_date.select(
            "fixture_id", *[pl.col(m).alias(f"{m}@date") for m in measures]
        )
        matched = matched.join(
            fallback, on="fixture_id", how="left", validate="1:1"
        ).with_columns(
            pl.when(pl.col("_n").is_null())
            .then(pl.col(f"{m}@date"))
            .otherwise(pl.col(m))
            .alias(m)
            for m in measures
        )
    total = expected.height
    out = {ROWS: float(matched["_n"].is_not_null().sum()) / total}
    for column in counted:
        out[column] = float(matched[column].fill_null(False).sum()) / total
    return out


def check_coverage(
    view: PITView, spec: ModelSpec, phase: Phase, gws: Sequence[GWKey] = ()
) -> None:
    """Check every effective source of ``spec`` against its floor (F4).

    Args:
        view: Unscoped view at the cutoff.
        spec: Spec whose ``resolved_data_sources`` are checked.
        phase: ``fit`` (``train_coverage`` per training season) or
            ``predict`` (``predict_coverage`` per scope of ``gws``).
        gws: The predicted horizon (predict only).

    Raises:
        MissingDataError: A source is below its floor; the first failing
            measure (rows before columns) is named.
        ValueError: ``phase`` is not ``fit`` or ``predict``.

    Each table is read once per check (one ``latest()``). A season is
    collected once for the columns asked so far; a later request whose
    columns are a subset of that frame does not collect again. Reads do
    not grow with the horizon.
    """
    from fplt.models.data_sources import resolved_data_sources

    if phase not in ("fit", "predict"):
        raise ValueError(f"phase must be 'fit' or 'predict', got {phase!r}")
    reads = _Reads(view)
    seasons = train_seasons(view.as_of, spec.train_window.seasons_back)
    fit = (
        fit_scopes(view, seasons, gameweeks=reads.gameweeks()) if phase == "fit" else []
    )
    for table, source in resolved_data_sources(spec).items():
        floor = source.train_coverage if phase == "fit" else source.predict_coverage
        if floor is None:
            continue
        universe = coverage_universe(table)
        scopes = (
            fit
            if phase == "fit"
            else predict_scopes(view, gws, universe, gameweeks=reads.gameweeks())
        )
        waived: frozenset[str] = (
            match_odds_predict_skip_seasons()
            if phase == "predict" and table == "match_odds"
            else frozenset()
        )
        for scope in scopes:
            if scope.season in waived:
                logger.warning(
                    "coverage: match_odds predict floor waived for %s GW%s "
                    "(configs/ops/coverage_waivers.yaml; no deadline-visible odds)",
                    scope.season,
                    scope.report_gw,
                )
                continue
            measured = _measure(reads, table, source.columns, scope)
            for column, value in measured.items():
                if value < floor:
                    raise MissingDataError(
                        table, column, scope.season, scope.report_gw, value, floor
                    )


def _gameweeks(view: PITView) -> pl.DataFrame:
    return _Reads(view).gameweeks()


class _Reads:
    """One coverage check's reads, each made once.

    A check measures many scopes (each training season, each target GW)
    against the same few tables, and each scope asks for its own columns.
    Each table gets one ``latest()``. Each ``(table, season)`` is collected
    for the union of columns requested so far. A later request whose columns
    are a subset of that frame selects from it and does not collect again.
    """

    def __init__(self, view: PITView) -> None:
        self._view = view
        self._latest: dict[str, pl.LazyFrame] = {}
        self._frames: dict[tuple[str, str | None], pl.DataFrame] = {}

    def season(self, table: str, season: str, columns: Sequence[str]) -> pl.DataFrame:
        """Latest rows of ``table`` in ``season``, only ``columns``."""
        return self._collect(table, season, columns)

    def gameweeks(self) -> pl.DataFrame:
        """Latest ``gameweeks`` rows of every season: season, gw, data_checked."""
        return self._collect("gameweeks", None, ["season", "gw", "data_checked"])

    def _collect(
        self, table: str, season: str | None, columns: Sequence[str]
    ) -> pl.DataFrame:
        kept = tuple(dict.fromkeys(columns))
        key = (table, season)
        cached = self._frames.get(key)
        if cached is not None and set(kept) <= set(cached.columns):
            return cached.select(kept)
        if table not in self._latest:
            self._latest[table] = self._view.latest(table, by=entity_key(table))
        frame = self._latest[table]
        if season is not None:
            frame = frame.filter(pl.col("season") == season)
        if cached is None:
            want = kept
        else:
            want = tuple(dict.fromkeys((*cached.columns, *kept)))
        collected = frame.select(want).collect()
        self._frames[key] = collected
        return collected.select(kept)


# Schedule columns an expected fixture carries.
_FIXTURE_COLUMNS = ("fixture_id", "team_h_key", "team_a_key", "kickoff_time")


def _expected(reads: _Reads, entity: str, scope: CoverageScope) -> pl.DataFrame:
    """Expected entities of a scope, from the schedule at the cutoff."""
    if entity == "gameweek":
        return pl.DataFrame({"gw": list(scope.gws)}, schema={"gw": pl.Int64})
    fixtures = (
        reads.season("fixtures", scope.season, ["gw", *_FIXTURE_COLUMNS])
        .filter(pl.col("gw").is_in(scope.gws))
        .select(_FIXTURE_COLUMNS)
    )
    if entity == "fixture":
        return fixtures
    teams = (
        pl.concat([fixtures["team_h_key"], fixtures["team_a_key"]])
        .unique()
        .alias("team_key")
    )
    if entity == "team":
        return teams.to_frame()
    players = reads.season("players", scope.season, ["player_key", "team_key"])
    return players.filter(pl.col("team_key").is_in(teams.implode())).select(
        "player_key"
    )


def _match(
    expected: pl.DataFrame, rows: pl.DataFrame, keys: list[str], counted: list[str]
) -> pl.DataFrame:
    """Per expected entity: ``_n`` matching rows, and per column all non-null."""
    stats = (
        rows.filter(pl.all_horizontal(pl.col(k).is_not_null() for k in keys))
        .group_by(keys)
        .agg(
            pl.len().alias("_n"),
            *[pl.col(c).is_not_null().all().alias(c) for c in counted],
        )
    )
    return expected.join(stats, on=keys, how="left", validate="1:1")
