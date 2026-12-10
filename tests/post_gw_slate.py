"""Module-scoped cache of scored post-GW squads.

Post-GW tests that only read tables still go through ``run_post_gw``, which
rescores the same fifteen with captain and vice trials and then again for
regret. One cache per module reuses that score. The season-scale runtime
test keeps its own 20-gameweek world; the cache does not change which world
a test builds.
"""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import polars as pl

_DEPTH = 0
_RESTORE: list[tuple[Any, str, Any]] = []
_MISSES = 0


def cache_misses() -> int:
    """Return how many scored-squad calls have computed a result in this process."""
    return _MISSES


def _freeze(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    return value


def _frame_key(frame: pl.DataFrame | None) -> tuple[Any, ...] | None:
    if frame is None:
        return None
    columns = tuple(frame.columns)
    rows = tuple(_freeze(row) for row in frame.iter_rows())
    return (columns, rows)


def _snapshot_key(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, pl.DataFrame):
        return _frame_key(value)
    ranks = getattr(value, "ranks", None)
    if ranks is not None and hasattr(value, "total_players"):
        ladder = tuple(
            (row.target_rank, row.observed_rank, row.points, row.page) for row in ranks
        )
        return (
            value.season,
            value.captured_at,
            value.league_id,
            value.total_players,
            ladder,
        )
    return ("repr", repr(value))


def _kwargs_key(kwargs: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(sorted((key, _snapshot_key(val)) for key, val in kwargs.items()))


def _install() -> None:
    global _RESTORE
    import fplt.optimise.attainable as attainable
    import fplt.optimise.decision_scoring as decision_scoring
    import fplt.optimise.realised as realised

    real_score = realised.score_gameweek
    real_regret = attainable.component_regret
    real_decisions = decision_scoring.score_gameweek_decisions
    scores: dict[tuple[Any, ...], Any] = {}
    regrets: dict[tuple[Any, ...], pl.DataFrame] = {}
    decisions: dict[tuple[Any, ...], Any] = {}

    def cached_score(
        picks: pl.DataFrame, hit: float = 0.0, chip: str | None = None
    ) -> int:
        global _MISSES
        key = ("score", _frame_key(picks), float(hit), chip)
        if key not in scores:
            _MISSES += 1
            scores[key] = real_score(picks, hit=hit, chip=chip)
        return int(scores[key])

    def cached_regret(
        frame: pl.DataFrame, *, market: pl.DataFrame | None = None
    ) -> pl.DataFrame:
        global _MISSES
        key = ("regret", _frame_key(frame), _frame_key(market))
        if key not in regrets:
            _MISSES += 1
            regrets[key] = real_regret(frame, market=market)
        return regrets[key].clone()

    def cached_decisions(frame: pl.DataFrame, **kwargs: Any) -> Any:
        global _MISSES
        key = ("decisions", _frame_key(frame), _kwargs_key(kwargs))
        if key not in decisions:
            _MISSES += 1
            decisions[key] = real_decisions(frame, **kwargs)
        return decisions[key]

    replacements = {
        id(real_score): cached_score,
        id(real_regret): cached_regret,
        id(real_decisions): cached_decisions,
    }
    restored: list[tuple[Any, str, Any]] = []
    for module in list(sys.modules.values()):
        if module is None:
            continue
        try:
            items = list(vars(module).items())
        except TypeError:
            continue
        for name, current in items:
            replacement = replacements.get(id(current))
            if replacement is None:
                continue
            restored.append((module, name, current))
            setattr(module, name, replacement)
    _RESTORE = restored


def _restore() -> None:
    global _RESTORE
    for module, name, original in _RESTORE:
        setattr(module, name, original)
    _RESTORE = []


@contextmanager
def scored_slate() -> Iterator[None]:
    """Reuse squad scores for the enclosing tests.

    The outermost context installs the cache and restores the original
    functions on exit. Nested uses (a test entering again while the module
    fixture is active) share that cache.
    """
    global _DEPTH
    if _DEPTH:
        _DEPTH += 1
        try:
            yield
        finally:
            _DEPTH -= 1
        return
    _install()
    _DEPTH = 1
    try:
        yield
    finally:
        _DEPTH = 0
        _restore()
