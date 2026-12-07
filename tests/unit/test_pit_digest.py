"""B6 follow-up: content digests of PIT-visible tables for component-cache keys."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

import fplt.data.pit_digest as pit_digest
from fplt.data.pit import PITData, PITView
from fplt.data.pit_digest import frame_digest, pit_inputs_digest, pit_table_digest
from fplt.data.store import DataStore
from fplt.models.component_cache import (
    component_hashes_for_spec,
    fit_or_load_component,
)
from fplt.models.spec import load_model_specs
from fplt.store.builds import CuratedBuildSource, build_from_staged
from fplt.store.fingerprint import component_input_tables
from fplt.types import GWKey
from tests.builders import build_league

_AS_OF = GWKey("2024-25", 1)
_CUTOFF = datetime(2024, 8, 16, 17, tzinfo=UTC)
_EARLY = _CUTOFF - timedelta(days=3)
_LATE = _CUTOFF + timedelta(days=1)


class _MemorySource:
    """In-memory ``TableSource`` (hashed by identity, like ``DataStore``)."""

    def __init__(self, tables: dict[str, pl.DataFrame]) -> None:
        self._tables = tables

    def table(self, name: str) -> pl.LazyFrame:
        return self._tables[name].lazy()

    def deadline(self, gw: GWKey) -> datetime:
        return _CUTOFF - timedelta(days=7 * (_AS_OF.gw - gw.gw))


def _stats(points: list[int], at: list[datetime], seasons: list[str] | None = None):
    return pl.DataFrame(
        {
            "season": seasons or ["2024-25"] * len(points),
            "player_key": list(range(len(points))),
            "total_points": points,
            "available_at": at,
        },
        schema_overrides={"available_at": pl.Datetime("us", "UTC")},
    )


def _odds(kinds: list[str], prices: list[float], at: list[datetime]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": ["2024-25"] * len(kinds),
            "odds_kind": kinds,
            "home": prices,
            "available_at": at,
        },
        schema_overrides={"available_at": pl.Datetime("us", "UTC")},
    )


def _view(**tables: pl.DataFrame) -> PITView:
    return PITView(as_of=_AS_OF, cutoff=_CUTOFF, _source=_MemorySource(tables))


def test_frame_digest_ignores_row_and_column_order() -> None:
    frame = _stats([1, 2, 3], [_EARLY, _EARLY, _CUTOFF])
    shuffled = frame.reverse().select(list(reversed(frame.columns)))
    assert frame_digest(shuffled) == frame_digest(frame)
    assert len(frame_digest(frame)) == 64


def test_frame_digest_sees_values_duplicates_dtypes_and_empty() -> None:
    frame = _stats([1, 2], [_EARLY, _EARLY])
    digest = frame_digest(frame)
    assert frame_digest(_stats([1, 3], [_EARLY, _EARLY])) != digest
    # A duplicated row is new content (row hashes are summed, not unioned).
    assert frame_digest(pl.concat([frame, frame.head(1)])) != digest
    assert frame_digest(frame.cast({"total_points": pl.Int32})) != digest
    empty = frame.clear()
    assert frame_digest(empty) == frame_digest(empty.clone())
    assert frame_digest(empty) != frame_digest(empty.drop("total_points"))


def test_frame_digest_is_stable_across_processes() -> None:
    """Not Python ``hash()``: another interpreter gets the same digest."""
    code = (
        "import polars as pl\n"
        "from fplt.data.pit_digest import frame_digest\n"
        "f = pl.DataFrame({'a': [1, None], 's': ['x', None], 'f': [0.5, 2.0]})\n"
        "print(frame_digest(f))\n"
    )
    env = {**os.environ, "PYTHONHASHSEED": "12345"}
    out = subprocess.run(  # noqa: S603 - fixed argv, no shell
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    here = pl.DataFrame({"a": [1, None], "s": ["x", None], "f": [0.5, 2.0]})
    assert out.stdout.strip() == frame_digest(here)


def test_pit_table_digest_counts_only_rows_at_or_before_cutoff() -> None:
    base = _stats([1, 2, 9], [_EARLY, _CUTOFF, _LATE])
    digest = pit_table_digest(_view(player_fixture_stats=base), "player_fixture_stats")
    # Changed row after the deadline: same visible content, same digest.
    after = _stats([1, 2, 7], [_EARLY, _CUTOFF, _LATE])
    extra = pl.concat([base, _stats([5], [_LATE])])
    for frame in (after, extra):
        view = _view(player_fixture_stats=frame)
        assert pit_table_digest(view, "player_fixture_stats") == digest
    # Changed row exactly at, or before, the deadline: different digest.
    at_cutoff = _stats([1, 3, 9], [_EARLY, _CUTOFF, _LATE])
    before = _stats([0, 2, 9], [_EARLY, _CUTOFF, _LATE])
    for frame in (at_cutoff, before):
        view = _view(player_fixture_stats=frame)
        assert pit_table_digest(view, "player_fixture_stats") != digest


def test_pit_table_digest_respects_season_window() -> None:
    seasons = ["2023-24", "2024-25"]
    base = _stats([1, 2], [_EARLY, _EARLY], seasons)
    other = _stats([5, 2], [_EARLY, _EARLY], seasons)
    narrow = {"2024-25"}
    a = _view(player_fixture_stats=base).within_seasons(narrow)
    b = _view(player_fixture_stats=other).within_seasons(narrow)
    assert pit_table_digest(a, "player_fixture_stats") == pit_table_digest(
        b, "player_fixture_stats"
    )
    full = _view(player_fixture_stats=other)
    assert pit_table_digest(full, "player_fixture_stats") != pit_table_digest(
        _view(player_fixture_stats=base), "player_fixture_stats"
    )


def test_match_odds_digest_covers_late_closing_proxy_rows() -> None:
    """Closing lines are readable past the cutoff, so they are hashed too."""
    base = _odds(["opening", "closing_proxy"], [2.0, 2.1], [_EARLY, _LATE])
    digest = pit_table_digest(_view(match_odds=base), "match_odds")
    moved_close = _odds(["opening", "closing_proxy"], [2.0, 2.3], [_EARLY, _LATE])
    assert pit_table_digest(_view(match_odds=moved_close), "match_odds") != digest
    late_open = pl.concat([base, _odds(["opening"], [1.9], [_LATE])])
    assert pit_table_digest(_view(match_odds=late_open), "match_odds") == digest
    # An on-time closing line is counted once, not twice.
    on_time = _odds(["closing_proxy"], [2.1], [_EARLY])
    once = frame_digest(on_time)
    assert pit_table_digest(_view(match_odds=on_time), "match_odds") == once


def test_pit_table_digest_memoises_per_source_cutoff_and_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []
    real = pit_digest.frame_digest

    def counting(frame: pl.DataFrame) -> str:
        calls.append(frame.height)
        return real(frame)

    monkeypatch.setattr(pit_digest, "frame_digest", counting)
    view = _view(player_fixture_stats=_stats([1, 2], [_EARLY, _LATE]))
    first = pit_table_digest(view, "player_fixture_stats")
    assert pit_table_digest(view, "player_fixture_stats") == first
    same_source = PITView(as_of=_AS_OF, cutoff=_CUTOFF, _source=view._source)
    assert pit_table_digest(same_source, "player_fixture_stats") == first
    assert len(calls) == 1
    earlier = view.rewind(_AS_OF, _EARLY - timedelta(days=1))
    assert pit_table_digest(earlier, "player_fixture_stats") != first
    assert calls == [1, 0]


def test_pit_inputs_digest_order_and_duplicate_insensitive() -> None:
    tables = {
        "player_fixture_stats": _stats([1], [_EARLY]),
        "match_odds": _odds(["opening"], [2.0], [_EARLY]),
    }
    view = _view(**tables)
    digest = pit_inputs_digest(view, ["player_fixture_stats", "match_odds"])
    assert pit_inputs_digest(view, ("match_odds", "player_fixture_stats")) == digest
    assert pit_inputs_digest(view, ["match_odds"] * 2 + ["player_fixture_stats"]) == (
        digest
    )
    # Fewer tables or a changed visible row: different digest.
    assert pit_inputs_digest(view, ["match_odds"]) != digest
    changed = _view(**{**tables, "player_fixture_stats": _stats([4], [_EARLY])})
    assert pit_inputs_digest(changed, ["player_fixture_stats", "match_odds"]) != (
        digest
    )


def test_curated_source_and_view_identity_are_hashable(tmp_path: Path) -> None:
    """Regression: ``CuratedBuildSource`` held a dict, so its hash raised."""
    build_league(DataStore(tmp_path))
    build_id = build_from_staged(tmp_path, code_sha="abc", push=False).build_id
    source = CuratedBuildSource.load(tmp_path, build_id)
    assert hash(source) == hash(CuratedBuildSource.load(tmp_path, build_id))
    view = PITData.from_build(tmp_path, build_id).view(_AS_OF)
    assert isinstance(hash(view.cache_identity), int)


def _post_deadline_capture(store: DataStore) -> None:
    """A later capture: new player_status rows after the GW1 deadline."""
    cutoff = store.deadline(_AS_OF)
    late = store.read("player_status").with_columns(
        pl.lit(cutoff + timedelta(days=1))
        .cast(pl.Datetime("us", "UTC"))
        .alias("available_at"),
        (pl.col("ep_next") + 5).alias("ep_next"),
    )
    store.write("player_status", late)


def _pre_deadline_capture(store: DataStore) -> None:
    """A backfill: changed player_status rows before the GW1 deadline."""
    cutoff = store.deadline(_AS_OF)
    # Restamp only the rows visible at the deadline: one per player, so the
    # backfill stays unique on (season, player_key, available_at).
    visible = store.read("player_status").filter(pl.col("available_at") <= cutoff)
    early = visible.with_columns(
        pl.lit(cutoff - timedelta(hours=1))
        .cast(pl.Datetime("us", "UTC"))
        .alias("available_at"),
        (pl.col("ep_next") + 1).alias("ep_next"),
    )
    store.write("player_status", early)


def test_new_build_with_same_visible_content_hits_cache(tmp_path: Path) -> None:
    """Regression: a new ``build_id`` no longer forces a component-cache miss.

    The key used to carry the curated ``build_id``, so every new build (one
    every ~3h) refit every historical deadline. Now it carries the digest of
    the slot's input tables visible at the deadline.
    """
    data_dir = tmp_path / "data"
    store = build_league(DataStore(data_dir))
    first = build_from_staged(data_dir, code_sha="abc", push=False).build_id
    _post_deadline_capture(store)
    second = build_from_staged(data_dir, code_sha="abc", push=False).build_id
    _pre_deadline_capture(store)
    third = build_from_staged(data_dir, code_sha="abc", push=False).build_id
    assert len({first, second, third}) == 3

    spec = load_model_specs()["dc_layered_v4"]
    hashes = component_hashes_for_spec(spec)
    tables = component_input_tables(spec.components["score"])
    assert "player_status" in tables
    calls: list[str] = []

    def lookup(build_id: str) -> tuple[str, bool]:
        view = PITData.from_build(data_dir, build_id).view(_AS_OF)
        assert view.build_id == build_id

        def fit() -> dict[str, str]:
            calls.append(build_id)
            return {"fitted_on": build_id}

        _, key, hit = fit_or_load_component(
            tmp_path / "cache",
            slot="score",
            component_spec=spec.components["score"],
            component_hashes=hashes,
            lockfile_hash="e" * 64,
            data_digest=pit_inputs_digest(view, tables),
            deadline=_AS_OF,
            fit=fit,
        )
        return key, hit

    key_first, hit_first = lookup(first)
    key_second, hit_second = lookup(second)
    key_third, hit_third = lookup(third)
    assert (hit_first, hit_second, hit_third) == (False, True, False)
    assert key_second == key_first
    assert key_third != key_first
    assert calls == [first, third]
