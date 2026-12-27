"""Golden hash: staging output must not drift without bumping STAGING_VERSION.

Records the SHA-256 of ``stage_bootstrap`` + ``stage_event_live`` over the
committed snapshot fixtures. If a staging transform changes output, bump
``STAGING_VERSION`` in ``fplt.store.builds`` and update ``_GOLDEN`` here.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import polars as pl

from fplt.data.staging import stage_bootstrap, stage_event_live
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.store.builds import STAGING_VERSION

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "staging_golden"
_CAPTURED = datetime(2024, 8, 10, 12, 0, 0, tzinfo=UTC)
_SEASON = "2024-25"

# Map STAGING_VERSION → content digest of the recorded fixture staging output.
# When bumping STAGING_VERSION, add a new entry with the new digest; keep old
# entries so history of intentional bumps stays auditable.
_GOLDEN: dict[int, str] = {
    1: "98486842a59fb2163a17a79270f7c2070984c5c3969f509f7c01477aeeba7c6d",
    # 2: curate stages football_data ``match_odds`` (A0); restage on upgrade.
    2: "a8d12eda5c4289530e2f47b040a81d3b076de575d55f56796217a608909bafa0",
    # 3: unchanged player_fixture_stats copies collapse at write (D2); the
    # single-capture fixture output is unchanged, only the version moves.
    3: "21b644b9ef0c54ef3fa5b14a881a6c2af7c5f1fb71ee31f6f607460683c8eb0b",
    # 4: football_data fixtures.csv odds (prematch_captured) and available_at in
    # the match_odds key; fixture output unchanged, only the version moves.
    4: "d6f0b6d935d2a3acdf2d4c8abbe966cb1b94135f2a0c10edeb4336e361fee669",
    # 5: vaastav player_transfers staged; fixture output unchanged.
    5: "5955372800c1a842db8790a1cb3986f8029868ca58d07f88a2e46567f4faddc8",
    # 6: curate stages Touchline ``predicted_lineups``; fixture output unchanged.
    6: "44d513dd26d6c74c25753e0a57a9b2877aa4d9643a724f476a57bc1b21137935",
    # 7: vaastav results-only 2016-17..2020-21 + 2019-20 GW remap; fixture
    # bootstrap output unchanged, only the version moves.
    7: "4fbd66e3861bb7fd27eda3d4d78de648d17dcfc268765f06e20352df267512bc",
    # 8: football_data Monday prematch_scheduled stamp moves to the preceding
    # Friday; fixture bootstrap output unchanged, only the version moves.
    8: "0ab26c617980ea174d753c989bef1dfc69c7d02a50cb4722bb633c643baff629",
    # 9: bootstrap crowd counts stage into player_transfers (fixture gained
    # is_next, total_players and the element transfer fields; earlier
    # versions ignore them, so their digests still hold).
    9: "7a9f6a5c7d3a65f8e483be83221ac75ca19e154a270595292fcb5c95e1cc4d22",
    # 10: football_data early Tuesday / Friday kickoffs take the previous
    # prematch collection; fixture bootstrap output unchanged, only the
    # version moves.
    10: "8aabad0c66a273715d8e442386d372c70a00c2ffd1a47df44c9bdfb01bde42fa",
    # 11: API-Football injuries map fixture_id from staged FPL fixtures;
    # fixture bootstrap output unchanged, only the version moves.
    11: "b2860579ec40888bf13ebbb6bd3369fc6dc0b89ef6f36cc871a97ff673b7ea0c",
    # 12: vaastav players carry the club as of each gameweek (club spells);
    # fixture bootstrap output unchanged, only the version moves.
    12: "aaa63cb96694dd7b6413f71c4257cbb3834f334658761694c476ccffd0804329",
    # 13: a late-joining vaastav player is stamped at his first gameweek's
    # deadline; fixture bootstrap output unchanged, only the version moves.
    13: "810730f9822649814f38a2fbbbbe8b5f4a5d792c71f6318726136736a6992eb5",
    # 14: event_live double gameweeks stage each fixture's own stats; the
    # single-fixture golden output is unchanged, only the version moves.
    14: "07a30b3b1d90ac7cff8ea735ac9d123ed8ca4e894de66043e2ab118945fe2627",
    # 15: curate stages The Odds API captures into ``match_odds``; fixture
    # bootstrap output unchanged, only the version moves.
    15: "19c37e65f95b37751e11cea4c67f9ca2798f73cd9dff00bcd33e9ed5bfac0c1c",
}

# The staged table set each STAGING_VERSION covers. A new staged table needs a
# bump so the next incremental curate restages all of raw/ into it (#697
# added player_transfers without one; only the weekly full run would have
# built it, and its parity check would have failed). Record only the current
# version: the set is what the code stages now.
_STAGED_TABLES: dict[int, frozenset[str]] = {
    15: frozenset(
        {
            "competition_fixtures",
            "fixture_outcomes",
            "fixtures",
            "gameweeks",
            "match_odds",
            "player_fixture_outcomes",
            "player_fixture_stats",
            "player_injuries",
            "player_status",
            "player_transfers",
            "players",
            "predicted_lineups",
            "teams",
            "understat_player_matches",
            "understat_team_matches",
        }
    ),
}


def _canonical_frame_digest(frame: pl.DataFrame) -> str:
    """Stable hex digest of one frame (column-sorted CSV bytes)."""
    if frame.is_empty():
        return hashlib.sha256(b"").hexdigest()
    ordered = frame.select(sorted(frame.columns)).sort(sorted(frame.columns))
    return hashlib.sha256(ordered.write_csv().encode()).hexdigest()


def _stage_fixture_digest() -> str:
    bootstrap = json.loads((_FIXTURES / "bootstrap_static.json").read_text())
    fixtures = json.loads((_FIXTURES / "fixtures.json").read_text())
    live = json.loads((_FIXTURES / "event_live.json").read_text())
    frames = stage_bootstrap(bootstrap, fixtures, _CAPTURED, _SEASON)
    players = frames["players"]
    element_to_player = {
        int(row["element_id"]): int(row["player_key"])
        for row in players.iter_rows(named=True)
    }
    frames["player_fixture_stats"] = stage_event_live(
        live,
        _SEASON,
        gw=1,
        available_at=_CAPTURED,
        element_to_player=element_to_player,
    )
    hasher = hashlib.sha256()
    hasher.update(f"staging_version={STAGING_VERSION}\n".encode())
    for name in sorted(frames):
        hasher.update(f"{name}:{_canonical_frame_digest(frames[name])}\n".encode())
    return hasher.hexdigest()


def test_staging_version_golden_hash() -> None:
    digest = _stage_fixture_digest()
    assert STAGING_VERSION in _GOLDEN, (
        f"STAGING_VERSION={STAGING_VERSION} missing from _GOLDEN; add digest {digest!r}"
    )
    expected = _GOLDEN[STAGING_VERSION]
    if expected == "REPLACE_ME":
        # First landing: print the digest so the PR can pin it.
        raise AssertionError(f"pin _GOLDEN[{STAGING_VERSION}] = {digest!r} then re-run")
    assert digest == expected, (
        "staging output changed without a STAGING_VERSION bump. "
        f"got {digest!r}, expected {expected!r}. "
        "If the change is intentional, bump STAGING_VERSION in "
        "fplt.store.builds and add the new digest to _GOLDEN."
    )


def test_new_staged_table_needs_a_staging_version_bump() -> None:
    """Regression: a new staged table without a bump never reaches history."""
    assert STAGING_VERSION in _STAGED_TABLES, (
        f"record _STAGED_TABLES[{STAGING_VERSION}] = {sorted(STAGED_SCHEMAS)}"
    )
    assert set(STAGED_SCHEMAS) == _STAGED_TABLES[STAGING_VERSION], (
        "STAGED_SCHEMAS changed: bump STAGING_VERSION in fplt.store.builds and "
        "record the new table set (and golden digest) for it"
    )
