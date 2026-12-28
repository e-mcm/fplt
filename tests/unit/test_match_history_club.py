"""Club as of each past match in match-conditioned history (bug kind: meaning).

``other_match_conditioned`` read ``team_goals`` from the latest ``players``
club, so a later move relabelled every earlier match. The fix is opt-in
(``club_as_of_match``); released specs leave it unset.
"""

from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.component_params import resolve_component_params
from fplt.models.components.other.match_conditioned import (
    OtherMatchConditioned,
    _match_history,  # pyright: ignore[reportPrivateUsage]
)
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import load_registry_lock, registry_hashes, spec_hash
from tests.builders import (
    SQUAD_AS_OF,
    add_club_move,
    build_squad_league,
    squad_player_key,
)

_OLD_CLUB, _NEW_CLUB = 3, 7
_MOVER = squad_player_key(_OLD_CLUB, 13)


def _views(root: Path) -> tuple[PITView, PITView]:
    stayed_store = build_squad_league(DataStore(root / "stayed"))
    moved_store = build_squad_league(DataStore(root / "moved"))
    add_club_move(moved_store, player_key=_MOVER, team_key=_NEW_CLUB, gw=SQUAD_AS_OF.gw)
    return (
        PITData(stayed_store).view(SQUAD_AS_OF),
        PITData(moved_store).view(SQUAD_AS_OF),
    )


def _mover(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.filter(pl.col("player_key") == _MOVER)


def test_released_history_reads_pre_move_goals_from_the_new_club(
    tmp_path: Path,
) -> None:
    """The bug, pinned on the released rows (``club_as_of_match`` false)."""
    stayed, moved = _views(tmp_path)
    base = _match_history(stayed, use_defensive=False)
    released = _match_history(moved, use_defensive=False)
    assert _mover(base).height > 0
    assert not _mover(released)["team_goals"].equals(_mover(base)["team_goals"])
    # Teammates who did not move keep their rows.
    others = pl.col("player_key") != _MOVER
    assert_frame_equal(released.filter(others), base.filter(others))


def test_pre_move_history_does_not_change_when_a_later_move_is_added(
    tmp_path: Path,
) -> None:
    """Kind guard (metamorphic): a later move leaves pre-move team goals alone.

    Fails on the released join: those rows take the club after the move.
    """
    stayed, moved = _views(tmp_path)
    base = _match_history(stayed, use_defensive=False)
    fixed = _match_history(moved, use_defensive=False, club_as_of_match=True)
    assert_frame_equal(fixed, base)
    # No move to correct: the two modes agree.
    assert_frame_equal(
        _match_history(stayed, use_defensive=False, club_as_of_match=True),
        base,
    )


def test_unprovable_club_drops_the_history(tmp_path: Path) -> None:
    """A player with no visible club contributes no match-history rows."""
    store = build_squad_league(DataStore(tmp_path))
    stats = store.read("player_fixture_stats").with_columns(
        pl.lit(999_999, dtype=pl.Int64).alias("player_key")
    )
    stats.write_parquet(store.path("player_fixture_stats"))
    view = PITData(store).view(SQUAD_AS_OF)
    out = _match_history(view, use_defensive=False, club_as_of_match=True)
    assert out.is_empty()
    assert "team_goals" in out.columns


def test_fit_passes_club_as_of_match_into_the_goal_deltas(tmp_path: Path) -> None:
    """The component flag, not only the helper, keeps the pre-move offsets."""
    stayed, moved = _views(tmp_path)

    def goals(view: PITView, *, club_as_of_match: bool) -> np.ndarray:
        model = OtherMatchConditioned(
            ModelSpec(
                name="match_club",
                kind="other_match_conditioned",
                params={
                    "club_as_of_match": club_as_of_match,
                    "match_shrinkage": 0.0,
                    "shrinkage": 0.0,
                    "bps_bonus_weight": 0.0,
                },
            )
        )
        model.fit(view)
        return model._delta_goals  # pyright: ignore[reportPrivateUsage]

    stayed_goals = goals(stayed, club_as_of_match=False)
    assert np.allclose(goals(moved, club_as_of_match=True), stayed_goals)
    assert not np.allclose(goals(moved, club_as_of_match=False), stayed_goals)


# The only specs that set the flag: new names minted by the owner-approved
# flip (register mover_history_fix), and the match-conditioned fork of v4 (keep:
# match_other_centred_ab). Every earlier spec stays without it.
# dc_layered_tabicl_minutes_v1 is production v4 with only the minutes heads
# swapped, so it carries v4's base club_as_of_match flag.
_FIX_SPECS = frozenset(
    {
        "dc_layered_lgbm_minutes_v4.yaml",
        "dc_layered_lgbm_crowd_v3.yaml",
        "dc_layered_tabicl_minutes_v1.yaml",
        "dc_layered_lgbm_match_other_v1.yaml",
    }
)


def test_existing_match_specs_stay_byte_identical() -> None:
    """Released YAML does not mention the flag, and locked hashes do not move."""
    root = Path(__file__).resolve().parents[2]
    watched = [
        root / "configs/ops/production.yaml",
        *sorted((root / "configs/models").glob("*.yaml")),
    ]
    for path in watched:
        if path.name in _FIX_SPECS:
            continue
        assert b"club_as_of_match" not in path.read_bytes(), path.name
    resolved = resolve_component_params("other_match_conditioned", {})
    assert resolved["club_as_of_match"] is False
    specs = load_model_specs()
    native = specs["dc_layered_v4_native"]
    assert native.components["other"].kind == "other_player"
    assert "club_as_of_match" not in specs["other_match_conditioned_v1"].params
    assert "club_as_of_match" not in specs["other_match_conditioned_v2"].params
    lock = load_registry_lock()
    live = registry_hashes()
    for name in (
        "other_match_conditioned_v1",
        "other_match_conditioned_v2",
        "dc_layered_match_other_v1",
        "dc_layered_bench_match_other_v1",
        "dc_layered_v4_native",
    ):
        assert live[name] == lock[name]
    raw = dict(specs["other_match_conditioned_v1"].params)
    raw["club_as_of_match"] = True
    opted = specs["other_match_conditioned_v1"].model_copy(update={"params": raw})
    assert spec_hash(opted) != lock["other_match_conditioned_v1"]
