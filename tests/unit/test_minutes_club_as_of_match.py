"""Club as of each past match in minutes history (bug kind: meaning).

``empirical_minutes_v2`` training rows and ``bench_minutes`` team budgets
joined the latest ``players`` club onto past appearances, so a later move
relabelled every earlier match. The fix is opt-in (``club_as_of_match``);
released specs leave it unset.
"""

from pathlib import Path

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from fplt.data.pit import PITData, PITView
from fplt.data.store import DataStore
from fplt.models.component_params import resolve_component_params
from fplt.models.components.minutes.bench import BenchMinutes
from fplt.models.components.minutes.empirical_v2 import (
    EmpiricalMinutesV2,
    _training_rows,  # pyright: ignore[reportPrivateUsage]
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
# Cameos in GW1, GW3 and GW6, so a later move changes a team bench budget.
_MOVER = squad_player_key(_OLD_CLUB, 13)
_WINDOWS = (3, 5, 10)


def _views(root: Path) -> tuple[PITView, PITView]:
    stayed_store = build_squad_league(DataStore(root / "stayed"))
    moved_store = build_squad_league(DataStore(root / "moved"))
    add_club_move(moved_store, player_key=_MOVER, team_key=_NEW_CLUB, gw=SQUAD_AS_OF.gw)
    return (
        PITData(stayed_store).view(SQUAD_AS_OF),
        PITData(moved_store).view(SQUAD_AS_OF),
    )


def _mover_stats(view: PITView) -> pl.DataFrame:
    stats = view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    return stats.filter(pl.col("player_key") == _MOVER)


def test_released_training_rows_label_pre_move_matches_with_the_new_club(
    tmp_path: Path,
) -> None:
    """The bug, pinned on the released rows (``club_as_of_match`` false)."""
    stayed, moved = _views(tmp_path)
    stats = _mover_stats(stayed)
    base = _training_rows(stayed, stats, _WINDOWS)
    released = _training_rows(moved, stats, _WINDOWS)
    assert base.height > 0
    assert released.height == base.height
    # He never played for the new club, yet home / opponent context moved.
    assert not released["was_home"].equals(base["was_home"])
    assert not released["opp_strength"].equals(base["opp_strength"])


def test_pre_move_training_rows_do_not_change_when_a_later_move_is_added(
    tmp_path: Path,
) -> None:
    """Kind guard (metamorphic): a later move leaves pre-move rows alone.

    Fails on the released join: those rows take the club after the move.
    """
    stayed, moved = _views(tmp_path)
    stats = _mover_stats(stayed)
    base = _training_rows(stayed, stats, _WINDOWS, club_as_of_match=True)
    fixed = _training_rows(moved, stats, _WINDOWS, club_as_of_match=True)
    assert_frame_equal(fixed, base)
    # No move to correct: the two modes agree.
    assert_frame_equal(_training_rows(stayed, stats, _WINDOWS), base)


def test_training_rows_replace_a_team_key_already_on_the_stats(tmp_path: Path) -> None:
    """A stale ``team_key`` on the stats is not the club of the match."""
    stayed, moved = _views(tmp_path)
    stats = _mover_stats(stayed).with_columns(pl.lit(_NEW_CLUB).alias("team_key"))
    base = _training_rows(stayed, _mover_stats(stayed), _WINDOWS, club_as_of_match=True)
    fixed = _training_rows(moved, stats, _WINDOWS, club_as_of_match=True)
    assert "team_key" in stats.columns
    assert_frame_equal(fixed, base)


def test_unprovable_club_drops_every_training_row(tmp_path: Path) -> None:
    """A player with no visible club contributes no logistic rows."""
    stayed, _moved = _views(tmp_path)
    stats = _mover_stats(stayed).with_columns(
        pl.lit(999_999, dtype=pl.Int64).alias("player_key")
    )
    out = _training_rows(stayed, stats, _WINDOWS, club_as_of_match=True)
    assert out.is_empty()
    assert "y_start" in out.columns


def test_fit_passes_club_as_of_match_into_the_logits(tmp_path: Path) -> None:
    """The component flag, not only the helper, keeps the pre-move logits."""
    stayed, moved = _views(tmp_path)

    def beta(view: PITView, *, club_as_of_match: bool) -> list[float]:
        model = EmpiricalMinutesV2(
            ModelSpec(
                name="minutes_club",
                kind="empirical_minutes_v2",
                params={
                    "club_as_of_match": club_as_of_match,
                    "calibrate_chance_flags": False,
                    "soft_squad": False,
                },
            )
        )
        model.fit(view)
        return [
            float(value)
            for value in model._start_beta  # pyright: ignore[reportPrivateUsage]
        ]

    assert beta(moved, club_as_of_match=True) == pytest.approx(
        beta(stayed, club_as_of_match=False)
    )
    assert beta(moved, club_as_of_match=False) != pytest.approx(
        beta(stayed, club_as_of_match=False)
    )


def _budgets(
    view: PITView,
    *,
    club_as_of_match: bool,
    available: pl.DataFrame | None = None,
) -> dict[int, float]:
    model = BenchMinutes(
        ModelSpec(
            name="bench_club",
            kind="bench_minutes",
            params={
                "club_as_of_match": club_as_of_match,
                "calibrate_chance_flags": False,
                "logistic_blend": 0.0,
                "soft_squad": False,
            },
        )
    )
    if available is None:
        model.fit(view)
    else:
        model._fit_team_budgets(view, available)  # pyright: ignore[reportPrivateUsage]
    return dict(model._team_subs)  # pyright: ignore[reportPrivateUsage]


def test_released_bench_budgets_count_pre_move_cameos_for_the_new_club(
    tmp_path: Path,
) -> None:
    """The bug, pinned: released budgets follow the club after the move."""
    stayed, moved = _views(tmp_path)
    base = _budgets(stayed, club_as_of_match=False)
    released = _budgets(moved, club_as_of_match=False)
    assert base[_OLD_CLUB] != pytest.approx(released[_OLD_CLUB])
    assert released[_NEW_CLUB] != pytest.approx(base[_NEW_CLUB])


def test_pre_move_bench_budgets_do_not_change_when_a_later_move_is_added(
    tmp_path: Path,
) -> None:
    """Kind guard (metamorphic): a later move leaves earlier cameo budgets."""
    stayed, moved = _views(tmp_path)
    base = _budgets(stayed, club_as_of_match=False)
    fixed = _budgets(moved, club_as_of_match=True)
    assert fixed.keys() == base.keys()
    for team, rate in base.items():
        assert fixed[team] == pytest.approx(rate)
    # No mover: the flag does not change a squad that stayed put.
    same = _budgets(stayed, club_as_of_match=True)
    assert same.keys() == base.keys()
    for team, rate in base.items():
        assert same[team] == pytest.approx(rate)


def test_bench_budgets_ignore_a_team_key_already_on_the_rows(tmp_path: Path) -> None:
    """A stale ``team_key`` on the appearance rows is not the cameo budget."""
    stayed, _moved = _views(tmp_path)
    stats = stayed.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    stale = stats.with_columns(pl.lit(_NEW_CLUB).alias("team_key"))
    base = _budgets(stayed, club_as_of_match=True, available=stats)
    labelled = _budgets(stayed, club_as_of_match=True, available=stale)
    assert base
    assert labelled.keys() == base.keys()
    for team, rate in base.items():
        assert labelled[team] == pytest.approx(rate)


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


def test_existing_minutes_specs_stay_byte_identical() -> None:
    """Released YAML does not mention the flag, and locked hashes do not move.

    ``club_as_of_match`` defaults false, so it stays out of ``spec_hash``
    until a spec sets it. Only the ``_FIX_SPECS`` do; the
    released specs, ``dc_layered_v4_native`` included, do not.
    """
    root = Path(__file__).resolve().parents[2]
    watched = [
        root / "configs/ops/production.yaml",
        *sorted((root / "configs/models").glob("*.yaml")),
    ]
    for path in watched:
        if path.name in _FIX_SPECS:
            continue
        assert b"club_as_of_match" not in path.read_bytes(), path.name
    for kind in ("empirical_minutes_v2", "empirical_minutes_v3", "bench_minutes"):
        assert resolve_component_params(kind, {})["club_as_of_match"] is False
    specs = load_model_specs()
    native = specs["dc_layered_v4_native"]
    assert "club_as_of_match" not in native.components["minutes"].params
    assert native.components["minutes"].kind == "empirical_minutes_v2"
    lock = load_registry_lock()
    live = registry_hashes()
    for name in (
        "empirical_minutes_v2",
        "bench_minutes_v1",
        "dc_layered_minutes_order_v1",
        "dc_layered_v4",
        "dc_layered_v4_native",
    ):
        assert live[name] == lock[name]
    raw = dict(specs["empirical_minutes_v2"].params)
    raw["club_as_of_match"] = True
    opted = specs["empirical_minutes_v2"].model_copy(update={"params": raw})
    assert spec_hash(opted) != lock["empirical_minutes_v2"]
