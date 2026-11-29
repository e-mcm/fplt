"""Per-GW decision series rows feeding ``decide_experiment`` stage 2."""

import polars as pl
import pytest

from fplt.backtest.decision_series import gw_net_points, per_unit_decision_rows
from fplt.schemas.experiment_results import PerUnitDiffSchema

_POSITIONS = [
    "GK",
    "DEF",
    "DEF",
    "DEF",
    "MID",
    "MID",
    "MID",
    "MID",
    "FWD",
    "FWD",
    "FWD",
]


def _decisions(
    model_id: str, pts_by_gw: dict[int, int], hit: float = 0.0
) -> pl.DataFrame:
    """Eleven starters scoring ``pts`` each per GW; player 1 captains (x2)."""
    rows = [
        {
            "model_id": model_id,
            "season": "2024-25",
            "gw": gw,
            "player_key": i + 1,
            "position": position,
            "in_xi": True,
            "captain": i == 0,
            "vice": i == 1,
            "actual_pts": pts,
            "actual_minutes": 90,
            "hit": hit,
        }
        for gw, pts in pts_by_gw.items()
        for i, position in enumerate(_POSITIONS)
    ]
    return pl.DataFrame(rows)


def test_gw_net_points_scores_each_gameweek_with_captain_and_hit() -> None:
    nets = gw_net_points(_decisions("m", {3: 2, 1: 1}, hit=4.0))
    # 11 starters x pts + captain extra (pts) - hit
    assert nets.to_dicts() == [
        {"gw": 1, "net_points": 12 - 4},
        {"gw": 3, "net_points": 24 - 4},
    ]


def test_gw_net_points_empty_input_gives_empty_typed_frame() -> None:
    populated = _decisions("m", {1: 1})
    nets = gw_net_points(populated.clear())
    assert nets.is_empty()
    assert nets.columns == ["gw", "net_points"]


def test_gw_net_points_rejects_mixed_models() -> None:
    mixed = pl.concat([_decisions("a", {1: 1}), _decisions("b", {1: 1})])
    with pytest.raises(ValueError, match="exactly one model_id"):
        gw_net_points(mixed)


def test_per_unit_rows_are_treatment_minus_control_on_shared_gws() -> None:
    treatment = gw_net_points(_decisions("t", {1: 2, 2: 3, 4: 1}))
    control = gw_net_points(_decisions("c", {1: 1, 2: 3, 3: 5}))
    rows = per_unit_decision_rows(
        treatment_arm="arm1",
        control_arm="control",
        window="primary",
        season="2024-25",
        treatment=treatment,
        control=control,
    )
    PerUnitDiffSchema.validate(rows)
    assert rows["unit_gw"].to_list() == [1, 2]
    assert rows["diff"].to_list() == [12.0, 0.0]
    assert set(rows["stage"]) == {"decision"}
    assert set(rows["metric"]) == {"season_points"}
    assert set(rows["window"]) == {"primary"}
    assert rows["player_key"].null_count() == 2


def test_per_unit_rows_rejects_unknown_window() -> None:
    empty = gw_net_points(_decisions("m", {1: 1}).clear())
    with pytest.raises(ValueError, match="window must be"):
        per_unit_decision_rows(
            treatment_arm="a",
            control_arm="control",
            window="confirm",
            season="2024-25",
            treatment=empty,
            control=empty,
        )
