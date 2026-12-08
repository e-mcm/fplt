"""P1/P2 chance-flag calibration from snapshot player_status."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import cast

import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import fplt.models.components.minutes  # noqa: F401 — registers the component
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.backtest.exp_run import changed_slots
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.component_params import (
    EmpiricalMinutesV2Params,
    parse_component_params,
)
from fplt.models.components.minutes import empirical_v2
from fplt.models.components.minutes.calibrate import (
    ChanceCalibration,
    PlayGateMode,
    _calibration_from_labelled,
    calibrated_long_factor,
    calibrated_play_gate,
    drop_stale_this_round,
    fit_chance_calibration,
    is_stale_this_round,
    relative_play_rate,
    snap_chance_bucket,
)
from fplt.models.components.minutes.common import (
    PlayerAvailability,
    chance,
    gate_for,
)
from fplt.models.components.minutes.empirical_v2 import EmpiricalMinutesV2
from fplt.models.distributions import MINUTE_BINS
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import spec_hash, without_data_sources
from fplt.types import GWKey
from tests.unit.eval_fixtures import load_fixture_eval

_PRE_F1_SPECS = Path(__file__).resolve().parents[1] / "fixtures" / "pre_f1_specs"


def _as_evaluated(name: str) -> ModelSpec:
    """``name`` as the gate evals ran it: before its F1 move (step 28).

    The two production forks also turned the F6 read gates off in that move
    (design §5.2), so their frozen pre-F1 spec is the one the evals compared.
    """
    frozen = _PRE_F1_SPECS / f"{name}.json"
    if frozen.exists():
        return ModelSpec.model_validate_json(frozen.read_text(encoding="utf-8"))
    return without_data_sources(load_model_specs()[name])


_SEASON = "2024-25"
_START = datetime(2024, 8, 1, tzinfo=UTC)
_ZERO = {
    "goals_scored": 0,
    "assists": 0,
    "clean_sheets": 0,
    "goals_conceded": 0,
    "saves": 0,
    "bonus": 0,
    "yellow_cards": 0,
    "red_cards": 0,
    "own_goals": 0,
    "penalties_saved": 0,
    "penalties_missed": 0,
    "total_points": 0,
}


def test_snap_chance_bucket_nearest_flag() -> None:
    assert snap_chance_bucket(None) is None
    assert snap_chance_bucket(0.0) == 0
    assert snap_chance_bucket(25.0) == 25
    assert snap_chance_bucket(70.0) == 75
    assert snap_chance_bucket(100.0) == 100


def test_calibrated_play_gate_falls_back_to_face() -> None:
    empty = ChanceCalibration.identity()
    assert calibrated_play_gate(75.0, 0.75, empty) == 0.75
    mapped = ChanceCalibration(play_gate={75: 0.4}, long_factor={})
    assert calibrated_play_gate(75.0, 0.75, mapped) == 0.4


def test_calibrated_long_factor_full_availability_is_one() -> None:
    cal = ChanceCalibration(play_gate={}, long_factor={75: 0.5})
    assert calibrated_long_factor(100.0, cal) == 1.0
    assert calibrated_long_factor(None, cal) == 1.0
    assert calibrated_long_factor(75.0, cal) == 0.5


def test_chance_uses_calibration_when_provided() -> None:
    cal = ChanceCalibration(play_gate={50: 0.3}, long_factor={})
    assert chance("a", 50.0, 0.5) == 0.5
    assert chance("a", 50.0, 0.5, calibration=cal) == 0.3


def test_fit_maps_flagged_underplay_and_early_sub(tmp_path: Path) -> None:
    """Snapshot 75% blanks lower the play gate; early-subs lower the ≥60 factor."""
    under = _calibration_store(tmp_path / "under", mode="underplay")
    early = _calibration_store(tmp_path / "early", mode="early_sub")
    under_view = PITData(under).view(GWKey(_SEASON, 21))
    early_view = PITData(early).view(GWKey(_SEASON, 21))
    under_stats = under_view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    early_stats = early_view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    under_cal = fit_chance_calibration(under_view, under_stats, min_count=10)
    early_cal = fit_chance_calibration(early_view, early_stats, min_count=10)
    assert under_cal.play_gate[75] < 0.3
    assert under_cal.play_gate[100] == pytest.approx(1.0, abs=0.05)
    assert early_cal.long_factor[75] < 0.5


def test_v2_replaces_face_value_gate_with_snapshot_map(tmp_path: Path) -> None:
    """P1: calibrated 75% gate benches a nailed starter that face-value still plays."""
    store = _calibration_store(tmp_path, mode="underplay")
    face = EmpiricalMinutesV2(
        _spec(
            calibrate_chance_flags=False,
            soft_squad=False,
            chance_cal_min_count=5,
            return_ramp_games=0.0,
        )
    )
    calibrated = EmpiricalMinutesV2(
        _spec(
            calibrate_chance_flags=True,
            soft_squad=False,
            chance_cal_min_count=5,
            return_ramp_games=0.0,
        )
    )
    view = PITData(store).view(GWKey(_SEASON, 21))
    face.fit(view)
    calibrated.fit(view)
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [21]})
    face_dist = face.predict(view, keys)
    cal_dist = calibrated.predict(view, keys)
    # Healthy start shares survive absence blanks; face 0.75 still plays.
    assert float(face_dist.pmf[0, 0]) < 0.5
    assert float(cal_dist.pmf[0, 0]) > 0.7


def test_v2_scales_p_long_for_flagged_players(tmp_path: Path) -> None:
    """P2: flagged starters get a lower P(≥60|start) than the face-value path."""
    store = _calibration_store(tmp_path, mode="early_sub")
    face = EmpiricalMinutesV2(
        _spec(
            calibrate_chance_flags=False,
            soft_squad=False,
            chance_cal_min_count=5,
            return_ramp_games=0.0,
        )
    )
    calibrated = EmpiricalMinutesV2(
        _spec(
            calibrate_chance_flags=True,
            soft_squad=False,
            chance_cal_min_count=5,
            return_ramp_games=0.0,
        )
    )
    view = PITData(store).view(GWKey(_SEASON, 21))
    face.fit(view)
    calibrated.fit(view)
    keys = pl.DataFrame({"player_key": [1], "fixture_id": [21]})
    face_p60 = float(face.predict(view, keys).pmf[0, MINUTE_BINS >= 60].sum())
    cal_p60 = float(calibrated.predict(view, keys).pmf[0, MINUTE_BINS >= 60].sum())
    assert cal_p60 < face_p60


def test_spec_defaults_enable_calibration() -> None:
    specs = load_model_specs()
    params = specs["empirical_minutes_v2"].params
    assert params["calibrate_chance_flags"] is True
    assert params["chance_cal_min_count"] == 20
    assert specs["dc_layered_v4"].components["minutes"].params["calibrate_chance_flags"]


def _spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="empirical_minutes_v2",
        kind="empirical_minutes_v2",
        params={
            "windows": [3, 5, 10],
            "shrinkage": 5,
            "doubtful_chance": 0.5,
            "soft_squad": False,
            "target_starters": 11.0,
            "soft_squad_strength": 0.5,
            "logistic_blend": 0.5,
            "l2": 1.0,
            "return_ramp_games": 2.0,
            **params,
        },
    )


def _calibration_store(
    tmp_path: Path, *, mode: str, companion_this_round: float = 100.0
) -> DataStore:
    """Nailed starter (#1) then flagged 75%; companion (#2) always 100%.

    ``underplay``: flagged GWs are doubtful blanks (absence-tagged so start
    shares stay high; play_gate[75] near 0).
    ``early_sub``: flagged GWs still start but only 45 minutes (long_factor
    drops; play_gate stays near 1).
    ``companion_this_round`` sets #2's predict-time this-round chance (0 =
    the stale status ``a`` / this-round 0 / next-round 100 snapshot).
    """
    store = DataStore(tmp_path)
    healthy = 10
    flagged = 10
    max_gw = healthy + flagged + 1
    store.write(
        "players",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON, _SEASON],
                    "player_key": [1, 2],
                    "element_id": [1, 2],
                    "team_key": [1, 1],
                    "position": ["MID", "MID"],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    store.write(
        "teams",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON, _SEASON],
                    "team_key": [1, 2],
                    "team_id": [1, 2],
                    "name": ["T1", "T2"],
                    "short_name": ["T1", "T2"],
                    "available_at": [_START, _START],
                    "source": ["fpl_api", "fpl_api"],
                }
            )
        ),
    )
    deadlines = [_kick(gw) - timedelta(hours=21) for gw in range(1, max_gw + 1)]
    store.write(
        "gameweeks",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON] * max_gw,
                    "gw": list(range(1, max_gw + 1)),
                    "deadline_time": deadlines,
                    "finished": [gw < max_gw for gw in range(1, max_gw + 1)],
                    "data_checked": [gw < max_gw for gw in range(1, max_gw + 1)],
                    "available_at": [_START] * max_gw,
                    "source": ["fpl_api"] * max_gw,
                }
            )
        ),
    )
    fixture_ids = list(range(1, max_gw + 1))
    store.write(
        "fixtures",
        _utc(
            pl.DataFrame(
                {
                    "season": [_SEASON] * len(fixture_ids),
                    "fixture_id": fixture_ids,
                    "gw": fixture_ids,
                    "team_h_key": [1] * len(fixture_ids),
                    "team_a_key": [2] * len(fixture_ids),
                    "kickoff_time": [_kick(gw) for gw in fixture_ids],
                    "team_h_score": [1 if gw < max_gw else None for gw in fixture_ids],
                    "team_a_score": [0 if gw < max_gw else None for gw in fixture_ids],
                    "finished": [gw < max_gw for gw in fixture_ids],
                    "available_at": [
                        _kick(gw) + timedelta(hours=3)
                        if gw < max_gw
                        else _kick(gw) - timedelta(days=14)
                        for gw in fixture_ids
                    ],
                    "source": ["fpl_api"] * len(fixture_ids),
                }
            )
        ),
    )
    status_rows: list[dict[str, object]] = []
    stats_rows: list[dict[str, object]] = []
    for gw in range(1, healthy + flagged + 1):
        flagged_gw = gw > healthy
        if flagged_gw and mode == "underplay":
            minutes, starts, chance_pct, status = 0, 0, 75.0, "d"
        elif flagged_gw and mode == "early_sub":
            minutes, starts, chance_pct, status = 45, 1, 75.0, "d"
        else:
            minutes, starts, chance_pct, status = 90, 1, 100.0, "a"
        status_rows.append(
            {
                "season": _SEASON,
                "player_key": 1,
                "status": status,
                "news": "Knock" if flagged_gw else "",
                "price": 70,
                "ep_next": None,
                "chance_of_playing": chance_pct,
                "chance_of_playing_this_round": chance_pct,
                "available_at": deadlines[gw - 1] - timedelta(minutes=5),
                "source": "fpl_api",
            }
        )
        stats_rows.append(
            {
                "season": _SEASON,
                "gw": gw,
                "player_key": 1,
                "fixture_id": gw,
                "minutes": minutes,
                "starts": starts,
                "available_at": _kick(gw) + timedelta(hours=3),
                "source": "fpl_api",
                **_ZERO,
            }
        )
        status_rows.append(
            {
                "season": _SEASON,
                "player_key": 2,
                "status": "a",
                "news": "",
                "price": 70,
                "ep_next": None,
                "chance_of_playing": 100.0,
                "chance_of_playing_this_round": 100.0,
                "available_at": deadlines[gw - 1] - timedelta(minutes=5),
                "source": "fpl_api",
            }
        )
        stats_rows.append(
            {
                "season": _SEASON,
                "gw": gw,
                "player_key": 2,
                "fixture_id": gw,
                "minutes": 90,
                "starts": 1,
                "available_at": _kick(gw) + timedelta(hours=3),
                "source": "fpl_api",
                **_ZERO,
            }
        )
    # Predict-time status: player 1 still flagged at 75%.
    status_rows.append(
        {
            "season": _SEASON,
            "player_key": 1,
            "status": "d",
            "news": "Knock",
            "price": 70,
            "ep_next": None,
            "chance_of_playing": 75.0,
            "chance_of_playing_this_round": 75.0,
            "available_at": deadlines[max_gw - 1] - timedelta(minutes=5),
            "source": "fpl_api",
        }
    )
    status_rows.append(
        {
            "season": _SEASON,
            "player_key": 2,
            "status": "a",
            "news": "",
            "price": 70,
            "ep_next": None,
            "chance_of_playing": 100.0,
            "chance_of_playing_this_round": companion_this_round,
            "available_at": deadlines[max_gw - 1] - timedelta(minutes=5),
            "source": "fpl_api",
        }
    )
    store.write("player_status", _utc(pl.DataFrame(status_rows)))
    store.write("player_fixture_stats", _utc(pl.DataFrame(stats_rows)))
    return store


def _kick(gw: int) -> datetime:
    return datetime(2024, 8, 10, 15, tzinfo=UTC) + timedelta(days=7 * (gw - 1))


def _utc(frame: pl.DataFrame) -> pl.DataFrame:
    columns = [
        pl.col(name).cast(pl.Datetime("us", "UTC"))
        for name, dtype in frame.schema.items()
        if isinstance(dtype, pl.Datetime)
    ]
    return frame.with_columns(columns) if columns else frame


# --- play_gate_mode / drop_stale_this_round (2026-27 GW13 replay) -----------


def _labelled(
    rows: Sequence[tuple[str | None, float | None, float | None, int]],
) -> pl.DataFrame:
    """Snapshot-labelled appearances: (status, next, this, minutes) per row."""
    return pl.DataFrame(
        {
            "season": [_SEASON] * len(rows),
            "player_key": list(range(len(rows))),
            "status": [row[0] for row in rows],
            "chance_of_playing": [row[1] for row in rows],
            "chance_of_playing_this_round": [row[2] for row in rows],
            "minutes": [row[3] for row in rows],
            "starts": [1 if row[3] >= 60 else 0 for row in rows],
            "source": ["fpl_api"] * len(rows),
        },
        schema_overrides={
            "status": pl.String,
            "chance_of_playing": pl.Float64,
            "chance_of_playing_this_round": pl.Float64,
        },
    )


def _block(
    status: str, pct: float | None, n: int, played: int
) -> list[tuple[str | None, float | None, float | None, int]]:
    """``n`` rows at one flag, the first ``played`` of them with 90 minutes."""
    return [(status, pct, pct, 90 if i < played else 0) for i in range(n)]


def _fit(
    frame: pl.DataFrame,
    *,
    min_count: int = 20,
    play_gate_mode: PlayGateMode = "absolute",
    drop_stale: bool = False,
) -> ChanceCalibration:
    return _calibration_from_labelled(
        frame,
        min_count=min_count,
        play_gate_mode=play_gate_mode,
        drop_stale=drop_stale,
    )


def test_absolute_gate_is_raw_bucket_rate_and_relative_removes_it() -> None:
    """Regression (GW13): bucket 100 fits the raw ~0.70 squad play rate.

    Absolute multiplies that into heads that already price non-selection;
    relative divides by the unflagged rate so bucket 100 is 1.0 and the 75%
    flag keeps its penalty relative to no flag.
    """
    frame = _labelled(
        _block("a", None, 100, 60)  # unflagged: 0.60
        + _block("a", 100.0, 100, 70)  # explicit 100: 0.70
        + _block("d", 75.0, 40, 14)  # 75%: 0.35
    )
    absolute = _fit(frame)
    relative = _fit(frame, play_gate_mode="relative")
    assert absolute.play_gate[100] == pytest.approx(0.70)
    assert absolute.play_gate[75] == pytest.approx(0.35)
    assert relative.play_gate[100] == 1.0
    assert relative.play_gate[75] == pytest.approx(0.35 / 0.60)
    assert relative.play_gate[75] < relative.play_gate[100]
    # The ≥60|start factor does not depend on the play-gate mode.
    assert relative.long_factor == absolute.long_factor


def test_relative_gate_below_one_when_bucket_underplays_unflagged() -> None:
    frame = _labelled(_block("a", None, 50, 40) + _block("a", 100.0, 50, 35))
    relative = _fit(frame, play_gate_mode="relative")
    assert relative.play_gate[100] == pytest.approx(0.70 / 0.80)


def test_relative_gate_falls_back_to_bucket_100_reference() -> None:
    frame = _labelled(_block("a", 100.0, 40, 28) + _block("d", 75.0, 40, 14))
    relative = _fit(frame, play_gate_mode="relative")
    assert relative.play_gate == {100: 1.0, 75: pytest.approx(0.5)}


def test_relative_gate_without_reference_stays_face_value() -> None:
    no_reference = _labelled(_block("d", 75.0, 40, 14) + _block("i", None, 5, 0))
    assert _fit(no_reference, play_gate_mode="relative").play_gate == {}
    zero_rate = _labelled(_block("a", None, 30, 0) + _block("d", 50.0, 30, 6))
    cal = _fit(zero_rate, play_gate_mode="relative")
    assert cal.play_gate == {}
    assert calibrated_play_gate(50.0, 0.5, cal) == 0.5


def test_relative_gate_shrinks_sparse_buckets_toward_face() -> None:
    frame = _labelled(_block("a", None, 100, 50) + _block("d", 25.0, 5, 0))
    relative = _fit(frame, play_gate_mode="relative", min_count=10)
    # Five of ten pseudo-rows: half the empirical ratio 0, half face 0.25.
    assert relative.play_gate[25] == pytest.approx(0.125)


def test_unflagged_reference_excludes_doubtful_rows() -> None:
    frame = _labelled(
        _block("a", None, 50, 40)
        + _block("d", None, 50, 0)
        + _block("a", 100.0, 50, 40)
    )
    # Doubtful null-chance rows (gate = doubtful_chance, not 1) are not in
    # the reference, so bucket 100 matches the 0.80 unflagged rate exactly.
    assert _fit(frame, play_gate_mode="relative").play_gate[100] == 1.0
    assert _fit(frame).play_gate[100] == pytest.approx(0.80)


def test_unknown_play_gate_mode_raises(tmp_path: Path) -> None:
    store = _calibration_store(tmp_path, mode="underplay")
    view = PITData(store).view(GWKey(_SEASON, 21))
    stats = view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    bad = cast(PlayGateMode, "ratio")
    with pytest.raises(ValueError, match="play_gate_mode"):
        fit_chance_calibration(view, stats, play_gate_mode=bad)


def test_relative_play_rate_clips_and_rejects_bad_reference() -> None:
    assert relative_play_rate(0.9, 0.6) == 1.0
    assert relative_play_rate(0.3, 0.6) == pytest.approx(0.5)
    assert relative_play_rate(0.0, 0.6) == 0.0
    with pytest.raises(ValueError, match="positive"):
        relative_play_rate(0.5, 0.0)


def test_is_stale_this_round_only_for_available_zero() -> None:
    assert is_stale_this_round("a", 0.0)
    assert not is_stale_this_round("a", 25.0)
    assert not is_stale_this_round("a", None)
    assert not is_stale_this_round("d", 0.0)
    assert not is_stale_this_round("i", 0.0)
    assert not is_stale_this_round(None, 0.0)


def test_drop_stale_this_round_clears_only_stale_rows() -> None:
    stale = PlayerAvailability("a", 100.0, 0.0, "", None)
    flagged = PlayerAvailability("d", 75.0, 0.0, "Knock", None)
    cleared = drop_stale_this_round(stale)
    assert cleared.chance_this is None
    assert cleared.chance_next == 100.0
    assert drop_stale_this_round(flagged) is flagged
    # Mateta GW13: the stale zero gated a 68-minute appearance to ~0.
    assert gate_for(stale, 0.5) == 0.0
    assert gate_for(cleared, 0.5) == 1.0


def test_fit_buckets_stale_this_round_by_next_round_chance() -> None:
    stale_rows: list[tuple[str | None, float | None, float | None, int]] = [
        ("a", 100.0, 0.0, 68)
    ] * 12 + [("a", 100.0, 0.0, 0)] * 5
    frame = _labelled(stale_rows + _block("a", 100.0, 20, 20))
    kept = _fit(frame)
    dropped = _fit(frame, drop_stale=True)
    assert kept.play_gate[0] == pytest.approx(12 / 17 * 17 / 20)
    assert 0 not in dropped.play_gate
    assert dropped.play_gate[100] == pytest.approx(32 / 37)
    # A genuine this-round zero (status i) is not stale.
    out = _labelled([("i", 0.0, 0.0, 0)] * 20)
    assert _fit(out, drop_stale=True).play_gate == {0: 0.0}


def test_fit_without_this_round_column_ignores_drop_stale() -> None:
    frame = _labelled(_block("a", 100.0, 20, 14)).drop("chance_of_playing_this_round")
    assert _fit(frame, drop_stale=True).play_gate == {100: pytest.approx(0.70)}


_STATUS = st.sampled_from(["a", "d", "i", "s", "u", "n", None])
_PCT = st.one_of(st.none(), st.sampled_from([0.0, 25.0, 50.0, 75.0, 100.0]))
_ROW = st.tuples(_STATUS, _PCT, _PCT, st.sampled_from([0, 1, 30, 59, 60, 90]))


@given(
    rows=st.lists(_ROW, min_size=1, max_size=60),
    mode=st.sampled_from(["absolute", "relative"]),
    drop_stale=st.booleans(),
    min_count=st.integers(min_value=1, max_value=30),
)
@settings(max_examples=60, deadline=None)
def test_gates_stay_in_unit_interval(
    rows: list[tuple[str | None, float | None, float | None, int]],
    mode: PlayGateMode,
    drop_stale: bool,
    min_count: int,
) -> None:
    cal = _fit(
        _labelled(rows),
        play_gate_mode=mode,
        drop_stale=drop_stale,
        min_count=min_count,
    )
    for value in [*cal.play_gate.values(), *cal.long_factor.values()]:
        assert 0.0 <= value <= 1.0
    for status, nxt, this, _ in rows:
        tags = PlayerAvailability(status, nxt, this, "", None)
        assert 0.0 <= gate_for(tags, 0.5, calibration=cal) <= 1.0


def test_default_mode_matches_released_absolute_fit(tmp_path: Path) -> None:
    """Default args reproduce the released fit (production output unchanged)."""
    store = _calibration_store(tmp_path, mode="underplay")
    view = PITData(store).view(GWKey(_SEASON, 21))
    stats = view.latest(
        "player_fixture_stats", ["season", "player_key", "fixture_id"]
    ).collect()
    default = fit_chance_calibration(view, stats, min_count=10)
    explicit = fit_chance_calibration(
        view, stats, min_count=10, play_gate_mode="absolute", drop_stale=False
    )
    assert default == explicit
    assert default.play_gate[75] < 0.3


def test_production_spec_keeps_absolute_gate_and_hash() -> None:
    specs = load_model_specs()
    production = specs["dc_layered_lgbm_minutes_v2"]
    base = production.components["minutes"].components["base"]
    params = parse_component_params(EmpiricalMinutesV2Params, base.params)
    assert params.play_gate_mode == "absolute"
    assert params.drop_stale_this_round is False
    assert "play_gate_mode" not in base.params
    assert "drop_stale_this_round" not in base.params
    # The hash locked before these params existed (#715) still resolves
    # (without the data_sources its F1 move added).
    assert spec_hash(without_data_sources(production)) == (
        "92cf75d1cdeaeddc0f233fafbdc017593b4c7b9eb44b5925d5ed9b3f3a64db51"
    )


@pytest.mark.parametrize(
    ("control", "treatment"),
    [
        ("dc_layered_lgbm_minutes_v2", "dc_layered_lgbm_minutes_v3"),
        ("dc_layered_lgbm_crowd_v1", "dc_layered_lgbm_crowd_v2"),
    ],
)
def test_relative_gate_forks_change_only_the_gate(control: str, treatment: str) -> None:
    old, new = _as_evaluated(control), _as_evaluated(treatment)
    assert new.params == old.params
    for slot in ("score", "involvement", "other"):
        assert new.components[slot] == old.components[slot]
    old_m, new_m = old.components["minutes"], new.components["minutes"]
    assert (new_m.kind, new_m.params, new_m.features) == (
        old_m.kind,
        old_m.params,
        old_m.features,
    )
    old_base, new_base = old_m.components["base"], new_m.components["base"]
    assert new_base.params == {
        **old_base.params,
        "play_gate_mode": "relative",
        "drop_stale_this_round": True,
    }


def test_gate_eval_spec_is_one_minutes_lever_on_hist_windows() -> None:
    spec = load_fixture_eval("minutes_gate_relative_ab")
    hist = load_fixture_eval("lgbm_minutes_hist_ab")
    assert (spec.control, spec.treatment) == (
        "dc_layered_lgbm_minutes_v2",
        "dc_layered_lgbm_minutes_v3",
    )
    assert (spec.kind, spec.change.lever) == ("config", "hyperparam")
    assert structural_eval_failures(spec) == []
    fields = {"note"}
    assert spec.window.model_dump(exclude=fields) == hist.window.model_dump(
        exclude=fields
    )
    assert spec.confirm_window == hist.confirm_window
    assert spec.gate == hist.gate
    control, treatment = _as_evaluated(spec.control), _as_evaluated(spec.treatment)
    assert changed_slots(control, treatment) == frozenset({"minutes"})


def test_v2_params_flow_into_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, object] = {}

    def fake_fit(view: object, stats: object, **kwargs: object) -> ChanceCalibration:
        del view, stats
        seen.update(kwargs)
        return ChanceCalibration.identity()

    monkeypatch.setattr(empirical_v2, "fit_chance_calibration", fake_fit)
    store = _calibration_store(tmp_path, mode="underplay")
    model = EmpiricalMinutesV2(
        _spec(play_gate_mode="relative", drop_stale_this_round=True)
    )
    model.fit(PITData(store).view(GWKey(_SEASON, 21)))
    assert seen == {"min_count": 20, "play_gate_mode": "relative", "drop_stale": True}


@pytest.mark.parametrize(("drop", "expected"), [(False, 0.0), (True, 1.0)])
def test_v2_gate_drops_stale_this_round_at_predict(
    tmp_path: Path, drop: bool, expected: float
) -> None:
    """Companion #2 is status a, next 100, this-round 0 at the GW21 deadline."""
    store = _calibration_store(tmp_path, mode="underplay", companion_this_round=0.0)
    view = PITData(store).view(GWKey(_SEASON, 21))
    model = EmpiricalMinutesV2(
        _spec(
            calibrate_chance_flags=False,
            return_ramp_games=0.0,
            drop_stale_this_round=drop,
        )
    )
    model.fit(view)
    keys = pl.DataFrame({"player_key": [1, 2], "fixture_id": [21, 21]})
    gates = model.availability_gates(view, keys)
    assert gates[0] == pytest.approx(0.75)
    assert gates[1] == pytest.approx(expected)
    played = 1.0 - float(model.predict(view, keys).pmf[1, 0])
    assert (played > 0.9) is drop
