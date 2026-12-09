"""B7 model-health board: paired gaps, alert streaks, calibration (synthetic)."""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st

from fplt.automation.model_health import (
    ModelHealthConfig,
    build_model_health,
    calibration,
    default_model_health_path,
    format_alert_lines,
    format_model_health_markdown,
    load_model_health_config,
    paired_gaps,
    resolve_model_id,
    select_scored_rows,
    summarise_gaps,
)
from fplt.schemas.ledger import LEDGER_COLUMNS, LedgerSchema
from fplt.schemas.model_health import (
    ModelHealthCalibrationSchema,
    ModelHealthGapSchema,
    ModelHealthSummarySchema,
)
from tests.post_gw_slate import scored_slate


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_SEASON = "2025-26"
_PROD = "prod"
_CHAL = "chal"


def _row(
    *,
    model_id: str,
    gw: int,
    player: int,
    xpts: float,
    pts: int | None,
    run_kind: str = "live",
    horizon: int = 1,
    season: str = _SEASON,
    position: str = "MID",
    minutes: int | None = 90,
    probs: float | None = 0.5,
) -> dict[str, object]:
    return {
        "model_id": model_id,
        "run_kind": run_kind,
        "as_of_season": season,
        "as_of_gw": gw - horizon + 1 if gw - horizon + 1 >= 1 else 1,
        "target_season": season,
        "target_gw": gw,
        "horizon": horizon,
        "player_key": player,
        "position": position,
        "fixture_id": 1000 + gw,
        "xpts": xpts,
        "xpts_sd": None,
        "p_played": probs,
        "p_60": probs,
        "p_goal": probs,
        "p_assist": probs,
        "p_cs": probs,
        "p_haul": probs,
        "actual_pts": pts,
        "actual_minutes": minutes,
        "actual_goals": 1 if pts is not None and pts >= 5 else 0,
        "actual_assists": 0,
        "actual_cs": 0,
    }


def _ledger(rows: list[dict[str, object]]) -> pl.DataFrame:
    return LedgerSchema.validate(pl.DataFrame(rows, schema=LEDGER_COLUMNS))


def _cfg(**overrides: object) -> ModelHealthConfig:
    base: dict[str, object] = {
        "challengers": [_CHAL],
        "run_kinds": ["live", "backtest", "benchmark"],
        "n_deciles": 2,
        "alert": {"k": 3.0, "m": 2},
    }
    base.update(overrides)
    return ModelHealthConfig.model_validate(base)


def _worse_week_after_week(n_gws: int, *, noise: bool = True) -> pl.DataFrame:
    """Production off by 2 (+ jitter), challenger off by 1, every row."""
    rows: list[dict[str, object]] = []
    for gw in range(1, n_gws + 1):
        for player in range(1, 5):
            jitter = 0.1 * ((gw + player) % 3) if noise else 0.0
            rows.append(
                _row(model_id=_PROD, gw=gw, player=player, xpts=4.0 + jitter, pts=2)
            )
            rows.append(_row(model_id=_CHAL, gw=gw, player=player, xpts=3.0, pts=2))
    return _ledger(rows)


def test_committed_config_loads_with_defaults() -> None:
    cfg = load_model_health_config()
    assert default_model_health_path().is_file()
    assert cfg.horizon == 1
    assert cfg.production is None
    assert "lgbm_direct_v2" in cfg.challengers
    assert "archive:ep_next" in cfg.challengers
    assert cfg.run_kinds[0] == "live"
    assert (cfg.alert.k, cfg.alert.m) == (3.0, 4)
    assert cfg.haul_points == 10


def test_config_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model_health_config(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_model_health_config(bad)
    empty_list = tmp_path / "empty.yaml"
    empty_list.write_text("challengers: []\nrun_kinds: [live]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="challengers"):
        load_model_health_config(empty_list)


def test_resolve_model_id() -> None:
    ids = {"lgbm_direct_v2": "abc"}
    assert resolve_model_id("lgbm_direct_v2", ids) == "abc"
    assert resolve_model_id("archive:ep_next", ids) == "archive:ep_next"
    with pytest.raises(KeyError, match="nope"):
        resolve_model_id("nope", ids)


def test_select_prefers_run_kind() -> None:
    # Store.ledger() keeps one run per model, run kind and deadline, so a
    # live checkpoint re-run no longer reaches the board as a duplicate row.
    ledger = _ledger(
        [
            # GW1: live + backtest → live kept.
            _row(model_id=_PROD, gw=1, player=1, xpts=3.0, pts=3),
            _row(model_id=_PROD, gw=1, player=1, xpts=9.0, pts=3, run_kind="backtest"),
            # GW2: backtest only → used.
            _row(model_id=_PROD, gw=2, player=1, xpts=5.0, pts=1, run_kind="backtest"),
            # Filtered out: unscored, wrong horizon, other season, other kind,
            # outside the GW window, other model.
            _row(model_id=_PROD, gw=3, player=1, xpts=5.0, pts=None),
            _row(model_id=_PROD, gw=2, player=2, xpts=5.0, pts=1, horizon=2),
            _row(model_id=_PROD, gw=2, player=3, xpts=5.0, pts=1, season="2024-25"),
            _row(model_id=_PROD, gw=2, player=4, xpts=5.0, pts=1, run_kind="weird"),
            _row(model_id=_PROD, gw=9, player=1, xpts=5.0, pts=1),
            _row(model_id=_CHAL, gw=1, player=1, xpts=5.0, pts=3),
        ]
    )
    out = select_scored_rows(
        ledger,
        model_id=_PROD,
        season=_SEASON,
        horizon=1,
        run_kinds=["live", "backtest"],
        to_gw=8,
    )
    assert out.select("target_gw", "player_key", "xpts").rows() == [
        (1, 1, 3.0),
        (2, 1, 5.0),
    ]
    later = select_scored_rows(
        ledger,
        model_id=_PROD,
        season=_SEASON,
        horizon=1,
        run_kinds=["live"],
        from_gw=5,
    )
    assert later["target_gw"].to_list() == [9]


def test_paired_gaps_values_and_cumulative_stats() -> None:
    rows = [
        # GW1: prod errors (2, 0) → mse 2; chal errors (1, 1) → mse 1.
        _row(model_id=_PROD, gw=1, player=1, xpts=4.0, pts=2),
        _row(model_id=_PROD, gw=1, player=2, xpts=2.0, pts=2),
        _row(model_id=_CHAL, gw=1, player=1, xpts=3.0, pts=2),
        _row(model_id=_CHAL, gw=1, player=2, xpts=1.0, pts=2),
        # GW2: single pair, prod better (0 vs 4).
        _row(model_id=_PROD, gw=2, player=1, xpts=2.0, pts=2),
        _row(model_id=_CHAL, gw=2, player=1, xpts=4.0, pts=2),
        # Unpaired rows (players only one model predicted) are dropped.
        _row(model_id=_PROD, gw=2, player=3, xpts=2.0, pts=2),
        _row(model_id=_CHAL, gw=2, player=4, xpts=2.0, pts=2),
    ]
    ledger = _ledger(rows)
    sel = {
        m: select_scored_rows(
            ledger, model_id=m, season=_SEASON, horizon=1, run_kinds=["live"]
        )
        for m in (_PROD, _CHAL)
    }
    gaps = paired_gaps(
        sel[_PROD],
        sel[_CHAL],
        production_model_id=_PROD,
        challenger_model_id=_CHAL,
        k=3.0,
    )
    ModelHealthGapSchema.validate(gaps)
    g1, g2 = gaps.iter_rows(named=True)
    assert (g1["n_rows"], g1["production_mse"], g1["challenger_mse"]) == (2, 2.0, 1.0)
    assert g1["gap"] == pytest.approx(1.0)
    # Row diffs (3, -1): sd = sqrt(8), se = 2.
    assert g1["gap_se"] == pytest.approx(2.0)
    assert g1["cum_gap_se"] is None
    assert g1["cum_z"] is None
    assert g1["beyond"] is False
    assert (g2["n_rows"], g2["gap"], g2["gap_se"]) == (1, -4.0, None)
    assert g2["cum_n_gws"] == 2
    assert g2["cum_gap_mean"] == pytest.approx(-1.5)
    assert g2["cum_gap_se"] == pytest.approx(2.5)
    assert g2["cum_z"] == pytest.approx(-0.6)


def test_paired_gaps_empty_when_no_overlap() -> None:
    ledger = _ledger(
        [
            _row(model_id=_PROD, gw=1, player=1, xpts=4.0, pts=2),
            _row(model_id=_CHAL, gw=1, player=2, xpts=4.0, pts=2),
        ]
    )
    sel = {
        m: select_scored_rows(
            ledger, model_id=m, season=_SEASON, horizon=1, run_kinds=["live"]
        )
        for m in (_PROD, _CHAL)
    }
    out = paired_gaps(
        sel[_PROD],
        sel[_CHAL],
        production_model_id=_PROD,
        challenger_model_id=_CHAL,
        k=3,
    )
    assert out.is_empty()
    assert summarise_gaps(out, k=3.0, m=4).is_empty()


def test_zero_se_is_not_beyond() -> None:
    """Identical per-GW gaps give SE 0: z is undefined, so no alert."""
    board = build_model_health(
        _worse_week_after_week(4, noise=False),
        season=_SEASON,
        production_model_id=_PROD,
        challenger_model_ids=[_CHAL],
        config=_cfg(),
    )
    assert board.gaps["cum_gap_se"].to_list()[1:] == [0.0, 0.0, 0.0]
    assert board.gaps["cum_z"].null_count() == 4
    assert not board.summary["alert"].any()


def test_alert_when_production_worse_week_after_week() -> None:
    board = build_model_health(
        _worse_week_after_week(6),
        season=_SEASON,
        production_model_id=_PROD,
        challenger_model_ids=[_CHAL, _PROD, "absent"],
        config=_cfg(),
    )
    ModelHealthSummarySchema.validate(board.summary)
    # Production is never its own challenger; absent challengers are listed.
    assert board.challenger_model_ids == (_CHAL, "absent")
    assert board.missing_challengers == ("absent",)
    row = board.summary.row(0, named=True)
    assert (row["first_gw"], row["last_gw"], row["n_gws"], row["n_rows"]) == (
        1,
        6,
        6,
        24,
    )
    assert row["n_worse"] == 6
    assert row["mean_gap"] > 3.0
    # Cumulative SE needs 2 GWs, so GW2..6 are beyond → streak 5 from GW2.
    assert (row["streak"], row["streak_start_gw"], row["alert"]) == (5, 2, True)
    assert board.alerts.height == 1
    text = format_alert_lines(board)
    assert "since GW2" in text
    assert "worse in 6" in text
    md = format_model_health_markdown(board, labels={_CHAL: "lgbm_direct_v2"})
    assert "lgbm_direct_v2 (`chal`)" in md
    assert "**ALERT**" in md
    assert "`absent` | — | 0" in md
    assert "## Per-GW paired gap" in md
    assert "## Production calibration by position" in md


def test_streak_resets_and_no_alert_below_m() -> None:
    gaps = pl.DataFrame(
        {
            "production_model_id": [_PROD] * 4,
            "challenger_model_id": [_CHAL] * 4,
            "target_season": [_SEASON] * 4,
            "target_gw": [1, 2, 3, 4],
            "n_rows": [3, 3, 3, 3],
            "production_mse": [1.0] * 4,
            "challenger_mse": [1.0] * 4,
            "gap": [0.5, -0.1, 0.4, 0.3],
            "gap_se": [None] * 4,
            "cum_n_gws": [1, 2, 3, 4],
            "cum_gap_mean": [0.0] * 4,
            "cum_gap_se": [None] * 4,
            "cum_z": [None] * 4,
            "beyond": [True, False, False, True],
        },
        schema_overrides={"gap_se": pl.Float64, "cum_gap_se": pl.Float64},
    )
    gaps = gaps.with_columns(pl.col("cum_z").cast(pl.Float64))
    out = summarise_gaps(gaps, k=3.0, m=2)
    row = out.row(0, named=True)
    assert (row["streak"], row["streak_start_gw"], row["alert"]) == (1, 4, False)
    assert row["n_worse"] == 3
    none = summarise_gaps(gaps.with_columns(pl.lit(False).alias("beyond")), k=3, m=2)
    assert none.row(0, named=True)["streak_start_gw"] is None
    every = summarise_gaps(gaps.with_columns(pl.lit(True).alias("beyond")), k=3, m=4)
    assert every.select("streak", "streak_start_gw", "alert").row(0) == (4, 1, True)


def test_calibration_slices_and_realised_outcomes() -> None:
    rows = [
        _row(
            model_id=_PROD,
            gw=1,
            player=1,
            xpts=1.0,
            pts=0,
            minutes=0,
            probs=0.2,
            position="DEF",
        ),
        _row(model_id=_PROD, gw=1, player=2, xpts=2.0, pts=2, minutes=30, probs=0.4),
        _row(model_id=_PROD, gw=1, player=3, xpts=6.0, pts=12, minutes=90, probs=0.6),
        _row(model_id=_PROD, gw=1, player=4, xpts=7.0, pts=6, minutes=None, probs=0.8),
    ]
    sel = select_scored_rows(
        _ledger(rows), model_id=_PROD, season=_SEASON, horizon=1, run_kinds=["live"]
    )
    cal = calibration(
        sel,
        model_id=_PROD,
        role="production",
        season=_SEASON,
        n_deciles=2,
        haul_points=10,
    )
    ModelHealthCalibrationSchema.validate(cal)

    def pick(measure: str, kind: str, value: str) -> dict[str, object]:
        return cal.filter(
            (pl.col("measure") == measure)
            & (pl.col("slice_kind") == kind)
            & (pl.col("slice_value") == value)
        ).row(0, named=True)

    xall = pick("xpts", "all", "all")
    assert (xall["n"], xall["predicted_mean"], xall["realised_mean"]) == (4, 4.0, 5.0)
    assert xall["gap"] == pytest.approx(1.0)
    assert pick("xpts", "xpts_decile", "1")["realised_mean"] == pytest.approx(1.0)
    assert pick("xpts", "xpts_decile", "2")["realised_mean"] == pytest.approx(9.0)
    assert pick("xpts", "position", "DEF")["n"] == 1
    # Null minutes drop that row from the minutes outcomes only.
    played = pick("p_played", "all", "all")
    assert (played["n"], played["realised_mean"]) == (3, pytest.approx(2 / 3))
    assert pick("p_60", "all", "all")["realised_mean"] == pytest.approx(1 / 3)
    assert pick("p_haul", "all", "all")["realised_mean"] == pytest.approx(0.25)
    assert pick("p_goal", "all", "all")["realised_mean"] == pytest.approx(0.5)
    assert pick("p_cs", "all", "all")["realised_mean"] == 0.0


def test_calibration_mean_only_model_and_empty() -> None:
    rows = [
        _row(model_id=_CHAL, gw=1, player=p, xpts=float(p), pts=p, probs=None)
        for p in range(1, 4)
    ]
    sel = select_scored_rows(
        _ledger(rows), model_id=_CHAL, season=_SEASON, horizon=1, run_kinds=["live"]
    )
    cal = calibration(
        sel,
        model_id=_CHAL,
        role="challenger",
        season=_SEASON,
        n_deciles=10,
        haul_points=10,
    )
    assert set(cal["measure"].to_list()) == {"xpts"}
    empty = calibration(
        sel.head(0),
        model_id=_CHAL,
        role="challenger",
        season=_SEASON,
        n_deciles=10,
        haul_points=10,
    )
    assert empty.is_empty()
    no_probs = calibration(
        sel.with_columns(pl.lit(None, dtype=pl.Int64).alias("actual_pts")),
        model_id=_CHAL,
        role="challenger",
        season=_SEASON,
        n_deciles=10,
        haul_points=10,
    )
    assert no_probs.is_empty()


def test_empty_ledger_board_and_markdown() -> None:
    board = build_model_health(
        _ledger([]),
        season=_SEASON,
        production_model_id=_PROD,
        challenger_model_ids=[_CHAL],
        config=_cfg(),
    )
    assert board.gaps.is_empty()
    assert board.summary.is_empty()
    assert board.calibration.is_empty()
    assert board.missing_challengers == (_CHAL,)
    md = format_model_health_markdown(board)
    assert "No alerts." in md
    assert "Per-GW" not in md
    no_chal = build_model_health(
        _ledger([]),
        season=_SEASON,
        production_model_id=_PROD,
        challenger_model_ids=[_PROD],
        config=_cfg(),
    )
    assert no_chal.challenger_model_ids == ()
    assert no_chal.gaps.is_empty()


@given(
    st.lists(
        st.tuples(
            st.floats(min_value=0, max_value=15, allow_nan=False),
            st.floats(min_value=0, max_value=15, allow_nan=False),
            st.integers(min_value=-1, max_value=20),
        ),
        min_size=1,
        max_size=30,
    )
)
def test_gap_is_difference_of_mses_and_antisymmetric(
    triples: list[tuple[float, float, int]],
) -> None:
    rows: list[dict[str, object]] = []
    for i, (xp, xc, pts) in enumerate(triples):
        gw = 1 + i % 3
        rows.append(_row(model_id=_PROD, gw=gw, player=i, xpts=xp, pts=pts))
        rows.append(_row(model_id=_CHAL, gw=gw, player=i, xpts=xc, pts=pts))
    # ``_ledger`` validates ``LedgerSchema``. This property is the gap
    # algebra, and that check on every example dominated the test.
    ledger = pl.DataFrame(rows, schema=LEDGER_COLUMNS)
    sel = {
        m: select_scored_rows(
            ledger, model_id=m, season=_SEASON, horizon=1, run_kinds=["live"]
        )
        for m in (_PROD, _CHAL)
    }
    fwd = paired_gaps(
        sel[_PROD],
        sel[_CHAL],
        production_model_id=_PROD,
        challenger_model_id=_CHAL,
        k=3,
    )
    rev = paired_gaps(
        sel[_CHAL],
        sel[_PROD],
        production_model_id=_CHAL,
        challenger_model_id=_PROD,
        k=3,
    )
    assert fwd["n_rows"].sum() == len(triples)
    for a, b in zip(fwd.iter_rows(named=True), rev.iter_rows(named=True), strict=True):
        assert a["gap"] == pytest.approx(a["production_mse"] - a["challenger_mse"])
        assert a["gap"] == pytest.approx(-b["gap"], abs=1e-9)
        if a["gap_se"] is not None:
            assert a["gap_se"] == pytest.approx(b["gap_se"])
        if a["cum_z"] is not None and b["cum_z"] is not None:
            assert a["cum_z"] == pytest.approx(-b["cum_z"], abs=1e-6)
            assert not (a["beyond"] and b["beyond"])
        assert math.isfinite(a["cum_gap_mean"])
