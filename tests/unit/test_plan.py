"""Transfer plans: hits, banking, and the decision ledger."""

from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path

import polars as pl
import pytest

from fplt.backtest.ledger import align_ledger_columns, ledger_path
from fplt.cli import main
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.optimise.chip_gate import ChipGateConfigError, chip_hold_gate_config_path
from fplt.optimise.chip_windows import ChipUseWindows, rule_based_chip_windows
from fplt.optimise.decisions import (
    DEFAULT_LIVE_CHIP_ARM,
    DEFAULT_LIVE_CHIP_HOLD_GATE,
    _require_usable_points,
    actual_rows_from_ledger,
    live_chip_hold_gate_path,
    points_from_ledger,
    prediction_rows_from_ledger,
    run_decision_bakeoff,
    run_decisions,
    run_plan,
    simulate_decisions,
    write_decisions,
)
from fplt.optimise.plan import (
    DEFAULT_PLAN_HORIZON,
    GameweekPlan,
    covered_horizon,
    ensure_plan_chip_column,
    plan_squad,
    plan_step_chip,
    plan_table,
    render_report,
)
from fplt.optimise.state import (
    OwnedPlayer,
    SquadState,
    apply_entry_picks,
    load_squad_state,
)
from fplt.schemas.ledger import LedgerSchema
from fplt.schemas.manifests import RunManifest
from fplt.settings import get_settings
from fplt.store.plan_runs import read_latest_plan
from fplt.types import GWKey
from tests.builders import write_test_plan_run
from tests.squad_builder import (
    install_decision_plan_memo,
    memo_plan_squad,
    selected_six_club,
    six_club_pool,
)

_WHEN = datetime(2024, 8, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _reuse_identical_decision_plans(monkeypatch: pytest.MonkeyPatch) -> None:
    """``run_plan`` reuses a plan when the MILP inputs match a prior solve."""
    install_decision_plan_memo(monkeypatch)


def test_identical_initial_drafts_reuse_one_solved_plan() -> None:
    """Two reads of the same initial draft share one solve."""
    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    args = (pool.drop("xpts"), points, _state())
    first = memo_plan_squad(*args, initial=True, horizon=1)
    second = memo_plan_squad(*args, initial=True, horizon=1)
    assert second is first
    assert first.picks.filter(~pl.col("sold")).height == 15


def test_initial_plan_matches_the_single_gameweek_squad() -> None:
    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    plan = memo_plan_squad(pool.drop("xpts"), points, _state(), initial=True, horizon=1)
    squad = selected_six_club()
    assert plan.points == pytest.approx(squad.total_xpts)
    assert plan.hits == (0.0,)
    assert plan.free_transfers == (0,)
    kept = plan.picks.filter(~pl.col("sold"))
    assert kept.height == 15
    assert kept.filter(pl.col("in_xi")).height == 11
    assert kept.filter(pl.col("captain")).height == 1
    assert kept.filter(pl.col("vice")).height == 1


def test_a_second_transfer_is_taken_only_when_it_beats_the_hit() -> None:
    worth_it = _swap_plan(6.0)
    assert worth_it.picks.filter(pl.col("bought")).height == 2
    assert worth_it.hits == (4.0,)
    declined = _swap_plan(2.0)
    assert declined.picks.filter(pl.col("bought")).height == 1
    assert declined.hits == (0.0,)


def test_a_free_transfer_is_banked_for_a_better_week() -> None:
    plan = _bank_plan()
    buys = [
        plan.picks.filter((pl.col("step") == step) & pl.col("bought")).height
        for step in (0, 1)
    ]
    assert buys == [0, 2]
    assert plan.hits == (0.0, 0.0)
    assert plan.free_transfers == (1, 2)
    report = render_report(plan, "2024-25", [1, 2])
    assert "GW 2" in report
    assert "Hit: 0" in report
    captain = int(
        plan.picks.filter((pl.col("step") == 0) & pl.col("captain"))["player_key"][0]
    )
    vice = int(
        plan.picks.filter((pl.col("step") == 0) & pl.col("vice"))["player_key"][0]
    )
    named = render_report(
        plan, "2024-25", [1, 2], names={captain: "Saka", vice: "Saliba"}
    )
    assert "Saka (C)" in named
    assert "Saliba (V)" in named
    assert "### Transfers out" in named
    assert "### Transfers in" in named
    assert "### Starting XI" in named
    assert "### Bench" in named
    assert "| Name | Pos | Team | Price | xPts |" in named
    blank = render_report(plan, "2024-25", [1, 2], names={captain: "  "})
    assert f"{captain} (C)" in blank


def test_render_report_tables_mark_armbands_and_empty_transfers() -> None:
    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    plan = memo_plan_squad(pool.drop("xpts"), points, _state(), initial=True, horizon=1)
    report = render_report(plan, "2024-25", [1], names={1: "Raya"})
    assert "### Transfers out" in report
    assert "_None_" in report
    assert "### Starting XI" in report
    assert "### Bench" in report
    assert "(C)" in report
    assert "(V)" in report
    assert report.count("| Name | Pos | Team | Price | xPts |") >= 2
    xi_block = report.split("### Starting XI")[1].split("### Bench")[0]
    assert "(C)" in xi_block
    assert "(V)" in xi_block
    assert "### Transfers out" not in xi_block


def test_bad_plans_are_rejected() -> None:
    pool = _pool().drop("xpts")
    points = _pool().select("player_key", pl.lit(0).alias("step"), "xpts")
    with pytest.raises(ValueError, match="no plan"):
        memo_plan_squad(pool, points, _state(bank=0), initial=True, horizon=1)
    owned = [OwnedPlayer(player_key=1, selling_price=40)]
    with pytest.raises(ValueError, match="15"):
        memo_plan_squad(pool, points, _state(owned=owned), initial=False, horizon=1)
    with pytest.raises(ValueError, match="outside"):
        memo_plan_squad(
            pool,
            pl.DataFrame({"player_key": [1], "step": [3], "xpts": [1.0]}),
            _state(),
            initial=True,
            horizon=1,
        )


def test_orphan_prediction_rows_are_ignored() -> None:
    """xpts for players without a PIT price do not break the plan.

    Mid-season additions can appear in the prediction universe (fixtures)
    before ``player_status`` has a row, so they are not candidates.
    """
    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    orphan = pl.DataFrame(
        {
            "player_key": pl.Series([999_999], dtype=pl.Int64),
            "step": pl.Series([0], dtype=points["step"].dtype),
            "xpts": pl.Series([100.0], dtype=pl.Float64),
        }
    )
    with_orphan = memo_plan_squad(
        pool.drop("xpts"),
        pl.concat([points, orphan]),
        _state(),
        initial=True,
        horizon=1,
    )
    without = memo_plan_squad(
        pool.drop("xpts"), points, _state(), initial=True, horizon=1
    )
    assert with_orphan.points == pytest.approx(without.points)
    kept = with_orphan.picks.filter(~pl.col("sold"))["player_key"].to_list()
    assert 999_999 not in kept


def test_entry_picks_replace_the_squad_and_the_bank() -> None:
    state = load_squad_state()
    assert state.bank == 1000
    assert state.ft_bank_cap == 5
    assert state.owned == []
    updated = apply_entry_picks(
        state,
        {
            "picks": [{"element": 10, "selling_price": 55}],
            "entry_history": {"bank": 12},
        },
        {10: 100},
    )
    assert updated.bank == 12
    assert updated.owned[0].player_key == 100
    assert updated.owned[0].purchase_price == 55
    assert updated.owned[0].selling_price == 55
    assert updated.free_transfers == state.free_transfers
    with pytest.raises(KeyError, match="element"):
        apply_entry_picks(
            state,
            {
                "picks": [{"element": 1, "selling_price": 1}],
                "entry_history": {"bank": 0},
            },
            {},
        )
    with pytest.raises(ValueError, match="picks"):
        apply_entry_picks(state, {}, {})


def test_covered_horizon_and_plan_run_writes(tmp_path: Path) -> None:
    assert covered_horizon(11, 2) == 2
    assert covered_horizon(38, 2) == 1
    assert covered_horizon(1, 0) == 0
    assert covered_horizon(39, 1) == 0

    pool = _pool()
    points = pool.select("player_key", pl.lit(0).alias("step"), "xpts")
    plan = memo_plan_squad(pool.drop("xpts"), points, _state(), initial=True, horizon=1)
    spec = load_model_specs()["rolling_mean_v1"]
    frame = plan_table(plan, spec.model_id, "2024-25", 1, [1])
    assert "chip" in frame.columns
    first_id = write_test_plan_run(tmp_path, frame, report="# one")
    assert not (tmp_path / "plans").exists()
    second_id = write_test_plan_run(tmp_path, frame, report="# two")
    assert first_id != second_id
    reports = list((tmp_path / "runs").rglob("report.md"))
    assert len(reports) >= 2


def test_plan_table_keeps_horizon_when_last_step_has_no_picks() -> None:
    """Regression: a coarsened far step with no picks failed the h9 plan.

    ``plan_table`` read the horizon off the picks' steps; the LP-relaxed last
    step of a 9-week plan rounded to zero picks, so 8 != 9 raised
    "gameweeks must have one entry per horizon step" and failed T-90m.
    """
    picks = pl.DataFrame(
        {
            "step": [0, 1],
            "player_key": [1, 1],
            "position": ["MID", "MID"],
            "team_key": [1, 1],
            "price": [50, 50],
            "xpts": [4.0, 3.0],
            "in_xi": [True, True],
            "captain": [True, True],
            "vice": [False, False],
            "bought": [False, False],
            "sold": [False, False],
        }
    )
    plan = GameweekPlan(
        picks=picks,
        hits=(0.0, 0.0, 0.0),
        free_transfers=(1, 2, 3),
        points=7.0,
        chips=(None, None, None),
    )
    frame = plan_table(plan, "model", "2026-27", 14, [14, 15, 16])
    assert sorted(frame["target_gw"].unique().to_list()) == [14, 15]
    assert "## GW 16" in render_report(plan, "2026-27", [14, 15, 16])
    with pytest.raises(ValueError, match="one entry per horizon step"):
        plan_table(plan, "model", "2026-27", 14, [14, 15])
    beyond = GameweekPlan(
        picks=picks, hits=(0.0,), free_transfers=(1,), points=4.0, chips=(None,)
    )
    with pytest.raises(ValueError, match="one entry per horizon step"):
        plan_table(beyond, "model", "2026-27", 14, [14])


def test_plan_table_persists_chip_and_legacy_coerces() -> None:
    """Free Hit / chip plans must keep chip on parquet so UI/apply can show it."""
    from fplt.optimise.plan import _chips_for_horizon

    picks = pl.DataFrame(
        {
            "step": [0, 0],
            "player_key": [1, 2],
            "position": ["MID", "FWD"],
            "team_key": [1, 2],
            "price": [50, 60],
            "xpts": [4.0, 5.0],
            "in_xi": [True, True],
            "captain": [True, False],
            "vice": [False, True],
            "bought": [True, False],
            "sold": [False, True],
        }
    )
    plan = GameweekPlan(
        picks=picks,
        hits=(0.0,),
        free_transfers=(1,),
        points=9.0,
        chips=("freehit",),
    )
    frame = plan_table(plan, "model", "2024-25", 1, [1])
    assert set(frame["chip"].to_list()) == {"freehit"}
    assert plan_step_chip(frame, step=0) == "freehit"
    report = render_report(plan, "2024-25", [1])
    assert "Chip: freehit" in report

    legacy = frame.drop("chip")
    filled = ensure_plan_chip_column(legacy)
    assert "chip" in filled.columns
    assert plan_step_chip(legacy, step=0) is None
    assert all(value is None for value in filled["chip"].to_list())

    # Edge branches for plan_step_chip / horizon padding (diff-cover).
    assert plan_step_chip(pl.DataFrame()) is None
    assert plan_step_chip(pl.DataFrame({"player_key": [1]})) is None
    assert plan_step_chip(frame, step=9) is None
    assert _chips_for_horizon((), 2) == [None, None]
    assert _chips_for_horizon(("bboost",), 2) == ["bboost", None]
    assert _chips_for_horizon(("freehit", "wildcard", "3xc"), 2) == [
        "freehit",
        "wildcard",
    ]

    # Empty chips on GameweekPlan still write a null chip column per step.
    no_chip = GameweekPlan(
        picks=picks,
        hits=(0.0,),
        free_transfers=(1,),
        points=9.0,
        chips=(),
    )
    padded = plan_table(no_chip, "model", "2024-25", 1, [1])
    assert set(padded["chip"].to_list()) == {None}


def test_decision_bakeoff_rejects_inflated_mean_ppg(tmp_path: Path) -> None:
    pool = _pool().drop("xpts")
    candidates = pl.concat([pool.with_columns(pl.lit(gw).alias("gw")) for gw in (1,)])
    predictions = pl.DataFrame(
        {
            "as_of_gw": [1],
            "target_gw": [1],
            "player_key": [1],
            "xpts": [4.0],
        }
    )
    # Huge actuals → mean well above the sanity band after captain ×2.
    actuals = pl.DataFrame(
        {
            "gw": [1],
            "player_key": [1],
            "actual_pts": [80],
            "actual_minutes": [90],
        }
    )
    frame = simulate_decisions(
        candidates,
        predictions,
        actuals,
        _state(),
        model_id="rolling_mean",
        season="2024-25",
        gameweeks=[1],
        horizon=1,
    )
    from fplt.models.spec import load_model_specs

    spec = load_model_specs()["rolling_mean_v1"]
    tagged = frame.with_columns(pl.lit(spec.model_id).alias("model_id"))
    write_decisions(tmp_path, tagged)
    with pytest.raises(ValueError, match="mean pts/GW"):
        run_decision_bakeoff(
            tmp_path,
            ["rolling_mean_v1"],
            "2024-25",
            1,
            1,
            1,
            simulate=False,
            max_mean_ppg=90.0,
        )


def test_decision_bakeoff_summarises_existing_ledger(tmp_path: Path) -> None:
    pool = _pool().drop("xpts")
    candidates = pl.concat([pool.with_columns(pl.lit(gw).alias("gw")) for gw in (1, 2)])
    predictions = pl.DataFrame(
        {
            "as_of_gw": [1, 2],
            "target_gw": [1, 2],
            "player_key": [1, 1],
            "xpts": [4.0, 4.0],
        }
    )
    actuals = pl.DataFrame(
        {
            "gw": [1, 2],
            "player_key": [1, 1],
            "actual_pts": [3, 5],
            "actual_minutes": [90, 90],
        }
    )
    frame = simulate_decisions(
        candidates,
        predictions,
        actuals,
        _state(),
        model_id="rolling_mean",
        season="2024-25",
        gameweeks=[1, 2],
        horizon=1,
    )
    write_decisions(tmp_path, frame)
    from fplt.models.spec import load_model_specs

    spec = load_model_specs()["rolling_mean_v1"]
    tagged = frame.with_columns(pl.lit(spec.model_id).alias("model_id"))
    write_decisions(tmp_path, tagged)
    summary = run_decision_bakeoff(
        tmp_path,
        ["rolling_mean_v1"],
        "2024-25",
        1,
        2,
        1,
        simulate=False,
    )
    assert summary.height == 1
    assert summary["gameweeks"].to_list() == [2]
    with pytest.raises(ValueError, match="non-empty"):
        run_decision_bakeoff(tmp_path, [], "2024-25", 1, 2, 1, simulate=False)


def test_two_gameweeks_record_a_decision_row_set(tmp_path: Path) -> None:
    pool = _pool().drop("xpts")
    candidates = pl.concat([pool.with_columns(pl.lit(gw).alias("gw")) for gw in (1, 2)])
    predictions = pl.DataFrame(
        {
            "as_of_gw": [1, 1, 2],
            "target_gw": [1, 2, 2],
            "player_key": [1, 1, 1],
            "xpts": [1.0, 4.0, 4.0],
        }
    )
    actuals = pl.DataFrame(
        {
            "gw": [1, 2],
            "player_key": [1, 1],
            "actual_pts": [3, 5],
            "actual_minutes": [90, 90],
        }
    )
    frame = simulate_decisions(
        candidates,
        predictions,
        actuals,
        _state(),
        model_id="model",
        season="2024-25",
        gameweeks=[1, 2],
        horizon=1,
    )
    for gameweek in (1, 2):
        part = frame.filter(pl.col("gw") == gameweek)
        assert part.filter(~pl.col("sold")).height == 15
    assert frame.filter(pl.col("gw") == 2)["free_transfers"][0] == 1
    path = write_decisions(tmp_path, frame)
    again = frame.with_columns(pl.lit(9.0).alias("hit"))
    write_decisions(tmp_path, again)
    saved = pl.read_parquet(path)
    assert saved.height == frame.height
    assert saved["hit"].unique().to_list() == [9.0]


def test_ledger_points_keep_the_deadline_that_issued_them() -> None:
    ledger = pl.DataFrame(
        {
            "model_id": ["m", "m", "m"],
            "as_of_season": ["2024-25"] * 3,
            "as_of_gw": [1, 1, 2],
            "target_season": ["2024-25"] * 3,
            "target_gw": [1, 1, 1],
            "player_key": [7, 7, 7],
            "xpts": [1.0, 2.0, 9.0],
        }
    )
    points = points_from_ledger(ledger, "m", "2024-25", 1, [1])
    assert points["xpts"].to_list() == [3.0]
    assert points_from_ledger(ledger.clear(), "m", "2024-25", 1, [1]).is_empty()


def test_prediction_rows_do_not_double_count_appended_fixtures() -> None:
    """Re-running backtest appends the same fixture; xpts must stay once."""
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * 4,
            "as_of_season": ["2024-25"] * 4,
            "as_of_gw": [1, 1, 1, 1],
            "target_season": ["2024-25"] * 4,
            "target_gw": [1, 1, 1, 1],
            "player_key": [7, 7, 7, 7],
            "fixture_id": [100, 100, 201, 201],
            "xpts": [2.0, 2.1, 3.0, 3.2],
        }
    )
    out = prediction_rows_from_ledger(ledger, "m", "2024-25")
    assert out.height == 1
    # keep="last" per fixture, then sum distinct fixtures (DGW).
    assert out["xpts"].to_list() == [pytest.approx(2.1 + 3.2)]


def test_points_from_ledger_dedupes_fixture_before_sum() -> None:
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * 3,
            "as_of_season": ["2024-25"] * 3,
            "as_of_gw": [1, 1, 1],
            "target_season": ["2024-25"] * 3,
            "target_gw": [1, 1, 1],
            "player_key": [7, 7, 7],
            "fixture_id": [100, 100, 201],
            "xpts": [1.0, 9.0, 2.0],
        }
    )
    points = points_from_ledger(ledger, "m", "2024-25", 1, [1])
    assert points["xpts"].to_list() == [pytest.approx(11.0)]


def test_actual_rows_do_not_double_count_horizon_duplicates() -> None:
    """steps=2 writes the same fixture twice; realised pts must stay once."""
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * 4,
            "as_of_gw": [1, 2, 1, 2],
            "horizon": [2, 1, 2, 1],
            "target_season": ["2024-25"] * 4,
            "target_gw": [2, 2, 2, 2],
            "player_key": [7, 7, 8, 8],
            "fixture_id": [100, 100, 100, 100],
            "actual_pts": [6, 6, 3, 3],
            "actual_minutes": [90, 90, 75, 75],
        }
    )
    out = actual_rows_from_ledger(ledger, "m", "2024-25").sort("player_key")
    assert out["actual_pts"].to_list() == [6, 3]
    assert out["actual_minutes"].to_list() == [90, 75]


def test_actual_rows_still_sum_distinct_fixtures_in_a_dgw() -> None:
    ledger = pl.DataFrame(
        {
            "model_id": ["m"] * 4,
            "as_of_gw": [10, 10, 11, 11],
            "horizon": [2, 2, 1, 1],
            "target_season": ["2024-25"] * 4,
            "target_gw": [11, 11, 11, 11],
            "player_key": [7, 7, 7, 7],
            "fixture_id": [200, 201, 200, 201],
            "actual_pts": [5, 4, 5, 4],
            "actual_minutes": [90, 90, 90, 90],
        }
    )
    out = actual_rows_from_ledger(ledger, "m", "2024-25")
    assert out.height == 1
    assert out["actual_pts"].to_list() == [9]
    assert out["actual_minutes"].to_list() == [180]


def test_run_plan_resolves_squad_when_entry_id_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage(tmp_path)
    _score(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FPLT_ENTRY_ID", "42")
    get_settings.cache_clear()
    resolved = _state()
    calls: list[object] = []

    def fake_resolve(view, **kwargs):  # noqa: ANN001
        from fplt.optimise.public_squad import ResolvedSquad

        calls.append(kwargs)
        return ResolvedSquad(state=resolved, source="my_team")

    monkeypatch.setattr("fplt.optimise.decisions.resolve_squad_state", fake_resolve)
    try:
        solved, _path, _report, _run_id = run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            chip_arm="optimised",
        )
    finally:
        get_settings.cache_clear()
    assert len(calls) == 1
    assert calls[0]["entry_json"] is None
    assert calls[0]["event"] == 1
    assert solved.picks.filter(~pl.col("sold")).height == 15


def test_run_plan_skips_resolve_when_squad_passed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stage(tmp_path)
    _score(tmp_path)
    monkeypatch.setenv("FPLT_ENTRY_ID", "42")
    get_settings.cache_clear()

    def boom(*_a, **_k):  # noqa: ANN001
        raise AssertionError("resolve_squad_state must not run when squad is set")

    monkeypatch.setattr("fplt.optimise.decisions.resolve_squad_state", boom)
    try:
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="optimised",
        )
    finally:
        get_settings.cache_clear()


def test_plan_command_writes_the_report_and_rejects_unknown_models(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _stage(tmp_path)
    _score(tmp_path)
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    try:
        main(
            [
                "plan",
                "--model",
                "rolling_mean_v1",
                "--season",
                "2024-25",
                "--gw",
                "1",
                "--horizon",
                "1",
                "--chip-arm",
                "optimised",
            ]
        )
        printed = capsys.readouterr().out
        saved = list((tmp_path / "runs").rglob("report.md"))
        assert len(saved) == 1
        assert str(saved[0]) in printed
        text = saved[0].read_text(encoding="utf-8")
        assert "### Starting XI" in text
        assert "(C)" in text
        assert "| Name | Pos | Team | Price | xPts |" in text
        assert "| p" in text
        main(
            [
                "plan",
                "--model",
                "rolling_mean_v1",
                "--season",
                "2024-25",
                "--gw",
                "1",
                "--horizon",
                "1",
                "--chip-arm",
                "optimised",
            ]
        )
        again = capsys.readouterr()
        assert "(C)" in again.out
        assert "### Starting XI" in again.out
        assert "plan already exists" not in again.err
        plan_runs = list((tmp_path / "runs").glob("run=*/manifest.json"))
        assert len(plan_runs) == 2
        replan_lines = [ln for ln in again.out.splitlines() if ln.endswith("report.md")]
        assert len(replan_lines) == 1
        assert replan_lines[0] != str(saved[0])
        _s2, path2, _r2, rid2 = run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="optimised",
        )
        assert path2.exists()
        assert "runs" in path2.parts
        assert rid2
        # The decision sim plays GW1 and GW2, so it needs forecasts made at both.
        _score(tmp_path, target_gws=(1, 2), as_of_gws=(1, 2))
        path = run_decisions(tmp_path, "rolling_mean_v1", "2024-25", 1, 2, 1)
        decisions = pl.read_parquet(path)
        assert set(decisions["gw"].unique().to_list()) == {1, 2}
        with pytest.raises(SystemExit):
            main(["plan", "--model", "missing", "--season", "2024-25", "--gw", "1"])
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("chip_arm", ["off", "optimised"])
def test_run_decisions_passes_pit_fixture_cutoffs_when_chips_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, chip_arm: str
) -> None:
    """Every decision sim hands each deadline's cutoff to ``simulate_decisions``.

    Chips-on arms schedule chips from it; every arm (chips-off included)
    uses it to exempt blank deadlines from the forecast preflight.
    """
    from fplt.data.pit import PITData
    from fplt.optimise.decisions import _empty_decisions

    _stage(tmp_path)
    _score(tmp_path, target_gws=(1, 2), as_of_gws=(1, 2))
    seen: dict[str, object] = {}

    def fake_simulate(*_args: object, **kwargs: object) -> pl.DataFrame:
        seen.update(kwargs)
        return _empty_decisions()

    monkeypatch.setattr("fplt.optimise.decisions.simulate_decisions", fake_simulate)
    run_decisions(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        2,
        1,
        chip_arm=chip_arm,  # type: ignore[arg-type]
    )
    pit = PITData(DataStore(tmp_path))
    expected = {gw: pit.view(GWKey("2024-25", gw)).cutoff for gw in (1, 2)}
    assert seen["fixture_cutoffs"] == expected


def test_decisions_cli_default_horizon_is_three(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``fplt decisions`` without ``--horizon`` uses ``DEFAULT_PLAN_HORIZON``."""
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    seen: dict[str, object] = {}

    def _bakeoff(*args: object, **kwargs: object) -> pl.DataFrame:
        seen["args"] = args
        seen["kwargs"] = kwargs
        return pl.DataFrame(
            {
                "model_id": ["x"],
                "season": ["2024-25"],
                "total_points": [0],
                "gameweeks": [1],
                "per_gw": [[0]],
            }
        )

    monkeypatch.setattr("fplt.cli.run_decision_bakeoff", _bakeoff)
    try:
        main(
            [
                "decisions",
                "--season",
                "2024-25",
                "--models",
                "rolling_mean_v1",
                "--summarise-only",
            ]
        )
    finally:
        get_settings.cache_clear()
    assert seen["args"][5] == DEFAULT_PLAN_HORIZON
    assert DEFAULT_PLAN_HORIZON == 3


def test_live_chip_arm_default_is_valued() -> None:
    """Live plan / automation default: optimised plus chip terminal values."""
    assert DEFAULT_LIVE_CHIP_ARM == "valued"
    assert DEFAULT_LIVE_CHIP_HOLD_GATE == "chip_hold_gate_squad.yaml"
    assert chip_hold_gate_config_path(DEFAULT_LIVE_CHIP_HOLD_GATE).is_file()
    assert DEFAULT_PLAN_HORIZON == 3


def test_live_chip_hold_gate_path_defaults_only_the_live_arm(tmp_path: Path) -> None:
    """Only the live arm, with no explicit file, reads the live hold gate."""
    live = chip_hold_gate_config_path(DEFAULT_LIVE_CHIP_HOLD_GATE)
    assert live_chip_hold_gate_path(DEFAULT_LIVE_CHIP_ARM, None) == live
    assert live_chip_hold_gate_path("gated", None) is None
    assert live_chip_hold_gate_path("optimised", None) is None
    explicit = tmp_path / "gate.yaml"
    assert live_chip_hold_gate_path(DEFAULT_LIVE_CHIP_ARM, explicit) == explicit


def test_run_plan_default_arm_names_the_fix_for_an_uncovered_season(
    tmp_path: Path,
) -> None:
    """The live default needs gate windows the season's chip rules lack.

    2024-25 has one chip window per season; the live hold gate is fitted for
    the 2025-26 first / second windows. The default must fail loudly, before
    planning, and say how to plan that season.
    """
    _stage(tmp_path)
    _score(tmp_path)
    with pytest.raises(ChipGateConfigError, match=r"--chip-arm optimised") as err:
        run_plan(tmp_path, "rolling_mean_v1", "2024-25", 1, 1, squad=_state())
    assert "no quantiles" in str(err.value)
    assert "2024-25" in str(err.value)
    assert not (tmp_path / "runs").exists() or not list(
        (tmp_path / "runs").glob("run=*/plan*")
    )
    # Asking for the arm by name with a file keeps the plain message.
    with pytest.raises(ChipGateConfigError) as plain:
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="valued",
            chip_hold_gate_path=chip_hold_gate_config_path(),
        )
    assert "--chip-arm optimised" not in str(plain.value)


def test_run_plan_optimised_chip_arm_schedules_then_enables_chips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``chip_arm='optimised'`` schedules windows then enables chips."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}
    real = plan_squad

    def spy_plan(*args: object, **kwargs: object):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", spy_plan)
    solved, _path, _report, _run_id = run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="optimised",
    )
    assert seen["season"] == "2024-25"
    assert seen["gameweeks"] == [1]
    assert seen["chip_windows"] is not None
    assert seen["chip_rules_season"] == "2024-25"
    assert len(solved.chips) == 1


def test_run_plan_chip_arm_off_skips_chip_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``chip_arm='off'`` keeps the pre-C6 chips-off ``plan_squad`` call."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}
    real = plan_squad

    def spy_plan(*args: object, **kwargs: object):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", spy_plan)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="off",
    )
    assert seen["season"] is None
    assert seen["gameweeks"] is None
    assert seen["chip_windows"] is None
    plan_runs = [
        RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
        for path in (tmp_path / "runs").glob("run=*/manifest.json")
    ]
    assert len(plan_runs) == 1
    assert plan_runs[0].run_type == "plan"
    assert (tmp_path / "runs" / f"run={plan_runs[0].run_id}" / "_SUCCESS").exists()


def test_run_plan_rule_based_sees_only_this_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live rule-based windows use this deadline's forecasts and chip inventory."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}
    real = rule_based_chip_windows

    def spy(*args: object, **kwargs: object) -> ChipUseWindows:
        seen.update(kwargs)
        return real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("fplt.optimise.decisions.rule_based_chip_windows", spy)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="rule_based",
    )
    predictions = seen["predictions"]
    assert isinstance(predictions, pl.DataFrame)
    assert set(predictions["as_of_gw"].to_list()) <= {1}
    assert seen["gameweeks"] == list(range(1, 39))
    assert seen["inventory"] is not None


def test_run_plan_chip_scheduler_ignores_rearrangements_after_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PIT: a fixture move captured after the GW1 deadline is hidden at GW1."""
    _stage(tmp_path)
    _score(tmp_path)
    store = DataStore(tmp_path)
    moved = (
        store.read("fixtures")
        .filter(pl.col("fixture_id") == 1)
        .with_columns(
            pl.lit(2).alias("gw"),
            pl.lit(datetime(2024, 8, 20, tzinfo=UTC)).alias("available_at"),
        )
    )
    store.write("fixtures", moved)
    seen: dict[str, object] = {}

    def spy_windows(**kwargs: object):
        seen.update(kwargs)
        from fplt.optimise.chip_windows import ChipUseWindows

        return ChipUseWindows()

    monkeypatch.setattr("fplt.optimise.decisions._scheduled_windows", spy_windows)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="optimised",
    )
    fixtures = seen["fixtures"]
    assert isinstance(fixtures, pl.DataFrame)
    assert fixtures.filter(pl.col("fixture_id") == 1)["gw"].to_list() == [1]


def test_run_plan_forwards_force_play_to_scheduler(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``force_play=False`` reaches ``_scheduled_windows`` for optimised plans."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}

    def spy_windows(**kwargs: object):
        seen.update(kwargs)
        from fplt.optimise.chip_windows import ChipUseWindows

        return ChipUseWindows()

    monkeypatch.setattr("fplt.optimise.decisions._scheduled_windows", spy_windows)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        force_play=False,
        chip_arm="optimised",
    )
    assert seen["force_play"] is False


def test_run_plan_defaults_to_mean_gw_delta_price_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live ``run_plan`` passes a ``mean_gw_delta`` forecast into ``plan_squad``."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}
    real = plan_squad

    def spy_plan(*args: object, **kwargs: object):
        seen["price_forecast"] = kwargs.get("price_forecast")
        return real(*args, **kwargs)

    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", spy_plan)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="off",
    )
    forecast = seen["price_forecast"]
    assert isinstance(forecast, pl.DataFrame)
    assert forecast.height > 0
    assert set(forecast["step"].to_list()) == {0}


def test_run_plan_flat_price_forecast_skips_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``price_forecast_method=None`` keeps as-of-only ``plan_squad`` cash."""
    _stage(tmp_path)
    _score(tmp_path)
    seen: dict[str, object] = {}
    real = plan_squad

    def spy_plan(*args: object, **kwargs: object):
        seen["price_forecast"] = kwargs.get("price_forecast")
        return real(*args, **kwargs)

    monkeypatch.setattr("fplt.optimise.decisions.plan_squad", spy_plan)
    run_plan(
        tmp_path,
        "rolling_mean_v1",
        "2024-25",
        1,
        1,
        squad=_state(),
        chip_arm="off",
        price_forecast_method=None,
    )
    assert seen["price_forecast"] is None


def test_run_plan_rejects_missing_or_blank_predictions(tmp_path: Path) -> None:
    _stage(tmp_path)
    with pytest.raises(ValueError, match="no predictions"):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="optimised",
        )
    _score(tmp_path)
    with pytest.raises(ValueError, match="gameweek 2"):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            2,
            squad=_state(),
            chip_arm="optimised",
        )
    keys = [int(key) for key in _pool()["player_key"].to_list()]
    _score(tmp_path, scores=dict.fromkeys(keys, 0.0))
    with pytest.raises(ValueError, match="all zero"):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="optimised",
        )
    _score(tmp_path, scores={keys[0]: 5.0})
    with pytest.raises(ValueError, match="missing predictions"):
        run_plan(
            tmp_path,
            "rolling_mean_v1",
            "2024-25",
            1,
            1,
            squad=_state(),
            chip_arm="optimised",
        )


@pytest.mark.parametrize(
    "staged_gws",
    [
        pytest.param((1, 3), id="blank-has-no-event"),
        pytest.param((1, 2, 3), id="blank-event-without-fixtures"),
    ],
)
def test_run_plan_spans_a_blank_gameweek(
    tmp_path: Path, staged_gws: tuple[int, ...]
) -> None:
    """Regression: H=3 at GW1 with GW2 blank was rejected as missing predictions.

    A league-wide blank has no fixtures, so the predict run has no GW2 rows.
    The plan keeps calendar steps [1, 2, 3] (``horizon_gameweeks``) with
    GW2 as a zero-points week, whether GW2 has no staged deadline (vaastav)
    or an FPL event with every fixture moved out.
    """
    _stage(tmp_path, gameweeks=staged_gws, fixture_gws=(1, 3))
    _score(tmp_path, target_gws=(1, 3))
    solved, _path, _report, _run_id = run_plan(
        tmp_path, "rolling_mean_v1", "2024-25", 1, 3, squad=_state(), chip_arm="off"
    )
    # The blank week is still a step: it banks a free transfer, as in the sim.
    assert solved.free_transfers == (0, 1, 2)
    table = read_latest_plan(
        tmp_path,
        spec_label="rolling_mean_v1",
        key=GWKey("2024-25", 1),
        horizon=covered_horizon(1, 3),
    )
    assert table.group_by("step", "target_gw").len().sort("step").select(
        "step", "target_gw"
    ).rows() == [(0, 1), (1, 2), (2, 3)]
    for (target_gw,), week in table.group_by("target_gw"):
        squad = week.filter(~pl.col("sold"))
        assert squad.height == 15, target_gw
        assert squad.filter(pl.col("in_xi")).height == 11, target_gw
        assert squad.filter(pl.col("captain")).height == 1, target_gw
        assert squad.group_by("team_key").len()["len"].max() <= 3, target_gw
        counts = dict(squad.group_by("position").len().iter_rows())
        assert counts == {"GK": 2, "DEF": 5, "MID": 5, "FWD": 3}, target_gw
    blank = table.filter(pl.col("target_gw") == 2)
    assert blank["xpts"].abs().sum() == 0.0
    assert table.filter(pl.col("target_gw") == 3)["xpts"].sum() > 0.0


def test_run_plan_still_rejects_missing_predictions_next_to_a_blank(
    tmp_path: Path,
) -> None:
    """Only a GW with no fixtures is exempt: GW3 has fixtures but no rows."""
    _stage(tmp_path, gameweeks=(1, 3), fixture_gws=(1, 3))
    _score(tmp_path, target_gws=(1,))
    with pytest.raises(ValueError, match="no predictions for gameweek 3$"):
        run_plan(
            tmp_path, "rolling_mean_v1", "2024-25", 1, 3, squad=_state(), chip_arm="off"
        )


def test_require_usable_points_skips_blank_weeks_only() -> None:
    candidates = pl.DataFrame({"player_key": [1, 2]})
    points = pl.DataFrame(
        {"player_key": [1, 2, 1, 2], "step": [0, 0, 2, 2], "xpts": [1.0, 2.0, 0, 0]}
    )
    with pytest.raises(ValueError, match="gameweek 3 are all zero"):
        _require_usable_points(points, candidates, [1, 2, 3], "m", blank={2})
    with pytest.raises(ValueError, match="no predictions for gameweek 2$"):
        _require_usable_points(points, candidates, [1, 2, 3], "m", blank={3})
    _require_usable_points(points, candidates, [1, 2, 3], "m", blank={2, 3})


def _state(**overrides: object) -> SquadState:
    values: dict[str, object] = {
        "bank": 1000,
        "free_transfers": 1,
        "ft_bank_cap": 2,
        "hit_cost": 4,
        "decay": 1.0,
        "bench_weight": 0.0,
        "owned": [],
    }
    values.update(overrides)
    return SquadState.model_validate(values)


def _pool() -> pl.DataFrame:
    return six_club_pool()


def _swap_plan(outsider: float):
    pool = _pool()
    selected = selected_six_club().players
    templates = selected.head(2)
    mirrors = templates.with_columns((pl.col("player_key") + 1000).alias("player_key"))
    candidates = pl.concat(
        [
            pool.select("player_key", "position", "team_key", "price"),
            mirrors.select("player_key", "position", "team_key", "price"),
        ]
    )
    owned_keys = set(selected["player_key"].to_list())
    mirror_keys = set(mirrors["player_key"].to_list())
    points = pl.DataFrame(
        {
            "player_key": candidates["player_key"].to_list(),
            "step": [0] * candidates.height,
            "xpts": [
                outsider if key in mirror_keys else 1.0 if key in owned_keys else 0.0
                for key in candidates["player_key"].to_list()
            ],
        }
    )
    owned = [
        OwnedPlayer(player_key=int(key), selling_price=int(price))
        for key, price in selected.select("player_key", "price").iter_rows()
    ]
    bank = 1000 - int(selected["price"].sum())
    return memo_plan_squad(
        candidates,
        points,
        _state(bank=bank, owned=owned),
        initial=False,
        horizon=1,
    )


def _bank_plan():
    pool = _pool()
    selected = selected_six_club().players
    templates = selected.head(3)
    keys = templates["player_key"].to_list()
    mirrors = pl.concat(
        [
            templates.head(1).with_columns(
                (pl.col("player_key") + 1000).alias("player_key")
            ),
            templates.tail(2).with_columns(
                (pl.col("player_key") + 2000).alias("player_key")
            ),
        ]
    )
    candidates = pl.concat(
        [
            pool.select("player_key", "position", "team_key", "price"),
            mirrors.select("player_key", "position", "team_key", "price"),
        ]
    )
    owned_keys = set(selected["player_key"].to_list())
    small = {int(keys[0]) + 1000}
    big = {int(key) + 2000 for key in keys[1:]}
    rows: list[dict[str, object]] = []
    for key in candidates["player_key"].to_list():
        for step in (0, 1):
            if key in small:
                xpts = 1.5 if step == 0 else 1.0
            elif key in big:
                # Zero now, so bringing a future star in early sits a worse bench.
                xpts = 0.0 if step == 0 else 3.0
            elif key in owned_keys:
                xpts = 1.0
            else:
                xpts = 0.0
            rows.append({"player_key": key, "step": step, "xpts": xpts})
    owned = [
        OwnedPlayer(player_key=int(key), selling_price=int(price))
        for key, price in selected.select("player_key", "price").iter_rows()
    ]
    return memo_plan_squad(
        candidates,
        pl.DataFrame(rows),
        _state(
            bank=1000 - int(selected["price"].sum()),
            owned=owned,
            bench_weight=0.005,
        ),
        initial=False,
        horizon=2,
    )


def test_an_empty_candidate_pool_skips_the_coverage_check() -> None:
    points = pl.DataFrame({"player_key": [1], "step": [0], "xpts": [1.0]})
    candidates = pl.DataFrame(schema={"player_key": pl.Int64()})
    _require_usable_points(points, candidates, [1], "rolling_mean_v1")


def _score(
    root: Path,
    *,
    scores: dict[int, float] | None = None,
    target_gws: tuple[int, ...] = (1,),
    as_of_gws: tuple[int, ...] = (1,),
) -> None:
    path = ledger_path(root)
    if path.exists():
        path.unlink()
    spec = load_model_specs()["rolling_mean_v1"]
    pool = _pool()
    if scores is not None:
        pool = pool.filter(pl.col("player_key").is_in(list(scores)))
    records: list[dict[str, object]] = []
    for row, target_gw, as_of_gw in product(
        pool.iter_rows(named=True), target_gws, as_of_gws
    ):
        if target_gw < as_of_gw:
            continue
        key = int(row["player_key"])
        records.append(
            {
                "model_id": spec.model_id,
                "run_kind": "live",
                "as_of_season": "2024-25",
                "as_of_gw": as_of_gw,
                "target_season": "2024-25",
                "target_gw": target_gw,
                "horizon": max(target_gws),
                "player_key": key,
                "position": row["position"],
                "fixture_id": key + 1000 * (target_gw - 1),
                "xpts": float(row["xpts"] if scores is None else scores[key]),
                "xpts_sd": None,
                "p_haul": None,
                "p_60": None,
                "actual_pts": None,
                "actual_minutes": None,
            }
        )
    frame = pl.DataFrame(records).with_columns(
        pl.col("xpts_sd").cast(pl.Float64()),
        pl.col("p_haul").cast(pl.Float64()),
        pl.col("p_60").cast(pl.Float64()),
        pl.col("actual_pts").cast(pl.Int64()),
        pl.col("actual_minutes").cast(pl.Int64()),
    )
    checked = LedgerSchema.validate(align_ledger_columns(frame))
    assert isinstance(checked, pl.DataFrame)
    path.parent.mkdir(parents=True, exist_ok=True)
    checked.write_parquet(path)


def _stage(
    root: Path,
    *,
    gameweeks: tuple[int, ...] = (1, 2),
    fixture_gws: tuple[int, ...] | None = None,
) -> None:
    """Stage the ``_pool`` world: deadlines for ``gameweeks``, fixtures for
    ``fixture_gws`` (default: the same GWs)."""
    store = DataStore(root)
    players: list[dict[str, object]] = []
    status: list[dict[str, object]] = []
    for row in _pool().iter_rows(named=True):
        key = int(row["player_key"])
        players.append(
            {
                "season": "2024-25",
                "player_key": key,
                "element_id": key,
                "team_key": int(row["team_key"]),
                "position": row["position"],
                "web_name": f"p{key}",
                "available_at": _WHEN,
                "source": "fpl_api",
            }
        )
        status.append(
            {
                "season": "2024-25",
                "player_key": key,
                "status": "a",
                "news": "",
                "price": int(row["price"]),
                "ep_next": None,
                "chance_of_playing": None,
                "available_at": _WHEN,
                "source": "test",
            }
        )
    store.write("players", pl.DataFrame(players))
    store.write(
        "player_status",
        pl.DataFrame(status).with_columns(
            pl.col("ep_next").cast(pl.Float64()),
            pl.col("chance_of_playing").cast(pl.Float64()),
        ),
    )
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": ["2024-25"] * len(gameweeks),
                "gw": list(gameweeks),
                "deadline_time": [
                    datetime(2024, 8, 16, 18, tzinfo=UTC) + timedelta(days=7 * (gw - 1))
                    for gw in gameweeks
                ],
                "finished": [False] * len(gameweeks),
                "data_checked": [False] * len(gameweeks),
                "available_at": [_WHEN] * len(gameweeks),
                "source": ["test"] * len(gameweeks),
            }
        ),
    )
    # Optimised live plans need fixtures for ``schedule_chip_windows``.
    pairs = [(1, 2), (3, 4), (5, 6)]
    fixture_rows: list[dict[str, object]] = []
    fixture_id = 1
    for gw in gameweeks if fixture_gws is None else fixture_gws:
        kickoff = datetime(2024, 8, 16, 14, tzinfo=UTC) + timedelta(days=7 * (gw - 1))
        for home, away in pairs:
            fixture_rows.append(
                {
                    "season": "2024-25",
                    "fixture_id": fixture_id,
                    "gw": gw,
                    "team_h_key": home,
                    "team_a_key": away,
                    "kickoff_time": kickoff,
                    "team_h_score": None,
                    "team_a_score": None,
                    "finished": False,
                    "available_at": _WHEN,
                    "source": "test",
                }
            )
            fixture_id += 1
    store.write(
        "fixtures",
        pl.DataFrame(fixture_rows).with_columns(
            pl.col("team_h_score").cast(pl.Int64()),
            pl.col("team_a_score").cast(pl.Int64()),
        ),
    )
