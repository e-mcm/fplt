"""Stage-1 screen metric follows the changed slot; ties never revert (#612)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.component_experiment import (
    _event_eval_rows,
    _gw_arm_metrics,
    _score_measures,
    measure_to_arm_metrics,
)
from fplt.backtest.decision_engine import GateSpec
from fplt.backtest.eval_gate import GATE_METRICS, EvalGateSpec
from fplt.backtest.eval_spec import EvalSpec, parse_screen_metric
from fplt.backtest.exp_run import (
    GATE_SCREEN_METRICS,
    PLAYER_RMSE_SCREEN,
    SLOT_SCREEN_CANDIDATES,
    TOP_LEVEL,
    _pick_stage1_metric_frame,
    _screen_from_metrics,
    _screened_label,
    apply_screen_guardrails,
    changed_slots,
    decide_and_summarise,
    gate_screen_metric,
    run_experiment,
    screen_candidates_for,
    screen_candidates_with_gate,
    screen_guardrails_for,
    screen_metric_from_gates,
    screen_stop_reason,
    stage1_metric_key,
    stage1_scores_from_arm_metrics,
)
from fplt.backtest.metrics import event_score_rows, overall_summary
from fplt.loop.exp_report import build_report
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.schemas.component_eval import COMPONENT_EVAL_COLUMNS
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.l2 import SCHEMA_VERSION
from fplt.store.experiments import hash_eval_spec_payload
from fplt.types import GWKey
from tests.experiment_support import builder_league_copy
from tests.unit.eval_fixtures import load_fixture_eval


def _ledger(**overrides: object) -> pl.DataFrame:
    base: dict[str, object] = {
        "model_id": ["m"] * 4,
        "horizon": [1] * 4,
        "target_season": ["2024-25"] * 4,
        "target_gw": [1] * 4,
        "player_key": [1, 2, 3, 4],
        "fixture_id": [1, 1, 1, 1],
        "position": ["MID", "MID", "FWD", "DEF"],
        "xpts": [8.0, 2.0, 5.0, 1.0],
        "p_played": [0.9, 0.2, 0.8, 0.1],
        "p_60": [0.8, 0.1, 0.7, 0.05],
        "p_goal": [0.4, 0.05, 0.3, 0.02],
        "p_assist": [0.3, 0.05, 0.2, 0.01],
        "p_cs": [0.0, 0.0, 0.0, 0.4],
        "p_haul": [0.25, 0.01, 0.1, 0.0],
        "actual_pts": [12, 0, 4, 6],
        "actual_minutes": [90, 0, 75, 90],
        "actual_goals": [1, 0, 0, 0],
        "actual_assists": [1, 0, 1, 0],
        "actual_cs": [0, 0, 0, 1],
    }
    base.update(overrides)
    return pl.DataFrame(base)


# --- event scores -----------------------------------------------------------


def test_event_score_rows_match_overall_summary() -> None:
    ledger = _ledger()
    rows = {str(r["metric"]): r for r in event_score_rows(ledger)}
    summary = overall_summary(ledger).to_dicts()[0]
    for event in ("played", "60", "goal", "assist", "cs", "haul"):
        for kind in ("brier", "log"):
            key = f"{kind}_{event}"
            assert rows[key]["value"] == pytest.approx(summary[key])
            assert rows[key]["n"] == 4
    # Brier before log per event, in _EVENT_SPECS order.
    assert [r["metric"] for r in event_score_rows(ledger)][:2] == [
        "brier_played",
        "log_played",
    ]


def test_event_score_rows_skip_missing_or_null_probs_and_unscored_rows() -> None:
    no_goal = _ledger().drop("p_goal")
    metrics = {r["metric"] for r in event_score_rows(no_goal)}
    assert "log_goal" not in metrics
    assert "log_assist" in metrics
    null_haul = _ledger(p_haul=[None, None, None, None])
    assert "log_haul" not in {r["metric"] for r in event_score_rows(null_haul)}
    unscored = _ledger(actual_pts=[None, None, None, None])
    assert event_score_rows(unscored) == []


def _preds(gw: int = 1) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "target_season": ["2024-25"] * 3,
            "target_gw": [gw] * 3,
            "player_key": [1, 2, 3],
            "fixture_id": [1, 1, 1],
            "p_played": [0.9, 0.5, 0.8],
            "p_60": [0.8, 0.3, 0.7],
            "p_goal": [0.4, 0.1, 0.3],
            "p_assist": [0.3, 0.1, 0.2],
            "p_cs": [0.2, 0.2, 0.2],
            "p_haul": [0.2, 0.05, 0.1],
        },
        schema_overrides={"target_gw": pl.Int32},
    )


def _outcomes() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "season": ["2024-25"] * 3,
            "gw": [1, 1, 1],
            "fixture_id": [1, 1, 1],
            "player_key": [1, 2, 3],
            "team_key": [10, 10, 11],
            "pts": [12, 1, 2],
            "minutes": [90, 20, 0],
            "goals": [1, 0, 0],
            "assists": [1, 0, 0],
            "clean_sheets": [0, 0, 0],
        }
    )


def test_event_eval_rows_are_log_losses_scored_on_realised_outcomes() -> None:
    rows = _event_eval_rows(_preds(), _outcomes(), GWKey("2024-25", 1), "arm_a")
    assert rows.schema == pl.Schema(COMPONENT_EVAL_COLUMNS)
    assert set(rows["metric"]) == {
        "log_played",
        "log_60",
        "log_goal",
        "log_assist",
        "log_cs",
        "log_haul",
    }
    assert set(rows["component"]) == {"player_fixture"}
    assert set(rows["slice"]) == {"all"}
    assert set(rows["model_name"]) == {"arm_a"}
    ledger = _preds().join(
        _outcomes().select(
            pl.col("player_key"),
            pl.col("pts").alias("actual_pts"),
            pl.col("minutes").alias("actual_minutes"),
            pl.col("goals").alias("actual_goals"),
            pl.col("assists").alias("actual_assists"),
            pl.col("clean_sheets").alias("actual_cs"),
        ),
        on="player_key",
    )
    expected = {r["metric"]: r["value"] for r in event_score_rows(ledger)}
    for row in rows.iter_rows(named=True):
        assert row["value"] == pytest.approx(expected[row["metric"]])
        assert row["n"] == 3


def test_event_eval_rows_empty_without_matching_gw_or_outcomes() -> None:
    other_gw = _event_eval_rows(_preds(gw=2), _outcomes(), GWKey("2024-25", 1), "a")
    assert other_gw.is_empty()
    no_outcomes = _event_eval_rows(
        _preds(), _outcomes().clear(), GWKey("2024-25", 1), "a"
    )
    assert no_outcomes.is_empty()


def test_event_scores_reach_prediction_stage_arm_metrics() -> None:
    gw1 = _event_eval_rows(_preds(), _outcomes(), GWKey("2024-25", 1), "control")
    aggregate = measure_to_arm_metrics(
        _score_measures(
            component_summaries=[],
            forecast_scores=[],
            window_label="2024-25:1-1",
            event_summaries=[gw1, gw1.clear()],
        )
    )
    log_goal = aggregate.filter(pl.col("metric") == "log_goal")
    assert log_goal["stage"].to_list() == ["prediction"]
    assert log_goal["value"][0] == pytest.approx(
        gw1.filter(pl.col("metric") == "log_goal")["value"][0]
    )
    per_gw = _gw_arm_metrics("control", GWKey("2024-25", 1), [], [], [gw1])
    ArmMetricsByGwSchema.validate(per_gw)
    assert "log_goal" in set(per_gw["metric"])
    assert set(per_gw["stage"]) == {"prediction"}


# --- changed slots and default candidates -----------------------------------


def _spec(**params: object) -> ModelSpec:
    return ModelSpec(
        name="base",
        kind="dc_layered",
        params={"n_sims": 100},
        components={
            "score": ModelSpec(name="dc", kind="dixon_coles", params={"xi": 0.01}),
            "involvement": ModelSpec(
                name="inv", kind="involvement_xg", params={"penalty_bonus": 0.3}
            ),
        },
        **params,  # type: ignore[arg-type]
    )


def test_changed_slots_from_component_spec_diffs() -> None:
    control = _spec()
    inv = control.components["involvement"]
    treatment = control.model_copy(
        update={
            "name": "treat",
            "components": {
                **control.components,
                "involvement": inv.model_copy(
                    update={"name": "inv_v2", "params": {"penalty_bonus": 0.0}}
                ),
            },
        }
    )
    assert changed_slots(control, treatment) == {"involvement"}
    renamed = control.model_copy(
        update={
            "name": "renamed",
            "components": {
                **control.components,
                "involvement": inv.model_copy(update={"name": "inv_copy"}),
            },
        }
    )
    assert changed_slots(control, renamed) == frozenset()
    top = control.model_copy(update={"params": {"n_sims": 200}})
    assert changed_slots(control, top) == {TOP_LEVEL}
    dropped = control.model_copy(
        update={"components": {"score": control.components["score"]}}
    )
    assert changed_slots(control, dropped) == {"involvement"}


def test_penalty_specs_change_only_the_involvement_slot() -> None:
    """Regression (#612): the penalty dose pair is an involvement-only change."""
    models = load_model_specs()
    control = models["dc_layered_pen_fallback_v1"]
    for treatment in ("dc_layered_pen_dose_0_v1", "dc_layered_pen_dose_01_v1"):
        assert changed_slots(control, models[treatment]) == {"involvement"}


@pytest.mark.parametrize(
    ("slots", "first"),
    [
        ({"score"}, ("components", "rps")),
        ({"minutes"}, ("components", "brier_60")),
        ({"involvement"}, ("prediction", "log_goal")),
        ({"other"}, ("prediction", "log_haul")),
        ({TOP_LEVEL}, ("prediction", "mse_mean")),
        ({"unknown_slot"}, ("prediction", "mse_mean")),
        ({"score", "minutes"}, ("prediction", "mse_mean")),
        (set(), ("prediction", "mse_mean")),
    ],
)
def test_screen_candidates_follow_the_changed_slot(
    slots: set[str], first: tuple[str, str]
) -> None:
    candidates = screen_candidates_for(slots)
    assert candidates[0] == first
    # Every list ends on player RMSE, and none screens on mean_log_score.
    assert candidates[-1] == PLAYER_RMSE_SCREEN[0]
    assert ("prediction", "mean_log_score") not in candidates


def _arm_metrics(rows: dict[tuple[str, str], dict[str, float | None]]) -> pl.DataFrame:
    out = [
        {
            "arm": arm,
            "window": "w",
            "metric": metric,
            "value": value,
            "se": None,
            "n": 10,
            "stage": stage,
            "schema_version": SCHEMA_VERSION,
        }
        for (stage, metric), values in rows.items()
        for arm, value in values.items()
    ]
    return ArmMetricsSchema.validate(pl.DataFrame(out))


def _by_gw(
    rows: dict[tuple[str, str], dict[str, list[float]]],
) -> pl.DataFrame:
    out = [
        {
            "arm": arm,
            "season": "2024-25",
            "gw": gw,
            "metric": metric,
            "value": value,
            "n": 5,
            "stage": stage,
            "schema_version": SCHEMA_VERSION,
        }
        for (stage, metric), series in rows.items()
        for arm, values in series.items()
        for gw, value in enumerate(values, start=1)
    ]
    return ArmMetricsByGwSchema.validate(pl.DataFrame(out))


_PRED = {
    ("prediction", "mean_rps"): {"control": 2.0, "treatment": 2.0},
    ("prediction", "log_goal"): {"control": 0.30, "treatment": 0.28},
    ("prediction", "log_assist"): {"control": 0.25, "treatment": 0.25},
    ("prediction", "mse_mean"): {"control": 5.0, "treatment": 4.9},
}


def test_involvement_lever_never_screens_on_mean_rps() -> None:
    """Regression (#612): an involvement lever fell back to prediction/mean_rps."""
    metrics = _arm_metrics(_PRED)
    involvement = SLOT_SCREEN_CANDIDATES["involvement"]
    stage, metric, _ = _pick_stage1_metric_frame(metrics, None, involvement)
    assert (stage, metric) == ("prediction", "log_goal")
    assert _screened_label(metrics, None, involvement) == "prediction/log_goal"
    # The legacy default still picks mean_rps (proposal path without slots).
    assert _screened_label(metrics, None) == "prediction/mean_rps"
    no_goal = metrics.filter(pl.col("metric") != "log_goal")
    assert _screened_label(no_goal, None, involvement) == "prediction/log_assist"
    only_rmse = metrics.filter(pl.col("metric") == "mse_mean")
    assert _screened_label(only_rmse, None, involvement) == "prediction/mse_mean"
    with pytest.raises(ValueError, match="prediction/log_haul"):
        _pick_stage1_metric_frame(
            metrics.filter(pl.col("metric") == "mean_rps"),
            None,
            SLOT_SCREEN_CANDIDATES["other"],
        )


def test_screen_metric_from_gates_picks_first_stage1_gate() -> None:
    assert screen_metric_from_gates([]) is None
    assert (
        screen_metric_from_gates([GateSpec(stage="season", metric="season_points")])
        is None
    )
    assert screen_metric_from_gates(
        [
            GateSpec(stage="season", metric="season_points"),
            GateSpec(stage=" component:score ", metric="scoreline_logloss"),
            GateSpec(stage="prediction", metric="mean_rps"),
        ]
    ) == ("components", "scoreline_logloss")
    assert screen_metric_from_gates(
        [GateSpec(stage="prediction", metric="mean_log_score")]
    ) == ("prediction", "mean_log_score")


def test_stage1_metric_key_prefers_declared_then_candidates() -> None:
    metrics = _arm_metrics(
        {
            ("components", "rps"): {"control": 0.22, "treatment": 0.21},
            ("components", "scoreline_logloss"): {"control": 2.1, "treatment": 2.0},
        }
    )
    declared = ("components", "scoreline_logloss")
    assert stage1_metric_key(metrics, declared) == "components/scoreline_logloss"
    assert stage1_metric_key(pl.DataFrame(), declared) == "components/scoreline_logloss"
    assert stage1_metric_key(metrics) == "components/rps"
    assert stage1_metric_key(pl.DataFrame()) is None


def test_stage1_scores_use_the_slot_candidates() -> None:
    metrics = _arm_metrics(_PRED)
    by_gw = _by_gw(
        {
            ("prediction", "mean_rps"): {"control": [2.0] * 3, "treatment": [2.0] * 3},
            ("prediction", "log_goal"): {
                "control": [0.3, 0.31, 0.29],
                "treatment": [0.28, 0.29, 0.27],
            },
        }
    )
    (score,) = stage1_scores_from_arm_metrics(
        metrics,
        by_gw,
        min_gws=2,
        candidates=SLOT_SCREEN_CANDIDATES["involvement"],
    )
    assert score.effect == pytest.approx(0.02)


# --- screen stop reason -----------------------------------------------------


def test_tied_screen_metric_is_a_stop_reason_not_a_revert() -> None:
    """Regression (#612): identical stage-1 metrics read as 'no survivors'."""
    metrics = _arm_metrics(
        {("prediction", "log_goal"): {"control": 0.3, "treatment": 0.3, "b": 0.3}}
    )
    by_gw = _by_gw(
        {
            ("prediction", "log_goal"): {
                "control": [0.3, 0.3],
                "treatment": [0.3, 0.3],
                "b": [0.3, 0.3],
            }
        }
    )
    reason = screen_stop_reason(
        metrics,
        by_gw,
        component="involvement",
        changed={"involvement"},
        candidates=SLOT_SCREEN_CANDIDATES["involvement"],
    )
    assert reason is not None
    assert "prediction/log_goal is identical" in reason
    # No per-GW rows (legacy experiment): the aggregate tie alone is enough.
    legacy = screen_stop_reason(
        metrics,
        None,
        component="involvement",
        changed=None,
        screen_metric=("prediction", "log_goal"),
    )
    assert legacy is not None
    assert "identical" in legacy


@pytest.mark.parametrize(
    ("aggregate", "series"),
    [
        ({"control": 0.3, "treatment": 0.29}, None),  # aggregate differs
        ({"control": 0.3, "treatment": 0.3}, [0.31, 0.29]),  # per-GW differs
        ({"treatment": 0.3}, None),  # no control row
        ({"control": 0.3}, None),  # no treatment arm
    ],
)
def test_screen_stop_reason_none_when_the_screen_can_decide(
    aggregate: dict[str, float | None], series: list[float] | None
) -> None:
    metrics = _arm_metrics({("prediction", "log_goal"): aggregate})
    by_gw = (
        _by_gw(
            {("prediction", "log_goal"): {"control": [0.3, 0.3], "treatment": series}}
        )
        if series is not None
        else None
    )
    assert (
        screen_stop_reason(
            metrics,
            by_gw,
            component="involvement",
            changed={"involvement"},
            screen_metric=("prediction", "log_goal"),
        )
        is None
    )


def test_components_metric_of_an_unchanged_slot_is_a_stop_reason() -> None:
    metrics = _arm_metrics(
        {("components", "brier_60"): {"control": 0.2, "treatment": 0.19}}
    )
    reason = screen_stop_reason(
        metrics,
        None,
        component="minutes",
        changed={"involvement"},
        screen_metric=("components", "brier_60"),
    )
    assert reason is not None
    assert "scores the minutes slot" in reason
    assert "changed: involvement" in reason
    # The changed slot itself, or an unknown change set, is not flagged.
    for changed in ({"minutes"}, None):
        assert (
            screen_stop_reason(
                metrics,
                None,
                component="minutes",
                changed=changed,
                screen_metric=("components", "brier_60"),
            )
            is None
        )


def test_screen_stop_reason_empty_metrics() -> None:
    assert (
        screen_stop_reason(
            pl.DataFrame(), None, component="minutes", changed={"minutes"}
        )
        is None
    )


# --- EvalSpec.screen_metric -------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("prediction/log_goal", ("prediction", "log_goal")),
        (" components/brier_60 ", ("components", "brier_60")),
    ],
)
def test_parse_screen_metric(raw: str, expected: tuple[str, str]) -> None:
    assert parse_screen_metric(raw) == expected


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("log_goal", "<stage>/<metric>"),
        ("prediction/", "<stage>/<metric>"),
        ("prediction/a/b", "<stage>/<metric>"),
        ("decisions/season_points", "stage must be one of"),
    ],
)
def test_parse_screen_metric_rejects_bad_shapes(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_screen_metric(raw)


def test_penalty_specs_declare_goal_log_loss_screen() -> None:
    for name in ("penalty_bonus_0_ab", "penalty_bonus_01_ab"):
        spec = load_fixture_eval(name)
        assert spec.screen_metric == "prediction/log_goal"
        assert spec.model_dump(mode="json")["screen_metric"] == "prediction/log_goal"


def test_unset_screen_metric_keeps_the_eval_spec_hash() -> None:
    spec = load_fixture_eval("penalty_bonus_0_ab")
    unset = spec.model_copy(update={"screen_metric": None})
    dumped = unset.model_dump(mode="json")
    assert "screen_metric" not in dumped
    assert hash_eval_spec_payload(dumped) != hash_eval_spec_payload(
        spec.model_dump(mode="json")
    )
    assert EvalSpec.model_validate(dumped) == unset
    with pytest.raises(ValueError, match="screen_metric"):
        EvalSpec.model_validate({**dumped, "screen_metric": "bad"})
    normalised = EvalSpec.model_validate(
        {**dumped, "screen_metric": " prediction/log_goal"}
    )
    assert normalised.screen_metric == "prediction/log_goal"


# --- fplt exp run end to end ------------------------------------------------


def _write_pen_eval(folder: Path, name: str, screen_metric: str | None) -> None:
    payload: dict[str, object] = {
        "name": name,
        "kind": "config",
        "question": "Does penalty_bonus 0.0 beat 0.3?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "slot": "involvement",
            "diff": ["components.involvement.params.penalty_bonus: 0.3 -> 0.0"],
        },
        "control": "dc_layered_pen_fallback_v1",
        "treatment": "dc_layered_pen_dose_0_v1",
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 1,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
    }
    if screen_metric is not None:
        payload["screen_metric"] = screen_metric
    (folder / f"{name}.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")


@pytest.mark.slow
@pytest.mark.parametrize(
    ("declared", "expected"),
    [(None, "prediction/log_goal"), ("prediction/log_assist", "prediction/log_assist")],
)
def test_exp_run_involvement_lever_screens_on_goal_log_loss(
    tmp_path: Path, declared: str | None, expected: str
) -> None:
    """Regression (#612): the penalty evals screened on prediction/mean_rps.

    The verdict and the phone summary must name the metric the run screened on.
    """
    data_dir = builder_league_copy(tmp_path / "data")
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_pen_eval(evals, "pen_screen", declared)
    result = run_experiment(
        data_dir,
        "pen_screen",
        evals_dir=evals,
        code_sha="deadbeef",
        lockfile_hash="a" * 64,
        build_id="build_pen_screen",
        n_sims_override=40,
        stage1_n_sims=40,
        host="test",
        submitted_by="test",
    )
    assert result.screen_metric == expected
    stage, metric = expected.split("/")
    rows = result.arm_metrics.filter(
        (pl.col("stage") == stage) & (pl.col("metric") == metric)
    )
    assert set(rows["arm"]) == {"control", "treatment"}
    outcome = decide_and_summarise(data_dir, result)
    assert outcome is not None
    assert outcome.verdict.screen_metric == expected
    assert build_report(data_dir, result.experiment_id).primary == expected


# --- stage-1 screen guardrails (B2b) ----------------------------------------

_MINUTES = SLOT_SCREEN_CANDIDATES["minutes"]
_N_GW = 20


def _wobble(n: int, scale: float, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    return [float(x) for x in rng.normal(0.0, scale, size=n)]


def _minutes_stage1(
    log60_shift: float, log60_noise: float = 0.002
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Treatment wins brier_60 by ~0.003; log_60 moves by ``log60_shift``."""
    brier_c = [0.20 + w for w in _wobble(_N_GW, 0.01, 1)]
    brier_t = [
        b - 0.003 + w for b, w in zip(brier_c, _wobble(_N_GW, 0.0005, 2), strict=True)
    ]
    log_c = [0.34 + w for w in _wobble(_N_GW, 0.02, 3)]
    log_t = [
        v + log60_shift + w
        for v, w in zip(log_c, _wobble(_N_GW, log60_noise, 4), strict=True)
    ]
    metrics = _arm_metrics(
        {
            ("components", "brier_60"): {"control": 0.200, "treatment": 0.197},
            ("components", "log_60"): {"control": 0.34, "treatment": 0.34},
        }
    )
    by_gw = _by_gw(
        {
            ("components", "brier_60"): {"control": brier_c, "treatment": brier_t},
            ("components", "log_60"): {"control": log_c, "treatment": log_t},
        }
    )
    return metrics, by_gw


def test_screen_guardrails_follow_the_minutes_default() -> None:
    assert screen_guardrails_for(_MINUTES) == (("components", "log_60"),)
    assert screen_guardrails_for(list(_MINUTES)) == (("components", "log_60"),)
    assert screen_guardrails_for(SLOT_SCREEN_CANDIDATES["score"]) == ()
    assert screen_guardrails_for(PLAYER_RMSE_SCREEN) == ()
    assert screen_guardrails_for(None) == ()


def test_minutes_screen_stops_brier_win_that_worsens_log_60() -> None:
    """Regression (minutes_isotonic_ab): brier_60 passed, log_60 got worse."""
    metrics, by_gw = _minutes_stage1(log60_shift=0.04)
    screen = _screen_from_metrics(metrics, by_gw, None, _MINUTES)
    row = screen.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert row["stop_reason"] == "stage1_guardrail"
    assert row["stop_stage"] == "stage1"
    assert row["stage2_selected"] is False
    assert row["stage1_pass"] is False
    assert row["stage1_effect"] == pytest.approx(0.003, abs=5e-4)
    # A declared screen metric carries no guardrail: brier alone passes.
    declared = _screen_from_metrics(metrics, by_gw, ("components", "brier_60"))
    kept = declared.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert kept["stop_reason"] == "stage2_complete"
    assert kept["stage2_selected"] is True


def test_minutes_screen_lets_unresolved_or_flat_log_60_through() -> None:
    for shift, noise in ((0.0, 0.0001), (0.0, 0.05)):
        metrics, by_gw = _minutes_stage1(log60_shift=shift, log60_noise=noise)
        screen = _screen_from_metrics(metrics, by_gw, None, _MINUTES)
        row = screen.filter(pl.col("arm") == "treatment").row(0, named=True)
        assert row["stop_reason"] == "stage2_complete", (shift, noise)


def test_apply_screen_guardrails_passthrough_cases() -> None:
    metrics, by_gw = _minutes_stage1(log60_shift=0.04)
    screen = _screen_from_metrics(metrics, by_gw, ("components", "brier_60"))
    guards = screen_guardrails_for(_MINUTES)
    # no guardrails, or no per-GW rows: unchanged
    assert apply_screen_guardrails(screen, by_gw, (), max_worsening=0.001).equals(
        screen
    )
    assert apply_screen_guardrails(screen, None, guards, max_worsening=0.001).equals(
        screen
    )
    # a generous tolerance keeps the arm
    loose = apply_screen_guardrails(screen, by_gw, guards, max_worsening=0.5)
    assert loose.equals(screen)
    stopped = apply_screen_guardrails(screen, by_gw, guards, max_worsening=0.001)
    assert stopped.filter(pl.col("stage2_selected")).is_empty()
    # no survivors: nothing to test
    assert apply_screen_guardrails(stopped, by_gw, guards, max_worsening=0.001).equals(
        stopped
    )


# --- gate implies the stage-1 screen ----------------------------------------

_OTHER = SLOT_SCREEN_CANDIDATES["other"]


def test_gate_screen_metric_maps_gate_losses_to_stage1_losses() -> None:
    assert gate_screen_metric(None) is None
    assert gate_screen_metric(EvalGateSpec()) == ("prediction", "mse_mean")
    assert gate_screen_metric(EvalGateSpec(metric="brier_60")) == (
        "prediction",
        "brier_ge60",
    )
    assert gate_screen_metric(EvalGateSpec(metric="log_cs")) == ("prediction", "log_cs")
    assert gate_screen_metric(EvalGateSpec(metric="mae")) == ("prediction", "mae")
    # no stage-1 loss: keep the slot default
    for metric in ("spearman", "top10_precision"):
        assert gate_screen_metric(EvalGateSpec(metric=metric)) is None


def test_every_lower_is_better_gate_has_a_screen() -> None:
    losses = {m for m, d in GATE_METRICS.items() if d == "lower"}
    assert set(GATE_SCREEN_METRICS) == losses


def test_screen_candidates_with_gate_leads_with_the_gate_screen() -> None:
    assert screen_candidates_with_gate(_OTHER, None) == _OTHER
    assert (
        screen_candidates_with_gate(_OTHER, EvalGateSpec(metric="spearman")) == _OTHER
    )
    assert screen_candidates_with_gate(_OTHER, EvalGateSpec()) == (
        ("prediction", "mse_mean"),
        ("prediction", "log_haul"),
    )
    led = screen_candidates_with_gate(_MINUTES, EvalGateSpec())
    assert led[0] == ("prediction", "mse_mean")
    assert sorted(led) == sorted(_MINUTES)
    # the minutes log_60 guardrail survives a gate-led screen
    assert screen_guardrails_for(led) == (("components", "log_60"),)


def test_rmse_gate_screens_on_mse_not_the_other_slot_log_haul() -> None:
    """Regression (defcon_rate_ab): gate rmse, screen fell back to log_haul.

    Treatment worse on log_haul but better on player squared error: the slot
    default reverts it at stage 1; the gate-led screen tests what the gate asks.
    """
    mse_c = [4.4 + w for w in _wobble(_N_GW, 0.2, 5)]
    mse_t = [v - 0.02 + w for v, w in zip(mse_c, _wobble(_N_GW, 0.002, 6), strict=True)]
    haul_c = [0.10 + w for w in _wobble(_N_GW, 0.01, 7)]
    haul_t = [
        v + 0.005 + w for v, w in zip(haul_c, _wobble(_N_GW, 0.0005, 8), strict=True)
    ]
    metrics = _arm_metrics(
        {
            ("prediction", "log_haul"): {"control": 0.100, "treatment": 0.105},
            ("prediction", "mse_mean"): {"control": 4.40, "treatment": 4.38},
        }
    )
    by_gw = _by_gw(
        {
            ("prediction", "log_haul"): {"control": haul_c, "treatment": haul_t},
            ("prediction", "mse_mean"): {"control": mse_c, "treatment": mse_t},
        }
    )
    default = _screen_from_metrics(metrics, by_gw, None, _OTHER)
    assert default.filter(pl.col("stage2_selected")).is_empty()
    gated = _screen_from_metrics(
        metrics, by_gw, None, screen_candidates_with_gate(_OTHER, EvalGateSpec())
    )
    row = gated.filter(pl.col("arm") == "treatment").row(0, named=True)
    assert row["stage2_selected"] is True
    assert row["stage1_effect"] == pytest.approx(0.02, abs=2e-3)
