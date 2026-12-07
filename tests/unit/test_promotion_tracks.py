"""Promotion tracks on EvalSpecs (G1; eval-protocol §2.8): schema and config."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from fplt.backtest.eval_gate import EvalGateSpec, GateGuardrail, non_inferiority_margins
from fplt.backtest.eval_spec import EvalSpec, default_evals_dir, load_eval_spec
from fplt.backtest.eval_structure import structural_eval_failures
from fplt.loop.config import (
    DEFAULT_NON_INFERIORITY_MARGIN,
    LoopConfig,
    load_loop_config,
)
from fplt.store.experiments import hash_eval_spec_payload
from tests.unit.eval_fixtures import FIXTURE_EVALS_DIR, load_fixture_eval

DECIDED_MARGINS = {
    "brier_60": 0.001,
    "log_60": 0.001,
    "log_played": 0.001,
    "log_goal": 0.001,
    "log_haul": 0.002,
    "rmse": 0.005,
}


def _eval_spec_paths() -> list[Path]:
    paths: list[Path] = []
    for folder in (default_evals_dir(), FIXTURE_EVALS_DIR):
        for path in sorted(folder.glob("*.yaml")):
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "kind" in raw:  # skip bakeoff specs
                paths.append(path)
    return paths


def _payload(**overrides: Any) -> dict[str, Any]:
    data = load_fixture_eval("penalty_bonus_0_ab").model_dump(mode="json")
    data.update(overrides)
    return data


def _correctness(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "track": "correctness",
        "fixes": "#612",
        "gate": {
            "metric": "log_goal",
            "guardrails": [{"metric": "rmse", "max_worsening": 0.005}],
        },
    }
    return _payload(**{**base, **overrides})


# --- hash stability ----------------------------------------------------------


def test_every_spec_on_disk_is_checked() -> None:
    names = {path.stem for path in _eval_spec_paths()}
    assert len(names) >= 20
    assert {"lgbm_minutes_ab", "penalty_bonus_0_ab"} <= names


@pytest.mark.parametrize("path", _eval_spec_paths(), ids=lambda p: p.stem)
def test_existing_specs_default_to_improvement_and_keep_their_hash(
    path: Path,
) -> None:
    spec = load_eval_spec(path.stem, directory=path.parent)
    assert spec.track == "improvement"
    assert spec.fixes is None
    dumped = spec.model_dump(mode="json")
    assert "track" not in dumped
    assert "fixes" not in dumped
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    explicit = EvalSpec.model_validate({**raw, "track": "improvement"})
    assert explicit == spec
    assert hash_eval_spec_payload(
        explicit.model_dump(mode="json")
    ) == hash_eval_spec_payload(dumped)


def test_correctness_round_trips_and_moves_the_hash() -> None:
    spec = EvalSpec.model_validate(_correctness())
    dumped = spec.model_dump(mode="json")
    assert (dumped["track"], dumped["fixes"]) == ("correctness", "#612")
    assert EvalSpec.model_validate(dumped) == spec
    improvement = {k: v for k, v in dumped.items() if k not in ("track", "fixes")}
    assert hash_eval_spec_payload(dumped) != hash_eval_spec_payload(improvement)


# --- validation ----------------------------------------------------------------


@pytest.mark.parametrize(
    "fixes",
    [
        "#612",
        "https://github.com/e-mcm/fplt/issues/612",
        "https://github.com/e-mcm/fplt/pull/771",
    ],
)
def test_fixes_accepts_issue_or_pr_refs(fixes: str) -> None:
    assert EvalSpec.model_validate(_correctness(fixes=fixes)).fixes == fixes


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"fixes": None}, "needs fixes"),
        ({"fixes": "612"}, "must be '#<number>'"),
        ({"fixes": "bug in minutes"}, "must be '#<number>'"),
        ({"fixes": "https://example.com/pull/1"}, "must be '#<number>'"),
        ({"gate": None}, "needs a gate: block"),
        ({"gate": {"metric": "log_goal", "min_effect": 0.001}}, "remove gate.min_eff"),
        ({"track": "bugfix"}, "track"),
    ],
)
def test_correctness_track_rejects_bad_specs(
    overrides: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        EvalSpec.model_validate(_correctness(**overrides))


def test_fixes_is_only_for_the_correctness_track() -> None:
    with pytest.raises(ValidationError, match="only for track: correctness"):
        EvalSpec.model_validate(_payload(fixes="#612"))


def test_correctness_track_is_not_for_equivalence_kinds() -> None:
    refactor = load_eval_spec("example_refactor_no_behaviour").model_dump(mode="json")
    payload = {
        **refactor,
        "track": "correctness",
        "fixes": "#1",
        "gate": {"metric": "rmse"},
    }
    with pytest.raises(ValidationError, match="decides by equivalence"):
        EvalSpec.model_validate(payload)


# --- loop.yaml margins --------------------------------------------------------


def test_loop_yaml_carries_the_decided_margins() -> None:
    assert load_loop_config().non_inferiority_margin == DECIDED_MARGINS
    assert DECIDED_MARGINS == DEFAULT_NON_INFERIORITY_MARGIN
    assert LoopConfig().non_inferiority_margin == DECIDED_MARGINS


@pytest.mark.parametrize(
    ("margins", "match"),
    [
        ({"scoreline_logloss": 0.001}, "not gate metrics"),
        ({"rmse": 0.0}, "must be > 0"),
        ({"log_goal": -0.001}, "must be > 0"),
    ],
)
def test_loop_config_rejects_bad_margins(margins: dict[str, float], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        LoopConfig(non_inferiority_margin=margins)


def test_non_inferiority_margins_orders_primary_then_guardrails() -> None:
    gate = EvalGateSpec(
        metric="log_haul",
        guardrails=[
            GateGuardrail(metric="rmse", max_worsening=0.01),
            GateGuardrail(metric="brier_60", max_worsening=0.01),
        ],
    )
    out = non_inferiority_margins(gate, DECIDED_MARGINS)
    assert list(out.items()) == [
        ("log_haul", 0.002),
        ("rmse", 0.005),
        ("brier_60", 0.001),
    ]


def test_non_inferiority_margins_names_missing_metrics() -> None:
    gate = EvalGateSpec(
        metric="log_goal",
        guardrails=[
            GateGuardrail(metric="brier_goal", max_worsening=0.01),
            GateGuardrail(metric="spearman", max_worsening=0.01),
        ],
    )
    with pytest.raises(ValueError, match=r"\['brier_goal', 'spearman'\]"):
        non_inferiority_margins(gate, DECIDED_MARGINS)


def test_structural_preflight_flags_a_correctness_metric_without_margin() -> None:
    unmargined = {
        "metric": "log_goal",
        "guardrails": [{"metric": "brier_goal", "max_worsening": 0.001}],
    }
    spec = EvalSpec.model_validate(_correctness(gate=unmargined))
    failures = structural_eval_failures(spec, check_holdout=False)
    assert any("brier_goal" in f and "non_inferiority_margin" in f for f in failures)
    ok = EvalSpec.model_validate(_correctness())
    assert not any(
        f.startswith("gate:") for f in structural_eval_failures(ok, check_holdout=False)
    )
    # The improvement track never needs a margin.
    improvement = EvalSpec.model_validate(_payload(gate=unmargined))
    assert not any(
        "non_inferiority_margin" in f
        for f in structural_eval_failures(improvement, check_holdout=False)
    )
