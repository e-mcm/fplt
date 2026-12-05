"""Coverage for ``fplt.backtest.eval_spec`` (#463 extract)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
import yaml

from fplt.backtest.eval_gate import EvalGateSpec
from fplt.backtest.eval_spec import (
    ChangeSpec,
    ConfirmWindowSpec,
    EvalSpec,
    WindowSpec,
    default_evals_dir,
    is_n_sims_lever,
    is_scoreline_lever,
    load_eval_spec,
    measure_eval_coverage,
    parse_screen_metric,
    raw_de_vig_spec,
    slot_component_names,
)
from fplt.models.spec import ModelSpec


def test_change_spec_slot_rules_reject_invalid_levers() -> None:
    with pytest.raises(ValueError, match="change.slot"):
        ChangeSpec(lever="component_swap")
    with pytest.raises(ValueError, match="leave change.slot null"):
        ChangeSpec(lever="model_fork", slot="minutes", orientation="opt_in")
    with pytest.raises(ValueError, match="change.tables"):
        ChangeSpec(lever="data_table", orientation="opt_in")
    with pytest.raises(ValueError, match="change.features"):
        ChangeSpec(lever="feature_version", orientation="opt_in")
    with pytest.raises(ValueError, match="change.packages"):
        ChangeSpec(
            lever="dependency_upgrade",
            control_ref="a",
            treatment_ref="b",
        )
    with pytest.raises(ValueError, match="control_ref"):
        ChangeSpec(lever="dependency_upgrade", packages=["polars"])
    with pytest.raises(ValueError, match="orientation null"):
        ChangeSpec(
            lever="dependency_upgrade",
            packages=["polars"],
            control_ref="a",
            treatment_ref="b",
            orientation="opt_in",
        )
    with pytest.raises(ValueError, match="control_ref"):
        ChangeSpec(lever="no_behaviour_change")
    with pytest.raises(ValueError, match="orientation null"):
        ChangeSpec(
            lever="no_behaviour_change",
            control_ref="a",
            treatment_ref="b",
            orientation="opt_out",
        )
    with pytest.raises(ValueError, match="packages empty"):
        ChangeSpec(
            lever="no_behaviour_change",
            control_ref="a",
            treatment_ref="b",
            packages=["x"],
        )


def test_change_spec_valid_equivalence_levers() -> None:
    dep = ChangeSpec(
        lever="dependency_upgrade",
        packages=["polars"],
        control_ref="base",
        treatment_ref="head",
    )
    assert dep.packages == ["polars"]
    refactor = ChangeSpec(
        lever="no_behaviour_change",
        control_ref="base",
        treatment_ref="head",
    )
    assert refactor.packages == []


def test_parse_screen_metric_and_eval_screen_validator() -> None:
    assert parse_screen_metric("prediction/log_goal") == ("prediction", "log_goal")
    with pytest.raises(ValueError, match="screen_metric must be"):
        parse_screen_metric("no_slash")
    with pytest.raises(ValueError, match="stage must be"):
        parse_screen_metric("other/foo")
    spec = load_eval_spec("defcon_rate_ab")
    dumped = spec.model_dump(mode="json")
    assert "screen_metric" not in dumped or dumped.get("screen_metric") is None
    with_screen = spec.model_copy(update={"screen_metric": "prediction/rmse"})
    assert with_screen.screen_metric == "prediction/rmse"
    assert with_screen.model_dump(mode="json")["screen_metric"] == "prediction/rmse"


def test_measure_eval_coverage_none_and_min_without_metric(tmp_path: Path) -> None:
    spec = load_eval_spec("defcon_rate_ab")
    treatment = ModelSpec(name="t", kind="rolling_mean")
    bare = spec.model_copy(
        update={
            "gates": spec.gates.model_copy(
                update={
                    "coverage": spec.gates.coverage.model_copy(update={"metric": None}),
                    "min_coverage": None,
                }
            )
        }
    )
    assert measure_eval_coverage(bare, data_dir=tmp_path, treatment=treatment) is None
    bad = bare.model_copy(
        update={
            "gates": bare.gates.model_copy(update={"min_coverage": 0.9}),
        }
    )
    with pytest.raises(ValueError, match="min_coverage"):
        measure_eval_coverage(bad, data_dir=tmp_path, treatment=treatment)


def test_lever_helpers_and_slot_names() -> None:
    score = load_eval_spec("example_config_dc_v1_vs_v2")
    assert isinstance(is_scoreline_lever(score), bool)
    n_sims = score.model_copy(
        update={
            "name": "n_sims_demo",
            "change": score.change.model_copy(
                update={"diff": ["params.n_sims"], "notes": ""}
            ),
        }
    )
    assert is_n_sims_lever(n_sims)
    notes_only = n_sims.model_copy(
        update={
            "change": n_sims.change.model_copy(
                update={"diff": ["params.other"], "notes": "n_sims bump"}
            )
        }
    )
    assert is_n_sims_lever(notes_only)
    unchanged = notes_only.model_copy(
        update={
            "change": notes_only.change.model_copy(
                update={"diff": [], "notes": "n_sims unchanged"}
            )
        }
    )
    assert not is_n_sims_lever(unchanged)
    assert (
        slot_component_names(
            ModelSpec(name="c", kind="rolling_mean"),
            ModelSpec(name="t", kind="rolling_mean"),
            None,
        )
        is None
    )
    assert (
        slot_component_names(
            ModelSpec(name="c", kind="rolling_mean"),
            ModelSpec(name="t", kind="rolling_mean"),
            "minutes",
        )
        is None
    )
    assert raw_de_vig_spec(coverage_read=None).params["use_closing_proxy"] is False
    assert (
        raw_de_vig_spec(coverage_read="closing_proxy_labelled").params[
            "use_closing_proxy"
        ]
        is True
    )


def test_default_evals_dir_points_at_configs() -> None:
    assert default_evals_dir().name == "evals"
    assert (default_evals_dir() / "runtime_deps_equivalence.yaml").is_file()


def test_window_and_confirm_validators() -> None:
    with pytest.raises(ValueError, match="from_gw"):
        WindowSpec(seasons=["2024-25"], from_gw=10, to_gw=1)
    with pytest.raises(ValueError, match="seasons"):
        WindowSpec(seasons=[], from_gw=1, to_gw=2)
    with pytest.raises(ValueError, match="modes"):
        WindowSpec(seasons=["2024-25"], from_gw=1, to_gw=2, modes=[])
    with pytest.raises(ValueError, match="from_gw"):
        ConfirmWindowSpec(season="2024-25", from_gw=5, to_gw=1)


def test_eval_spec_gate_and_question_and_load_errors(tmp_path: Path) -> None:
    base = load_eval_spec("defcon_rate_ab").model_dump(mode="json")
    with pytest.raises(ValueError, match="non-blank"):
        EvalSpec.model_validate({**base, "question": "   "})
    gate = EvalGateSpec(metric="rmse", min_effect=0.0, alpha=0.05).model_dump(
        mode="json"
    )
    with pytest.raises(ValueError, match="equivalence"):
        EvalSpec.model_validate(
            {
                **base,
                "kind": "environment",
                "change": {
                    "lever": "dependency_upgrade",
                    "packages": ["polars"],
                    "control_ref": "a",
                    "treatment_ref": "b",
                },
                "gate": gate,
            }
        )
    with pytest.raises(ValueError, match="suites.prediction"):
        EvalSpec.model_validate(
            {
                **base,
                "suites": {**base["suites"], "prediction": False},
                "gate": gate,
            }
        )
    bad = tmp_path / "evals"
    bad.mkdir()
    (bad / "empty.yaml").write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_eval_spec("empty", directory=bad)
    (bad / "mismatched.yaml").write_text(
        yaml.safe_dump({**base, "name": "other"}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="does not match"):
        load_eval_spec("mismatched", directory=bad)


def test_measure_eval_coverage_unknown_and_history_metrics(tmp_path: Path) -> None:
    spec = load_eval_spec("defcon_rate_ab")
    treatment = ModelSpec(name="t", kind="rolling_mean")
    history = spec.model_copy(
        update={
            "gates": spec.gates.model_copy(
                update={
                    "coverage": spec.gates.coverage.model_copy(
                        update={"metric": "odds_history_join"}
                    )
                }
            )
        }
    )
    with pytest.raises(ValueError, match="not implemented"):
        measure_eval_coverage(history, data_dir=tmp_path, treatment=treatment)
    unknown = history.model_copy(
        update={
            "gates": history.gates.model_copy(
                update={
                    "coverage": history.gates.coverage.model_copy(
                        update={"metric": cast(Any, "not_a_real_metric")}
                    )
                }
            )
        }
    )
    with pytest.raises(ValueError, match="unknown coverage metric"):
        measure_eval_coverage(unknown, data_dir=tmp_path, treatment=treatment)
