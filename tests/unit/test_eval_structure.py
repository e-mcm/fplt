"""Structural EvalSpec checks: preflight, dry-run and ``fplt exp run`` fail fast."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.eval_structure import holdout_warnings, structural_eval_failures
from fplt.backtest.exp_decide import holdout_overlap_reason, holdout_season_for
from fplt.backtest.exp_run import window_label
from fplt.backtest.promote_eval import (
    EvalSpec,
    default_evals_dir,
    execute_promote_eval,
    format_structural_failures,
    load_eval_spec,
    plan_promote_eval,
    preflight_promote_eval,
)
from fplt.cli import main
from fplt.loop.config import load_loop_config
from fplt.schemas.manifests import ExperimentWindow
from fplt.store.experiment_submit import eval_spec_windows
from fplt.store.experiments import list_experiment_ids

# Committed EvalSpecs that fail today. Reported in the PR rather than edited,
# because fixing them changes the question they pre-registered. Remove an
# entry once its spec is fixed (the test fails if a listed spec passes).
KNOWN_STRUCTURAL_FAILURES: dict[str, str] = {
    "dc_layered_v4_native_ab": "overlaps",
    "forecast_combine_equal_ab": "overlaps",
    "pens_order_involvement_ab": "overlaps",
    "set_piece_involvement_ab": "overlaps",
    "minutes_appearance_order_ab": "paired GWs",
    "penalty_miss_fallback_ab": "paired GWs",
}


def _payload(**window: Any) -> dict[str, Any]:
    return {
        "name": "struct_demo",
        "kind": "config",
        "question": "Does a stronger logistic blend help minutes?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "slot": "minutes",
            "allow_multi_lever": True,
            "diff": ["components.minutes.params.logistic_blend"],
        },
        "control": "dc_layered_v4",
        "treatment": "dc_layered_v2",
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 20,
            "modes": ["walk_forward"],
            **window,
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
    }


def _spec(**window: Any) -> EvalSpec:
    return EvalSpec.model_validate(_payload(**window))


def _eval_spec_stems() -> list[str]:
    stems = []
    for path in sorted(default_evals_dir().glob("*.yaml")):
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        if "kind" in raw:  # bakeoff specs (models: [...]) are not EvalSpecs
            stems.append(path.stem)
    return stems


def test_passing_spec_has_no_failures() -> None:
    spec = _spec()
    assert structural_eval_failures(spec) == []
    assert structural_eval_failures(spec, plan_promote_eval(spec)) == []


def test_holdout_overlap_fails_with_the_stage2_reason() -> None:
    (failure,) = structural_eval_failures(_spec(seasons=["2025-26"], to_gw=19))
    assert "holdout 2025-26 overlaps the screening window" in failure
    assert "Move development off 2025-26" in failure
    # Stage 1 scores only the first season, but the manifest freezes both, so
    # stage 2 still sees the overlap.
    (multi,) = structural_eval_failures(_spec(seasons=["2024-25", "2025-26"]))
    assert "overlaps" in multi


def test_holdout_override_moves_the_check() -> None:
    spec = _spec(seasons=["2025-26"], to_gw=19)
    assert structural_eval_failures(spec, holdout_season="2026-27") == []
    (failure,) = structural_eval_failures(_spec(), holdout_season="2024-25")
    assert "holdout 2024-25" in failure


def test_too_few_paired_gws_uses_loop_minimum() -> None:
    need = load_loop_config().stage1_min_gws
    (failure,) = structural_eval_failures(_spec(from_gw=11, to_gw=10 + need - 1))
    assert f"has {need - 1} GW(s)" in failure
    assert f">= {need} paired GWs" in failure
    assert structural_eval_failures(_spec(from_gw=11, to_gw=10 + need)) == []


def test_min_paired_gws_override() -> None:
    spec = _spec(seasons=["2026-27"], from_gw=11, to_gw=12)
    assert structural_eval_failures(spec, min_paired_gws=2) == []
    (failure,) = structural_eval_failures(spec, min_paired_gws=3)
    assert "2026-27:11-12 has 2 GW(s)" in failure


def test_holdout_and_short_window_both_reported() -> None:
    failures = structural_eval_failures(_spec(seasons=["2025-26"], to_gw=2))
    assert len(failures) == 2
    assert "overlaps" in failures[0]
    assert "paired GWs" in failures[1]


def test_equivalence_kinds_skip_experiment_rules() -> None:
    payload = _payload(seasons=["2025-26"], to_gw=3)
    payload["kind"] = "environment"
    payload["change"] = {
        "lever": "dependency_upgrade",
        "packages": ["numpy"],
        "control_ref": "main",
        "treatment_ref": "upgrade/numpy",
        "diff": ["uv.lock: numpy"],
    }
    payload["treatment"] = payload["control"]
    payload["suites"] = {"prediction": True}
    spec = EvalSpec.model_validate(payload)
    assert structural_eval_failures(spec) == []


def test_plan_window_bounds_are_checked() -> None:
    spec = _spec()
    plan = plan_promote_eval(spec)
    high = plan.model_copy(update={"to_gw": 50})
    (failure,) = structural_eval_failures(spec, high)
    assert failure == "plan: gameweeks must be in 1..38, got 1-50"
    zero = plan.model_copy(update={"from_gw": 0})
    assert structural_eval_failures(spec, zero) == [
        "plan: gameweeks must be in 1..38, got 0-20"
    ]
    reversed_ = plan.model_copy(update={"from_gw": 21})
    assert structural_eval_failures(spec, reversed_) == [
        "plan: from_gw (21) must be <= to_gw (20)"
    ]
    empty = plan.model_copy(update={"seasons": []})
    assert structural_eval_failures(spec, empty) == ["plan: seasons must be non-empty"]
    bad_season = plan.model_copy(update={"seasons": ["2024-25", "2024-26"]})
    (failure,) = structural_eval_failures(spec, bad_season)
    assert "plan: season '2024-26' must span consecutive years" == failure


def test_spec_window_bounds_stop_further_checks() -> None:
    spec = _spec()
    broken = spec.window.model_copy(update={"seasons": ["2025-26"], "from_gw": 30})
    bad = spec.model_copy(update={"window": broken})
    # The holdout and paired-GW checks are skipped: the window is unparseable.
    assert structural_eval_failures(bad) == [
        "window: from_gw (30) must be <= to_gw (20)"
    ]


@pytest.mark.parametrize("stem", _eval_spec_stems())
def test_committed_eval_specs_pass_structural_checks(stem: str) -> None:
    failures = structural_eval_failures(load_eval_spec(stem))
    if stem in KNOWN_STRUCTURAL_FAILURES:
        assert failures, f"{stem} now passes: drop it from KNOWN_STRUCTURAL_FAILURES"
        assert KNOWN_STRUCTURAL_FAILURES[stem] in " ".join(failures)
    else:
        assert failures == []


def test_known_failures_are_committed_specs() -> None:
    assert set(KNOWN_STRUCTURAL_FAILURES) <= set(_eval_spec_stems())


def test_penalty_bonus_specs_develop_off_the_holdout() -> None:
    for stem in ("penalty_bonus_0_ab", "penalty_bonus_01_ab"):
        window = load_eval_spec(stem).window
        assert (window.seasons, window.from_gw, window.to_gw) == (["2024-25"], 1, 38)
        assert "2025-26 holdout" in window.note
        assert "2026-27 GW11+" in window.note


def test_match_conditioned_other_develops_off_the_holdout() -> None:
    spec = load_eval_spec("match_conditioned_other_ab")
    window = spec.window
    assert (window.seasons, window.from_gw, window.to_gw) == (["2024-25"], 1, 38)
    assert "2025-26 holdout" in window.note
    # A3a: haul / captaincy metrics get paired intervals; RMSE stays named.
    assert set(spec.gates.keep_if.prediction_any) == {
        "brier_haul",
        "log_haul",
        "captain_regret",
        "rmse",
    }


def test_format_structural_failures() -> None:
    assert format_structural_failures([]) == ""
    text = format_structural_failures(["a", "b"])
    assert "structural preflight FAILED" in text
    assert text.endswith("    - a\n    - b")


def test_dry_run_reports_failures_with_nonzero_exit(tmp_path: Path) -> None:
    spec = _spec(seasons=["2024-25"], from_gw=11, to_gw=12)
    result = execute_promote_eval(
        spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
    )
    assert result.exit_code == 2
    assert not result.preflight.ok
    assert "paired GWs" in result.preflight.failures[0]
    assert "structural preflight FAILED" in result.recommendation
    assert (tmp_path / "out" / "plan.json").is_file()


def test_dry_run_holdout_overlap_only_warns(tmp_path: Path) -> None:
    """promote-eval never plays the holdout (eval-protocol §1.1 row stays)."""
    spec = _spec(seasons=["2025-26"], to_gw=19)
    result = execute_promote_eval(
        spec, data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
    )
    assert result.exit_code == 0
    assert result.preflight.ok
    assert result.preflight.failures == []
    assert "would stop inconclusive" in result.preflight.warnings[0]
    assert "structural preflight warnings" in result.recommendation
    assert "FAILED" not in result.recommendation


def test_holdout_warnings() -> None:
    assert holdout_warnings(_spec()) == []
    (warning,) = holdout_warnings(_spec(seasons=["2025-26"], to_gw=19))
    assert "holdout 2025-26 overlaps the screening window" in warning
    assert (
        structural_eval_failures(
            _spec(seasons=["2025-26"], to_gw=19), check_holdout=False
        )
        == []
    )


def test_dry_run_passing_spec_exits_zero(tmp_path: Path) -> None:
    result = execute_promote_eval(
        _spec(), data_dir=tmp_path, dry_run=True, output_dir=tmp_path / "out"
    )
    assert result.exit_code == 0
    assert result.preflight.ok
    assert result.preflight.failures == []
    assert "structural" not in result.recommendation


def test_preflight_includes_structural_failures(tmp_path: Path) -> None:
    spec = _spec(seasons=["2025-26"], from_gw=11, to_gw=12)
    plan = plan_promote_eval(spec, dry_run=False)
    with patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False):
        result = preflight_promote_eval(spec, plan, data_dir=tmp_path)
    assert not result.ok
    assert any("paired GWs" in f for f in result.failures)
    assert not any("overlaps" in f for f in result.failures)
    assert any("overlaps the screening window" in w for w in result.warnings)


@pytest.mark.skip(reason="promote-eval CLI removed (#463)")
def test_cli_dry_run_exits_two_on_structural_failure(
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = _spec(seasons=["2026-27"], from_gw=11, to_gw=12)
    with patch("fplt.cli.load_eval_spec", return_value=spec):
        with pytest.raises(SystemExit) as exc:
            main(["promote-eval", "--eval", "struct_demo", "--dry-run"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert "promote-eval struct_demo" in captured.out
    assert "structural preflight FAILED" in captured.out
    assert "structural preflight failed: window: stage-1 window" in captured.err


@pytest.mark.skip(reason="promote-eval CLI removed (#463)")
def test_cli_dry_run_json_still_fails(capsys: pytest.CaptureFixture[str]) -> None:
    spec = _spec(seasons=["2024-25"], from_gw=11, to_gw=12)
    with patch("fplt.cli.load_eval_spec", return_value=spec):
        with pytest.raises(SystemExit) as exc:
            main(["promote-eval", "--eval", "struct_demo", "--dry-run", "--json"])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert '"eval_name": "struct_demo"' in captured.out
    assert "paired GWs" in captured.err


@pytest.mark.skip(reason="promote-eval CLI removed (#463)")
def test_cli_dry_run_holdout_overlap_warns_and_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    spec = _spec(seasons=["2025-26"], to_gw=19)
    with patch("fplt.cli.load_eval_spec", return_value=spec):
        main(["promote-eval", "--eval", "struct_demo", "--dry-run"])
    captured = capsys.readouterr()
    assert "structural preflight warnings" in captured.out
    assert "warning: window: holdout 2025-26 overlaps" in captured.err


@pytest.mark.skip(reason="promote-eval CLI removed (#463)")
def test_cli_dry_run_passing_spec_exits_zero(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with patch("fplt.cli.load_eval_spec", return_value=_spec()):
        main(["promote-eval", "--eval", "struct_demo", "--dry-run"])
    assert "structural" not in capsys.readouterr().out


def test_exp_run_fails_before_submit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    evals = tmp_path / "evals"
    evals.mkdir()
    payload = _payload(seasons=["2025-26"], to_gw=19)
    (evals / "struct_demo.yaml").write_text(yaml.safe_dump(payload), encoding="utf-8")
    data_dir = tmp_path / "data"
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    with pytest.raises(SystemExit) as exc:
        main(["exp", "run", "struct_demo", "--evals-dir", str(evals)])
    assert exc.value.code == 1
    err = capsys.readouterr().err
    assert "'struct_demo' fails structural preflight (no fit run)" in err
    assert "overlaps" in err
    assert list_experiment_ids(data_dir) == []  # nothing submitted


def test_eval_spec_windows_matches_submit_shape() -> None:
    (window,) = eval_spec_windows(_spec(seasons=["2023-24", "2024-25"], to_gw=19))
    assert window == ExperimentWindow(
        role="primary", seasons=["2023-24", "2024-25"], from_gw=1, to_gw=19
    )


def test_holdout_season_for_prefers_manifest_window() -> None:
    primary = ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=38)
    holdout = ExperimentWindow(role="holdout", seasons=["2026-27"], from_gw=1, to_gw=38)
    assert holdout_season_for([primary]) == standing_holdout_season()
    assert holdout_season_for([primary, holdout]) == "2026-27"


def test_holdout_overlap_reason_ignores_holdout_windows() -> None:
    holdout = ExperimentWindow(role="holdout", seasons=["2025-26"], from_gw=1, to_gw=38)
    confirm = ExperimentWindow(role="confirm", seasons=["2025-26"], from_gw=1, to_gw=9)
    assert holdout_overlap_reason([holdout], "2025-26") is None
    assert holdout_overlap_reason([holdout, confirm], "2025-26") == (
        "holdout 2025-26 overlaps the screening window"
    )


def test_window_label_matches_stage1_labels() -> None:
    assert window_label(["2024-25"], 1, 38) == "2024-25"
    assert window_label(["2024-25", "2025-26"], 1, 38) == "2024-25:1-38"
    assert window_label(["2024-25"], 11, 12) == "2024-25:11-12"


# --- protocol: confirm (B2) ---------------------------------------------------


def _confirm_spec(
    *, dev: dict[str, Any] | None = None, confirm: dict[str, Any] | None = None
) -> EvalSpec:
    payload = _payload(**(dev or {"seasons": ["2025-26"], "to_gw": 19}))
    payload["protocol"] = "confirm"
    payload["confirm_window"] = confirm or {
        "season": "2025-26",
        "from_gw": 20,
        "to_gw": 38,
    }
    return EvalSpec.model_validate(payload)


def test_confirm_protocol_waives_the_season_overlap_only() -> None:
    spec = _confirm_spec()
    assert structural_eval_failures(spec) == []
    windows = eval_spec_windows(spec)
    assert [w.role for w in windows] == ["primary", "confirm_retest"]
    assert (windows[1].seasons, windows[1].from_gw, windows[1].to_gw) == (
        ["2025-26"],
        20,
        38,
    )
    # The re-test season is the confirmation season, not the standing holdout.
    assert holdout_season_for(windows) == "2025-26"
    assert holdout_overlap_reason(windows, "2025-26") is None
    # The plain spec on the same development window still fails.
    assert structural_eval_failures(_spec(seasons=["2025-26"], to_gw=19))


def test_confirm_overlap_is_checked_per_gameweek() -> None:
    windows = [
        ExperimentWindow(role="primary", seasons=["2025-26"], from_gw=1, to_gw=19),
        ExperimentWindow(
            role="confirm_retest", seasons=["2025-26"], from_gw=15, to_gw=38
        ),
    ]
    reason = holdout_overlap_reason(windows, "2025-26")
    assert reason == "confirm window overlaps the screening window on 5 GW(s)"


def test_confirm_protocol_keeps_the_sealed_season_out() -> None:
    latest = standing_holdout_season()
    sealed = _confirm_spec(confirm={"season": "2026-27", "from_gw": 1, "to_gw": 10})
    (failure,) = structural_eval_failures(sealed)
    assert f"complete seasons only (<= {latest})" in failure
    assert "['2026-27'] is sealed" in failure
    dev_sealed = _confirm_spec(dev={"seasons": ["2026-27"], "to_gw": 10})
    assert "is sealed" in " ".join(structural_eval_failures(dev_sealed))
    # promote-eval (check_holdout=False) runs only the development window.
    assert structural_eval_failures(sealed, check_holdout=False) == []


def test_defcon_specs_take_the_confirm_protocol() -> None:
    for stem in ("defcon_rate_ab", "defcon_bucket_minutes_ab"):
        spec = load_eval_spec(stem)
        assert spec.protocol == "confirm"
        assert spec.confirm_window is not None
        window, confirm = spec.window, spec.confirm_window
        assert (window.seasons, window.from_gw, window.to_gw) == (["2025-26"], 1, 19)
        assert (confirm.season, confirm.from_gw, confirm.to_gw) == ("2025-26", 20, 38)
        assert structural_eval_failures(spec) == []


@pytest.mark.parametrize(
    ("patch", "match"),
    [
        ({"protocol": "confirm"}, "needs a confirm_window"),
        (
            {"confirm_window": {"season": "2025-26", "from_gw": 20, "to_gw": 38}},
            "needs protocol: confirm",
        ),
        (
            {
                "protocol": "holdout",
                "confirm_window": {"season": "2025-26", "from_gw": 20, "to_gw": 38},
            },
            "needs protocol: confirm",
        ),
        (
            {
                "protocol": "confirm",
                "confirm_window": {"season": "2025-26", "from_gw": 19, "to_gw": 38},
            },
            "overlaps the development window",
        ),
        (
            {
                "protocol": "confirm",
                "confirm_window": {"season": "2025-26", "from_gw": 30, "to_gw": 20},
            },
            "from_gw must be <=",
        ),
    ],
)
def test_confirm_protocol_validation(patch: dict[str, Any], match: str) -> None:
    payload = _payload(seasons=["2025-26"], to_gw=19)
    payload.update(patch)
    with pytest.raises(ValueError, match=match):
        EvalSpec.model_validate(payload)


def test_confirm_protocol_other_season_and_hash_stability() -> None:
    # A confirmation season the development window does not use never overlaps.
    spec = _confirm_spec(
        dev={"seasons": ["2024-25"], "to_gw": 38},
        confirm={"season": "2025-26", "from_gw": 1, "to_gw": 38},
    )
    assert structural_eval_failures(spec) == []
    dumped = spec.model_dump(mode="json")
    assert dumped["protocol"] == "confirm"
    assert EvalSpec.model_validate(dumped) == spec
    # Unset protocol fields are left out, so existing eval_spec_hash values hold.
    plain = _spec().model_dump(mode="json")
    assert "protocol" not in plain
    assert "confirm_window" not in plain
    explicit = EvalSpec.model_validate({**_payload(), "protocol": "holdout"})
    assert explicit.model_dump(mode="json")["protocol"] == "holdout"
    assert eval_spec_windows(explicit) == eval_spec_windows(_spec())
