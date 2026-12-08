"""Experiment coverage preflight (F4; design §5.2, eval-protocol §2.9; step 30).

A window that lacks a declared source must fail before anything is submitted
or fitted, naming arm / window / deadline / table / column / season / GW /
coverage / floor. The tiny world is ``build_league`` (2024-25, GW1 checked,
GW2 upcoming) with every declared source (``add_declared_sources``); a test
removes one source by deleting its staged parquet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from hypothesis import given
from hypothesis import strategies as st

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest import coverage_preflight
from fplt.backtest.coverage_preflight import (
    CoveragePreflightError,
    PreflightWindow,
    eval_spec_preflight_windows,
    preflight_windows,
    require_window_coverage,
)
from fplt.backtest.decision_engine import standing_holdout_season
from fplt.backtest.eval_spec import EvalSpec, load_eval_spec
from fplt.backtest.exp_run import run_experiment
from fplt.backtest.promote_eval import (
    _declared_coverage_failures,  # pyright: ignore[reportPrivateUsage]
    plan_promote_eval,
)
from fplt.backtest.walk_forward import horizon_for
from fplt.cli import main
from fplt.data.coverage import MissingDataError
from fplt.data.store import DataStore
from fplt.loop.proposal_run import run_proposal_experiment
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.schemas.manifests import ExperimentWindow
from fplt.store.experiment_submit import submit_batch
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league

_SPECS = load_model_specs()
_CONTROL = "dc_layered_v4"  # declares match_odds (predict floor 0.90)
_TREATMENT = "dc_layered_v2"  # declares no match_odds


def _world(tmp_path: Path, *, drop: str | None = None) -> Path:
    root = tmp_path / "data"
    store = add_declared_sources(build_league(DataStore(root)))
    if drop is not None:
        store.path(drop).unlink()
    return root


def _payload(name: str = "pf", **window: Any) -> dict[str, Any]:
    return {
        "name": name,
        "kind": "config",
        "question": "Does the lever help?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "slot": "minutes",
            "allow_multi_lever": True,
            "diff": ["components.minutes.params.logistic_blend"],
        },
        "control": _CONTROL,
        "treatment": _TREATMENT,
        "window": {
            "seasons": ["2024-25"],
            "from_gw": 1,
            "to_gw": 2,
            "modes": ["walk_forward"],
            **window,
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {
            "min_coverage": 0.5,
            "keep_if": {
                "components_any": ["minutes_brier_60"],
                "prediction_any": ["rmse"],
            },
            "drop_if": {"coverage_below_min": True, "mean_ppg_gate_fail": True},
        },
    }


def _eval(payload: dict[str, Any]) -> EvalSpec:
    return EvalSpec.model_validate(payload)


def _write(folder: Path, payload: dict[str, Any]) -> Path:
    folder.mkdir(exist_ok=True)
    path = folder / f"{payload['name']}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _arms(*names: str) -> dict[str, ModelSpec]:
    return {name: _SPECS[name] for name in names}


@pytest.fixture
def model_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every outermost registered fit / predict / sample call."""
    import fplt.models.data_sources as data_sources

    calls: list[str] = []
    real = data_sources.check_call_coverage

    def _spy(view: Any, spec: ModelSpec, phase: str, asked: object = None) -> None:
        calls.append(f"{spec.name}:{phase}")
        real(view, spec, phase, asked)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(data_sources, "check_call_coverage", _spy)
    return calls


# --- windows -----------------------------------------------------------------


def test_windows_are_selection_then_the_standing_holdout() -> None:
    spec = _eval(_payload(seasons=["2023-24", "2024-25"], seasons_back=3))
    windows = eval_spec_preflight_windows(spec)
    assert windows == [
        PreflightWindow("selection", "2023-24", 1, 2, 3),
        PreflightWindow("selection", "2024-25", 1, 2, 3),
        PreflightWindow("holdout", standing_holdout_season(), 1, 38, None),
    ]


def test_windows_take_the_confirm_window_as_the_retest() -> None:
    payload = _payload()
    payload["protocol"] = "confirm"
    payload["confirm_window"] = {"season": "2024-25", "from_gw": 20, "to_gw": 38}
    windows = eval_spec_preflight_windows(_eval(payload))
    assert windows[-1] == PreflightWindow("confirm", "2024-25", 20, 38, None)
    assert [w.label for w in windows] == ["selection", "confirm"]


def test_windows_have_no_retest_when_the_holdout_is_screened() -> None:
    spec = _eval(_payload(seasons=[standing_holdout_season()]))
    assert [w.label for w in eval_spec_preflight_windows(spec)] == ["selection"]


# --- require_window_coverage on the tiny world -----------------------------


def test_a_covered_window_passes(
    tmp_path: Path, model_calls: list[str], caplog: pytest.LogCaptureFixture
) -> None:
    root = _world(tmp_path)
    caplog.set_level("INFO", logger=coverage_preflight.__name__)
    window = PreflightWindow("selection", "2024-25", 1, 2, 4)
    require_window_coverage(root, _arms(_CONTROL, _TREATMENT), [window], horizon=2)
    assert "2 arm(s) x 2 deadline(s), horizon 2" in caplog.text
    assert model_calls == []  # the preflight fits and predicts nothing


def test_a_missing_source_names_the_first_failure_and_counts_the_rest(
    tmp_path: Path,
) -> None:
    root = _world(tmp_path, drop="match_odds")
    window = PreflightWindow("selection", "2024-25", 1, 2, 4)
    with pytest.raises(CoveragePreflightError) as caught:
        require_window_coverage(root, _arms(_TREATMENT, _CONTROL), [window], horizon=1)
    err = caught.value
    assert isinstance(err, MissingDataError)  # one error family (F4)
    assert (err.arm, err.window, err.phase) == (_CONTROL, "selection", "predict")
    assert err.deadline == GWKey("2024-25", 1)
    assert (err.table, err.column, err.season, err.gw) == (
        "match_odds",
        "(rows)",
        "2024-25",
        1,
    )
    assert (err.coverage, err.required) == (0.0, 0.9)
    assert err.failing == 2  # the control's predict at GW1 and GW2
    text = str(err)
    for part in ("arm=dc_layered_v4", "deadline=2024-25 GW1", "phase=predict"):
        assert part in text
    assert "match_odds.(rows) covers 0.0%" in text
    assert "1 more failing check(s), sources: match_odds.(rows)" in text


def test_every_arm_deadline_and_phase_is_counted(tmp_path: Path) -> None:
    root = _world(tmp_path, drop="competition_fixtures")
    window = PreflightWindow("selection", "2024-25", 1, 2, 4)
    with pytest.raises(CoveragePreflightError) as caught:
        require_window_coverage(root, _arms(_CONTROL, _TREATMENT), [window], horizon=1)
    # GW1: no finished GW to fit on, so predict only; GW2: fit and predict.
    assert caught.value.failing == 2 * 3
    assert (caught.value.arm, caught.value.phase) == (_CONTROL, "predict")


def test_an_unstaged_window_has_nothing_to_check(tmp_path: Path) -> None:
    root = _world(tmp_path, drop="match_odds")
    holdout = PreflightWindow("holdout", "2025-26", 1, 38)
    require_window_coverage(root, _arms(_CONTROL), [holdout], horizon=1)


# --- what each check is given -----------------------------------------------


@given(
    own=st.integers(min_value=1, max_value=6),
    window=st.one_of(st.none(), st.integers(min_value=1, max_value=6)),
    horizon=st.integers(min_value=1, max_value=4),
)
def test_fit_uses_the_longer_window_and_predict_the_horizon(
    own: int, window: int | None, horizon: int
) -> None:
    """Property: fit checks max(own, window) seasons back, predict ``horizon``."""
    spec = _SPECS[_CONTROL]
    spec = spec.model_copy(
        update={
            "train_window": spec.train_window.model_copy(update={"seasons_back": own})
        }
    )
    seen: list[tuple[str, int, list[GWKey]]] = []

    def _record(view: Any, checked: ModelSpec, phase: str, gws: Any = ()) -> None:
        seen.append((phase, checked.train_window.seasons_back, list(gws)))

    as_of = GWKey("2024-25", 5)
    view: Any = type("View", (), {"as_of": as_of})()
    pf = PreflightWindow("selection", "2024-25", 5, 5, window)
    memo: dict[Any, MissingDataError | None] = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(coverage_preflight, "check_coverage", _record)
        for phase in ("fit", "predict", "fit", "predict"):
            coverage_preflight._check(  # pyright: ignore[reportPrivateUsage]
                view, spec, phase, pf, horizon, memo
            )
    assert seen == [
        ("fit", max(own, window or 0), []),
        ("predict", own, horizon_for(as_of, horizon)),
    ]  # the repeat calls hit the memo


def test_arms_with_the_same_sources_share_one_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _world(tmp_path)
    calls: list[str] = []
    real = coverage_preflight.check_coverage

    def _count(view: Any, spec: ModelSpec, phase: Any, gws: Any = ()) -> None:
        calls.append(phase)
        real(view, spec, phase, gws)

    monkeypatch.setattr(coverage_preflight, "check_coverage", _count)
    twin = _SPECS[_TREATMENT].model_copy(update={"name": "twin"})
    arms = {_TREATMENT: _SPECS[_TREATMENT], "twin": twin}
    window = PreflightWindow("selection", "2024-25", 1, 2, 4)
    require_window_coverage(root, arms, [window], horizon=1)
    assert calls == ["fit", "predict"] * 2  # one per deadline and phase


# --- call sites ---------------------------------------------------------------


def test_submit_batch_writes_nothing_when_a_later_spec_fails(tmp_path: Path) -> None:
    root = _world(tmp_path, drop="match_odds")
    covered = _eval({**_payload("covered"), "control": "dc_layered_v3"})
    short = _eval(_payload("short"))
    with pytest.raises(CoveragePreflightError) as caught:
        submit_batch(root, [covered, short], batch_label="pf", code_sha="x")
    assert caught.value.arm == _CONTROL
    assert not (root / "experiments").exists()
    assert not (root / "batches").exists()


def test_submit_batch_submits_a_covered_spec(tmp_path: Path) -> None:
    root = _world(tmp_path)
    result = submit_batch(
        root, [_eval(_payload())], batch_label="pf", code_sha="x", host="t"
    )
    assert len(result.experiment_ids) == 1


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_exp_run_raises_before_any_fit(tmp_path: Path, model_calls: list[str]) -> None:
    root = _world(tmp_path, drop="match_odds")
    path = _write(tmp_path / "evals", _payload("short"))
    with pytest.raises(CoveragePreflightError) as caught:
        run_experiment(root, path, code_sha="x", lockfile_hash="a" * 64, host="t")
    assert caught.value.table == "match_odds"
    assert model_calls == []
    assert not (root / "experiments").exists()


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_cli_exp_run_raises_before_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_calls: list[str]
) -> None:
    root = _world(tmp_path, drop="competition_fixtures")
    evals = tmp_path / "evals"
    _write(evals, _payload("short"))
    monkeypatch.setenv("FPLT_DATA_DIR", str(root))
    monkeypatch.setattr(  # let the two-GW league through the structural checks
        "fplt.backtest.eval_structure.structural_eval_failures", lambda spec: []
    )
    with pytest.raises(MissingDataError, match="competition_fixtures"):
        main(["exp", "run", "short", "--evals-dir", str(evals), "--n-sims", "40"])
    assert model_calls == []
    assert not (root / "experiments").exists()


def test_cli_exp_run_validate_only_reads_no_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--validate-only`` skips the preflight: an empty data dir still passes."""
    evals = tmp_path / "evals"
    _write(evals, _payload("short"))
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "absent"))
    monkeypatch.setattr(
        "fplt.backtest.eval_structure.structural_eval_failures", lambda spec: []
    )
    monkeypatch.setattr(
        coverage_preflight,
        "require_window_coverage",
        lambda *_a, **_k: pytest.fail("preflight ran"),
    )
    main(["exp", "run", "short", "--evals-dir", str(evals), "--validate-only"])
    assert "spec_ok=short" in capsys.readouterr().out


def _proposal(folder: Path) -> Path:
    """A minutes-blend proposal on ``dc_layered_v4`` (declares ``match_odds``)."""
    payload = {
        "hypothesis": "Stronger logistic blend improves minutes Brier.",
        "gap_ids": ["minutes.calibration.def.price_lt_5"],
        "base": _CONTROL,
        "intervention": {
            "patch": {"model.components.minutes.params.logistic_blend": 0.8}
        },
        "measures": [{"stage": "component:minutes", "metrics": ["brier_60"]}],
        "expected_effect": {"direction": "improve", "rough_size": 0.02},
        "gates": {
            "type": "superiority",
            "primary": {
                "stage": "season",
                "metric": "season_points",
                "window": "holdout",
            },
        },
        "est_cost_minutes": 5,
        "windows": {"primary": "2024-25:1-2"},
    }
    folder.mkdir(exist_ok=True)
    path = folder / "blend.yaml"
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def test_proposal_windows_are_screening_then_the_holdout() -> None:
    windows = [
        ExperimentWindow(role="primary", seasons=["2024-25"], from_gw=1, to_gw=19),
        ExperimentWindow(role="confirm", seasons=["2024-25"], from_gw=20, to_gw=38),
        ExperimentWindow(role="holdout", seasons=["2025-26"], from_gw=1, to_gw=38),
    ]
    assert preflight_windows(windows) == [
        PreflightWindow("selection", "2024-25", 1, 19),
        PreflightWindow("selection", "2024-25", 20, 38),
        PreflightWindow("holdout", "2025-26", 1, 38),
    ]


@pytest.mark.slow
@pytest.mark.timeout(120)
def test_proposal_run_raises_before_any_fit(
    tmp_path: Path, model_calls: list[str]
) -> None:
    root = _world(tmp_path, drop="match_odds")
    path = _proposal(tmp_path / "props")
    with pytest.raises(CoveragePreflightError) as caught:
        run_proposal_experiment(
            root, str(path), code_sha="x", lockfile_hash="a" * 64, host="t"
        )
    assert (caught.value.arm, caught.value.table) == ("control", "match_odds")
    assert caught.value.failing == 4  # both arms' predict at GW1 and GW2
    assert model_calls == []
    assert not (root / "experiments").exists()


@pytest.mark.parametrize(
    ("drop", "failed"), [(None, False), ("match_odds", True)], ids=["ok", "gap"]
)
def test_promote_eval_preflight_lists_the_gap(
    tmp_path: Path, drop: str | None, failed: bool
) -> None:
    root = _world(tmp_path, drop=drop)
    _write(tmp_path / "evals", _payload("pe"))
    spec = load_eval_spec("pe", directory=tmp_path / "evals")
    plan = plan_promote_eval(spec, dry_run=False)
    failures = _declared_coverage_failures(spec, plan, root, dict(_SPECS))
    assert bool(failures) is failed
    if failed:
        assert "match_odds.(rows)" in failures[0]
        assert "arm=dc_layered_v4" in failures[0]
