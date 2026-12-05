"""Inert-lever abort wired into promote-eval, ``fplt exp run`` and the loop (B1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import patch

import polars as pl
import pytest

from fplt.backtest.compare import CompareRun
from fplt.backtest.equivalence import EquivalenceTolerance
from fplt.backtest.exp_run import (
    _stored_inert,
    _write_inert_verdict,
    decide_and_summarise,
    run_experiment,
    stage1_inert_check,
)
from fplt.backtest.inert import InertCheck, InertSettings, InertSpec
from fplt.backtest.promote_eval import (
    CoverageResult,
    EvalSpec,
    GatesSpec,
    PreflightResult,
    _coverage_inert,
    _inert_arm_specs,
    _inert_full_window,
    _inert_precheck,
    _verdict_paragraph,
    execute_promote_eval,
    load_eval_spec,
    measure_eval_coverage,
    plan_promote_eval,
)
from fplt.backtest.results_registry import PromoteResult
from fplt.cli import main
from fplt.loop.config import load_loop_config
from fplt.loop.exp_report import _hint
from fplt.loop.ideas import transition_status
from fplt.loop.runner import verdict_status
from fplt.models.spec import load_model_specs
from fplt.schemas.loop_ideas import IdeaEntry
from fplt.schemas.manifests import ExperimentVerdict
from fplt.store.experiments import experiment_dir, write_experiment_results
from tests.unit.eval_fixtures import load_fixture_eval
from tests.unit.test_exp_run import _league, _write_eval
from tests.unit.test_promote_eval import _seed_pens_store

_TOL = EquivalenceTolerance()
_ON = InertSettings(enabled=True, tolerance=_TOL, precheck_gws=3)
_INERT = InertCheck(inert=True, source="precheck", reason="identical", gws=(1,))


@pytest.fixture(autouse=True)
def _no_structural(monkeypatch: pytest.MonkeyPatch) -> None:
    """One-GW synthetic stores fail the paired-GW rule (test_eval_structure)."""
    monkeypatch.setattr(
        "fplt.backtest.promote_eval._structural_failures", lambda spec, plan: []
    )
    monkeypatch.setattr(
        "fplt.backtest.eval_structure.structural_eval_failures", lambda spec: []
    )


def _preds(xpts: float) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "as_of_season": ["2025-26"],
            "as_of_gw": [1],
            "target_season": ["2025-26"],
            "target_gw": [1],
            "player_key": [1],
            "fixture_id": [1],
            "xpts": [xpts],
            "xpts_sd": [1.0],
        }
    )


class _FakeCompare:
    summary = pl.DataFrame(
        {
            "model_name": ["dc_layered_nopens_v1", "dc_layered_v4"],
            "mode": ["walk_forward", "walk_forward"],
            "horizon": [1, 1],
            "rmse": [1.5, 1.4],
        }
    )
    detail = summary
    output_dir = Path("compare")
    runs: ClassVar[list[Any]] = []
    calibration = pl.DataFrame()


# --- promote-eval ---------------------------------------------------------


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_promote_eval_coverage_zero_is_inert(tmp_path: Path) -> None:
    _seed_pens_store(tmp_path, order=None, source="vaastav")
    spec = load_eval_spec("pens_order_involvement_ab")
    out = tmp_path / "out"
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch("fplt.backtest.promote_eval.compare_models") as compare,
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    compare.assert_not_called()
    assert result.verdict == "inert"
    assert result.exit_code == 1
    assert result.preflight.inert is not None
    assert result.preflight.inert.source == "coverage"
    rec = (out / "recommendation.md").read_text(encoding="utf-8")
    assert "**inert**" in rec
    assert "Inert lever: input coverage penalties_order_non_null is 0" in rec
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["verdict"] == "inert"
    assert summary["inert"]["source"] == "coverage"
    audit = json.loads((out / "audit.json").read_text(encoding="utf-8"))
    assert audit["inert"]["inert"] is True
    assert result.experiment_id is not None
    verdict = json.loads(
        (
            experiment_dir(tmp_path, result.experiment_id) / "results" / "verdict.json"
        ).read_text(encoding="utf-8")
    )
    assert verdict["overall"] == "inert"


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_promote_eval_precheck_inert_stops_before_compare(tmp_path: Path) -> None:
    _seed_pens_store(tmp_path, order=1)
    spec = load_eval_spec("pens_order_involvement_ab")
    out = tmp_path / "out"
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch("fplt.backtest.promote_eval.run_inert_precheck", return_value=_INERT),
        patch("fplt.backtest.promote_eval.compare_models") as compare,
        patch("fplt.backtest.promote_eval._run_components") as components,
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    compare.assert_not_called()
    components.assert_not_called()
    assert result.verdict == "inert"
    assert result.exit_code == 1
    assert "Inert lever: identical" in result.recommendation


@pytest.mark.skip(reason="promote-eval A/B runner retired (#463)")
def test_promote_eval_full_window_inert_after_compare(tmp_path: Path) -> None:
    _seed_pens_store(tmp_path, order=1)
    spec = load_eval_spec("pens_order_involvement_ab")
    out = tmp_path / "out"
    full = InertCheck(inert=True, source="full_window", reason="same on window")
    with (
        patch("fplt.backtest.promote_eval.git_is_dirty", return_value=False),
        patch(
            "fplt.backtest.promote_eval._run_components",
            return_value=(None, None, None),
        ),
        patch("fplt.backtest.promote_eval.compare_models", return_value=_FakeCompare()),
        patch("fplt.backtest.promote_eval._inert_full_window", return_value=full),
        patch("fplt.backtest.promote_eval._prediction_deltas") as deltas,
    ):
        result = execute_promote_eval(
            spec, data_dir=tmp_path, dry_run=False, to_gw=1, output_dir=out
        )
    deltas.assert_not_called()  # no statistics on an inert window
    assert result.verdict == "inert"
    assert result.compare is not None
    assert "(compare output:" in result.recommendation


def test_coverage_inert_rules() -> None:
    spec = load_eval_spec("pens_order_involvement_ab")
    zero = CoverageResult("penalties_order_non_null", 0, 5, 0.0, 0.01, False)
    some = CoverageResult("penalties_order_non_null", 1, 5, 0.2, 0.5, False)
    assert _coverage_inert(spec, PreflightResult(ok=True), _ON) is None
    hit = _coverage_inert(spec, PreflightResult(ok=True, coverage=zero), _ON)
    assert hit is not None
    assert hit.inert
    assert _coverage_inert(spec, PreflightResult(ok=True, coverage=some), _ON) is None
    off = InertSettings(enabled=False, tolerance=_TOL, precheck_gws=3)
    assert _coverage_inert(spec, PreflightResult(ok=True, coverage=zero), off) is None
    lenient = spec.model_copy(
        update={"gates": spec.gates.model_copy(update={"allow_low_coverage": True})}
    )
    assert (
        _coverage_inert(lenient, PreflightResult(ok=True, coverage=zero), _ON) is None
    )


def test_inert_precheck_samples_window_and_arms(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = load_fixture_eval("xg_blend_ab")
    plan = plan_promote_eval(spec, dry_run=True)
    specs = load_model_specs()
    preflight = PreflightResult(
        ok=True,
        control_spec=specs[spec.control],
        treatment_spec=specs[spec.treatment],
    )
    seen: dict[str, Any] = {}

    def fake(data_dir: Path, control: Any, arms: Any, **kw: Any) -> InertCheck:
        seen.update(kw, control=control.name, arms=sorted(arms))
        return _INERT

    monkeypatch.setattr("fplt.backtest.promote_eval.run_inert_precheck", fake)
    check = _inert_precheck(spec, plan, preflight, _ON, Path("."))
    assert check is _INERT
    assert seen["control"] == spec.control
    assert seen["arms"] == sorted([spec.treatment, *spec.dose_arms])
    assert seen["season"] == plan.seasons[0]
    assert seen["gws"] == [1, 11, 20]  # xg_blend_ab window 2024-25 GW1-20
    assert seen["eval_seed"] == int(specs[spec.control].seed)

    off = InertSettings(enabled=True, tolerance=_TOL, precheck_gws=0)
    assert _inert_precheck(spec, plan, preflight, off, Path(".")) is None
    assert _inert_precheck(spec, plan, PreflightResult(ok=True), _ON, Path(".")) is None


def test_inert_arm_specs_missing_dose_arm() -> None:
    spec = load_fixture_eval("xg_blend_ab")
    plan = plan_promote_eval(spec, dry_run=True).model_copy(
        update={"dose_arms": ["no_such_spec"]}
    )
    specs = load_model_specs()
    preflight = PreflightResult(
        ok=True,
        control_spec=specs[spec.control],
        treatment_spec=specs[spec.treatment],
    )
    assert _inert_arm_specs(plan, preflight) is None
    dosed = plan.model_copy(update={"dose_arms": ["dc_layered_v2"]})
    resolved = _inert_arm_specs(dosed, preflight)
    assert resolved is not None
    assert sorted(resolved[1]) == sorted([spec.treatment, "dc_layered_v2"])
    # A baseline is not the lever: it is never predicted for the inert check,
    # even when it names a spec that does not exist.
    based = dosed.model_copy(update={"baselines": ["no_such_spec"]})
    resolved = _inert_arm_specs(based, preflight)
    assert resolved is not None
    assert sorted(resolved[1]) == sorted([spec.treatment, "dc_layered_v2"])


def test_inert_full_window_reads_each_run(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = load_eval_spec("pens_order_involvement_ab")
    plan = plan_promote_eval(spec, dry_run=True)
    specs = load_model_specs()
    frames = {"c": _preds(1.0), "t": _preds(1.0), "f": _preds(9.0)}
    monkeypatch.setattr(
        "fplt.store.Store.ledger", lambda self, runs=None, **_: frames[runs[0]]
    )

    class _Cmp:
        def __init__(self, runs: list[CompareRun]) -> None:
            self.runs = runs

    def run(name: str, mode: str, rid: str | None) -> CompareRun:
        return CompareRun(
            model_name=name,
            mode=mode,
            spec=specs[name],
            run_id=rid,  # type: ignore[arg-type]
        )

    same = _Cmp(
        [
            run(spec.control, "walk_forward", "c"),
            run(spec.treatment, "walk_forward", "t"),
            run(spec.treatment, "fixed", "f"),
        ]
    )
    check = _inert_full_window(same, plan, _ON, Path("."))  # type: ignore[arg-type]
    assert check is not None
    assert check.inert
    assert check.source == "full_window"
    fixed_only = _Cmp(
        [run(spec.control, "fixed", "c"), run(spec.treatment, "fixed", "f")]
    )
    moved = _inert_full_window(fixed_only, plan, _ON, Path("."))  # type: ignore[arg-type]
    assert moved is not None
    assert not moved.inert
    missing = _Cmp([run(spec.control, "walk_forward", "c")])
    assert _inert_full_window(missing, plan, _ON, Path(".")) is None  # type: ignore[arg-type]
    off = InertSettings(enabled=False, tolerance=_TOL, precheck_gws=3)
    assert _inert_full_window(same, plan, off, Path(".")) is None  # type: ignore[arg-type]
    assert _inert_full_window(_Cmp([]), plan, _ON, Path(".")) is None  # type: ignore[arg-type]


def test_gates_inert_serialises_only_when_set() -> None:
    assert "inert" not in GatesSpec().model_dump(mode="json")
    dumped = GatesSpec(inert=InertSpec(precheck_gws=0)).model_dump(mode="json")
    assert dumped["inert"]["precheck_gws"] == 0
    spec = load_eval_spec("pens_order_involvement_ab")
    assert "inert" not in spec.model_dump(mode="json")["gates"]
    payload = spec.model_dump(mode="json")
    payload["gates"]["inert"] = {"enabled": False}
    assert EvalSpec.model_validate(payload).gates.inert == InertSpec(enabled=False)


def test_measure_eval_coverage(tmp_path: Path) -> None:
    _seed_pens_store(tmp_path, order=None, source="vaastav")
    spec = load_eval_spec("pens_order_involvement_ab")
    treatment = load_model_specs()[spec.treatment]
    coverage = measure_eval_coverage(spec, data_dir=tmp_path, treatment=treatment)
    assert coverage is not None
    assert coverage.numerator == 0
    plain = load_fixture_eval("xg_blend_ab")
    assert plain.gates.coverage.metric is None
    assert measure_eval_coverage(plain, data_dir=tmp_path, treatment=treatment) is None


def test_verdict_paragraph_inert() -> None:
    spec = load_eval_spec("pens_order_involvement_ab")
    with_check = PreflightResult(ok=True, inert=_INERT)
    assert "Inert lever: identical" in _verdict_paragraph(
        spec, "inert", with_check, allow_dirty=False
    )
    assert "Inert lever: ." in _verdict_paragraph(
        spec, "inert", PreflightResult(ok=True), allow_dirty=False
    )


# --- fplt exp run ---------------------------------------------------------


def test_exp_run_inert_writes_verdict_and_resumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals)
    calls: list[str] = []

    def fake_check(data_dir: Path, spec: EvalSpec, **_: Any) -> InertCheck:
        calls.append(spec.name)
        return _INERT

    monkeypatch.setattr("fplt.backtest.exp_run.stage1_inert_check", fake_check)
    monkeypatch.setattr(
        "fplt.backtest.exp_run.execute_stage1",
        lambda *a, **k: pytest.fail("stage 1 must not run for an inert lever"),
    )
    kwargs: dict[str, Any] = {
        "evals_dir": evals,
        "code_sha": "deadbeef",
        "lockfile_hash": "a" * 64,
        "build_id": "b",
        "host": "test",
        "submitted_by": "test",
    }
    first = run_experiment(data_dir, "minutes_stage1", **kwargs)
    assert first.inert == _INERT
    assert first.stage2_skip_reason == "inert: identical"
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    verdict = ExperimentVerdict.model_validate_json(
        (results / "verdict.json").read_text(encoding="utf-8")
    )
    assert verdict.overall == "inert"
    assert verdict.stopped_at == "inert"
    assert "INERT" in (results / "summary.md").read_text(encoding="utf-8")
    assert decide_and_summarise(data_dir, first) is None

    second = run_experiment(data_dir, "minutes_stage1", **kwargs)
    assert calls == ["minutes_stage1"]  # resume reads the stored verdict
    assert second.inert is not None
    assert second.inert.gws == (1,)
    assert second.experiment_id == first.experiment_id


def test_stored_inert_branches(tmp_path: Path) -> None:
    assert _stored_inert(tmp_path, "missing") is None
    root = experiment_dir(tmp_path, "keep1") / "results"
    root.mkdir(parents=True)
    write_experiment_results(
        tmp_path,
        "keep1",
        verdict=ExperimentVerdict(overall="keep", computed_at="2026-12-01T00:00:00Z"),  # type: ignore[arg-type]
    )
    assert _stored_inert(tmp_path, "keep1") is None
    (experiment_dir(tmp_path, "odd") / "results").mkdir(parents=True)
    write_experiment_results(
        tmp_path,
        "odd",
        verdict=ExperimentVerdict(
            overall="inert",
            gates=[{"inert": {"source": "weird"}}],
            computed_at="2026-12-01T00:00:00Z",  # type: ignore[arg-type]
        ),
    )
    odd = _stored_inert(tmp_path, "odd")
    assert odd is not None
    assert odd.source == "precheck"
    assert odd.reason == "inert"
    (experiment_dir(tmp_path, "cov") / "results").mkdir(parents=True)
    _write_inert_verdict(
        tmp_path,
        "cov",
        InertCheck(inert=True, source="coverage", reason="coverage 0"),
        "hash",
    )
    cov = _stored_inert(tmp_path, "cov")
    assert cov is not None
    assert cov.source == "coverage"
    assert cov.reason == "coverage 0"


def test_stage1_inert_check_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = load_eval_spec("pens_order_involvement_ab")
    models = load_model_specs()
    loop = load_loop_config()
    zero = CoverageResult("penalties_order_non_null", 0, 5, 0.0, 0.01, False)
    some = CoverageResult("penalties_order_non_null", 4, 5, 0.8, 0.01, True)
    precheck: list[dict[str, Any]] = []

    def fake_precheck(data_dir: Path, control: Any, arms: Any, **kw: Any) -> InertCheck:
        precheck.append({"control": control.name, "arms": sorted(arms), **kw})
        return _INERT

    monkeypatch.setattr("fplt.backtest.exp_run.run_inert_precheck", fake_precheck)
    monkeypatch.setattr(
        "fplt.backtest.exp_run.measure_eval_coverage", lambda *a, **k: zero
    )
    hit = stage1_inert_check(tmp_path, spec, models=models, loop=loop)
    assert hit is not None
    assert hit.source == "coverage"
    assert precheck == []

    monkeypatch.setattr(
        "fplt.backtest.exp_run.measure_eval_coverage", lambda *a, **k: some
    )
    assert stage1_inert_check(tmp_path, spec, models=models, loop=loop) is _INERT
    call = precheck[-1]
    assert call["control"] == spec.control
    assert call["arms"] == ["treatment"]
    assert call["season"] == spec.window.seasons[0]
    assert call["gws"] == [1, 19, 38]  # stage-1 window 2025-26 GW1-38
    assert call["seasons_back"] == spec.window.seasons_back

    def boom(*_a: Any, **_k: Any) -> None:
        raise ValueError("no fixtures")

    monkeypatch.setattr("fplt.backtest.exp_run.measure_eval_coverage", boom)
    assert stage1_inert_check(tmp_path, spec, models=models, loop=loop) is _INERT

    no_precheck = loop.model_copy(update={"inert_precheck_gws": 0})
    assert stage1_inert_check(tmp_path, spec, models=models, loop=no_precheck) is None
    disabled = spec.model_copy(
        update={
            "gates": spec.gates.model_copy(update={"inert": InertSpec(enabled=False)})
        }
    )
    assert stage1_inert_check(tmp_path, disabled, models=models, loop=loop) is None


def test_cli_exp_run_prints_inert(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    data_dir = _league(tmp_path)
    evals = tmp_path / "evals"
    evals.mkdir()
    _write_eval(evals, name="cli_inert")
    monkeypatch.setenv("FPLT_DATA_DIR", str(data_dir))
    monkeypatch.setattr(
        "fplt.backtest.exp_run.stage1_inert_check", lambda *a, **k: _INERT
    )
    main(["exp", "run", "cli_inert", "--evals-dir", str(evals)])
    out = capsys.readouterr().out
    assert "verdict=inert stopped_at=inert source=precheck" in out
    assert "reason=identical" in out
    assert "stage2_skipped=" not in out


# --- loop register / registry ---------------------------------------------


def test_loop_and_registry_accept_inert() -> None:
    assert verdict_status("inert") == "inert"
    running = IdeaEntry(idea_id="i1", hypothesis="h", spec="s", status="running")
    assert transition_status(running, "inert").status == "inert"
    assert _hint("inert", "inert", ()).startswith("INERT")
    entry = PromoteResult(id="w8", date="2026-12-04", path="modelspec", verdict="inert")
    assert entry.verdict == "inert"
