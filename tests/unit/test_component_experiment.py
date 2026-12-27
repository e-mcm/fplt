"""Toolkit 6 / §2.4: fplt exp component CLI + cache reuse + results schema."""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import polars as pl
import pytest

import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.backtest.component_eval import SCORE_JOINT_METRICS
from fplt.backtest.component_experiment import (
    CONTROL_ARM,
    ComponentExperimentResult,
    FitCacheAddress,
    ParsedWindow,
    _aggregate_component_eval,
    _concat_arm_metrics_by_gw,
    _gw_arm_metrics,
    _score_eval_from_fixtures,
    _score_measures,
    cached_fit_predictor,
    empty_arm_metrics_by_gw,
    load_base_pipeline,
    measure_to_arm_metrics,
    model_for_pipeline,
    parse_arm_patch,
    parse_component_window,
    run_component_experiment,
    run_component_experiment_bench,
)
from fplt.backtest.measure import empty_measure_metrics
from fplt.backtest.walk_forward import walk_forward
from fplt.cli import _exp, main
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.component_cache import LAYERED_COMPONENT_SLOTS
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.models.spec import load_model_specs
from fplt.schemas.experiment_results import ArmMetricsByGwSchema, ArmMetricsSchema
from fplt.schemas.measure import MeasureMetricsSchema
from fplt.store.experiments import experiment_dir, load_experiment_manifest
from fplt.types import GWKey
from tests.builders import add_declared_sources
from tests.experiment_support import (
    build_once,
    builder_league_copy,
    clone_cache,
    copy_tree,
    dump_pickle,
    load_pickle,
)
from tests.unit.test_pit_digest import _post_deadline_capture, _pre_deadline_capture

_LOCK = "a" * 64
_SHA = "deadbeef"
_TS = datetime(2026, 11, 29, 0, 0, 0, tzinfo=UTC)
_MINUTES_BLEND: tuple[Path, ComponentExperimentResult] | None = None
_SCORE_TWO_ARM: tuple[Path, ComponentExperimentResult] | None = None


def _league(tmp_path: Path) -> Path:
    return builder_league_copy(tmp_path / "data")


def _clone_component(
    result: ComponentExperimentResult,
) -> ComponentExperimentResult:
    """Private frames and cache so one test cannot mutate another's result."""
    return dataclasses.replace(
        result,
        arm_metrics=result.arm_metrics.clone(),
        measure_metrics=result.measure_metrics.clone(),
        arm_metrics_by_gw=result.arm_metrics_by_gw.clone(),
        cache=clone_cache(result.cache),
        phases=dict(result.phases),
    )


def _copy_component(
    tmp_path: Path, template: tuple[Path, ComponentExperimentResult]
) -> tuple[Path, ComponentExperimentResult]:
    src, result = template
    return copy_tree(src, tmp_path / "data"), _clone_component(result)


def _minutes_blend_template() -> tuple[Path, ComponentExperimentResult]:
    """One minutes-slot stage 1 (logistic blend 0.8) per pytest run."""
    global _MINUTES_BLEND
    if _MINUTES_BLEND is None:

        def build(root: Path) -> None:
            data_dir = builder_league_copy(root / "data")
            result = run_component_experiment(
                data_dir,
                base="dc_layered_v4",
                component="minutes",
                arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
                window="2024-25:1-1",
                code_sha=_SHA,
                lockfile_hash=_LOCK,
                build_id="build_test",
                experiment_id="exp_20261129T000000Z_comp01",
                n_sims_override=40,
                host="test",
                submitted_by="test",
            )
            dump_pickle(root / "result.pkl", result)

        root = build_once("minutes-blend-08", build)
        _MINUTES_BLEND = (root / "data", load_pickle(root / "result.pkl"))
    return _MINUTES_BLEND


@pytest.fixture(scope="module")
def _minutes_blend_ran() -> tuple[Path, ComponentExperimentResult]:
    """The shared minutes stage-1 experiment for this module."""
    return _minutes_blend_template()


@pytest.fixture
def minutes_blend(
    tmp_path: Path, _minutes_blend_ran: tuple[Path, ComponentExperimentResult]
) -> tuple[Path, ComponentExperimentResult]:
    """Isolated copy of the module minutes stage-1 directory."""
    return _copy_component(tmp_path, _minutes_blend_ran)


def _score_two_arm_template() -> tuple[Path, ComponentExperimentResult]:
    """One score-slot stage 1 (two xi arms) per pytest run."""
    global _SCORE_TWO_ARM
    if _SCORE_TWO_ARM is None:

        def build(root: Path) -> None:
            data_dir = builder_league_copy(root / "data")
            result = run_component_experiment(
                data_dir,
                base="dc_layered_v4",
                component="score",
                arms=[
                    {"model.components.score.params.xi": 0.01},
                    {"model.components.score.params.xi": 0.02},
                ],
                window=ParsedWindow(("2024-25",), 1, 1),
                code_sha=_SHA,
                lockfile_hash=_LOCK,
                build_id="build_test",
                experiment_id="exp_20261129T000000Z_score1",
                n_sims_override=40,
                host="test",
                submitted_by="test",
            )
            dump_pickle(root / "result.pkl", result)

        root = build_once("score-two-arm", build)
        _SCORE_TWO_ARM = (root / "data", load_pickle(root / "result.pkl"))
    return _SCORE_TWO_ARM


@pytest.fixture(scope="module")
def _score_two_arm_ran() -> tuple[Path, ComponentExperimentResult]:
    """The shared score stage-1 experiment for this module."""
    return _score_two_arm_template()


@pytest.fixture
def score_two_arm(
    tmp_path: Path, _score_two_arm_ran: tuple[Path, ComponentExperimentResult]
) -> tuple[Path, ComponentExperimentResult]:
    """Isolated copy of the module score stage-1 directory."""
    return _copy_component(tmp_path, _score_two_arm_ran)


def test_parse_component_window_forms() -> None:
    full = parse_component_window("2024-25")
    assert full.seasons == ("2024-25",)
    assert full.from_gw == 1
    assert full.to_gw == 38
    assert full.label() == "2024-25"
    part = parse_component_window("2024-25:2-10")
    assert part.from_gw == 2
    assert part.to_gw == 10
    assert part.label() == "2024-25:2-10"
    assert part.as_ofs()[0].gw == 2
    with pytest.raises(ValueError, match="window must"):
        parse_component_window("2024")
    with pytest.raises(ValueError, match="from_gw"):
        parse_component_window("2024-25:5-1")
    with pytest.raises(ValueError, match="1..38"):
        parse_component_window("2024-25:0-1")
    with pytest.raises(ValueError, match="1..38"):
        parse_component_window("2024-25:1-99")


def test_parse_component_window_season_range() -> None:
    """Inclusive season ranges, optional shared GW range, stable labels (#600)."""
    span = parse_component_window("2017-18..2022-23")
    assert span.seasons == (
        "2017-18",
        "2018-19",
        "2019-20",
        "2020-21",
        "2021-22",
        "2022-23",
    )
    assert (span.from_gw, span.to_gw) == (1, 38)
    assert span.label() == "2017-18..2022-23"
    assert len(span.as_ofs()) == 6 * 38
    part = parse_component_window(" 2023-24..2024-25:1-2 ")
    assert part.label() == "2023-24..2024-25:1-2"
    assert [(k.season, k.gw) for k in part.as_ofs()] == [
        ("2023-24", 1),
        ("2023-24", 2),
        ("2024-25", 1),
        ("2024-25", 2),
    ]
    # A one-season range collapses to the single-season label.
    assert parse_component_window("2024-25..2024-25:1-19").label() == "2024-25:1-19"
    # Century wrap keeps the two-digit end label.
    assert parse_component_window("2098-99..2099-00").seasons == ("2098-99", "2099-00")


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ("2022-23..2017-18", "reversed"),
        ("2017-19..2022-23", "consecutive"),
        ("2017-18..2022-24", "consecutive"),
        ("2024-26", "consecutive"),
        ("2017-18..2022-23:5-1", "from_gw"),
        ("2017-18..2022-23:0-3", "1..38"),
        ("2017-18...2022-23", "window must"),
        ("2017-18..", "window must"),
    ],
)
def test_parse_component_window_range_errors(raw: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_component_window(raw)


def test_parsed_window_requires_a_season() -> None:
    with pytest.raises(ValueError, match="at least one season"):
        ParsedWindow((), 1, 38)


def test_parse_arm_patch_json_kv_and_spec(tmp_path: Path) -> None:
    assert parse_arm_patch(
        '{"model.components.minutes.params.logistic_blend": 0.8}',
        component="minutes",
    ) == {"model.components.minutes.params.logistic_blend": 0.8}
    assert parse_arm_patch(
        "model.components.minutes.params.logistic_blend=0.75",
        component="minutes",
    ) == {"model.components.minutes.params.logistic_blend": 0.75}
    assert parse_arm_patch(
        "model.components.minutes.params.note=plain",
        component="minutes",
    ) == {"model.components.minutes.params.note": "plain"}
    assert parse_arm_patch("empirical_minutes_v2", component="minutes") == {
        "model.components.minutes": "empirical_minutes_v2"
    }
    path = tmp_path / "arm.yaml"
    path.write_text(
        "model.components.minutes.params.logistic_blend: 0.9\n",
        encoding="utf-8",
    )
    assert parse_arm_patch(str(path), component="minutes")[
        "model.components.minutes.params.logistic_blend"
    ] == pytest.approx(0.9)
    json_path = tmp_path / "arm.json"
    json_path.write_text(
        '{"model.components.minutes.params.logistic_blend": 0.7}',
        encoding="utf-8",
    )
    assert parse_arm_patch(str(json_path), component="minutes")[
        "model.components.minutes.params.logistic_blend"
    ] == pytest.approx(0.7)
    with pytest.raises(ValueError, match="unrecognised"):
        parse_arm_patch("not_a_real_spec_zzz", component="minutes")
    with pytest.raises(ValueError, match="non-empty"):
        parse_arm_patch("   ", component="minutes")
    with pytest.raises(ValueError, match="object"):
        parse_arm_patch("[1, 2]", component="minutes")
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        parse_arm_patch(str(bad_yaml), component="minutes")


def test_load_base_pipeline_and_model_for_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fplt.models.spec import load_model_specs

    with pytest.raises(ValueError, match="non-empty"):
        load_base_pipeline("  ")
    with pytest.raises(KeyError, match="unknown base"):
        load_base_pipeline("no_such_model_zzz")
    pipe = load_base_pipeline("dc_layered_v4")
    assert pipe.model_name == "dc_layered_v4"
    model = model_for_pipeline(pipe)
    assert str(model.params.get("mc_backend", "python")) == str(pipe.env.mc_backend)
    # Already-matching backend (implicit python) returns without rewriting params.
    again = model_for_pipeline(
        live_pipeline_defaults(model="dc_layered_v4", mc_backend="python")
    )
    assert str(again.params.get("mc_backend", "python")) == "python"
    # Explicit env override rewrites model params.
    native_pipe = live_pipeline_defaults(model="dc_layered_v4", mc_backend="native")
    rewritten = model_for_pipeline(native_pipe)
    assert rewritten.params.get("mc_backend") == "native"
    fake = live_pipeline_defaults(model="dc_layered_v4", name="prod")
    monkeypatch.setattr(
        "fplt.automation.production.load_production_pipeline",
        lambda: fake,
    )
    assert load_base_pipeline("production").name == "prod"
    # Unknown mc_backend on the ModelSpec falls back to python.
    specs = load_model_specs()
    weird = specs["dc_layered_v4"].model_copy(
        update={"params": {**specs["dc_layered_v4"].params, "mc_backend": "cuda"}}
    )
    loaded = load_base_pipeline(
        "dc_layered_v4",
        specs={**specs, "dc_layered_v4": weird},
    )
    assert loaded.env.mc_backend == "python"


def test_measure_to_arm_metrics_schema() -> None:
    empty = measure_to_arm_metrics(empty_measure_metrics())
    ArmMetricsSchema.validate(empty)
    assert empty.is_empty()
    measure = MeasureMetricsSchema.validate(
        pl.DataFrame(
            {
                "arm": ["control", "control", "blend"],
                "window": ["2024-25:1-1"] * 3,
                "metric": ["brier_60", "brier_60", "mean_rps"],
                "value": [0.2, 0.25, 1.1],
                "se": [None, None, None],
                "n": [10, 4, 10],
                "stage": ["components", "components", "prediction"],
                "slice": ["overall", "source=fpl_api", "all"],
                "schema_version": [1, 1, 1],
            }
        )
    )
    arm_metrics = measure_to_arm_metrics(measure)
    ArmMetricsSchema.validate(arm_metrics)
    assert "slice" not in arm_metrics.columns
    # Prefer overall over source= for the same metric.
    control = arm_metrics.filter(
        (pl.col("arm") == "control") & (pl.col("metric") == "brier_60")
    )
    assert control.height == 1
    assert control["value"][0] == pytest.approx(0.2)
    # No preferred slices → fall back to all rows.
    other = MeasureMetricsSchema.validate(
        pl.DataFrame(
            {
                "arm": ["a"],
                "window": ["w"],
                "metric": ["m"],
                "value": [1.0],
                "se": [None],
                "n": [1],
                "stage": ["components"],
                "slice": ["position=MID"],
                "schema_version": [1],
            }
        )
    )
    fallback = measure_to_arm_metrics(other)
    assert fallback.height == 1


def test_run_rejects_bad_component_and_empty_arms(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    with pytest.raises(ValueError, match="component must"):
        run_component_experiment(
            data_dir,
            base="dc_layered_v4",
            component="lineup",  # type: ignore[arg-type]
            arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
            window="2024-25:1-1",
            n_sims_override=40,
        )
    with pytest.raises(ValueError, match="at least one"):
        run_component_experiment(
            data_dir,
            base="dc_layered_v4",
            component="minutes",
            arms=[],
            window=ParsedWindow(("2024-25",), 1, 1),
            n_sims_override=40,
        )
    with pytest.raises(ValueError, match="skip_submit requires experiment_id"):
        run_component_experiment(
            data_dir,
            base="dc_layered_v4",
            component="minutes",
            arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
            window="2024-25:1-1",
            n_sims_override=40,
            skip_submit=True,
        )
    with pytest.raises(ValueError, match="arm_labels length"):
        run_component_experiment(
            data_dir,
            base="dc_layered_v4",
            component="minutes",
            arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
            window="2024-25:1-1",
            n_sims_override=40,
            arm_labels=["a", "b"],
        )


def test_run_component_experiment_bench(tmp_path: Path) -> None:
    data_dir = _league(tmp_path)
    phases = run_component_experiment_bench(data_dir, n_sims=40)
    assert "exp_component" in phases
    assert phases["exp_component"] >= 0.0


def test_score_component_arm_and_deadline_helpers(
    tmp_path: Path, score_two_arm: tuple[Path, ComponentExperimentResult]
) -> None:
    """Non-minutes slot + ParsedWindow path still writes results."""
    from fplt.backtest import component_experiment as mod
    from fplt.types import GWKey

    _, result = score_two_arm
    assert result.experiment_id.endswith("score1")
    key = GWKey("2024-25", 1)
    # Fallback deadline when gameweeks are empty.
    monkey_empty = MagicMock()
    monkey_empty.read.return_value = pl.DataFrame(
        {
            "season": pl.Series([], dtype=pl.Utf8),
            "gw": pl.Series([], dtype=pl.Int64),
            "deadline_time": pl.Series([], dtype=pl.Datetime("us", "UTC")),
            "available_at": pl.Series([], dtype=pl.Datetime("us", "UTC")),
        }
    )
    assert mod._deadline_utc(monkey_empty, key).year == 2024
    # Non-datetime deadline value falls back.
    monkey = MagicMock()
    monkey.read.return_value = pl.DataFrame(
        {
            "season": ["2024-25"],
            "gw": [1],
            "deadline_time": ["not-a-datetime"],
            "available_at": [datetime(2024, 8, 1, tzinfo=UTC)],
        }
    )
    assert mod._deadline_utc(monkey, key).year == 2024
    # Naive datetime gets UTC.
    naive = datetime(2024, 8, 16, 17, 0, 0)
    monkey_naive = MagicMock()
    monkey_naive.read.return_value = pl.DataFrame(
        {
            "season": ["2024-25"],
            "gw": [1],
            "deadline_time": [naive],
            "available_at": [naive],
        }
    )
    stamped = mod._deadline_utc(monkey_naive, key)
    assert stamped.tzinfo is not None
    # Aggregate / detail helpers on empty inputs.
    from fplt.schemas.component_eval import COMPONENT_EVAL_COLUMNS

    empty_detail = pl.DataFrame()
    assert mod._component_eval_from_detail(empty_detail, "a").is_empty()
    assert mod._aggregate_component_eval(
        pl.DataFrame(schema=COMPONENT_EVAL_COLUMNS)
    ).is_empty()
    assert mod._score_measures(
        component_summaries=[],
        forecast_scores=[],
        window_label="w",
    ).is_empty()
    # Weighted aggregate with null values / zero n.
    sparse = pl.DataFrame(
        {
            "component": ["minutes", "minutes"],
            "metric": ["brier_60", "brier_60"],
            "model_name": ["a", "a"],
            "slice": ["overall", "overall"],
            "value": [None, None],
            "n": [0, 0],
        },
        schema=COMPONENT_EVAL_COLUMNS,
    )
    agg = mod._aggregate_component_eval(sparse)
    assert agg.height == 1
    assert agg["value"][0] is None


def test_component_experiment_e2e_cache_and_schema(
    minutes_blend: tuple[Path, ComponentExperimentResult],
) -> None:
    """End-to-end on builder data: results schema + upstream cache hits."""
    data_dir, first = minutes_blend
    patch = {"model.components.minutes.params.logistic_blend": 0.8}
    assert first.experiment_id == "exp_20261129T000000Z_comp01"
    assert CONTROL_ARM in first.arms
    assert len(first.arms) == 2
    MeasureMetricsSchema.validate(first.measure_metrics)
    ArmMetricsSchema.validate(first.arm_metrics)
    results = experiment_dir(data_dir, first.experiment_id) / "results"
    assert (results / "arm_metrics.parquet").is_file()
    on_disk = pl.read_parquet(results / "arm_metrics.parquet")
    ArmMetricsSchema.validate(on_disk)
    manifest = load_experiment_manifest(data_dir, first.experiment_id)
    assert manifest.flavour == "comparison"
    assert len(manifest.arms) == 2
    # Control miss-fills the cache; treatment reuses score/involvement/other.
    for slot in ("score", "involvement", "other"):
        assert first.cache.hits.get(slot, 0) >= 1
    assert first.cache.misses.get("minutes", 0) >= 1

    # Second run: every slot hits disk (no refit).
    second = run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="minutes",
        arms=[patch],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_test",
        experiment_id="exp_20261129T000000Z_comp02",
        n_sims_override=40,
        host="test",
        submitted_by="test",
    )
    assert sum(second.cache.misses.values()) == 0
    for slot in LAYERED_COMPONENT_SLOTS:
        assert second.cache.hits.get(slot, 0) >= 1


@pytest.mark.slow
def test_exp_component_cli_e2e(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI surface on builder data writes an experiment and prints ids."""
    data_dir = _league(tmp_path)
    main(
        [
            "exp",
            "component",
            "--base",
            "dc_layered_v4",
            "--component",
            "minutes",
            "--arm",
            "model.components.minutes.params.logistic_blend=0.8",
            "--window",
            "2024-25:1-1",
            "--data-dir",
            str(data_dir),
            "--build-id",
            "cli_build",
            "--n-sims",
            "40",
        ]
    )
    out = capsys.readouterr().out
    assert "experiment_id=exp_" in out
    assert "cache_hits=" in out
    exp_ids = [
        path.name.removeprefix("exp=")
        for path in (data_dir / "experiments").glob("exp=*")
        if path.is_dir()
    ]
    assert exp_ids
    metrics_path = (
        data_dir
        / "experiments"
        / f"exp={exp_ids[0]}"
        / "results"
        / "arm_metrics.parquet"
    )
    assert metrics_path.is_file()
    ArmMetricsSchema.validate(pl.read_parquet(metrics_path))


def test_exp_component_handler_errors(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        _exp(
            SimpleNamespace(
                exp_command="component",
                base="missing_model_zzz",
                component="minutes",
                arms=["model.components.minutes.params.logistic_blend=0.8"],
                window="2024-25:1-1",
                data_dir=tmp_path,
                build_id="x",
                n_sims=40,
            )
        )
    assert exc.value.code == 1


def test_score_slot_arm_metrics_keep_every_treatment_arm(
    score_two_arm: tuple[Path, ComponentExperimentResult],
) -> None:
    """Regression: only the first arm's forecast scores used to survive.

    The score slot has no component-stage rows, so arm_metrics came from the
    prediction-stage aggregate alone, which kept the control and dropped every
    treatment (stage 1 then had nothing to compare).
    """
    _, result = score_two_arm
    assert len(result.arms) == 3
    assert set(result.arm_metrics["arm"].to_list()) == set(result.arms)


def test_score_slot_emits_component_score_metrics_for_every_arm(
    tmp_path: Path,
    score_two_arm: tuple[Path, ComponentExperimentResult],
) -> None:
    """Regression: the score slot never produced component:score rows.

    Stage 1 therefore could not read ``rps`` / ``logloss`` / ``brier_cs_*`` for
    any arm, though proposals list them as measures and gate on rps. Values
    must match what ``fplt eval-components`` computes for the same spec.
    """
    from fplt.backtest.component_eval import run_component_eval

    data_dir, result = score_two_arm
    comp = result.arm_metrics.filter(pl.col("stage") == "components")
    metrics = (
        "rps",
        "logloss",
        "brier_cs_home",
        "brier_cs_away",
        "scoreline_logloss",
        "goals_logloss_home",
        "goals_logloss_away",
        "total_goals_rps",
    )
    for metric in metrics:
        rows = comp.filter(pl.col("metric") == metric)
        assert set(rows["arm"].to_list()) == set(result.arms)
        assert rows["value"].null_count() == 0
        assert (rows["n"] > 0).all()
    control = model_for_pipeline(load_base_pipeline("dc_layered_v4"))
    for arm, xi in ((result.arms[1], 0.01), (result.arms[2], 0.02)):
        base_spec = control.components["score"]
        spec = base_spec.model_copy(
            update={"name": "xi_check", "params": {**base_spec.params, "xi": xi}}
        )
        evaluated = run_component_eval(
            data_dir,
            "2024-25",
            from_gw=1,
            to_gw=1,
            score_models=[],
            minutes_model=[],
            involvement_model=[],
            sims=[],
            output_dir=tmp_path / f"eval_{arm}",
            extra_score_specs=[spec],
        ).summary
        for metric in metrics:
            expected = evaluated.filter(pl.col("metric") == metric)["value"][0]
            got = comp.filter((pl.col("arm") == arm) & (pl.col("metric") == metric))[
                "value"
            ][0]
            assert got == pytest.approx(expected, rel=1e-6)


def test_score_slot_stage1_screen_uses_component_rps(
    score_two_arm: tuple[Path, ComponentExperimentResult],
) -> None:
    """Stage-1 metric selection picks component:score rps over prediction."""
    from fplt.backtest.exp_run import _pick_stage1_metric_frame

    _, result = score_two_arm
    stage, metric, frame = _pick_stage1_metric_frame(result.arm_metrics)
    assert (stage, metric) == ("components", "rps")
    assert set(frame["arm"].to_list()) == set(result.arms)


def test_score_eval_from_fixtures_and_empty_outcomes(tmp_path: Path) -> None:
    """Row builder averages per metric; no finished fixtures yields None."""
    from fplt.backtest import component_experiment as mod
    from fplt.backtest.component_eval import scoreline_fixture_metrics
    from fplt.data.pit import PITData
    from fplt.models.spec import get_component, load_model_specs
    from fplt.types import GWKey

    scored = pl.DataFrame(
        {
            "fixture_id": [1, 2],
            "rps": [0.1, 0.3],
            "logloss": [1.0, 2.0],
            "brier_cs_home": [0.0, 0.5],
            "brier_cs_away": [0.25, 0.25],
            "scoreline_logloss": [3.0, 5.0],
            "goals_logloss_home": [1.0, 1.0],
            "goals_logloss_away": [1.0, 1.0],
            "total_goals_rps": [0.5, 0.5],
        }
    )
    rows = mod._score_eval_from_fixtures(scored, "arm")
    by_metric = {r["metric"]: r for r in rows.iter_rows(named=True)}
    assert by_metric["rps"]["value"] == pytest.approx(0.2)
    assert by_metric["brier_cs_home"]["n"] == 2
    assert by_metric["scoreline_logloss"]["value"] == pytest.approx(4.0)
    assert set(rows["component"].to_list()) == {"score"}

    store = DataStore(_league(tmp_path))
    key = GWKey("2024-25", 1)
    view = PITData(store).view(key)
    # Unknown gameweek: no fixtures at all.
    assert (
        scoreline_fixture_metrics(MagicMock(), view, GWKey("2024-25", 38), store)
        is None
    )
    # Fixtures exist but none finished: nothing to score against.
    spec = load_model_specs()["dixon_coles_1x2_v1"]
    fitted = get_component(spec.kind)(spec)
    fitted.fit(view)
    unfinished = MagicMock()
    unfinished.read.return_value = store.read("fixtures").filter(pl.lit(False))
    assert scoreline_fixture_metrics(fitted, view, key, unfinished) is None


def test_minutes_slot_component_rows_unchanged(
    minutes_blend: tuple[Path, ComponentExperimentResult],
) -> None:
    """Minutes slot still reports only minutes component metrics."""
    _, result = minutes_blend
    metrics = set(
        result.arm_metrics.filter(pl.col("stage") == "components")["metric"].to_list()
    )
    assert metrics == {"brier_played", "brier_60", "log_played", "log_60"}


def test_minutes_slot_per_gw_metrics_match_one_gw_aggregate(
    minutes_blend: tuple[Path, ComponentExperimentResult],
) -> None:
    """Per-deadline rows use the aggregate's definitions (minutes slot)."""
    data_dir, result = minutes_blend
    by_gw = ArmMetricsByGwSchema.validate(result.arm_metrics_by_gw)
    assert set(by_gw["arm"].to_list()) == set(result.arms)
    assert set(by_gw["gw"].to_list()) == {1}
    assert set(by_gw["season"].to_list()) == {"2024-25"}
    # One-GW window: per-GW value == aggregate value, row for row.
    joined = by_gw.join(
        result.arm_metrics, on=["arm", "metric", "stage"], suffix="_agg"
    )
    assert joined.height == by_gw.height > 0
    for value, agg in zip(joined["value"], joined["value_agg"], strict=True):
        assert value == pytest.approx(agg)
    on_disk = (
        experiment_dir(data_dir, result.experiment_id)
        / "results"
        / "arm_metrics_by_gw.parquet"
    )
    assert on_disk.is_file()


def test_score_slot_per_gw_metrics_cover_component_rps(
    score_two_arm: tuple[Path, ComponentExperimentResult],
) -> None:
    _, result = score_two_arm
    rps = result.arm_metrics_by_gw.filter(
        (pl.col("stage") == "components") & (pl.col("metric") == "rps")
    )
    assert set(rps["arm"].to_list()) == set(result.arms)


def test_gw_arm_metrics_two_deadlines_weighted_mean_equals_aggregate() -> None:
    """Per-GW values of two deadlines recombine (n-weighted) to the aggregate."""
    scored = [
        pl.DataFrame(
            {
                m: [v, v + 0.1]
                for m, v in zip(
                    (
                        "rps",
                        "logloss",
                        "brier_cs_home",
                        "brier_cs_away",
                        *SCORE_JOINT_METRICS,
                    ),
                    (0.2 + gw / 10, 1.0, 0.1, 0.1, 3.0, 1.0, 1.0, 0.5),
                    strict=True,
                )
            }
        )
        for gw in (1, 2)
    ]
    frames = [_score_eval_from_fixtures(f, "control") for f in scored]
    per_gw = pl.concat(
        [
            _gw_arm_metrics("control", GWKey("2024-25", gw), [frame], [])
            for gw, frame in zip((1, 2), frames, strict=True)
        ]
    )
    assert sorted(per_gw["gw"].unique().to_list()) == [1, 2]
    aggregate = measure_to_arm_metrics(
        _score_measures(
            component_summaries=[_aggregate_component_eval(pl.concat(frames))],
            forecast_scores=[],
            window_label="2024-25:1-2",
        )
    )
    for metric in ("rps", "logloss"):
        values = per_gw.filter(pl.col("metric") == metric)["value"].to_list()
        agg = aggregate.filter(pl.col("metric") == metric)["value"][0]
        assert sum(values) / 2 == pytest.approx(agg)


def test_gw_arm_metrics_empty_when_nothing_scored() -> None:
    out = _gw_arm_metrics("control", GWKey("2024-25", 3), [], [])
    assert out.is_empty()
    ArmMetricsByGwSchema.validate(out)
    assert _concat_arm_metrics_by_gw([out]).is_empty()
    assert empty_arm_metrics_by_gw().is_empty()


_SCORE_ARMS = [
    {"model.components.score.params.xi": 0.005},
    {"model.components.score.params.xi": 0.03},
]


_SCORE_HISTORY: Path | None = None


def _score_history_league(tmp_path: Path) -> Path:
    """Copy of the shared GW1–GW3 score league.

    The league is built once per pytest run. Each test gets its own directory,
    so deleting staged tables cannot change the next test's world. The extra
    clubs and finished GW1–GW3 results give the score slot two finished
    fixtures per deadline.
    """
    global _SCORE_HISTORY
    if _SCORE_HISTORY is None:

        def publish(root: Path) -> None:
            _build_score_history_league(root)

        root = build_once("score-history", publish)
        _SCORE_HISTORY = root / "data"
    return copy_tree(_SCORE_HISTORY, tmp_path / "data")


def _build_score_history_league(root: Path) -> Path:
    """Builder league plus two clubs and finished GW1–GW3 results."""
    from datetime import timedelta

    data_dir = builder_league_copy(root / "data")
    store = DataStore(data_dir)
    season = "2024-25"
    start = datetime(2024, 8, 1, tzinfo=UTC)
    deadline1 = datetime(2024, 8, 16, 17, tzinfo=UTC)
    store.write(
        "teams",
        pl.DataFrame(
            {
                "season": [season, season],
                "team_key": [11, 13],
                "team_id": [3, 4],
                "name": ["Chelsea", "Everton"],
                "short_name": ["CHE", "EVE"],
                "available_at": [start, start],
                "source": ["fpl_api", "fpl_api"],
            }
        ),
    )
    deadlines = [deadline1 + timedelta(days=7 * k) for k in range(3)]
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                "season": [season],
                "gw": [3],
                "deadline_time": [deadlines[2]],
                "finished": [False],
                "data_checked": [False],
                "available_at": [start],
                "source": ["fpl_api"],
            }
        ),
    )
    # (fixture_id, gw, home, away, home_goals, away_goals); fixture 1 exists.
    games = [
        (10, 1, 11, 13, 1, 1),
        (2, 2, 7, 3, 1, 3),
        (20, 2, 13, 11, 0, 2),
        (30, 3, 3, 11, 2, 2),
        (31, 3, 7, 13, 3, 1),
    ]
    rows: list[dict[str, object]] = []
    for fid, gw, home, away, hg, ag in games:
        kickoff = deadlines[gw - 1] + timedelta(hours=21)
        base = {
            "season": season,
            "fixture_id": fid,
            "gw": gw,
            "team_h_key": home,
            "team_a_key": away,
            "kickoff_time": kickoff,
            "source": "fpl_api",
        }
        rows.append(
            {
                **base,
                "team_h_score": None,
                "team_a_score": None,
                "finished": False,
                "available_at": start,
            }
        )
        rows.append(
            {
                **base,
                "team_h_score": hg,
                "team_a_score": ag,
                "finished": True,
                "available_at": kickoff + timedelta(hours=3),
            }
        )
    store.write("fixtures", pl.DataFrame(rows))
    # F4 coverage (design §5.2): the added clubs get a squad, and the checked
    # GW1 fixture they play gets stats rows; add_declared_sources prices the
    # added fixtures.
    squad = {110: 11, 130: 13}
    players = store.read("players").filter(pl.col("player_key") == 100)
    store.write(
        "players",
        pl.concat(
            players.with_columns(
                pl.lit(key).alias("player_key"),
                pl.lit(key).alias("element_id"),
                pl.lit(team).alias("team_key"),
            )
            for key, team in squad.items()
        ),
    )
    status = store.read("player_status").filter(pl.col("player_key") == 100)
    store.write(
        "player_status",
        pl.concat(
            status.with_columns(pl.lit(key).alias("player_key")) for key in squad
        ),
    )
    stats = (
        store.read("player_fixture_stats")
        .filter((pl.col("player_key") == 100) & (pl.col("fixture_id") == 1))
        .head(1)
    )
    kickoff = deadlines[0] + timedelta(hours=21)
    store.write(
        "player_fixture_stats",
        pl.concat(
            stats.with_columns(
                pl.lit(key).alias("player_key"),
                pl.lit(10).alias("fixture_id"),
                pl.lit(kickoff + timedelta(hours=3))
                .cast(pl.Datetime("us", "UTC"))
                .alias("available_at"),
            )
            for key in squad
        ),
    )
    add_declared_sources(store)
    return data_dir


def _run_score(
    data_dir: Path, *, score_only: bool, exp_id: str, window: str = "2024-25:1-3"
) -> ComponentExperimentResult:
    return run_component_experiment(
        data_dir,
        base="dc_layered_v4",
        component="score",
        arms=_SCORE_ARMS,
        window=window,
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id=f"build_{exp_id}",
        experiment_id=f"exp_20261201T000000Z_{exp_id}",
        n_sims_override=40,
        host="test",
        submitted_by="test",
        score_only=score_only,
    )


@pytest.mark.timeout(120)
@pytest.mark.slow
def test_score_only_component_metrics_equal_full_path(tmp_path: Path) -> None:
    """Score-only yields the same component:score metrics as the full path.

    Same ``PITView`` per deadline and same score fits, so aggregate and per-GW
    score rows must match; score-only emits no prediction-stage rows.
    """
    data_dir = _score_history_league(tmp_path)
    full = _run_score(data_dir, score_only=False, exp_id="full01")
    fast = _run_score(data_dir, score_only=True, exp_id="fast01")
    assert fast.arms == full.arms
    keys = ["arm", "window", "metric", "stage"]
    full_comp = full.arm_metrics.filter(pl.col("stage") == "components").sort(keys)
    assert not full_comp.is_empty()
    assert set(full_comp["arm"].to_list()) == set(full.arms)
    assert set(fast.arm_metrics["stage"].to_list()) == {"components"}
    assert fast.arm_metrics.sort(keys).equals(full_comp)
    gw_keys = ["arm", "season", "gw", "metric"]
    full_gw = full.arm_metrics_by_gw.filter(pl.col("stage") == "components")
    assert set(fast.arm_metrics_by_gw["stage"].to_list()) == {"components"}
    assert fast.arm_metrics_by_gw.sort(gw_keys).equals(full_gw.sort(gw_keys))
    assert full_gw["gw"].n_unique() > 1
    # Non-trivial window: the arms' fitted score models really differ.
    logloss = fast.arm_metrics.filter(pl.col("metric") == "logloss")
    assert logloss["value"].n_unique() == len(fast.arms)


def test_score_only_fits_only_the_score_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-score slots, the composite fit and the Monte Carlo never run."""
    from fplt.backtest import component_experiment as mod

    fitted_kinds: list[str] = []
    real_get_component = mod.get_component

    def _spy(kind: str) -> object:
        fitted_kinds.append(kind)
        return real_get_component(kind)

    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("score-only must not build a CompositePredictor")

    monkeypatch.setattr(mod, "get_component", _spy)
    monkeypatch.setattr(mod, "CompositePredictor", _forbidden)
    data_dir = _score_history_league(tmp_path)
    result = _run_score(data_dir, score_only=True, exp_id="only01")
    control = model_for_pipeline(load_base_pipeline("dc_layered_v4"))
    score_kind = control.components["score"].kind
    assert fitted_kinds
    assert set(fitted_kinds) == {score_kind}
    assert set(result.cache.misses) | set(result.cache.hits) == {"score"}
    # Per-arm wall time is recorded for every arm (experiment_speed timing).
    for arm in result.arms:
        assert f"arm/{arm}" in result.phases
    assert result.timing_path is not None
    timing = json.loads(result.timing_path.read_text(encoding="utf-8"))
    assert timing["meta"]["score_only"] is True


def test_full_path_records_per_arm_timing(
    score_two_arm: tuple[Path, ComponentExperimentResult],
) -> None:
    """The full path records ``arm/<label>`` phases too, for the speedup."""
    _, result = score_two_arm
    for arm in result.arms:
        assert f"arm/{arm}" in result.phases


@pytest.mark.slow
def test_score_only_runs_on_fixtures_only_store(tmp_path: Path) -> None:
    """Vaastav-era seasons: no players / stats tables, fixtures + results only."""
    import shutil

    data_dir = _score_history_league(tmp_path)
    for table in ("players", "player_status", "player_fixture_stats"):
        shutil.rmtree(data_dir / "staged" / table)
    result = _run_score(data_dir, score_only=True, exp_id="vaas01")
    rps = result.arm_metrics.filter(pl.col("metric") == "rps")
    assert set(rps["arm"].to_list()) == set(result.arms)
    assert rps["value"].null_count() == 0


def test_scoreline_metrics_use_realised_scores(tmp_path: Path) -> None:
    """Regression: metrics were scored against null outcomes.

    ``record_scorelines`` carries null ``actual_home`` / ``actual_away``; the
    join with the realised scores suffixed them ``*_right``, so ``rps`` /
    ``logloss`` / CS Brier used NaN outcomes and every joint log-loss hit the
    probability floor (27.63) for every arm. Check each metric against the
    realised score directly.
    """
    import math

    import numpy as np

    from fplt.backtest.component_eval import (
        _score_actuals,
        _target_fixtures,
        scoreline_fixture_metrics,
    )
    from fplt.data.pit import PITData
    from fplt.models.spec import get_component, load_model_specs

    data_dir = _score_history_league(tmp_path)
    store = DataStore(data_dir)
    as_of = GWKey("2024-25", 2)
    view = PITData(store).view(as_of)
    node = load_model_specs()["dc_layered_v4"].components["score"]
    model = get_component(node.kind)(node)
    model.fit(view)
    scored = scoreline_fixture_metrics(model, view, as_of, store)
    assert scored is not None
    dist = model.predict(view, _target_fixtures(view, as_of))
    order = {int(f): i for i, f in enumerate(dist.fixture_ids.tolist())}
    actuals = _score_actuals(store, as_of)
    joined = scored.join(actuals, on="fixture_id")
    assert joined.height == actuals.height > 0
    for row in joined.iter_rows(named=True):
        pmf = dist.pmf[order[int(row["fixture_id"])]]
        h, a = int(row["actual_home"]), int(row["actual_away"])
        assert row["scoreline_logloss"] == pytest.approx(-math.log(pmf[h, a]))
        assert row["goals_logloss_home"] == pytest.approx(-math.log(pmf.sum(axis=1)[h]))
        assert row["scoreline_logloss"] < 20.0  # not the 1e-12 floor
        p_cs_home = float(pmf[:, 0].sum())
        assert row["brier_cs_home"] == pytest.approx((p_cs_home - (a == 0)) ** 2)
        p_h, p_d = float(np.tril(pmf, -1).sum()), float(np.trace(pmf))
        outcome = (1.0, 1.0) if h > a else ((0.0, 1.0) if h == a else (0.0, 0.0))
        rps = ((p_h - outcome[0]) ** 2 + (p_h + p_d - outcome[1]) ** 2) / 2
        assert row["rps"] == pytest.approx(rps, rel=1e-6)


def test_window_skips_deadlines_with_no_staged_gameweek(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: 2022-23 GW7 has no staged gameweek (all fixtures postponed).

    The league stages GW1-GW3 only; a GW1-GW5 window must score GW1-GW3 and
    skip GW4-GW5 with a warning instead of raising ``KeyError`` in
    ``pit.view``.
    """
    data_dir = _score_history_league(tmp_path)
    with caplog.at_level("WARNING", logger="fplt.backtest.component_experiment"):
        result = _run_score(
            data_dir, score_only=True, exp_id="gap01", window="2024-25:1-5"
        )
    assert sorted(set(result.arm_metrics_by_gw["gw"].to_list())) == [1, 2, 3]
    assert "skipping 2 deadline(s) with no staged gameweek" in caplog.text
    assert "2024-25 gw4" in caplog.text


def test_score_only_requires_score_component(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="score_only requires component 'score'"):
        run_component_experiment(
            _league(tmp_path),
            base="dc_layered_v4",
            component="minutes",
            arms=[{"model.components.minutes.params.logistic_blend": 0.8}],
            window="2024-25:1-1",
            score_only=True,
        )


def test_exp_component_cli_score_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """``--score-only`` reaches the runner: only component-stage rows land."""
    data_dir = _league(tmp_path)
    main(
        [
            "exp",
            "component",
            "--base",
            "dc_layered_v4",
            "--component",
            "score",
            "--arm",
            "model.components.score.params.xi=0.02",
            "--window",
            "2024-25:1-1",
            "--data-dir",
            str(data_dir),
            "--score-only",
        ]
    )
    out = capsys.readouterr().out
    assert "experiment_id=exp_" in out
    (exp_path,) = (data_dir / "experiments").glob("exp=*")
    metrics = pl.read_parquet(exp_path / "results" / "arm_metrics.parquet")
    assert set(metrics["stage"].to_list()) == {"components"}


def test_layered_model_keeps_composite_subclasses() -> None:
    """Regression: arms were built as plain CompositePredictor (A1a anchor lost)."""
    from fplt.backtest.component_experiment import layered_model
    from fplt.models.composite import CompositePredictor
    from fplt.models.ensemble.anchored import AnchoredLayeredPredictor
    from fplt.models.spec import load_model_specs

    specs = load_model_specs()
    spec = specs["dc_layered_anchored_v1"]
    # Python MC so the test does not need the optional fplt-mc wheel.
    spec = spec.model_copy(update={"params": {**spec.params, "mc_backend": "python"}})
    anchored = layered_model(spec)
    assert isinstance(anchored, AnchoredLayeredPredictor)
    assert type(layered_model(specs["dc_layered_v4"])) is CompositePredictor
    with pytest.raises(ValueError, match="layered arm"):
        layered_model(specs["lgbm_direct_v2"])


def test_cached_fit_keys_on_visible_content_not_build(tmp_path: Path) -> None:
    """B6 follow-up: cache keys follow the rows visible at the deadline.

    A later capture (a new curated build) that only adds rows after the
    deadline reuses every slot's fit; a changed row before it refits.
    """
    base = load_model_specs()["dc_layered_v4"]
    spec = base.model_copy(
        update={"params": {**base.params, "n_sims": 40, "mc_backend": "python"}}
    )
    address = FitCacheAddress(lockfile_hash="e" * 64)
    league = builder_league_copy(tmp_path / "league")
    store = DataStore(league)

    def fit_counts() -> tuple[int, int]:
        model = cached_fit_predictor(spec, data_dir=tmp_path / "cache", address=address)
        assert model is not None
        # A fresh store per pass, as a new process on a new build would read.
        model.fit(PITData(DataStore(league)).view(GWKey("2024-25", 1)))
        return sum(model.cache.hits.values()), sum(model.cache.misses.values())

    slots = len(LAYERED_COMPONENT_SLOTS)
    assert fit_counts() == (0, slots)
    _post_deadline_capture(store)
    assert fit_counts() == (slots, 0)
    _pre_deadline_capture(store)
    assert fit_counts() == (0, slots)


def _add_schedule_only_season(store: DataStore, season: str) -> None:
    """One checked GW of ``season``: schedule and score, no player tables."""
    start = datetime(int(season[:4]), 8, 1, tzinfo=UTC)
    deadline = start.replace(day=12, hour=17)
    checked = {"season": [season], "gw": [1], "source": ["fpl_api"]}
    store.write(
        "gameweeks",
        pl.DataFrame(
            {
                **checked,
                "deadline_time": [deadline],
                "finished": [True],
                "data_checked": [True],
                "available_at": [deadline.replace(day=15)],
            }
        ),
    )
    store.write(
        "fixtures",
        pl.DataFrame(
            {
                **checked,
                "fixture_id": [1],
                "team_h_key": [3],
                "team_a_key": [7],
                "kickoff_time": [deadline.replace(day=13)],
                "team_h_score": [4],
                "team_a_score": [0],
                "finished": [True],
                "available_at": [deadline.replace(day=14)],
            }
        ),
    )


@pytest.mark.parametrize("score_only", [False, True])
@pytest.mark.parametrize("old_season", ["2022-23", "2020-21"])
def test_stage1_fits_the_model_walk_forward_fits(
    tmp_path: Path, old_season: str, score_only: bool
) -> None:
    """Stage 1 trains on ``train_window``, so walk-forward hits all its fits.

    Regression (GW16 experiments): stage 1 fitted on every visible season. With
    a two-season control on 2024-25, a season inside the components' own
    four-season default failed the coverage check (2022-23 here); an older one
    (2020-21) was trained on silently.
    """
    data_dir = _league(tmp_path)
    _add_schedule_only_season(DataStore(data_dir), old_season)
    base = "dc_layered_lgbm_minutes_v4_tw2"
    result = run_component_experiment(
        data_dir,
        base=base,
        component="score",
        arms=[{"model.components.score.params.xi": 0.01}],
        window="2024-25:1-1",
        code_sha=_SHA,
        lockfile_hash=_LOCK,
        build_id="build_test",
        experiment_id="exp_20261227T000000Z_window",
        n_sims_override=40,
        host="test",
        submitted_by="test",
        score_only=score_only,
    )
    assert result.cache.misses["score"] == 2
    spec = load_model_specs()[base]
    assert spec.train_window.seasons_back == 2
    model = cached_fit_predictor(
        spec.model_copy(update={"params": {**spec.params, "n_sims": 40}}),
        data_dir=data_dir,
        address=FitCacheAddress(lockfile_hash=_LOCK),
    )
    assert model is not None
    walk_forward(model, PITData(DataStore(data_dir)), [GWKey("2024-25", 1)], steps=1)
    fitted = {"score"} if score_only else set(LAYERED_COMPONENT_SLOTS)
    assert {slot for slot, n in model.cache.hits.items() if n} == fitted
