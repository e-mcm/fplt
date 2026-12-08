"""Unit tests for ``scripts/fit_profile`` (wall clock by region, no profiler)."""

from __future__ import annotations

import inspect
import json
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.types import GWKey
from scripts.fit_profile import (
    DEFAULT_TARGETS,
    REGIONS,
    REMAINDER,
    FitProfile,
    Recorder,
    WrapTarget,
    WrapTargetMissingError,
    cap_n_sims,
    format_profile,
    instrumented,
    main,
    open_source,
    profile_fit_predict,
    resolve_target,
)
from tests.builders import add_declared_sources, build_league

# Cheap spec: no simulation, but it runs the coverage check, PIT reads and the
# PredictionSchema validation, so every region is exercised.
_SPEC = "rolling_mean_v2"
_AS_OF = GWKey("2024-25", 1)


def _originals() -> list[Any]:
    return [resolve_target(t)[2] for t in DEFAULT_TARGETS]


def _current() -> list[Any]:
    return [
        inspect.getattr_static(resolve_target(t)[0], resolve_target(t)[1])
        for t in DEFAULT_TARGETS
    ]


@pytest.fixture(scope="module")
def league_template(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build the synthetic league once per worker."""
    root = tmp_path_factory.mktemp("fit_profile_league")
    add_declared_sources(build_league(DataStore(root)))
    return root


@pytest.fixture
def league(tmp_path: Path, league_template: Path) -> Path:
    """A fresh copy of the synthetic league's data root."""
    dest = tmp_path / "league"
    shutil.copytree(league_template, dest)
    return dest


@pytest.fixture
def fake_module(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """An importable module whose functions call each other by module name."""
    module = types.ModuleType("fit_profile_fake")

    def leaf() -> int:
        return 1

    def inner(depth: int = 0) -> int:
        return module.leaf() + (module.inner(depth - 1) if depth else 0)

    def outer() -> int:
        return module.inner(2) + module.leaf()

    def boom() -> None:
        raise RuntimeError("boom")

    class Base:
        def method(self) -> str:
            return "base"

    class Child(Base):
        pass

    module.__dict__.update(
        leaf=leaf, inner=inner, outer=outer, boom=boom, Base=Base, Child=Child
    )
    monkeypatch.setitem(sys.modules, "fit_profile_fake", module)
    return module


def _fake(qualname: str, region: str | None) -> WrapTarget:
    return WrapTarget("fit_profile_fake", qualname, region)


def test_profile_on_synthetic_league_is_consistent(league: Path) -> None:
    """Regions sum to the total; distinct keys never exceed calls."""
    before = _originals()
    spec = load_model_specs()[_SPEC]
    source, label = open_source(league, None)
    profile = profile_fit_predict(
        spec, source, _AS_OF, 2, source_label=label, warmup=1, repeats=2
    )

    assert profile.spec == _SPEC
    assert profile.as_of == "2024-25 GW1"
    assert profile.horizon == ["2024-25 GW1", "2024-25 GW2"]
    assert len(profile.run_totals) == 2
    assert profile.total == pytest.approx(min(profile.run_totals))
    assert set(profile.regions) == {*REGIONS, REMAINDER}
    for phase in ("fit", "predict", "total"):
        summed = sum(row[phase] for row in profile.regions.values())
        expected = profile.total if phase == "total" else profile.phases[phase]
        assert summed == pytest.approx(expected)
    assert all(v >= 0 for row in profile.regions.values() for v in row.values())
    assert profile.regions["coverage"]["total"] > 0
    assert profile.regions["pandera"]["total"] > 0
    assert profile.regions["reads"]["total"] > 0

    counts = profile.counts
    assert counts["latest"] > 0
    assert 0 < counts["latest_distinct_unscoped"] <= counts["latest_distinct_scoped"]
    assert counts["latest_distinct_scoped"] <= counts["latest"]
    assert counts["pit_table"] >= counts["latest"]
    assert counts["source_reads"] > 0
    assert counts["collect"] > 0
    assert counts["pandera_validations"] > 0
    # One F4 check at fit and one at predict (design §5.2).
    assert counts["coverage_checks"] == 2

    assert sum(t.latest for t in profile.tables) == counts["latest"]
    assert (
        sum(t.latest_distinct for t in profile.tables)
        == (counts["latest_distinct_scoped"])
    )
    assert all(t.latest_distinct <= t.latest for t in profile.tables)
    for fn in profile.functions:
        assert fn.calls == sum(int(v["calls"]) for v in fn.by_region.values())
    collect = next(f for f in profile.functions if f.label == "LazyFrame.collect")
    assert {"coverage", "pandera", "model"} <= set(collect.by_region)
    assert _current() == before, "wrapped functions were not restored"


def test_profile_restores_wrapped_functions_when_the_run_raises(
    league: Path,
) -> None:
    """A failing fit+predict still leaves the library unpatched."""
    before = _originals()
    spec = load_model_specs()[_SPEC]
    source, _ = open_source(league, None)
    with pytest.raises(KeyError, match="2023-24"):
        profile_fit_predict(spec, source, GWKey("2023-24", 1), 1, warmup=0)
    assert _current() == before


def test_instrumented_restores_on_error() -> None:
    """Patched inside the block, restored after an exception."""
    before = _originals()
    inside: list[Any] = []

    def run() -> None:
        with instrumented(Recorder()):
            inside.extend(_current())
            raise RuntimeError("inside")

    with pytest.raises(RuntimeError, match="inside"):
        run()
    assert inside != before
    assert _current() == before


@pytest.mark.parametrize(
    ("target", "reason"),
    [
        (WrapTarget("fplt.no_such_module", "f", None), "module not found"),
        (WrapTarget("fplt.data.pit", "NoSuchView.latest", None), "'NoSuchView'"),
        (WrapTarget("fplt.data.pit", "PITView.no_such", None), "'no_such'"),
        (WrapTarget("fplt.data.pit", "PITView.cache_identity", None), "property"),
    ],
)
def test_missing_target_fails_loudly_before_patching(
    target: WrapTarget, reason: str
) -> None:
    """A renamed library function stops the run and names itself."""
    before = _originals()
    targets = (*DEFAULT_TARGETS, target)
    with (
        pytest.raises(WrapTargetMissingError, match=reason) as info,
        instrumented(Recorder(), targets),
    ):
        pytest.fail("block must not run")
    assert target.qualname in str(info.value)
    assert "DEFAULT_TARGETS" in str(info.value)
    assert info.value.target == target
    assert _current() == before


def test_outermost_region_wins_and_recursion_counts_once(
    fake_module: types.ModuleType,
) -> None:
    """Nested regions charge the outer one; inclusive time is not doubled."""
    targets = (
        _fake("outer", "coverage"),
        _fake("inner", "reads"),
        _fake("leaf", None),
    )
    recorder = Recorder(phase="predict")
    with instrumented(recorder, targets):
        assert fake_module.outer() == 4
        fake_module.leaf()

    assert set(recorder.region_seconds) == {("predict", "coverage")}
    assert recorder.calls[("outer", "model")] == 1
    assert recorder.calls[("inner", "coverage")] == 3
    assert recorder.calls[("leaf", "coverage")] == 4
    assert recorder.calls[("leaf", "model")] == 1
    # Recursive inner: one inclusive interval, inside outer's.
    assert (
        0
        < recorder.seconds[("inner", "coverage")]
        <= (recorder.seconds[("outer", "model")])
    )
    assert recorder.stack == []
    assert fake_module.leaf.__name__ == "leaf"
    assert not hasattr(fake_module.leaf, "__wrapped__")


def test_region_closes_when_the_wrapped_call_raises(
    fake_module: types.ModuleType,
) -> None:
    """An exception inside a region pops it and still records the time."""
    recorder = Recorder()
    with instrumented(recorder, (_fake("boom", "pandera"),)):
        with pytest.raises(RuntimeError, match="boom"):
            fake_module.boom()
        assert recorder.stack == []
    assert recorder.region_seconds[("fit", "pandera")] > 0


def test_inherited_method_is_removed_from_the_subclass_on_restore(
    fake_module: types.ModuleType,
) -> None:
    """Wrapping an inherited method shadows it only for the block."""
    recorder = Recorder()
    with instrumented(recorder, (_fake("Child.method", None),)):
        assert "method" in vars(fake_module.Child)
        assert fake_module.Child().method() == "base"
    assert "method" not in vars(fake_module.Child)
    assert recorder.calls[("Child.method", "model")] == 1


def test_record_latest_without_name_and_by_fails_loudly() -> None:
    """A changed ``latest`` signature raises instead of miscounting."""
    with pytest.raises(WrapTargetMissingError, match="PITView.latest"):
        Recorder().record_latest((object(),), {})


def test_record_latest_reads_keyword_arguments() -> None:
    """``by`` (and ``name``) may be passed by keyword."""
    view = types.SimpleNamespace(cache_identity="scope", cutoff=1)
    recorder = Recorder()
    recorder.record_latest((view,), {"name": "players", "by": ["player_key"]})
    recorder.record_latest((view, "players"), {"by": ["player_key"]})
    assert recorder.latest_keys == {("players", ("player_key",), 1, "scope")}
    assert recorder.latest_unscoped == {("players", ("player_key",), 1)}


def test_profile_rejects_bad_arguments(league: Path) -> None:
    """Non-positive repeats or horizon are errors, not empty reports."""
    spec = load_model_specs()[_SPEC]
    source, _ = open_source(league, None)
    with pytest.raises(ValueError, match="repeats"):
        profile_fit_predict(spec, source, _AS_OF, 1, repeats=0)
    with pytest.raises(ValueError, match="horizon"):
        profile_fit_predict(spec, source, _AS_OF, 0)


def test_cap_n_sims_lowers_nested_components_only() -> None:
    """Every ``n_sims`` above the cap drops; lower or absent values stay."""
    specs = load_model_specs()
    layered = specs["dc_layered_v4"]
    capped = cap_n_sims(layered, 7)

    def sims(spec: Any) -> list[object]:
        found = [spec.params["n_sims"]] if "n_sims" in spec.params else []
        for child in spec.components.values():
            found += sims(child)
        return found

    assert sims(layered), "fixture spec must declare n_sims"
    assert all(value == 7 for value in sims(capped))
    assert sims(cap_n_sims(layered, 10**9)) == sims(layered)
    plain = specs[_SPEC]
    assert cap_n_sims(plain, 7) is plain


def test_open_source_requires_staged_tables_or_a_build(tmp_path: Path) -> None:
    """A data dir with nothing staged fails with the path in the message."""
    with pytest.raises(FileNotFoundError, match="staged"):
        open_source(tmp_path, None)
    with pytest.raises(FileNotFoundError):
        open_source(tmp_path, "no-such-build")


def test_format_profile_renders_regions_counts_and_tables(league: Path) -> None:
    """The text report names every region, count and (optionally) table."""
    spec = load_model_specs()[_SPEC]
    source, label = open_source(league, None)
    profile = profile_fit_predict(spec, source, _AS_OF, 1, source_label=label)
    text = format_profile(profile, per_table=True)
    for word in (*REGIONS, REMAINDER, "total", "PITView.latest", "players"):
        assert word in text
    assert "distinct (table, by, cutoff, scope)" in text
    assert "players" not in format_profile(profile).split("wrapped functions")[1]


def test_format_profile_survives_an_empty_profile() -> None:
    """A zero-length run renders instead of dividing by zero."""
    zero = {"fit": 0.0, "predict": 0.0, "total": 0.0}
    profile = FitProfile(
        spec="x",
        as_of="2024-25 GW1",
        horizon=[],
        source="",
        warmup=0,
        run_totals=[0.0],
        phases={"fit": 0.0, "predict": 0.0},
        total=0.0,
        regions={region: dict(zero) for region in (*REGIONS, REMAINDER)},
        counts=dict.fromkeys(
            (
                "latest",
                "latest_distinct_scoped",
                "latest_distinct_unscoped",
                "pit_table",
                "source_reads",
                "collect",
                "pandera_validations",
                "coverage_checks",
            ),
            0,
        ),
        functions=[],
        tables=[],
    )
    assert "0.0%" in format_profile(profile)


def test_main_prints_json_and_text(
    league: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI emits a JSON report or the plain-text tables."""
    common = [_SPEC, "--season", "2024-25", "--gw", "1", "--horizon", "2"]
    common += ["--data-dir", str(league), "--warmup", "0", "--n-sims", "5"]
    assert main([*common, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["spec"] == _SPEC
    assert set(payload["regions"]) == {*REGIONS, REMAINDER}
    assert payload["counts"]["latest"] > 0
    assert payload["tables"]

    assert main([*common, "--per-table"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"fit-profile {_SPEC}")
    assert "table" in out


def test_main_reports_a_missing_spec_or_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Unknown spec or empty data dir exit 2 with a message on stderr."""
    args = ["--season", "2024-25", "--gw", "1", "--data-dir", str(tmp_path)]
    assert main(["no_such_spec", *args]) == 2
    assert "no_such_spec" in capsys.readouterr().err
    assert main([_SPEC, *args]) == 2
    assert "staged" in capsys.readouterr().err
