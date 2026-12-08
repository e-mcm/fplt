"""Production input gate: coverage recorded, degraded alert once, optional fail.

Regression for A0: every production curate build lacked six required tables
and curate only logged a warning, so the deployed model silently differed
from the evaluated one.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from urllib.request import Request

import pytest
from pydantic import ValidationError

from fplt.automation import input_coverage as ic
from fplt.automation.input_coverage import (
    InputCoverageConfig,
    InputCoverageError,
    check_build_inputs,
    compute_input_coverage,
    format_coverage_alert,
    load_coverage_status,
    load_input_coverage_config,
    should_alert,
)
from fplt.data.remote import Remote
from fplt.schemas.manifests import (
    BuildManifest,
    BuildTableEntry,
    InputCoverage,
    InputCoverageStatus,
    TableCoverage,
)

_NOW = datetime(2026, 12, 4, 15, 0, tzinfo=UTC)


def _manifest(tables: dict[str, int], build_id: str = "b" * 8) -> BuildManifest:
    return BuildManifest(
        build_id=build_id,
        created_at=_NOW,
        staging_version=2,
        code_sha="x",
        raw_manifest_hash="h",
        raw_cutoff=_NOW,
        tables={
            name: BuildTableEntry(sha="s", rows=rows, schema_hash="h")
            for name, rows in tables.items()
        },
    )


class _Posts:
    def __init__(self) -> None:
        self.bodies: list[str] = []

    def __call__(self, request: Request) -> object:
        data = request.data
        assert isinstance(data, bytes)
        self.bodies.append(data.decode("utf-8"))
        return object()


# --- schema ---------------------------------------------------------------


def test_input_coverage_derives_missing_and_degraded() -> None:
    cov = InputCoverage.from_tables(
        {
            "match_odds": TableCoverage(rows=0, min_rows=1),
            "fixtures": TableCoverage(rows=380, min_rows=1),
            "player_injuries": TableCoverage(rows=5, min_rows=10),
        }
    )
    assert cov.missing == ["match_odds", "player_injuries"]
    assert cov.degraded is True
    assert InputCoverage.from_tables({}).degraded is False
    # Round-trips and rejects a manifest that hides a missing input.
    assert InputCoverage.model_validate_json(cov.model_dump_json()) == cov
    with pytest.raises(ValidationError, match="must match tables"):
        InputCoverage(
            tables={"match_odds": TableCoverage(rows=0, min_rows=1)},
            missing=[],
            degraded=False,
        )


# --- config ---------------------------------------------------------------


def test_repo_config_fails_on_missing_inputs() -> None:
    """Production fails curate on a missing input since the F6 gate (step 30)."""
    cfg = load_input_coverage_config()
    assert cfg.on_missing == "fail"
    assert cfg.default_min_rows == 1


def test_config_validation(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_input_coverage_config(tmp_path / "absent.yaml")
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_input_coverage_config(bad)
    with pytest.raises(ValidationError, match="unknown staged tables"):
        InputCoverageConfig(extra_required=["nope"])
    with pytest.raises(ValidationError, match="unknown staged tables"):
        InputCoverageConfig(min_rows={"nope": 3})
    with pytest.raises(ValidationError, match=">= 1"):
        InputCoverageConfig(min_rows={"match_odds": 0})
    cfg = InputCoverageConfig(extra_required=["teams", "teams", "fixtures"])
    assert cfg.extra_required == ["fixtures", "teams"]


def test_compute_uses_floors_and_extra_required() -> None:
    cfg = InputCoverageConfig(min_rows={"match_odds": 100}, extra_required=["teams"])
    cov = compute_input_coverage(
        {"match_odds": 40, "fixtures": 10}, {"match_odds", "fixtures"}, cfg
    )
    assert sorted(cov.tables) == ["fixtures", "match_odds", "teams"]
    assert cov.tables["match_odds"].min_rows == 100
    assert cov.missing == ["match_odds", "teams"]


# --- alert once -----------------------------------------------------------


def _status(missing_rows: dict[str, int]) -> InputCoverageStatus:
    cov = InputCoverage.from_tables(
        {n: TableCoverage(rows=r, min_rows=1) for n, r in missing_rows.items()}
    )
    return InputCoverageStatus(
        build_id="a", checked_at=_NOW, on_missing="degraded", coverage=cov
    )


def test_should_alert_only_on_new_missing_set() -> None:
    degraded = _status({"match_odds": 0}).coverage
    assert should_alert(None, degraded) is True
    assert should_alert(_status({"match_odds": 0}), degraded) is False
    assert should_alert(_status({"fixtures": 0}), degraded) is True
    healthy = _status({"match_odds": 3}).coverage
    assert should_alert(_status({"match_odds": 0}), healthy) is False


def test_alert_body_lists_each_missing_table() -> None:
    body = format_coverage_alert("abc", _status({"match_odds": 0}).coverage)
    assert "abc is DEGRADED" in body
    assert "- match_odds: rows=0 (min 1)" in body


# --- check_build_inputs ---------------------------------------------------


def test_check_build_inputs_records_alerts_once_and_pushes(tmp_path: Path) -> None:
    data = tmp_path / "data"
    bucket = tmp_path / "bucket"
    remote = Remote(target=str(bucket), kind="data", env={})
    posts = _Posts()
    required = {"fixtures", "match_odds", "player_injuries"}
    cfg = InputCoverageConfig()
    first = check_build_inputs(
        data,
        _manifest({"fixtures": 10}),
        ntfy_url="https://ntfy.invalid/t",
        remote=remote,
        config=cfg,
        required=required,
        now=_NOW,
        post=posts,
    )
    assert first is not None
    assert first.coverage.missing == ["match_odds", "player_injuries"]
    assert len(posts.bodies) == 1
    assert "production-inputs-missing" in posts.bodies[0]
    pushed = json.loads(
        (bucket / "status" / "curated" / "input_coverage.json").read_text("utf-8")
    )
    assert pushed["coverage"]["degraded"] is True
    assert load_coverage_status(data) == first

    # Next 15-minute run, same gap, new build: no second alert.
    second = check_build_inputs(
        data,
        _manifest({"fixtures": 11}, build_id="c" * 8),
        ntfy_url="https://ntfy.invalid/t",
        remote=remote,
        config=cfg,
        required=required,
        now=_NOW,
        post=posts,
    )
    assert second is not None
    assert len(posts.bodies) == 1
    assert load_coverage_status(data) == second

    # Inputs arrive: healthy, no alert; a later new gap alerts again.
    check_build_inputs(
        data,
        _manifest({"fixtures": 11, "match_odds": 9, "player_injuries": 4}),
        ntfy_url="https://ntfy.invalid/t",
        config=cfg,
        required=required,
        now=_NOW,
        post=posts,
    )
    assert len(posts.bodies) == 1
    check_build_inputs(
        data,
        _manifest({"fixtures": 11, "match_odds": 9}),
        ntfy_url="https://ntfy.invalid/t",
        config=cfg,
        required=required,
        now=_NOW,
        post=posts,
    )
    assert len(posts.bodies) == 2
    assert "player_injuries" in posts.bodies[1]


def test_check_build_inputs_unchanged_status_not_rewritten(tmp_path: Path) -> None:
    kwargs = {
        "ntfy_url": None,
        "config": InputCoverageConfig(),
        "required": {"fixtures"},
        "now": _NOW,
    }
    check_build_inputs(tmp_path, _manifest({"fixtures": 1}), **kwargs)  # type: ignore[arg-type]
    path = ic.status_path(tmp_path)
    path.write_text(path.read_text("utf-8").replace("\n", "\n "), encoding="utf-8")
    marker = path.read_text("utf-8")
    later = {**kwargs, "now": datetime(2026, 12, 5, tzinfo=UTC)}
    check_build_inputs(tmp_path, _manifest({"fixtures": 1}), **later)  # type: ignore[arg-type]
    assert path.read_text("utf-8") == marker


def test_check_build_inputs_fail_mode_raises_after_recording(tmp_path: Path) -> None:
    with pytest.raises(InputCoverageError, match="match_odds"):
        check_build_inputs(
            tmp_path,
            _manifest({"fixtures": 1}),
            ntfy_url=None,
            config=InputCoverageConfig(on_missing="fail"),
            required={"fixtures", "match_odds"},
            now=_NOW,
        )
    status = load_coverage_status(tmp_path)
    assert status is not None
    assert status.on_missing == "fail"


def test_check_build_inputs_uses_production_specs_and_survives_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(
        "fplt.automation.input_coverage.production_required_tables",
        lambda: {"fixtures"},
    )
    status = check_build_inputs(tmp_path, _manifest({"fixtures": 2}), ntfy_url=None)
    assert status is not None
    assert status.coverage.degraded is False
    assert status.on_missing == "fail"  # committed YAML (F6, step 30)

    def boom() -> set[str]:
        raise KeyError("spec")

    monkeypatch.setattr(
        "fplt.automation.input_coverage.production_required_tables", boom
    )
    with caplog.at_level("WARNING"):
        assert (
            check_build_inputs(tmp_path, _manifest({"teams": 1}), ntfy_url=None) is None
        )
    assert "could not compute required tables" in caplog.text


def test_cli_data_curate_input_coverage_error_exits_1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fplt.cli import main

    def boom(*_a: object, **_k: object) -> object:
        raise InputCoverageError("lacks match_odds")

    monkeypatch.setattr("fplt.automation.curate.run_curate", boom)
    with pytest.raises(SystemExit) as exc:
        main(["data", "curate", "--data-dir", str(tmp_path)])
    assert exc.value.code == 1


def test_production_required_tables_are_the_declared_sources() -> None:
    """Regression (bug kind ``meaning``, step 30): ``required_tables`` names
    tables no live build has (kind ``can_read``), so ``on_missing: fail``
    over it failed every curate. Production specs read only what they
    declare."""
    from fplt.automation.input_coverage import production_required_tables
    from fplt.store.fingerprint import PLANNER_AND_OUTCOME_TABLES

    tables = production_required_tables()
    assert PLANNER_AND_OUTCOME_TABLES <= tables
    assert {"match_odds", "player_transfers"} <= tables
    for absent in (
        "understat_player_matches",
        "understat_team_matches",
        "player_injuries",
        "competition_fixtures",
    ):
        assert absent not in tables


def test_production_required_tables_fall_back_for_undeclared_specs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fplt.automation.input_coverage import production_required_tables
    from fplt.automation.ops_data import tables_for_slate
    from fplt.automation.production import load_production_ops

    monkeypatch.setattr(
        "fplt.models.data_sources.resolved_data_sources", lambda _spec: {}
    )
    assert production_required_tables() == tables_for_slate(load_production_ops())
