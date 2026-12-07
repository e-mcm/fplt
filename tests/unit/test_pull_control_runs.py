"""Tests for ``fplt exp pull-control-runs`` (power gate runs in GHA).

rclone is emulated against local directories (as in test_pull_experiments),
so these tests need no binary and no network. The "lab" is a data root whose
``runs/`` and ``catalog/`` hold what ``fplt backtest`` would have pushed.
"""

from __future__ import annotations

import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from fplt.backtest.power import window_power_estimate
from fplt.backtest.power_gate import (
    NoPowerEstimateError,
    UnderpoweredExperimentError,
    eval_window_estimator,
    require_gate_power,
)
from fplt.cli import main
from fplt.data import remote as remote_mod
from fplt.data.remote import Remote, RemoteError
from fplt.data.store import DataStore
from fplt.loop.ideas import load_proposal_spec
from fplt.loop.proposal_run import require_proposal_power
from fplt.schemas.manifests import AsOfDeadline
from fplt.store import Store
from fplt.store import pull_experiments as pull_experiments_mod
from fplt.store.catalog import (
    catalog_inbox_dir,
    read_runs_catalog,
    rebuild_runs_catalog,
)
from fplt.store.experiment_submit import load_eval_ref
from fplt.store.pull_control_runs import (
    PowerRunTargets,
    power_run_targets,
    pull_control_runs,
)
from fplt.store.runs import RunWriter, run_dir

_ROOT = Path(__file__).resolve().parents[2]
_PROPOSAL = _ROOT / "configs/experiments/proposals/cs_only_player_rmse_ab.yaml"
_SEASON = "2024-25"
_TS = datetime(2026, 11, 1, tzinfo=UTC)
_TARGETS = PowerRunTargets(("ctrl", "trt"), (_SEASON,))


def _fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
    """Emulate ``rclone copy SRC DEST --immutable`` on local paths."""
    assert args[0] == "copy"
    src, dest = Path(args[1]), Path(args[2])
    if not src.exists():
        raise RemoteError("directory not found")
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        target = dest / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != path.read_bytes():
                raise RemoteError(f"immutable: {target} differs")
            continue
        shutil.copy2(path, target)


@pytest.fixture(autouse=True)
def _local_rclone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", _fake_rclone)


@pytest.fixture
def lab_local(tmp_path: Path) -> tuple[Path, Remote, Path]:
    lab_dir, local = tmp_path / "lab", tmp_path / "local"
    lab_dir.mkdir()
    local.mkdir()
    return lab_dir, Remote(target=str(lab_dir), kind="lab", env={}), local


def _predictions(model_id: str, gws: list[int], error: float) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for gw in gws:
        for player in (1, 2):
            rows.append(
                {
                    "model_id": model_id,
                    "run_kind": "adhoc",
                    "as_of_season": _SEASON,
                    "as_of_gw": gw,
                    "target_season": _SEASON,
                    "target_gw": gw,
                    "horizon": 1,
                    "player_key": player,
                    "position": "MID",
                    "fixture_id": gw * 10,
                    # Error grows with the GW so the per-GW loss has spread.
                    "xpts": float(player) + error * gw * player,
                }
            )
    return pl.DataFrame(rows)


def _run(
    root: Path,
    *,
    label: str = "ctrl",
    mode: str = "backtest",
    run_type: str = "predict",
    season: str = _SEASON,
    gws: tuple[int, ...] = (1, 2, 3),
    error: float = 1.0,
) -> str:
    with RunWriter(
        root,
        kind="adhoc",
        mode=mode,  # type: ignore[arg-type]
        run_type=run_type,  # type: ignore[arg-type]
        spec_hash="a" * 64,
        spec_label=label,
        model_id=f"m_{label}",
        as_of=[AsOfDeadline(season=season, gw=gw, deadline_utc=_TS) for gw in gws],
        horizon=1,
        code_sha="abc",
        code_dirty=False,
        lockfile_hash="b" * 64,
        host="test",
        raw_manifest_hash="c" * 64,
        staged_digests={},
        started_at=_TS,
        auto_build_id=False,
    ) as writer:
        writer.write_parquet(
            "predictions/player_fixture.parquet",
            _predictions(f"m_{label}", list(gws), error),
        )
    return writer.run_id


def _outcomes(root: Path, gws: list[int]) -> None:
    rows = [
        {
            "season": _SEASON,
            "gw": gw,
            "fixture_id": gw * 10,
            "player_key": player,
            "team_key": 3,
            "pts": player,
            "minutes": 90,
            "goals": 0,
            "assists": 0,
            "clean_sheets": 0,
            "available_at": _TS,
            "schema_version": 1,
            "source": "test",
        }
        for gw in gws
        for player in (1, 2)
    ]
    DataStore(root).write("player_fixture_outcomes", pl.DataFrame(rows))


# --- power_run_targets ------------------------------------------------------


def _eval_yaml(tmp_path: Path, *, gate: bool, min_effect: float = 0.002) -> Path:
    payload: dict[str, Any] = {
        "name": "pull_ab",
        "kind": "config",
        "question": "Does the lever help?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "allow_multi_lever": True,
            "slot": "minutes",
            "diff": ["components.minutes.params.logistic_blend"],
        },
        "control": "dc_layered_v4",
        "treatment": "dc_layered_v2",
        "window": {
            "seasons": ["2023-24", _SEASON],
            "from_gw": 1,
            "to_gw": 19,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {"min_coverage": 0.5},
    }
    if gate:
        payload["gate"] = {"metric": "rmse", "min_effect": min_effect}
    path = tmp_path / "pull_ab.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_targets_for_a_gated_evalspec_are_both_arms_on_the_window(
    tmp_path: Path,
) -> None:
    targets = power_run_targets(str(_eval_yaml(tmp_path, gate=True)))
    assert targets == PowerRunTargets(
        ("dc_layered_v4", "dc_layered_v2"), ("2023-24", _SEASON)
    )
    by_stem = power_run_targets("pull_ab", evals_dir=tmp_path)
    assert by_stem == targets


def test_targets_for_an_ungated_evalspec_are_empty(tmp_path: Path) -> None:
    assert power_run_targets(str(_eval_yaml(tmp_path, gate=False))) == (
        PowerRunTargets()
    )


def test_targets_for_a_proposal_are_the_base_model_on_the_primary_window() -> None:
    targets = power_run_targets(str(_PROPOSAL))
    assert targets == PowerRunTargets(("dc_layered_nocs_v1",), (_SEASON,))


def test_targets_for_a_proposal_without_a_per_gw_metric_are_empty(
    tmp_path: Path,
) -> None:
    payload = yaml.safe_load(_PROPOSAL.read_text(encoding="utf-8"))
    payload["gates"]["primary"]["metric"] = "season_points"
    path = tmp_path / "season_points.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert power_run_targets(str(path)) == PowerRunTargets()


def test_targets_for_a_missing_spec_raise(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        power_run_targets("no_such_spec", evals_dir=tmp_path)


# --- pull_control_runs ------------------------------------------------------


def test_pull_selects_what_the_estimate_reads(
    lab_local: tuple[Path, Remote, Path],
) -> None:
    lab_dir, lab, local = lab_local
    ctrl = _run(lab_dir)
    trt = _run(lab_dir, label="trt")
    _run(lab_dir, label="other")
    _run(lab_dir, mode="live")
    _run(lab_dir, season="2023-24")
    _run(lab_dir, run_type="eval")

    result = pull_control_runs(local, lab, _TARGETS)

    assert result == tuple(sorted([ctrl, trt]))
    pulled = sorted(p.name for p in (local / "runs").iterdir())
    assert pulled == sorted(f"run={r}" for r in (ctrl, trt))
    for run_id in (ctrl, trt):
        assert (run_dir(local, run_id) / "_SUCCESS").is_file()
        assert (run_dir(local, run_id) / "predictions/player_fixture.parquet").is_file()
        # The remote inbox file is copied byte for byte (a later push is a no-op).
        name = f"run={run_id}.parquet"
        assert (catalog_inbox_dir(local) / name).read_bytes() == (
            catalog_inbox_dir(lab_dir) / name
        ).read_bytes()
    catalog = Store(local).runs(run_type="predict")
    assert sorted(catalog["run_id"].to_list()) == sorted([ctrl, trt])


def test_pull_is_idempotent(lab_local: tuple[Path, Remote, Path]) -> None:
    lab_dir, lab, local = lab_local
    run_id = _run(lab_dir)
    first = pull_control_runs(local, lab, _TARGETS)
    second = pull_control_runs(local, lab, _TARGETS)
    assert first == second == (run_id,)
    remote = sorted(
        p.relative_to(lab_dir) for p in (lab_dir / "runs").rglob("*") if p.is_file()
    )
    mirrored = sorted(
        p.relative_to(local) for p in (local / "runs").rglob("*") if p.is_file()
    )
    assert mirrored == remote  # the whole run folder, nothing else


def test_pull_writes_inbox_rows_for_compacted_remote_rows(
    lab_local: tuple[Path, Remote, Path],
) -> None:
    lab_dir, lab, local = lab_local
    run_id = _run(lab_dir)
    rebuild_runs_catalog(lab_dir)  # compacts runs.parquet and clears the inbox
    assert not catalog_inbox_dir(lab_dir).exists()

    result = pull_control_runs(local, lab, _TARGETS)

    assert result == (run_id,)
    assert (catalog_inbox_dir(local) / f"run={run_id}.parquet").is_file()
    assert read_runs_catalog(local)["spec_label"].to_list() == ["ctrl"]


def test_pull_skips_listed_runs_missing_or_incomplete_in_the_lab(
    lab_local: tuple[Path, Remote, Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    lab_dir, lab, local = lab_local
    gone = _run(lab_dir)
    partial = _run(lab_dir, gws=(4, 5))
    kept = _run(lab_dir, gws=(6, 7))
    stray = _run(lab_dir, gws=(8, 9))
    shutil.rmtree(run_dir(lab_dir, gone))
    shutil.rmtree(run_dir(lab_dir, stray))
    run_dir(local, stray).mkdir(parents=True)
    (run_dir(local, stray) / "note.txt").write_text("local", encoding="utf-8")
    (run_dir(lab_dir, partial) / "_SUCCESS").unlink()

    with caplog.at_level(logging.WARNING, logger="fplt.store.pull_control_runs"):
        result = pull_control_runs(local, lab, _TARGETS)

    assert result == (kept,)
    assert f"run {gone} is in the lab catalog but not in runs/" in caplog.text
    assert f"run {partial} has no _SUCCESS in the lab; skipped" in caplog.text
    assert not run_dir(local, gone).exists()  # no empty folder left behind
    assert (run_dir(local, stray) / "note.txt").is_file()  # local files are kept
    assert not (catalog_inbox_dir(local) / f"run={partial}.parquet").exists()
    assert read_runs_catalog(local)["run_id"].to_list() == [kept]


def test_pull_with_no_lab_catalog_or_an_empty_one_pulls_nothing(
    lab_local: tuple[Path, Remote, Path],
) -> None:
    lab_dir, lab, local = lab_local
    assert pull_control_runs(local, lab, _TARGETS) == ()
    (lab_dir / "catalog").mkdir()
    (lab_dir / "catalog" / "README").write_text("x", encoding="utf-8")
    assert pull_control_runs(local, lab, _TARGETS) == ()
    assert not (local / "runs").exists()


def test_pull_with_empty_targets_never_calls_the_remote(
    lab_local: tuple[Path, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _lab_dir, lab, local = lab_local

    def boom(args: list[str], *, env: dict[str, str]) -> None:
        raise AssertionError("no transfer expected")

    monkeypatch.setattr(remote_mod, "_rclone", boom)
    assert pull_control_runs(local, lab, PowerRunTargets()) == ()
    assert pull_control_runs(local, lab, PowerRunTargets(("ctrl",), ())) == ()


def test_pull_propagates_other_remote_errors(
    lab_local: tuple[Path, Remote, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lab_dir, lab, local = lab_local
    _run(lab_dir)

    def flaky(args: list[str], *, env: dict[str, str]) -> None:
        if "/runs/" in args[1]:
            raise RemoteError("access denied")
        _fake_rclone(args, env=env)

    monkeypatch.setattr(remote_mod, "_rclone", flaky)
    with pytest.raises(RemoteError, match="access denied"):
        pull_control_runs(local, lab, _TARGETS)


def test_pulled_runs_give_the_power_estimate_a_fresh_runner_lacked(
    lab_local: tuple[Path, Remote, Path],
) -> None:
    lab_dir, lab, local = lab_local
    _outcomes(local, [1, 2, 3])  # the curated build the workflow pulls first
    _run(lab_dir)
    _run(lab_dir, label="trt", error=0.5)
    window: dict[str, Any] = {"seasons": [_SEASON], "from_gw": 1, "to_gw": 3}

    before = window_power_estimate(local, control="ctrl", treatment="trt", **window)
    pull_control_runs(local, lab, _TARGETS)
    after = window_power_estimate(local, control="ctrl", treatment="trt", **window)

    assert before is None
    assert after is not None
    assert after.source == "paired"
    assert after.n_gw == 3


def test_the_gha_power_gate_refuses_before_the_pull_and_checks_after_it(
    lab_local: tuple[Path, Remote, Path], tmp_path: Path
) -> None:
    """experiment.yml order: build pull, pull-control-runs, then the gate (E2)."""
    lab_dir, lab, local = lab_local
    _outcomes(local, [1, 2, 3])
    _run(lab_dir, label="dc_layered_v4")
    _run(lab_dir, label="dc_layered_v2", error=0.5)
    # A min_effect far above any detectable effect: the gate resolves.
    spec = load_eval_ref(str(_eval_yaml(tmp_path, gate=True, min_effect=10.0)))

    with pytest.raises(NoPowerEstimateError, match="no rmse power estimate"):
        require_gate_power(spec, eval_window_estimator(spec, local))
    pulled = pull_control_runs(
        local, lab, power_run_targets(str(tmp_path / "pull_ab.yaml"))
    )

    assert len(pulled) == 2
    assert require_gate_power(spec, eval_window_estimator(spec, local)) == []


def test_the_gha_proposal_gate_refuses_before_the_pull_and_passes_after_it(
    lab_local: tuple[Path, Remote, Path],
) -> None:
    """Same order for a proposal: the run-time check requires an estimate (E5)."""
    lab_dir, lab, local = lab_local
    _outcomes(local, [1, 2, 3])
    # Tiny, steady per-GW losses: rough_size 0.01 is well above the bound.
    _run(lab_dir, label="dc_layered_nocs_v1", error=0.0001)
    proposal = load_proposal_spec(_PROPOSAL)

    with pytest.raises(UnderpoweredExperimentError, match="no power estimate"):
        require_proposal_power(proposal, _PROPOSAL.stem, local)
    pulled = pull_control_runs(local, lab, power_run_targets(str(_PROPOSAL)))

    assert len(pulled) == 1
    require_proposal_power(proposal, _PROPOSAL.stem, local)  # no raise


# --- CLI --------------------------------------------------------------------


def test_cli_pulls_for_the_spec_and_prints_a_summary(
    lab_local: tuple[Path, Remote, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    lab_dir, lab, local = lab_local
    run_id = _run(lab_dir, label="dc_layered_v4")
    spec = _eval_yaml(tmp_path, gate=True)
    monkeypatch.setattr(pull_experiments_mod, "require_lab_remote", lambda: lab)

    args = ["pull_ab", "--evals-dir", str(tmp_path), "--data-dir", str(local)]
    main(["exp", "pull-control-runs", *args])

    out = capsys.readouterr().out
    assert "labels=['dc_layered_v4', 'dc_layered_v2']" in out
    assert "seasons=['2023-24', '2024-25']" in out
    assert f"runs=['{run_id}']" in out
    assert run_dir(local, run_id).is_dir()
    assert spec.is_file()


def test_cli_exits_1_when_the_lab_is_not_configured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _eval_yaml(tmp_path, gate=True)  # conftest strips every FPLT_* variable
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "data"))
    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "pull-control-runs", "pull_ab", "--evals-dir", str(tmp_path)])
    assert excinfo.value.code == 1
    assert "FPLT_LAB_BUCKET" in capsys.readouterr().err
