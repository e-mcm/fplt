"""CLI chain for experiments on the tiny-world season (fail-loud plan, D2).

``experiment.yml`` runs ``fplt exp run <spec> --validate-only`` before
pulling any data, then ``fplt exp run <spec>``, whose first step is the E1
power preflight (``fplt.backtest.power_gate``). These tests drive both
through ``fplt.cli.main`` with a small EvalSpec on ``TINY_SEASON``:

- a window as short as the tiny world is refused by ``--validate-only``;
- a valid spec passes ``--validate-only`` and the power preflight, and the
  run reaches ``submit_batch`` (stubbed: the first compute step);
- an underpowered gate exits 1 with ``UnderpoweredExperimentError`` before
  ``submit_batch``.

Five gameweeks cannot give a real power estimate (it comes from earlier
backtests of the arms on the window), so ``window_power_estimate`` is mocked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from fplt.backtest.power import PowerEstimate
from fplt.backtest.power_gate import UnderpoweredExperimentError
from fplt.cli import main
from fplt.settings import get_settings
from tests.builders_e2e import E2E_MODEL
from tests.tiny_world import DEADLINES, TINY_SEASON

pytestmark = pytest.mark.slow

_BLEND = "components.minutes.params.logistic_blend"
# configs/loop.yaml stage1_min_gws: a valid window needs >= 8 paired GWs.
_VALID_TO_GW = 8
_TINY_LAST_GW = max(DEADLINES)


class _ReachedSubmitError(RuntimeError):
    """Raised by the ``submit_batch`` stub: preflight passed, compute next."""


def _cli(argv: list[str]) -> int:
    """Run ``fplt <argv>`` in-process and return its exit code."""
    try:
        main(argv)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
    return 0


def _write_eval(folder: Path, *, to_gw: int) -> Path:
    """Write a minutes-slot EvalSpec on ``TINY_SEASON`` GW1..``to_gw``."""
    payload: dict[str, Any] = {
        "name": f"tiny_world_gw{to_gw}_ab",
        "kind": "config",
        "question": "Does a stronger logistic minutes blend help?",
        "change": {
            "lever": "hyperparam",
            "orientation": "opt_in",
            "slot": "minutes",
            "diff": [_BLEND],
        },
        "control": E2E_MODEL,
        "treatment": {"base": E2E_MODEL, "patch": {_BLEND: 0.8}},
        "window": {
            "seasons": [TINY_SEASON],
            "from_gw": 1,
            "to_gw": to_gw,
            "modes": ["walk_forward"],
        },
        "suites": {"prediction": True, "components": True, "steps": 1},
        "gates": {"min_coverage": 0.5},
        "gate": {
            "metric": "rmse",
            "min_effect": 0.002,
            "guardrails": [{"metric": "log_60", "max_worsening": 0.001}],
        },
    }
    path = folder / f"{payload['name']}.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def _configure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, detectable: float
) -> tuple[Path, list[dict[str, object]]]:
    """Point the CLI at an empty data dir; mock estimates and submit.

    Returns:
        The EvalSpec path and the recorded ``window_power_estimate`` calls.
    """
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    get_settings.cache_clear()
    calls: list[dict[str, object]] = []

    def estimate(data_dir: Path, **kwargs: object) -> PowerEstimate:
        calls.append({"data_dir": data_dir, **kwargs})
        return PowerEstimate(
            metric=str(kwargs["metric"]),
            source="paired",
            n_gw=_VALID_TO_GW,
            sd_diff=0.01,
            se=0.0035,
            detectable_effect=detectable,
            alpha=0.05,
            power=0.8,
        )

    def submit(*args: object, **kwargs: object) -> object:
        raise _ReachedSubmitError

    monkeypatch.setattr("fplt.backtest.power_gate.window_power_estimate", estimate)
    monkeypatch.setattr("fplt.backtest.exp_run.submit_batch", submit)
    return _write_eval(tmp_path, to_gw=_VALID_TO_GW), calls


def test_cli_exp_validate_only_refuses_a_tiny_world_window(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Five GWs cannot test an arm: refused from config, before any data."""
    spec = _write_eval(tmp_path, to_gw=_TINY_LAST_GW)
    assert _cli(["exp", "run", str(spec), "--validate-only"]) == 1
    err = capsys.readouterr().err
    assert "spec invalid" in err
    assert f"has {_TINY_LAST_GW} GW(s) but stage 1 needs >= 8 paired GWs" in err


def test_cli_exp_valid_spec_passes_validate_only_and_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """validate-only prints spec_ok; preflight passes and submit is reached."""
    spec, calls = _configure(tmp_path, monkeypatch, detectable=0.0005)

    assert _cli(["exp", "run", str(spec), "--validate-only"]) == 0
    assert f"spec_ok={spec} kind=evalspec slot=minutes" in capsys.readouterr().out
    assert calls == [], "--validate-only must read no data"

    with pytest.raises(_ReachedSubmitError):
        main(["exp", "run", str(spec)])
    assert [call["metric"] for call in calls] == ["rmse", "log_60"]
    for call in calls:
        assert call["data_dir"] == tmp_path / "data"
        assert call["seasons"] == [TINY_SEASON]
        assert (call["from_gw"], call["to_gw"]) == (1, _VALID_TO_GW)


def test_cli_exp_preflight_refuses_an_underpowered_gate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Detectable effect above min_effect and the margin: exit 1, no submit."""
    spec, calls = _configure(tmp_path, monkeypatch, detectable=0.01)

    assert _cli(["exp", "run", str(spec), "--validate-only"]) == 0
    capsys.readouterr()

    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "run", str(spec)])
    assert excinfo.value.code == 1
    assert isinstance(excinfo.value.__cause__, UnderpoweredExperimentError)
    err = capsys.readouterr().err
    assert "cannot pass its gate on this window" in err
    assert "gate min_effect 0.002" in err
    assert "guardrail log_60 max_worsening 0.001" in err
    assert [call["metric"] for call in calls] == ["rmse", "log_60"]
    assert not (tmp_path / "data" / "experiments").exists()
