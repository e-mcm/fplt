"""ops-tick applies the F6 slate gate per checkpoint (design §5.2, step 30)."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from fplt.automation import ops_tick
from fplt.automation.checkpoints import NoPlanAlarm
from fplt.automation.ops_tick import run_ops_tick
from fplt.automation.production import ProductionOps
from fplt.automation.slate_gate import GateResult, LineGateFailure, SlateInputError
from fplt.data.coverage import MissingDataError
from fplt.settings import Settings, get_settings
from fplt.types import GWKey
from tests.unit.test_ops_tick_checkpoints import (
    _DEADLINE,  # pyright: ignore[reportPrivateUsage]
    _league,  # pyright: ignore[reportPrivateUsage]
    _patch_tick_deps,  # pyright: ignore[reportPrivateUsage]
    _seed_done,  # pyright: ignore[reportPrivateUsage]
    _tiny_ops,  # pyright: ignore[reportPrivateUsage]
)

_KEY = GWKey("2024-25", 3)
_GAP = MissingDataError("match_odds", "(rows)", "2024-25", 3, 0.0, 0.9)


def _failing_gate(seen: list[tuple[str, str]]) -> Any:
    def gate(
        root: Path,
        ops: ProductionOps,
        key: GWKey,
        *,
        mode: str,
        checkpoint: str,
        **_: Any,
    ) -> GateResult:
        del root
        seen.append((mode, checkpoint))
        primary = ops.primary_line()
        return GateResult(key, (primary,), (LineGateFailure(primary, _GAP),))

    return gate


def _tick(root: Path, hours_before: float) -> Any:
    return run_ops_tick(
        root,
        now=_DEADLINE - timedelta(hours=hours_before),
        models=["rolling_mean_v1"],
        horizon=1,
        settings=Settings(data_dir=root),
        notify=False,
    )


def test_readiness_gap_skips_the_plan_and_stays_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    _league(tmp_path)
    plan_calls: list[str] = []
    _patch_tick_deps(monkeypatch, plan_calls=plan_calls)
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(ops_tick, "check_slate", _failing_gate(seen))
    result = _tick(tmp_path, 5)
    assert result.checkpoints_run == ["T-24h", "T-6h"]
    assert plan_calls == []
    assert seen == [("readiness", "T-24h"), ("readiness", "T-6h")]
    assert _tick(tmp_path, 5).checkpoints_run == []  # recorded: alert once
    get_settings.cache_clear()


def test_t90m_gap_fails_the_tick_after_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()
    _league(tmp_path)
    _seed_done(tmp_path, checkpoints=frozenset({"T-24h", "T-6h"}))
    _patch_tick_deps(monkeypatch)
    failure = SlateInputError(_KEY, [LineGateFailure(_tiny_ops().primary_line(), _GAP)])

    def official(*_a: Any, **_k: Any) -> Any:
        raise failure

    later: list[str] = []
    monkeypatch.setattr(ops_tick, "run_official_checkpoint", official)
    monkeypatch.setattr(
        ops_tick, "pre_deadline", lambda *a, **k: later.append("pre") or None
    )
    with pytest.raises(SlateInputError) as info:
        _tick(tmp_path, 1.4)
    assert info.value is failure
    assert later == ["pre"]
    get_settings.cache_clear()


@pytest.mark.parametrize("fails", [True, False])
def test_primary_ready_gates_only_the_primary_in_background(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails: bool
) -> None:
    calls: list[dict[str, Any]] = []

    def gate(root: Path, ops: ProductionOps, key: GWKey, **kwargs: Any) -> GateResult:
        calls.append(kwargs)
        primary = ops.primary_line()
        failures = (LineGateFailure(primary, _GAP),) if fails else ()
        return GateResult(key, (primary,), failures)

    monkeypatch.setattr(ops_tick, "check_slate", gate)
    ready = ops_tick._primary_ready(tmp_path, _tiny_ops())  # pyright: ignore[reportPrivateUsage]
    assert ready(_KEY) is not fails
    [kwargs] = calls
    assert kwargs["mode"] == "background"
    assert kwargs["lines"] == (_tiny_ops().primary_line(),)


def test_no_plan_retry_passes_the_gate_to_plan_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got: list[object] = []
    monkeypatch.setattr(
        ops_tick, "plan_deadline", lambda *a, **k: got.append(k["ready"]) or True
    )

    def ready(_key: GWKey) -> bool:
        return False

    ops_tick._run_no_plan_alarm(  # pyright: ignore[reportPrivateUsage]
        tmp_path,
        _KEY,
        NoPlanAlarm(id="retry", offset=timedelta(hours=3)),
        _DEADLINE - timedelta(hours=3),
        ["rolling_mean_v1"],
        1,
        Settings(data_dir=tmp_path),
        notify=False,
        ready=ready,
    )
    assert got == [ready]
