"""The F6 slate gate on declared sources (design §5.2; step 30)."""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from fplt.automation import slate_gate
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.automation.runbook import SLATE_INPUT_MISSING
from fplt.automation.slate_gate import (
    RERUN_COMMAND,
    GateResult,
    LineGateFailure,
    SlateInputError,
    apply_gate,
    check_slate,
    gate_alert,
    gate_decision_lines,
)
from fplt.data.coverage import MissingDataError
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.store.official import slate_failed_path
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league

_KEY = GWKey("2024-25", 2)
_NOW = datetime(2024, 8, 23, 15, 30, tzinfo=UTC)
_ODDS_SPEC = "dc_layered_lgbm_minutes_v3"  # declares match_odds (predict 0.9)
_PLAIN_SPEC = "rolling_mean_v1"  # declares no side table


def _ops(primary: str, candidate: str) -> ProductionOps:
    return ProductionOps(
        models=[primary],
        plan_horizon=1,
        pipeline=live_pipeline_defaults(model=primary, horizon=1),
        lines=[
            OfficialLine(line="main", spec=primary, horizon=1, role="primary"),
            OfficialLine(line="cand", spec=candidate, horizon=1, role="candidate"),
            OfficialLine(
                line="shadow", spec=_PLAIN_SPEC, horizon=1, role="shadow_predict"
            ),
        ],
    )


def _world(tmp_path: Path, *, odds: bool) -> Path:
    store = DataStore(tmp_path)
    add_declared_sources(build_league(store))
    if not odds:
        store.path("match_odds").unlink()
    return tmp_path


@pytest.fixture
def alerts(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    sent: list[dict[str, Any]] = []

    def _notify(settings: object, title: str, body: str, **kwargs: Any) -> bool:
        del settings
        sent.append({"title": title, "body": body, **kwargs})
        return True

    monkeypatch.setattr(slate_gate, "notify_recommendation", _notify)
    return sent


@pytest.fixture
def pushes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[GWKey, str]]:
    calls: list[tuple[GWKey, str]] = []

    def _push(root: Path, key: GWKey, checkpoint: str, **_: object) -> bool:
        del root
        calls.append((key, checkpoint))
        return True

    monkeypatch.setattr(slate_gate, "push_checkpoint_markers", _push)
    return calls


def _marker(root: Path, line: str) -> dict[str, Any]:
    path = slate_failed_path(root, season=_KEY.season, gw=_KEY.gw, line=line)
    return json.loads(path.read_text(encoding="utf-8"))


def _gate(root: Path, ops: ProductionOps) -> GateResult:
    return gate_decision_lines(PITData(DataStore(root)).view(_KEY), ops, _KEY)


def test_covered_world_passes_every_decision_line(tmp_path: Path) -> None:
    ops = _ops(_ODDS_SPEC, _PLAIN_SPEC)
    result = _gate(_world(tmp_path, odds=True), ops)
    assert result.failures == ()
    assert result.primary_failure is None
    assert [line.line for line in result.runnable()] == ["main", "cand"]


def test_primary_gap_marks_every_line_alerts_and_raises(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=False)
    ops = _ops(_ODDS_SPEC, _PLAIN_SPEC)
    result = _gate(root, ops)
    assert result.runnable() == ()
    with pytest.raises(SlateInputError, match="table=match_odds") as info:
        apply_gate(root, result, mode="official", checkpoint="T-90m", now=_NOW)
    assert "2024-25 GW2" in str(info.value)
    assert [item.line.line for item in info.value.failures] == ["main"]
    main, cand = _marker(root, "main"), _marker(root, "cand")
    assert main["missing_tables"] == ["match_odds"]
    assert "line=main" in main["reason"]
    assert cand["reason"].startswith("primary line failed the gate:")
    assert not slate_failed_path(root, season="2024-25", gw=2, line="shadow").exists()
    assert pushes == [(_KEY, "T-90m")]
    [alert] = alerts
    assert alert["priority"] == "5"
    assert alert["runbook_anchor"] == SLATE_INPUT_MISSING
    for text in ("table=match_odds", "season=2024-25", "gw=2", "coverage=0.0%"):
        assert text in alert["body"]
    assert "floor=90.0%" in alert["body"]
    assert RERUN_COMMAND in alert["body"]
    assert "No predict, plan, PMF or pointer" in alert["body"]


def test_candidate_gap_marks_only_that_line(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=False)
    result = _gate(root, _ops(_PLAIN_SPEC, _ODDS_SPEC))
    apply_gate(root, result, mode="official", checkpoint="T-90m", now=_NOW)
    assert [line.line for line in result.runnable()] == ["main"]
    assert _marker(root, "cand")["missing_tables"] == ["match_odds"]
    assert not slate_failed_path(root, season="2024-25", gw=2, line="main").exists()
    [alert] = alerts
    assert alert["priority"] == "4"
    assert "Only these lines were skipped" in alert["body"]
    assert pushes == [(_KEY, "T-90m")]


def test_retry_keeps_first_marker_and_does_not_realert(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=False)
    result = _gate(root, _ops(_PLAIN_SPEC, _ODDS_SPEC))
    apply_gate(root, result, mode="official", checkpoint="T-90m", now=_NOW)
    first = _marker(root, "cand")
    later = _NOW.replace(minute=45)
    apply_gate(root, result, mode="official", checkpoint="T-90m", now=later)
    assert _marker(root, "cand") == first
    assert len(alerts) == 1
    assert len(pushes) == 2


def test_marker_already_in_bucket_is_not_rewritten(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=False)
    result = _gate(root, _ops(_PLAIN_SPEC, _ODDS_SPEC))
    apply_gate(
        root,
        result,
        mode="official",
        checkpoint="T-90m",
        already_marked={"cand"},
    )
    assert not slate_failed_path(root, season="2024-25", gw=2, line="cand").exists()
    assert alerts == []
    assert pushes == [(_KEY, "T-90m")]


def test_manual_checkpoint_raises_without_markers(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=False)
    result = _gate(root, _ops(_ODDS_SPEC, _PLAIN_SPEC))
    with pytest.raises(SlateInputError):
        apply_gate(
            root,
            result,
            mode="official",
            checkpoint="manual-20240823T153000Z",
            notify=False,
        )
    assert not (root / "official").exists()
    assert alerts == []
    assert pushes == []


@pytest.mark.parametrize(
    ("primary", "candidate", "runnable", "said"),
    [
        (_ODDS_SPEC, _PLAIN_SPEC, [], "the primary was not planned"),
        (_PLAIN_SPEC, _ODDS_SPEC, ["main"], "candidates are decided at T-90m"),
    ],
)
def test_readiness_alerts_only(
    tmp_path: Path,
    alerts: list[dict[str, Any]],
    pushes: list[tuple[GWKey, str]],
    primary: str,
    candidate: str,
    runnable: list[str],
    said: str,
) -> None:
    root = _world(tmp_path, odds=False)
    result = check_slate(
        root, _ops(primary, candidate), _KEY, mode="readiness", checkpoint="T-24h"
    )
    assert [line.line for line in result.runnable()] == runnable
    assert not (root / "official").exists()
    assert pushes == []
    [alert] = alerts
    assert said in alert["body"]
    assert "T-24h" in alert["title"]


def test_background_logs_one_warning_per_line(
    tmp_path: Path,
    alerts: list[dict[str, Any]],
    pushes: list[tuple[GWKey, str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    root = _world(tmp_path, odds=False)
    ops = _ops(_ODDS_SPEC, _ODDS_SPEC)
    with caplog.at_level(logging.WARNING, logger="fplt.automation.slate_gate"):
        result = check_slate(root, ops, _KEY, mode="background", checkpoint="adhoc")
    assert result.runnable() == ()
    warned = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warned) == 2
    assert all("table=match_odds" in r.getMessage() for r in warned)
    assert alerts == []
    assert pushes == []
    assert not (root / "official").exists()


def test_no_failures_does_nothing(
    tmp_path: Path, alerts: list[dict[str, Any]], pushes: list[tuple[GWKey, str]]
) -> None:
    root = _world(tmp_path, odds=True)
    result = check_slate(
        root, _ops(_ODDS_SPEC, _PLAIN_SPEC), _KEY, mode="official", checkpoint="T-90m"
    )
    assert result.failures == ()
    assert alerts == []
    assert pushes == []


def test_fit_failure_is_checked_once_per_spec(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, str, int]] = []

    def _check(view: object, spec: Any, phase: str, gws: list[GWKey] = []) -> None:  # noqa: B006
        del view
        calls.append((spec.name, phase, len(gws)))
        if spec.name == _ODDS_SPEC and phase == "fit":
            raise MissingDataError("player_status", "news", "2023-24", None, 0.5, 0.95)

    monkeypatch.setattr(slate_gate, "check_coverage", _check)
    ops = ProductionOps(
        models=[_PLAIN_SPEC],
        plan_horizon=1,
        pipeline=live_pipeline_defaults(model=_PLAIN_SPEC, horizon=1),
        lines=[
            OfficialLine(line="main", spec=_PLAIN_SPEC, horizon=1, role="primary"),
            OfficialLine(line="c3", spec=_ODDS_SPEC, horizon=3, role="candidate"),
            OfficialLine(line="c5", spec=_ODDS_SPEC, horizon=5, role="candidate"),
        ],
    )
    view = PITData(build_league(DataStore(tmp_path))).view(_KEY)
    result = gate_decision_lines(view, ops, _KEY)
    assert [item.line.line for item in result.failures] == ["c3", "c5"]
    assert calls.count((_ODDS_SPEC, "fit", 0)) == 1
    assert (_ODDS_SPEC, "predict", 3) in calls
    assert (_ODDS_SPEC, "predict", 5) in calls
    assert "season=2023-24 gw=-" in result.failures[0].describe()


def _failure(role: str) -> LineGateFailure:
    line = OfficialLine(line="x", spec=_ODDS_SPEC, horizon=1, role=role)  # type: ignore[arg-type]
    error = MissingDataError("match_odds", "(rows)", "2024-25", 2, 0.0, 0.9)
    return LineGateFailure(line, error)


def test_gate_alert_title_names_deadline_and_checkpoint() -> None:
    result = GateResult(_KEY, (), (_failure("candidate"),))
    title, body = gate_alert(result, mode="readiness", checkpoint="T-6h")
    assert title == "fplt SLATE INPUT MISSING 2024-25 gw2 T-6h"
    assert body.splitlines()[0] == "T-6h: declared input missing for 2024-25 gw2."
    assert (
        "- line=x (candidate, dc_layered_lgbm_minutes_v3, h1): table=match_odds" in body
    )
