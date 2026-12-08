"""The official and fingerprint slates gate on declared sources (F6, step 30)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from fplt.automation import official_slate, slate_gate
from fplt.automation.official_slate import (
    ShadowPredictResult,
    ensure_slate_runs,
    run_official_checkpoint,
)
from fplt.automation.production import OfficialLine, ProductionOps
from fplt.automation.slate_gate import SlateInputError
from fplt.data.store import DataStore
from fplt.models.pipeline_spec import live_pipeline_defaults
from fplt.store.official import LineRunPair, pointer_path, slate_failed_path
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league

_KEY = GWKey("2024-25", 2)
_NOW = datetime(2024, 8, 23, 15, 30, tzinfo=UTC)
_ODDS = "dc_layered_lgbm_minutes_v3"  # declares match_odds
_PLAIN = "rolling_mean_v1"


def _ops(primary: str, candidate: str, *, cand_h: int = 1) -> ProductionOps:
    return ProductionOps(
        models=[primary],
        plan_horizon=1,
        pipeline=live_pipeline_defaults(model=primary, horizon=1),
        lines=[
            OfficialLine(line="main", spec=primary, horizon=1, role="primary"),
            OfficialLine(line="cand", spec=candidate, horizon=cand_h, role="candidate"),
            OfficialLine(line="shadow", spec=_PLAIN, horizon=1, role="shadow_predict"),
        ],
    )


class _Slate:
    """Records the stubbed heavy steps of ``run_official_checkpoint``."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.calls: list[str] = []
        self.ensured: list[tuple[str, ...]] = []
        self.applied: list[bool] = []
        self.alerts: list[str] = []
        monkeypatch.setattr(official_slate, "pull_required_tables", lambda *a, **k: [])
        monkeypatch.setattr(official_slate, "ensure_slate_runs", self.ensure)
        monkeypatch.setattr(
            official_slate, "finalize_official_checkpoint", self.finalize
        )
        monkeypatch.setattr(official_slate, "maybe_push_official", self.push)
        monkeypatch.setattr(official_slate, "run_shadow_predicts", self.shadow)
        monkeypatch.setattr(slate_gate, "push_checkpoint_markers", lambda *a, **k: True)
        monkeypatch.setattr(
            slate_gate,
            "notify_recommendation",
            lambda _s, title, _b, **_k: self.alerts.append(title) or True,
        )

    def ensure(self, *_a: Any, lines: tuple[OfficialLine, ...], **_k: Any) -> Any:
        self.calls.append("ensure")
        self.ensured.append(tuple(line.line for line in lines))
        pairs = tuple(
            LineRunPair(line.line, line.role, line.squad_mode, "p", "q")
            for line in lines
        )
        return "build1", pairs

    def finalize(self, *_a: Any, pairs: list[LineRunPair], **kwargs: Any) -> list[Path]:
        self.calls.append("finalize")
        self.applied.append(bool(kwargs["apply_primary"]))
        for pair in pairs:
            dest = pointer_path(self.root, season="2024-25", gw=2, line=pair.line)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text("{}", encoding="utf-8")
        return []

    def push(self, *_a: Any, **_k: Any) -> None:
        self.calls.append("push")

    def shadow(self, *_a: Any, **_k: Any) -> ShadowPredictResult:
        self.calls.append("shadow")
        return ShadowPredictResult(build_id="build1", run_ids=(), failures=())


def _world(tmp_path: Path, *, odds: bool) -> Path:
    store = DataStore(tmp_path)
    add_declared_sources(build_league(store))
    if not odds:
        store.path("match_odds").unlink()
    return tmp_path


def _run(root: Path, ops: ProductionOps) -> Any:
    return run_official_checkpoint(root, ops, _KEY, build_id="build1", now=_NOW)


def _marked(root: Path, line: str) -> bool:
    return slate_failed_path(root, season="2024-25", gw=2, line=line).is_file()


def test_primary_gap_writes_nothing_but_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _world(tmp_path, odds=False)
    slate = _Slate(root, monkeypatch)
    with pytest.raises(SlateInputError, match="line=main"):
        _run(root, _ops(_ODDS, _PLAIN))
    assert slate.calls == []
    assert _marked(root, "main")
    assert _marked(root, "cand")
    assert not pointer_path(root, season="2024-25", gw=2, line="main").exists()
    assert len(slate.alerts) == 1


def test_candidate_gap_runs_the_rest_then_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _world(tmp_path, odds=False)
    slate = _Slate(root, monkeypatch)
    with pytest.raises(SlateInputError, match="line=cand") as info:
        _run(root, _ops(_PLAIN, _ODDS))
    assert [item.line.line for item in info.value.failures] == ["cand"]
    assert slate.calls == ["ensure", "finalize", "push", "shadow"]
    assert slate.ensured == [("main",)]
    assert slate.applied == [True]
    assert _marked(root, "cand")
    assert not _marked(root, "main")


def test_retry_runs_only_unpointed_lines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry after a candidate gap leaves the pointed primary alone."""
    root = _world(tmp_path, odds=False)
    slate = _Slate(root, monkeypatch)
    ops = _ops(_PLAIN, _ODDS)
    with pytest.raises(SlateInputError):
        _run(root, ops)
    marker = slate_failed_path(root, season="2024-25", gw=2, line="cand")
    first = json.loads(marker.read_text(encoding="utf-8"))
    with pytest.raises(SlateInputError):
        _run(root, ops)  # still missing: nothing re-run, no second alert
    assert slate.ensured == [("main",)]
    assert json.loads(marker.read_text(encoding="utf-8")) == first
    assert len(slate.alerts) == 1
    add_declared_sources(DataStore(root))  # the odds land
    result = _run(root, ops)
    assert slate.ensured == [("main",), ("cand",)]
    assert slate.applied == [True, False]
    assert [pair.line for pair in result.pairs] == ["cand"]


def test_retry_with_every_line_pointed_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _world(tmp_path, odds=True)
    slate = _Slate(root, monkeypatch)
    for line in ("main", "cand"):
        dest = pointer_path(root, season="2024-25", gw=2, line=line)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("{}", encoding="utf-8")
    result = _run(root, _ops(_PLAIN, _ODDS))
    assert result.pairs == ()
    assert slate.calls == ["push", "shadow"]


def test_manual_preview_without_gap_pushes_nothing_new(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No pointer and no marker: no checkpoint directory to push."""
    root = _world(tmp_path, odds=False)
    slate = _Slate(root, monkeypatch)
    monkeypatch.setattr(
        official_slate,
        "check_slate",
        lambda *a, **k: slate_gate.GateResult(_KEY, (), ()),
    )
    result = run_official_checkpoint(
        root, _ops(_PLAIN, _ODDS), _KEY, build_id="build1", checkpoint="manual-x"
    )
    assert result.pairs == ()
    assert slate.calls == ["shadow"]


def test_checkpoint_state_reads_the_bucket_listing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        official_slate,
        "list_official_gw_outputs",
        lambda *a, **k: frozenset(
            {
                "checkpoint=T-90m/line=main.json",
                "checkpoint=T-90m/slate_failed=cand.json",
                "checkpoint=T-24h/line=main.json",
                "checkpoint=T-90m/applied.json",
                "checkpoint=T-90m/line=tmp.part",
            }
        ),
    )
    from fplt.settings import Settings

    pointed, marked = official_slate._checkpoint_state(  # pyright: ignore[reportPrivateUsage]
        tmp_path, _KEY, "T-90m", Settings(data_dir=tmp_path)
    )
    assert pointed == {"main"}
    assert marked == {"cand"}


def _stub_ensure(monkeypatch: pytest.MonkeyPatch, horizons: list[int]) -> Any:
    from fplt.optimise.public_squad import ResolvedSquad
    from fplt.optimise.state import SquadState
    from fplt.schemas.manifests import BuildManifest, BuildTableEntry

    build = BuildManifest(
        build_id="b" * 64,
        created_at=_NOW,
        staging_version=1,
        code_sha="abc",
        raw_manifest_hash="r" * 64,
        raw_cutoff=_NOW,
        tables={
            "gameweeks": BuildTableEntry(sha="g" * 64, rows=1, schema_hash="s" * 64)
        },
    )
    monkeypatch.setattr(official_slate, "load_build_manifest", lambda *a: build)
    monkeypatch.setattr(official_slate, "pull_required_tables", lambda *a, **k: [])
    monkeypatch.setattr(official_slate, "push_fp_index", lambda *a, **k: None)
    monkeypatch.setattr(official_slate, "record_line_run", lambda *a, **k: None)
    monkeypatch.setattr(official_slate, "safe_entry_state_digest", lambda *a: None)
    monkeypatch.setattr(
        official_slate,
        "resolve_squad_state",
        lambda *a, **k: ResolvedSquad(
            state=SquadState(bank=0, free_transfers=1, ft_bank_cap=5, owned=[]),
            source="yaml",
        ),
    )

    def predict(*_a: Any, horizon: int, **_k: Any) -> str:
        horizons.append(horizon)
        return "pred"

    monkeypatch.setattr(official_slate, "slate_predict", predict)
    monkeypatch.setattr(official_slate, "_slate_plan", lambda *a, **k: "plan")
    return build


def test_official_lines_set_the_predict_horizon(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped longer candidate does not stretch the shared predict."""
    horizons: list[int] = []
    _stub_ensure(monkeypatch, horizons)
    build_league(DataStore(tmp_path))
    ops = _ops(_PLAIN, _PLAIN, cand_h=5)
    _, pairs = ensure_slate_runs(
        tmp_path, ops, _KEY, build_id="b" * 64, lines=(ops.primary_line(),)
    )
    assert horizons == [1]
    assert [pair.line for pair in pairs] == ["main"]
    ensure_slate_runs(tmp_path, ops, _KEY, build_id="b" * 64)
    assert horizons == [1, 5]


def test_fingerprint_run_skips_when_primary_fails_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    horizons: list[int] = []
    _stub_ensure(monkeypatch, horizons)
    root = _world(tmp_path, odds=False)
    bid, pairs = ensure_slate_runs(
        root, _ops(_ODDS, _PLAIN), _KEY, build_id="b" * 64, slate="fingerprint"
    )
    assert (bid, pairs) == ("b" * 64, ())
    assert horizons == []
    assert not (root / "official").exists()
