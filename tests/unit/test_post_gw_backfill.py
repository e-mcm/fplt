"""Owner-dispatched post-GW replay backfill orchestration (#40)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from fplt.automation import post_gw_backfill as backfill
from fplt.automation.ops_data import OpsBuildContext
from fplt.automation.post_gw import PostGwResult
from fplt.automation.post_gw_backfill import (
    POST_GW_TABLES,
    BackfillResult,
    format_backfill_status,
    parse_gw_range,
    run_replay_backfill,
)
from fplt.automation.post_gw_replay import ReplayRun
from fplt.cli import main
from fplt.models.spec import load_model_specs
from fplt.settings import Settings
from fplt.store.fingerprint import required_tables
from fplt.types import GWKey
from tests.unit.test_post_gw import _build

_SEASON = "2026-27"
_SPEC = "rolling_mean_v1"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1-12", list(range(1, 13))),
        ("3", [3]),
        ("5-7, 1,3,6", [1, 3, 5, 6, 7]),
        ("38-38", [38]),
    ],
)
def test_parse_gw_range(text: str, expected: list[int]) -> None:
    assert parse_gw_range(text) == expected


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "empty"),
        ("1,,2", "empty"),
        ("a-3", "bad gameweek"),
        ("4-x", "bad gameweek"),
        ("5-2", "within 1-38"),
        ("0", "within 1-38"),
        ("30-39", "within 1-38"),
    ],
)
def test_parse_gw_range_rejects(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_gw_range(text)


def _ctx() -> OpsBuildContext:
    return OpsBuildContext(pointer=None, build=_build(), remote_by_fp=frozenset())  # type: ignore[arg-type]


def test_run_replay_backfill_predicts_then_scores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {}
    replays = [
        ReplayRun(GWKey(_SEASON, 1), "r1", reused=False, degraded=True),
        ReplayRun(GWKey(_SEASON, 2), None, reused=True, degraded=False),
        ReplayRun(GWKey(_SEASON, 3), "r3", reused=True, degraded=False),
    ]
    monkeypatch.setattr(backfill, "load_ops_build_context", lambda *_a, **_k: _ctx())

    def fake_pull(root: Path, build_id: str, tables: set[str], **_k: Any) -> list[str]:
        calls["pull"] = (root, build_id, tables)
        return sorted(tables)

    def fake_replay(root: Path, **kwargs: Any) -> list[ReplayRun]:
        calls["replay"] = (root, kwargs)
        return replays

    def fake_score(root: Path, key: GWKey, **kwargs: Any) -> PostGwResult:
        return PostGwResult(
            key=key,
            run_id=f"pg{key.gw}",
            fp="f",
            skipped=False,
            notified=False,
        )

    monkeypatch.setattr(backfill, "pull_required_tables", fake_pull)
    monkeypatch.setattr(backfill, "replay_forecasts", fake_replay)
    monkeypatch.setattr(backfill, "run_post_gw_replay", fake_score)
    result = run_replay_backfill(
        season=_SEASON,
        gws=[1, 2, 3],
        spec_name=_SPEC,
        data_dir=tmp_path,
        settings=Settings(data_dir=tmp_path),
    )
    build = _build()
    root, build_id, tables = calls["pull"]
    assert (root, build_id) == (tmp_path, build.build_id)
    wanted = required_tables(load_model_specs()[_SPEC]) | POST_GW_TABLES
    assert tables == wanted & set(build.tables)
    assert calls["replay"] == (
        tmp_path,
        {
            "season": _SEASON,
            "gws": [1, 2, 3],
            "spec_name": _SPEC,
            "build_id": build.build_id,
        },
    )
    assert result.replays == tuple(replays)
    # The remote-only replay (no local run id) is not re-scored.
    assert [r.run_id for r in result.scored] == ["pg1", "pg3"]


def test_run_replay_backfill_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = Settings(data_dir=tmp_path)
    with pytest.raises(ValueError, match="unknown model spec"):
        run_replay_backfill(season=_SEASON, gws=[1], spec_name="nope", settings=cfg)
    monkeypatch.setattr(backfill, "load_ops_build_context", lambda *_a, **_k: None)
    with pytest.raises(ValueError, match="curated build"):
        run_replay_backfill(season=_SEASON, gws=[1], spec_name=_SPEC, settings=cfg)


def test_format_backfill_status() -> None:
    k1, k2, k3 = (GWKey(_SEASON, gw) for gw in (1, 2, 3))
    result = BackfillResult(
        replays=(
            ReplayRun(k1, "r1", reused=False, degraded=True),
            ReplayRun(k2, None, reused=True, degraded=False),
            ReplayRun(k3, "r3", reused=True, degraded=False),
        ),
        scored=(
            PostGwResult(key=k1, run_id="pg1", fp="f", skipped=False, notified=False),
            PostGwResult(key=k3, run_id=None, fp="f", skipped=True, notified=False),
        ),
    )
    assert format_backfill_status(result).splitlines() == [
        "post-gw replay:",
        f"  {_SEASON} GW1: predict=r1 degraded post_gw=pg1",
        f"  {_SEASON} GW2: predict=remote (reused) post_gw=-",
        f"  {_SEASON} GW3: predict=r3 (reused) post_gw=already scored",
    ]
    empty = format_backfill_status(BackfillResult(replays=(), scored=()))
    assert empty == "post-gw replay:\n  (no gameweeks)\n"


def test_cli_post_gw_replay(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(**kwargs: Any) -> BackfillResult:
        seen.update(kwargs)
        return BackfillResult(replays=(), scored=())

    monkeypatch.setattr(backfill, "run_replay_backfill", fake_run)
    main(["post-gw-replay", "--season", _SEASON, "--gws", "1-3", "--spec", _SPEC])
    assert seen == {"season": _SEASON, "gws": [1, 2, 3], "spec_name": _SPEC}
    assert "post-gw replay:" in capsys.readouterr().out


def test_cli_post_gw_replay_bad_input_exits_2(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["post-gw-replay", "--season", _SEASON, "--gws", "9-1", "--spec", _SPEC])
    assert exc.value.code == 2
    assert "within 1-38" in capsys.readouterr().err
