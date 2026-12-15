"""post_gw reads real decisions from T-90m pointers and hydrates them (#441)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import pytest

from fplt.automation import post_gw as post_gw_mod
from fplt.automation.post_gw import NoDecisionsError, run_pending_post_gw, run_post_gw
from fplt.automation.post_gw_inputs import (
    GwContext,
    fetch_gw_context,
    hydrate_official_history,
)
from fplt.data.fpl_client import FPLClient
from fplt.data.remote import Remote, RemoteError
from fplt.data.store import DataStore
from fplt.optimise.decisions import read_decisions
from fplt.settings import Settings
from fplt.store.runs import run_dir
from fplt.types import GWKey
from tests.post_gw_slate import scored_slate
from tests.unit.test_post_gw import (
    _SEASON,
    _build,
    _decisions_for,
    _ops,
    _write_gameweeks,
)
from tests.unit.test_post_gw_lines import _write_line, _write_outcomes


@pytest.fixture(scope="module", autouse=True)
def _module_scored_slate():
    """Share one module-scoped scored squad across tests that only read tables."""
    with scored_slate():
        yield


_XI = [2, 3, 4, 5, 1, 1, 1, 1, 1, 1, 6]


def _primary(gw: int, model_id: str) -> pl.DataFrame:
    return _decisions_for(gw=gw, xi_pts=_XI).with_columns(
        pl.lit(model_id).alias("model_id"),
        pl.lit(None, dtype=pl.Utf8).alias("chip"),
    )


def _run(root: Path, gw: int, **kw: Any) -> Any:
    return run_post_gw(
        root,
        GWKey(_SEASON, gw),
        build=_build(),
        ops=_ops(),
        notify=False,
        push=False,
        rank_snapshot=None,
        n_fixtures=10,
        line_decisions={},
        **kw,
    )


def test_primary_decisions_fall_back_to_official_pointers(tmp_path: Path) -> None:
    """Regression: a production flip left every GW without a post_gw run.

    The replay ledger had no rows for the newly promoted model, so post_gw
    raised NoDecisionsError for GW12..13 and no brief was ever written. The
    primary line's own T-90m pointers record the squads actually played.
    """
    _write_gameweeks(tmp_path, checked=[1, 2], n_fixtures_by_gw={1: 10, 2: 10})
    frames = [_primary(1, "old_model"), _primary(2, "new_model")]
    _write_outcomes(tmp_path, frames, dgw=False)
    for frame in frames:
        _write_line(tmp_path, "primary", frame)
    assert read_decisions(tmp_path).is_empty()

    result = _run(tmp_path, 2)
    assert result.run_id is not None
    out = run_dir(tmp_path, result.run_id)
    scorecard = pl.read_parquet(out / "scorecard.parquet")
    assert set(scorecard["model_id"].to_list()) == {"new_model"}
    assert (out / "brief.json").is_file()
    cmp = pl.read_parquet(out / "line_comparison.parquet")
    assert set(cmp["line"]) == {"primary"}


def test_explicit_decisions_still_raise_and_no_pointer_raises(tmp_path: Path) -> None:
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    frame = _primary(1, "m")
    _write_outcomes(tmp_path, [frame], dgw=False)
    with pytest.raises(NoDecisionsError):
        _run(tmp_path, 1)  # empty ledger and no pointer
    _write_line(tmp_path, "primary", frame)
    with pytest.raises(NoDecisionsError):
        _run(tmp_path, 1, decisions=read_decisions(tmp_path))  # caller's rows win


def _bucket_pointer(bucket: Path, gw: int, checkpoint: str, body: object) -> None:
    path = (
        bucket
        / "official"
        / f"season={_SEASON}"
        / f"gw={gw}"
        / f"checkpoint={checkpoint}"
        / "line=primary.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")


def _bucket_run(bucket: Path, run_id: str) -> None:
    path = bucket / "runs" / f"run={run_id}" / "_SUCCESS"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_hydrate_pulls_requested_pointers_and_missing_runs(tmp_path: Path) -> None:
    bucket, data = tmp_path / "bucket", tmp_path / "data"
    remote = Remote(target=str(bucket), kind="data", env={})
    _bucket_pointer(bucket, 1, "T-90m", {"predict_run_id": "p1", "plan_run_id": "l1"})
    _bucket_pointer(bucket, 2, "T-90m", {"predict_run_id": "p1", "plan_run_id": "l2"})
    _bucket_pointer(bucket, 2, "T-6h", {"plan_run_id": "skip"})
    _bucket_pointer(bucket, 3, "T-90m", {"plan_run_id": "later"})
    for run_id in ("p1", "l1", "l2", "skip", "later"):
        _bucket_run(bucket, run_id)
    run_dir(data, "l1").mkdir(parents=True)  # already cached locally

    pulled = hydrate_official_history(data, remote, season=_SEASON, gws=[2, 1, 1])
    # T-6h is pulled too: a missed T-90m falls back to it. GW3 is not requested.
    assert pulled == ["p1", "l2", "skip"]
    official = data / "official" / f"season={_SEASON}"
    assert (official / "gw=1/checkpoint=T-90m/line=primary.json").is_file()
    assert (official / "gw=2/checkpoint=T-6h/line=primary.json").is_file()
    assert not (official / "gw=3").exists()
    assert (run_dir(data, "p1") / "_SUCCESS").is_file()
    assert (run_dir(data, "skip") / "_SUCCESS").is_file()
    # Second call: everything is local, nothing more is pulled.
    assert hydrate_official_history(data, remote, season=_SEASON, gws=[1, 2]) == []
    assert hydrate_official_history(data, remote, season=_SEASON, gws=[]) == []


def test_hydrate_degrades_on_bad_pointers_and_failed_pulls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bucket, data = tmp_path / "bucket", tmp_path / "data"
    remote = Remote(target=str(bucket), kind="data", env={})
    _bucket_pointer(bucket, 1, "T-90m", {"plan_run_id": "gone", "predict_run_id": ""})
    _bucket_pointer(bucket, 2, "T-90m", ["not", "a", "dict"])
    path = bucket / "official" / f"season={_SEASON}" / "gw=3/checkpoint=T-90m"
    path.mkdir(parents=True)
    (path / "line=bad.json").write_text("not json", encoding="utf-8")

    calls: list[str] = []
    from fplt.data.remote import pull as real_pull

    def flaky_pull(target: Remote, prefix: str, dest: Path, **kw: Any) -> list[Path]:
        calls.append(prefix)
        if prefix.startswith("runs/"):
            raise RemoteError("missing run")
        return real_pull(target, prefix, dest, **kw)

    monkeypatch.setattr("fplt.automation.post_gw_inputs.pull", flaky_pull)
    assert hydrate_official_history(data, remote, season=_SEASON, gws=[1, 2, 3]) == []
    assert calls == [f"official/season={_SEASON}", "runs/run=gone"]

    def failing(*_a: Any, **_k: Any) -> list[Path]:
        raise RemoteError("no bucket")

    monkeypatch.setattr("fplt.automation.post_gw_inputs.pull", failing)
    assert hydrate_official_history(data, remote, season=_SEASON, gws=[1]) == []


def test_run_pending_hydrates_all_checked_gws_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_gameweeks(tmp_path, checked=[1, 2], n_fixtures_by_gw={1: 10, 2: 10})
    seen: list[tuple[str, list[int]]] = []

    def fake_hydrate(
        data_dir: Path, remote: Remote, *, season: str, gws: list[int]
    ) -> list[str]:
        seen.append((season, list(gws)))
        return []

    monkeypatch.setattr(post_gw_mod, "hydrate_official_history", fake_hydrate)
    kwargs: dict[str, Any] = {
        "ops": _ops(),
        "notify": False,
        "push": False,
        "decisions": pl.concat(
            [_decisions_for(gw=1, xi_pts=_XI), _decisions_for(gw=2, xi_pts=_XI)]
        ),
        "line_decisions": {},
    }
    store = DataStore(tmp_path)
    run_pending_post_gw(tmp_path, store, _build(), **kwargs)
    assert seen == []  # no remote configured: no hydration
    remote = Remote(target=str(tmp_path / "bucket"), kind="data", env={})
    results = run_pending_post_gw(tmp_path, store, _build(), remote=remote, **kwargs)
    assert seen == [(_SEASON, [1, 2])]
    assert results == []  # both GWs already written by the first call


def _write_predictions(root: Path, frame: pl.DataFrame, model_id: str) -> None:
    """Official predictions for the pointer's predict run ``p`` (one per pick)."""
    path = run_dir(root, "p") / "predictions" / "player_fixture.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.select(
        pl.lit(model_id).alias("model_id"),
        pl.col("season").alias("target_season"),
        pl.col("gw").alias("target_gw"),
        "player_key",
        (pl.col("gw") * 100).alias("fixture_id"),
        pl.lit(0.5).alias("xpts"),
    ).write_parquet(path)


def test_biggest_misses_use_the_model_that_made_the_predictions(
    tmp_path: Path,
) -> None:
    """Regression: misses filtered official predictions by the current spec.

    After a flip, GW13's predictions carry the old model id, so filtering by
    the new production model id left ``biggest_misses`` empty.
    """
    _write_gameweeks(tmp_path, checked=[1], n_fixtures_by_gw={1: 10})
    frame = _primary(1, "flipped_model")
    _write_outcomes(tmp_path, [frame], dgw=False)
    _write_line(tmp_path, "primary", frame)
    _write_predictions(tmp_path, frame, "flipped_model")
    result = _run(tmp_path, 1)
    out = run_dir(tmp_path, result.run_id)
    misses = pl.read_parquet(out / "biggest_misses.parquet")
    assert misses.height > 0
    assert set(misses["model_id"].to_list()) == {"flipped_model"}


def test_official_model_id_defaults(tmp_path: Path) -> None:
    key = GWKey(_SEASON, 1)
    official = post_gw_mod._official_model_id  # pyright: ignore[reportPrivateUsage]
    assert official(tmp_path, key, line="primary", default="d") == "d"  # no pointer
    frame = _primary(1, "a")
    _write_line(tmp_path, "primary", frame)
    _write_predictions(tmp_path, frame, "a")
    assert official(tmp_path, key, line="primary", default="d") == "a"
    path = run_dir(tmp_path, "p") / "predictions" / "player_fixture.parquet"
    mixed = pl.read_parquet(path)
    pl.concat([mixed, mixed.with_columns(pl.lit("b").alias("model_id"))]).write_parquet(
        path
    )
    assert official(tmp_path, key, line="primary", default="d") == "d"
    mixed.drop("model_id").write_parquet(path)
    assert official(tmp_path, key, line="primary", default="d") == "d"


_API = "https://fantasy.premierleague.com/api"
_FPL_FIXTURES = Path(__file__).parents[1] / "fixtures" / "fpl_api"


def _fpl(fail: set[str] | None = None) -> FPLClient:
    """FPL client over a mock transport; ``fail`` names paths that return 503."""
    bootstrap = json.loads(
        (_FPL_FIXTURES / "bootstrap_static_total_players.json").read_text("utf-8")
    )
    bootstrap["events"] = [
        {"id": 1, "average_entry_score": 41, "highest_score": 120},
        {"id": 2, "average_entry_score": 52, "highest_score": 131},
    ]
    page = json.loads((_FPL_FIXTURES / "standings_page_200.json").read_text("utf-8"))
    history = {
        "current": [
            {"event": 1, "overall_rank": 900_000},
            {"event": 2, "overall_rank": 750_000},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        for name in fail or set():
            if name in path:
                return httpx.Response(503, json={})
        if path.endswith("/bootstrap-static/"):
            return httpx.Response(200, json=bootstrap)
        if "/leagues-classic/314/standings/" in path:
            return httpx.Response(200, json=page)
        if path.endswith("/entry/7/history/"):
            return httpx.Response(200, json=history)
        if path == "/api/entry/7/event/1/picks/":
            return httpx.Response(404, json={"detail": "Not found."})
        if path.startswith("/api/entry/7/event/") and path.endswith("/picks/"):
            return httpx.Response(200, json={"picks": [], "active_chip": None})
        if path.endswith("/entry/7/transfers/"):
            return httpx.Response(200, json=[{"event": 2, "element_in": 1}])
        raise AssertionError(request.url)

    http = httpx.Client(transport=httpx.MockTransport(handler), base_url=_API)
    return FPLClient(http, base_url=_API)


def test_fetch_gw_context_reads_public_endpoints_and_degrades() -> None:
    context = fetch_gw_context(_fpl(), entry_id=7)
    assert context.bootstrap is not None
    assert context.entry_history is not None
    assert context.rank_snapshot is not None
    assert context.rank_snapshot.total_players == 10_000_000
    assert context.entry_picks == {}  # no through_gw: no picks
    assert context.entry_transfers is None
    assert fetch_gw_context(_fpl(), entry_id=None).entry_history is None
    broken = fetch_gw_context(
        _fpl(fail={"bootstrap-static", "history", "standings"}), entry_id=7
    )
    assert broken == GwContext()
    # Picks GW1..through_gw; GW1 (404: before the entry existed) is skipped.
    with_picks = fetch_gw_context(_fpl(), entry_id=7, through_gw=3)
    assert sorted(with_picks.entry_picks) == [2, 3]
    assert with_picks.entry_transfers == [{"event": 2, "element_in": 1}]
    no_moves = fetch_gw_context(_fpl(fail={"transfers"}), entry_id=7, through_gw=2)
    assert no_moves.entry_transfers is None
    assert sorted(no_moves.entry_picks) == [2]


def test_run_pending_fills_fpl_average_and_rank_change_from_live_context(
    tmp_path: Path,
) -> None:
    """Regression: GW13's scorecard had no FPL average, highest or rank change.

    Ops never pulls ``raw/``, so the local bootstrap / ladder post_gw read did
    not exist on the runner; the tick now passes its FPL client instead.
    """
    _write_gameweeks(tmp_path, checked=[1, 2], n_fixtures_by_gw={1: 10, 2: 10})
    decisions = pl.concat(
        [_decisions_for(gw=1, xi_pts=_XI), _decisions_for(gw=2, xi_pts=_XI)]
    )
    results = run_pending_post_gw(
        tmp_path,
        DataStore(tmp_path),
        _build(),
        ops=_ops(),
        settings=Settings(data_dir=tmp_path, entry_id=7),
        notify=False,
        push=False,
        decisions=decisions,
        line_decisions={},
        fpl=_fpl(),
    )
    by_gw = {item.key.gw: item for item in results}
    gw2 = pl.read_parquet(run_dir(tmp_path, by_gw[2].run_id) / "scorecard.parquet")
    assert gw2["fpl_average"].to_list() == [52.0]
    assert gw2["fpl_highest"].to_list() == [131.0]
    assert gw2["rank_change"].to_list() == [150_000.0]
    assert gw2["points_at_rank"].null_count() == 0
    gw1 = pl.read_parquet(run_dir(tmp_path, by_gw[1].run_id) / "scorecard.parquet")
    assert gw1["fpl_average"].to_list() == [41.0]
    assert gw1["rank_change"].to_list() == [None]  # no GW0 rank to compare
