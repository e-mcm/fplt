"""CLI chain on the tiny world: curate → predict → plan → post_gw (D2).

Drives ``fplt.cli.main`` with the commands ``curate.yml`` and ``ops-tick.yml``
run, end to end on ``tests.tiny_world``:

1. ``fplt data curate --source bucket`` bootstraps the first build from raw/.
2. ``fplt ops-tick --source auto`` at T−90m before GW3: official predict,
   plan and pointer (horizon 3: GW3, blank GW4, double GW5).
3. A later capture drop (GW3 finished and ``data_checked``), then
   ``fplt data curate`` again, which is incremental.
4. ``fplt ops-tick`` mid-week: post_gw scores the GW3 official plan.

Only the network is replaced: R2 by a local bucket directory (rclone still
copies), the live FPL context and the OpenFPL archive by stubs. The tick clock
is pinned by wrapping ``run_ops_tick``, because the CLI passes no ``now``.

TODO(F6a): add the T−90m missing-input failure path (non-zero exit, no plan,
no pointer, alert) once the F6a slate pre-predict check lands
(``docs/proposals/fail-loud-correctness.md`` §D2, §F6).
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import pandera.polars as pa
import polars as pl
import pytest

from fplt.automation import curate as curate_module
from fplt.automation import ops_tick as ops_tick_module
from fplt.automation.checkpoints import (
    write_notified_marker,
    write_plan_checkpoint_marker,
)
from fplt.automation.curate import load_curated_latest
from fplt.automation.official_slate import run_official_checkpoint
from fplt.automation.post_gw_inputs import GwContext
from fplt.cli import main
from fplt.data.remote import Remote
from fplt.data.store import DataStore
from fplt.models.spec import load_model_specs
from fplt.schemas.forecast_scores import ForecastScoreAggSchema, ForecastScoresSchema
from fplt.schemas.ledger import LedgerSchema
from fplt.schemas.line_comparison import LineComparisonSchema
from fplt.schemas.plan import PlanSchema
from fplt.schemas.post_gw import (
    PostGwAttributionSchema,
    PostGwBiggestMissSchema,
    PostGwScorecardSchema,
)
from fplt.schemas.run_components import (
    ComponentInvolvementSchema,
    ComponentMinutesSchema,
    ComponentScorelineSchema,
)
from fplt.schemas.staged import STAGED_SCHEMAS
from fplt.settings import get_settings
from fplt.store.api import Store
from fplt.store.builds import load_build_manifest
from fplt.types import GWKey
from tests.builders import add_declared_sources, write_test_plan_run
from tests.builders_e2e import (
    E2E_LINE,
    E2E_MODEL,
    PRIOR_SEASONS,
    e2e_production_ops,
)
from tests.tiny_world import (
    BLANK_GW,
    DEADLINES,
    DOUBLE_GW,
    GW3_RESULTS_AT,
    TINY_HORIZON,
    TINY_NOW_T90M,
    TINY_SEASON,
    TINY_TICK_GW,
    TRANSFER_PLAYER_KEY,
    build_tiny_world,
    seed_tiny_world_bucket,
)

_HAS_RCLONE = shutil.which("rclone") is not None

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(not _HAS_RCLONE, reason="rclone binary not installed"),
]

# Unpatched, so pinning the clock a second time never wraps the first pin.
_REAL_RUN_OPS_TICK: Callable[..., object] = ops_tick_module.run_ops_tick

# After GW3 is checked, inside the quiet window before GW5's T−24h: no
# checkpoint is due and the background fingerprint run is skipped.
_MIDWEEK_AFTER_GW3 = DEADLINES[DOUBLE_GW] - timedelta(hours=24, minutes=30)

# GW3 as played: fixture 300 (Arsenal v Bournemouth), 301 (Villa v Fulham).
# Teams 4 and 6 blank (their fixture 302 moved to GW5).
_GW3_FIXTURES = {300, 301}
# FPL team codes at home in GW3 (Arsenal, Aston Villa). The transferred
# player is a Fulham (away) player by GW3.
_GW3_HOME_TEAM_KEYS = {3, 7}
# Event-live points in the tiny world: 6 at home, 2 away.
_HOME_POINTS, _AWAY_POINTS = 6, 2

_PREDICT_TABLES: dict[str, type[pa.DataFrameModel]] = {
    "player_fixture": LedgerSchema,
    "minutes": ComponentMinutesSchema,
    "scoreline": ComponentScorelineSchema,
    "involvement": ComponentInvolvementSchema,
}
_POST_GW_TABLES: dict[str, type[pa.DataFrameModel]] = {
    "scorecard": PostGwScorecardSchema,
    "attribution": PostGwAttributionSchema,
    "biggest_misses": PostGwBiggestMissSchema,
    "forecast_scores": ForecastScoresSchema,
    "forecast_score_agg": ForecastScoreAggSchema,
    "line_comparison": LineComparisonSchema,
}


def _cli(argv: list[str]) -> int:
    """Run ``fplt <argv>`` in-process and return its exit code."""
    try:
        main(argv)
    except SystemExit as exc:
        return 0 if exc.code is None else int(exc.code)
    return 0


def _stub_plan(model_id: str, season: str, gw: int) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "model_id": [model_id],
            "as_of_season": [season],
            "as_of_gw": [gw],
            "target_gw": [gw],
            "step": [0],
            "player_key": [100],
            "position": ["MID"],
            "team_key": [1],
            "in_xi": [True],
            "captain": [True],
            "vice": [False],
            "bought": [False],
            "sold": [False],
            "xpts": [1.0],
            "hit": [0.0],
        }
    )


def _configure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """Seed the tiny-world bucket and point the CLI at it; return dirs.

    Same network replacements as ``test_tiny_world_e2e.py``. The data dir
    starts empty, so the first ``fplt data curate`` bootstraps.
    """
    bucket = tmp_path / "bucket"
    data = tmp_path / "data"
    data.mkdir()
    seed_tiny_world_bucket(bucket, build_tiny_world())
    remote = Remote(target=str(bucket), kind="data", env={})
    monkeypatch.setattr(
        "fplt.data.remote.Remote.from_settings",
        classmethod(lambda cls, s, bucket=None: remote),
    )
    monkeypatch.setenv("FPLT_DATA_DIR", str(data))
    monkeypatch.setenv("FPLT_DATA_BUCKET", "fplt-data")
    monkeypatch.setenv("FPLT_R2_ACCOUNT_ID", "test")
    monkeypatch.setenv("FPLT_R2_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("FPLT_R2_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("FPLT_MC_BACKEND", "python")
    monkeypatch.setenv("JOB_STARTED_AT", "1700000000")
    get_settings.cache_clear()
    ops = e2e_production_ops(horizon=TINY_HORIZON)
    for target in (
        "fplt.automation.production.load_production_ops",
        "fplt.automation.ops_tick.load_production_ops",
        "fplt.automation.post_gw.load_production_ops",
    ):
        monkeypatch.setattr(target, lambda: ops)

    def _official(*args: object, **kwargs: object) -> object:
        kwargs.setdefault("chip_arm", "off")
        return run_official_checkpoint(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr("fplt.automation.ops_tick.run_official_checkpoint", _official)
    monkeypatch.setattr(
        "fplt.automation.cycle.archive_if_missing", lambda *a, **k: None
    )
    # The tiny world's raw/ holds FPL captures only: each curate also stages
    # the side sources the production spec declares, so its F4 coverage check
    # holds (§5.2). The rows are deterministic, so rebuild parity still holds.
    stage_derived = curate_module._stage_derived  # pyright: ignore[reportPrivateUsage]

    def _stage(store: DataStore) -> None:
        stage_derived(store)
        add_declared_sources(store)

    monkeypatch.setattr(curate_module, "_stage_derived", _stage)
    monkeypatch.setattr(
        "fplt.automation.post_gw.fetch_gw_context", lambda *a, **k: GwContext()
    )
    return bucket, data


def _seed_tick_state(data: Path, bucket: Path) -> None:
    """T−24h / T−6h done for GW3; checked GW1s count as planned (catch_up).

    The tick lists checkpoint markers on the data bucket (preferred over the
    local tree), so they also go where an earlier tick would have pushed them.
    """
    key = GWKey(TINY_SEASON, TINY_TICK_GW)
    for root in (data, bucket):
        write_plan_checkpoint_marker(root, key, "T-24h", primary_line=E2E_LINE)
        write_plan_checkpoint_marker(root, key, "T-6h", primary_line=E2E_LINE)
        write_notified_marker(root, key)
    model_id = load_model_specs()[E2E_MODEL].model_id
    for season in (TINY_SEASON, *PRIOR_SEASONS):
        write_test_plan_run(data, _stub_plan(model_id, season, 1), report="# stub")


def _pin_tick_clock(monkeypatch: pytest.MonkeyPatch, now: datetime) -> None:
    """Make ``fplt ops-tick`` run at ``now``."""
    monkeypatch.setattr(
        ops_tick_module,
        "run_ops_tick",
        lambda *args, **kwargs: _REAL_RUN_OPS_TICK(*args, **{**kwargs, "now": now}),
    )


def _assert_curated(data: Path, bucket: Path, *, raw_cutoff: datetime) -> str:
    """Pointer published locally and on the bucket; staged tables validate."""
    pointer = load_curated_latest(data)
    assert pointer is not None, "status/curated/latest.json missing"
    assert pointer.raw_cutoff == raw_cutoff
    assert (bucket / "status" / "curated" / "latest.json").is_file()
    assert (bucket / "curated" / "builds" / f"build={pointer.build_id}.json").is_file()
    manifest = load_build_manifest(data, pointer.build_id)
    for name, entry in manifest.tables.items():
        table = data / "curated" / "tables" / name / f"sha={entry.sha}.parquet"
        frame = pl.read_parquet(table)
        assert frame.height == entry.rows, name
        if name in STAGED_SCHEMAS:
            STAGED_SCHEMAS[name].validate(frame)
    return pointer.build_id


def _post_gw_run_id(store: Store, key: GWKey) -> str | None:
    runs = store.runs(kind="official", run_type="eval")
    for run_id in [] if runs.is_empty() else runs["run_id"].to_list():
        manifest = store.manifest(run_id)
        if (
            manifest is not None
            and manifest.purpose == "post_gw"
            and manifest.tags.get("gw") == f"{key.season}-{key.gw}"
        ):
            return run_id
    return None


@pytest.mark.timeout(300)
def test_cli_chain_curate_predict_plan_post_gw(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """curate → ops-tick (predict, plan) → curate → ops-tick (post_gw)."""
    bucket, data = _configure(tmp_path, monkeypatch)

    # curate.yml on an empty data dir: full bootstrap from raw/.
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    pre_gw3 = max(capture.captured_at for capture in build_tiny_world().captures)
    first_build = _assert_curated(data, bucket, raw_cutoff=pre_gw3)

    # ops-tick.yml at T−90m before GW3: official predict → plan → pointer.
    _seed_tick_state(data, bucket)
    _pin_tick_clock(monkeypatch, TINY_NOW_T90M)
    assert _cli(["ops-tick", "--source", "auto"]) == 0

    store = Store(data)
    plan_manifest = store.official(
        season=TINY_SEASON, gw=TINY_TICK_GW, line=E2E_LINE, checkpoint="T-90m"
    )
    assert plan_manifest is not None, "official T-90m plan pointer missing"
    assert plan_manifest.run_type == "plan"
    assert plan_manifest.build_id == first_build
    pointer = (
        bucket
        / "official"
        / f"season={TINY_SEASON}"
        / f"gw={TINY_TICK_GW}"
        / "checkpoint=T-90m"
        / f"line={E2E_LINE}.json"
    )
    assert pointer.is_file(), "T-90m pointer not pushed to the data bucket"
    plan = PlanSchema.validate(store.load("plans", run=plan_manifest).collect())
    steps = plan.select("step", "target_gw").unique().sort("step")
    assert steps.rows() == [(0, TINY_TICK_GW), (1, BLANK_GW), (2, DOUBLE_GW)]
    assert plan.filter((pl.col("step") == 0) & pl.col("in_xi")).height == 11
    # Blank GW4 is a zero-points step.
    assert plan.filter(pl.col("target_gw") == BLANK_GW)["xpts"].sum() == 0.0

    predict_id = plan_manifest.parent_run_id
    assert predict_id, "plan missing parent_run_id (predict)"
    for table, schema in _PREDICT_TABLES.items():
        frame = schema.validate(store.load(table, run=predict_id).collect())
        assert not frame.is_empty(), table
    assert not store.load("points_pmf", run=predict_id).collect().is_empty()

    # Capture drops GW3 results (finished, data_checked, event_live).
    seed_tiny_world_bucket(bucket, build_tiny_world(gw3_checked=True), after=pre_gw3)
    assert _cli(["data", "curate", "--source", "bucket"]) == 0
    second_build = _assert_curated(data, bucket, raw_cutoff=GW3_RESULTS_AT)
    assert second_build != first_build

    # ops-tick mid-week: GW3 is checked, so post_gw scores the GW3 plan.
    _pin_tick_clock(monkeypatch, _MIDWEEK_AFTER_GW3)
    assert _cli(["ops-tick", "--source", "auto"]) == 0

    store = Store(data)
    post_gw_id = _post_gw_run_id(store, GWKey(TINY_SEASON, TINY_TICK_GW))
    assert post_gw_id is not None, "post_gw run for GW3 missing"
    post_gw = store.manifest(post_gw_id)
    assert post_gw is not None
    assert post_gw.build_id == second_build
    tables = {
        name: schema.validate(store.load(name, run=post_gw_id).collect())
        for name, schema in _POST_GW_TABLES.items()
    }
    scorecard = tables["scorecard"]
    assert scorecard.select("season", "gw").rows() == [(TINY_SEASON, TINY_TICK_GW)]
    assert scorecard["model_id"].to_list() == [plan_manifest.model_id]

    # Actuals reach scoring: only GW3's played fixtures, each player's
    # event-live points, and the transferred player at his new club.
    scores = tables["forecast_scores"]
    assert set(scores["fixture_id"].to_list()) == _GW3_FIXTURES
    home = (pl.col("player_key") // 100).is_in(list(_GW3_HOME_TEAM_KEYS)) & (
        pl.col("player_key") != TRANSFER_PLAYER_KEY
    )
    expected = pl.when(home).then(_HOME_POINTS).otherwise(_AWAY_POINTS)
    assert scores.filter(pl.col("y") != expected).is_empty()
    moved = scores.filter(pl.col("player_key") == TRANSFER_PLAYER_KEY)
    assert moved["fixture_id"].to_list() == [301]

    # No GW5 checkpoint was due mid-week.
    assert store.official(season=TINY_SEASON, gw=DOUBLE_GW, line=E2E_LINE) is None
