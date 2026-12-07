"""Tests for ``fplt data runs`` (``fplt.store.run_query``).

The buckets are local directories and rclone is emulated (same pattern as
``test_pull_experiments``), so no binary and no network are needed.
"""

from __future__ import annotations

import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest
from pydantic import SecretStr

from fplt.cli import main
from fplt.data import remote as remote_mod
from fplt.data.remote import Remote, RemoteError
from fplt.schemas.catalog import CATALOG_RUN_COLUMNS
from fplt.settings import Settings, get_settings
from fplt.store.catalog import catalog_inbox_dir, catalog_runs_path
from fplt.store.pull_official import RunPullResult
from fplt.store.run_query import (
    RunQuery,
    filter_runs,
    format_runs_table,
    query_runs,
    read_remote_runs,
    require_catalog_remotes,
)

_T0 = datetime(2026, 11, 1, 12, 0, tzinfo=UTC)


def _fake_rclone(args: list[str], *, env: dict[str, str]) -> None:
    """Emulate ``rclone copy SRC DEST --immutable`` on local paths."""
    assert args[0] == "copy"
    src, dest = Path(args[1]), Path(args[2])
    if not src.exists():
        raise RemoteError("directory not found")
    for path in sorted(p for p in src.rglob("*") if p.is_file()):
        target = dest / path.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)


@pytest.fixture(autouse=True)
def _local_rclone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(remote_mod, "_rclone", _fake_rclone)


def _row(
    run_id: str,
    *,
    hours: int = 0,
    spec_label: str = "dc_layered_v4_native",
    season: str = "2025-26",
    run_type: str = "predict",
    n_as_of: int = 38,
    horizon: int = 3,
    kind: str = "adhoc",
    purpose: str = "walk-forward predict",
    model_id: str = "m1",
) -> dict[str, object]:
    started = _T0 + timedelta(hours=hours)
    return {
        "run_id": run_id,
        "kind": kind,
        "mode": "backtest",
        "purpose": purpose,
        "experiment_id": None,
        "arm": None,
        "run_type": run_type,
        "spec_hash": "a" * 64,
        "spec_label": spec_label,
        "model_id": model_id,
        "line": None,
        "plan_horizon": None,
        "squad_mode": None,
        "prev_run_id": None,
        "code_sha": "0123456789abcdef",
        "code_dirty": False,
        "prod_tag": None,
        "fplt_mc_version": None,
        "lockfile_hash": "b" * 64,
        "build_id": None,
        "as_of_season": season,
        "as_of_gw": 1,
        "deadline_utc": _T0,
        "n_as_of": n_as_of,
        "horizon": horizon,
        "checkpoint": None,
        "host": "test",
        "started_at": started,
        "finished_at": started,
        "status": "succeeded",
        "parent_run_id": None,
    }


def _frame(rows: list[dict[str, object]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=CATALOG_RUN_COLUMNS)


def _write_compacted(bucket: Path, rows: list[dict[str, object]]) -> None:
    path = catalog_runs_path(bucket)
    path.parent.mkdir(parents=True, exist_ok=True)
    _frame(rows).write_parquet(path)


def _write_inbox(bucket: Path, row: dict[str, object]) -> None:
    inbox = catalog_inbox_dir(bucket)
    inbox.mkdir(parents=True, exist_ok=True)
    _frame([row]).write_parquet(inbox / f"run={row['run_id']}.parquet")


@pytest.fixture
def buckets(tmp_path: Path) -> tuple[Path, Path, Remote, Remote]:
    data_dir, lab_dir = tmp_path / "data", tmp_path / "lab"
    data_dir.mkdir()
    lab_dir.mkdir()
    data = Remote(target=str(data_dir), kind="data", env={})
    lab = Remote(target=str(lab_dir), kind="lab", env={})
    return data_dir, lab_dir, data, lab


def _with_bucket(rows: list[dict[str, object]], bucket: str = "data") -> pl.DataFrame:
    return _frame(rows).with_columns(bucket=pl.lit(bucket))


# --- reading / dedupe ---------------------------------------------------------


def test_read_remote_runs_unions_buckets_and_dedupes(
    buckets: tuple[Path, Path, Remote, Remote],
) -> None:
    data_dir, lab_dir, data, lab = buckets
    _write_compacted(data_dir, [_row("r_a"), _row("r_both")])
    # Inbox row for r_a replaces the compacted one (newer purpose wins).
    _write_inbox(data_dir, _row("r_a", purpose="inbox copy"))
    _write_compacted(lab_dir, [_row("r_lab"), _row("r_both", purpose="lab copy")])
    out = read_remote_runs([data, lab]).sort("run_id")
    assert out["run_id"].to_list() == ["r_a", "r_both", "r_lab"]
    assert out["bucket"].to_list() == ["data", "data", "lab"]
    by_id = dict(zip(out["run_id"], out["purpose"], strict=True))
    assert by_id["r_a"] == "inbox copy"
    assert by_id["r_both"] == "walk-forward predict"  # data bucket listed first


def test_read_remote_runs_bucket_without_catalog_is_empty(
    buckets: tuple[Path, Path, Remote, Remote],
) -> None:
    _data_dir, lab_dir, data, lab = buckets
    _write_compacted(lab_dir, [_row("r_lab")])
    assert read_remote_runs([data, lab])["run_id"].to_list() == ["r_lab"]
    empty = read_remote_runs([data])
    assert empty.is_empty()
    assert "bucket" in empty.columns


def test_read_remote_runs_propagates_other_errors(
    buckets: tuple[Path, Path, Remote, Remote], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(args: list[str], *, env: dict[str, str]) -> None:
        raise RemoteError("access denied")

    monkeypatch.setattr(remote_mod, "_rclone", boom)
    with pytest.raises(RemoteError, match="access denied"):
        read_remote_runs([buckets[2]])


# --- filtering ----------------------------------------------------------------


def test_filter_runs_default_keeps_succeeded_newest_first() -> None:
    failed = {**_row("r_fail", hours=5), "status": "failed"}
    runs = _with_bucket([_row("r_old", hours=0), _row("r_new", hours=2), failed])
    out = filter_runs(runs, RunQuery())
    assert out["run_id"].to_list() == ["r_new", "r_old"]
    assert filter_runs(runs, RunQuery(status=None)).height == 3


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (RunQuery(run_type="plan"), ["r_plan"]),
        (RunQuery(spec_label="other"), ["r_spec"]),
        (RunQuery(model_id="m2"), ["r_model"]),
        (RunQuery(season="2024-25"), ["r_season"]),
        (RunQuery(kind="official"), ["r_kind"]),
        (RunQuery(min_n_as_of=30), ["r_base", "r_plan", "r_spec", "r_model"]),
        (RunQuery(min_horizon=5), ["r_h6"]),
        (RunQuery(purpose="WALK"), []),
        (RunQuery(purpose="nightly"), ["r_kind"]),
    ],
)
def test_filter_runs_each_filter(query: RunQuery, expected: list[str]) -> None:
    runs = _with_bucket(
        [
            _row("r_base", hours=9),
            _row("r_plan", hours=8, run_type="plan"),
            _row("r_spec", hours=7, spec_label="other"),
            _row("r_model", hours=6, model_id="m2"),
            _row("r_season", hours=5, season="2024-25", n_as_of=10),
            _row("r_kind", hours=4, kind="official", purpose="nightly", n_as_of=5),
            _row("r_h6", hours=3, horizon=6, n_as_of=20),
        ]
    )
    assert filter_runs(runs, query)["run_id"].to_list() == expected


def test_filter_runs_latest_per_spec_season_horizon() -> None:
    runs = _with_bucket(
        [
            _row("r_a_old", hours=0),
            _row("r_a_new", hours=3),
            _row("r_h1", hours=1, horizon=1),
            _row("r_s24", hours=2, season="2024-25"),
            _row("r_spec", hours=4, spec_label="other"),
        ]
    )
    out = filter_runs(runs, RunQuery(latest=True))
    assert out["run_id"].to_list() == ["r_spec", "r_a_new", "r_s24", "r_h1"]


def test_filter_runs_ties_break_on_run_id() -> None:
    runs = _with_bucket([_row("r_1"), _row("r_2")])
    assert filter_runs(runs, RunQuery())["run_id"].to_list() == ["r_2", "r_1"]
    latest = filter_runs(runs, RunQuery(latest=True))
    assert latest["run_id"].to_list() == ["r_2"]


def test_query_runs_end_to_end(buckets: tuple[Path, Path, Remote, Remote]) -> None:
    data_dir, lab_dir, data, lab = buckets
    _write_compacted(data_dir, [_row("r_data", hours=1, horizon=1)])
    _write_compacted(lab_dir, [_row("r_lab", hours=2)])
    out = query_runs([data, lab], RunQuery(min_horizon=3))
    assert out["run_id"].to_list() == ["r_lab"]
    assert out["bucket"].to_list() == ["lab"]


# --- table --------------------------------------------------------------------


def test_format_runs_table_aligns_and_truncates_sha() -> None:
    runs = _with_bucket([_row("r_long_id_1", purpose="p")], bucket="lab")
    lines = format_runs_table(runs).splitlines()
    assert lines[0].split() == [
        "run_id",
        "bucket",
        "spec_label",
        "season",
        "n_as_of",
        "horizon",
        "code_sha",
        "started_at",
        "purpose",
    ]
    assert lines[1].split() == [
        "r_long_id_1",
        "lab",
        "dc_layered_v4_native",
        "2025-26",
        "38",
        "3",
        "01234567",
        "2026-11-01T12:00:00Z",
        "p",
    ]
    assert lines[0].index("bucket") == lines[1].index("lab")


# --- credentials / bucket selection -------------------------------------------


def _settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "data_bucket": "fplt-data",
        "lab_bucket": "fplt-lab",
        "r2_account_id": "a",
        "r2_access_key_id": SecretStr("k"),
        "r2_secret_access_key": SecretStr("s"),
    }
    base.update(overrides)
    return Settings.model_validate(base)


@pytest.mark.parametrize(
    ("bucket", "targets"),
    [
        ("data", ["fplt:fplt-data"]),
        ("lab", ["fplt:fplt-lab"]),
        ("both", ["fplt:fplt-data", "fplt:fplt-lab"]),
    ],
)
def test_require_catalog_remotes_selects_buckets(
    bucket: str, targets: list[str]
) -> None:
    remotes = require_catalog_remotes(bucket, _settings())  # type: ignore[arg-type]
    assert [r.target for r in remotes] == targets
    assert [r.kind for r in remotes] == [t.split("-")[-1] for t in targets]


def test_require_catalog_remotes_same_bucket_once() -> None:
    remotes = require_catalog_remotes("both", _settings(lab_bucket="fplt-data"))
    assert [r.target for r in remotes] == ["fplt:fplt-data"]


@pytest.mark.parametrize(
    ("bucket", "overrides", "needle"),
    [
        ("lab", {"lab_bucket": None}, "requires FPLT_LAB_BUCKET and FPLT_R2_"),
        ("data", {"data_bucket": None}, "requires FPLT_DATA_BUCKET and FPLT_R2_"),
        ("both", {"r2_account_id": None}, "FPLT_DATA_BUCKET and FPLT_LAB_BUCKET"),
    ],
)
def test_require_catalog_remotes_missing_credentials(
    bucket: str, overrides: dict[str, object], needle: str
) -> None:
    with pytest.raises(RemoteError, match=needle):
        require_catalog_remotes(bucket, _settings(**overrides))  # type: ignore[arg-type]


# --- CLI ----------------------------------------------------------------------


@pytest.fixture
def cli_buckets(
    buckets: tuple[Path, Path, Remote, Remote],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> dict[str, object]:
    data_dir, lab_dir, data, lab = buckets
    _write_compacted(data_dir, [_row("r_data", hours=1, horizon=1)])
    _write_compacted(lab_dir, [_row("r_lab_old", hours=2), _row("r_lab_new", hours=3)])
    seen: dict[str, object] = {"pulled": []}

    def fake_remotes(bucket: str, settings: Settings | None = None) -> list[Remote]:
        seen["bucket"] = bucket
        return {"data": [data], "lab": [lab], "both": [data, lab]}[bucket]

    def fake_pull_run(
        data_root: Path, remotes: list[Remote], run_id: str, **kwargs: object
    ) -> RunPullResult:
        seen["pulled"].append((data_root, run_id, kwargs["build_remote"]))  # type: ignore[union-attr]
        return RunPullResult(
            run_id=run_id, parent_run_id=None, build_ids=(), n_written=2
        )

    monkeypatch.setattr("fplt.store.run_query.require_catalog_remotes", fake_remotes)
    monkeypatch.setattr(
        "fplt.store.pull_official.require_run_pull_remotes",
        lambda settings=None: (data, [data, lab]),
    )
    monkeypatch.setattr("fplt.store.pull_official.pull_run", fake_pull_run)
    seen["data"] = data
    seen["local"] = tmp_path / "local"
    return seen


def test_cli_data_runs_prints_table(
    cli_buckets: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "runs", "--run-type", "predict", "--spec", "dc_layered_v4_native"])
    out = capsys.readouterr().out.splitlines()
    assert cli_buckets["bucket"] == "both"
    assert [line.split()[0] for line in out] == [
        "run_id",
        "r_lab_new",
        "r_lab_old",
        "r_data",
    ]
    assert cli_buckets["pulled"] == []


def test_cli_data_runs_latest_pull(
    cli_buckets: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    local = cli_buckets["local"]
    main(
        ["data", "runs", "--bucket", "lab", "--season", "2025-26"]
        + ["--min-as-of", "20", "--min-horizon", "3", "--latest", "--pull"]
        + ["--data-dir", str(local)]
    )
    out = capsys.readouterr().out
    assert cli_buckets["bucket"] == "lab"
    assert "r_lab_old" not in out
    assert "run pull: run=r_lab_new new_files=2" in out
    assert cli_buckets["pulled"] == [(local, "r_lab_new", cli_buckets["data"])]


def test_cli_data_runs_pull_defaults_to_settings_data_dir(
    cli_buckets: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path / "mirror"))
    get_settings.cache_clear()
    try:
        main(["data", "runs", "--bucket", "data", "--pull"])
    finally:
        get_settings.cache_clear()
    pulled = cli_buckets["pulled"]
    assert [(p[0], p[1]) for p in pulled] == [(tmp_path / "mirror", "r_data")]  # type: ignore[union-attr]


def test_cli_data_runs_no_match_skips_pull(
    cli_buckets: dict[str, object], capsys: pytest.CaptureFixture[str]
) -> None:
    main(["data", "runs", "--spec", "nope", "--pull"])
    assert capsys.readouterr().out.strip() == "no matching runs"
    assert cli_buckets["pulled"] == []


def test_cli_data_runs_remote_error_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("FPLT_DATA_BUCKET", "")
    monkeypatch.setenv("FPLT_LAB_BUCKET", "")
    get_settings.cache_clear()
    try:
        with pytest.raises(SystemExit) as exc:
            main(["data", "runs", "--bucket", "lab"])
    finally:
        get_settings.cache_clear()
    assert exc.value.code == 1
    assert "fplt data runs --bucket lab requires FPLT_LAB_BUCKET" in (
        capsys.readouterr().err
    )
