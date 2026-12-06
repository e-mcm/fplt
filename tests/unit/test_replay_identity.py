"""Post-GW replay runs never pass for live runs (#40)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from fplt.data.store import DataStore
from fplt.models.predictions import empty_predictions
from fplt.models.spec import load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.schemas.manifests import BuildManifest, BuildTableEntry
from fplt.store import fingerprint as fp_mod
from fplt.store.builds import build_from_staged
from fplt.store.fingerprint import required_tables, run_fingerprint
from fplt.store.push import load_run_manifest
from fplt.store.runs import (
    MISSING_INPUTS_TAG,
    REPLAY_SOURCE,
    SOURCE_TAG,
    is_replay_run,
    write_predict_run,
)
from fplt.types import GWKey
from tests.builders import build_league

_TS = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)
_SEASON = "2024-25"


def _build(tables: dict[str, str]) -> BuildManifest:
    return BuildManifest(
        build_id="b" * 64,
        created_at=_TS,
        staging_version=1,
        code_sha="abc1234",
        raw_manifest_hash="r" * 64,
        raw_cutoff=_TS,
        tables={
            name: BuildTableEntry(sha=sha, rows=1, schema_hash="s" * 64)
            for name, sha in tables.items()
        },
    )


def _inputs() -> tuple[object, BuildManifest, set[str]]:
    spec = load_model_specs()["rolling_mean_v1"]
    needed = required_tables(spec)
    build = _build({name: f"{i:064d}" for i, name in enumerate(sorted(needed))})
    return spec, build, needed


def test_live_fingerprint_payload_has_no_mode_key() -> None:
    """Adding ``mode`` must not move any existing live fingerprint."""
    spec, build, needed = _inputs()
    key = GWKey(_SEASON, 3)
    expected = fp_mod._sha256_canonical(  # noqa: SLF001 - pin the live payload
        {
            "spec_hash": spec_hash(spec),  # type: ignore[arg-type]
            "prod_tag": None,
            "target_gw": {"season": key.season, "gw": key.gw},
            "run_type": "predict",
            "kind": "adhoc",
            "tables": fp_mod._table_sha_pairs(build, needed),  # noqa: SLF001
        }
    )
    common = {
        "spec": spec,
        "build": build,
        "target_gw": key,
        "run_type": "predict",
        "kind": "adhoc",
        "tables": needed,
    }
    assert run_fingerprint(**common) == expected  # type: ignore[arg-type]
    assert run_fingerprint(**common, mode="live") == expected  # type: ignore[arg-type]


@pytest.mark.parametrize("extra", [None, {"line": "v4_h3"}])
def test_replay_fingerprint_differs_from_live(extra: dict[str, str] | None) -> None:
    spec, build, needed = _inputs()
    common = {
        "spec": spec,
        "build": build,
        "target_gw": GWKey(_SEASON, 3),
        "run_type": "predict",
        "kind": "adhoc",
        "tables": needed,
        "extra": extra,
    }
    live = run_fingerprint(**common)  # type: ignore[arg-type]
    replay = run_fingerprint(**common, mode="backtest")  # type: ignore[arg-type]
    assert replay != live
    assert replay == run_fingerprint(**common, mode="backtest")  # type: ignore[arg-type]


def test_replay_predict_run_records_mode_and_source(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    build_from_staged(tmp_path, code_sha="test")
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        mode="backtest",
        tags={SOURCE_TAG: REPLAY_SOURCE},
    )
    stored = load_run_manifest(tmp_path, manifest.run_id)
    assert stored.mode == "backtest"
    assert stored.kind == "adhoc"
    assert stored.tags[SOURCE_TAG] == REPLAY_SOURCE
    assert is_replay_run(stored)


def test_replay_tags_merge_with_missing_inputs(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    (fixtures := store.path("fixtures")).unlink()
    assert not fixtures.exists()
    build_from_staged(tmp_path, code_sha="test")
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
        mode="backtest",
        tags={SOURCE_TAG: REPLAY_SOURCE},
    )
    assert manifest.tags[SOURCE_TAG] == REPLAY_SOURCE
    assert "fixtures" in manifest.tags[MISSING_INPUTS_TAG].split(",")


def test_live_predict_run_is_not_replay(tmp_path: Path) -> None:
    store = build_league(DataStore(tmp_path))
    spec = load_model_specs()["rolling_mean_v1"]
    as_of = GWKey(_SEASON, 2)
    manifest = write_predict_run(
        tmp_path,
        spec=spec,
        as_of=as_of,
        deadline_utc=store.deadline(as_of),
        horizon=1,
        frame=empty_predictions(),
    )
    assert manifest.mode == "live"
    assert SOURCE_TAG not in manifest.tags
    assert not is_replay_run(manifest)
