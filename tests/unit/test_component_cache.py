"""Toolkit 5 / experiments step 4: component output cache + composite hook."""

from __future__ import annotations

import json
import os
import time
from datetime import timedelta
from pathlib import Path
from typing import Any

import polars as pl
import pytest

import fplt.models.component_cache as component_cache
import fplt.models.composite  # noqa: F401 — registers dc_layered
from fplt.data.pit import PITData
from fplt.data.store import DataStore
from fplt.models.code_fingerprint import (
    component_code_fingerprint,
    registered_components_fingerprint,
)
from fplt.models.component_cache import (
    LAYERED_COMPONENT_SLOTS,
    LAYERED_COMPONENT_UPSTREAM,
    UnknownComponentSlotError,
    component_cache_dir,
    component_cache_key,
    component_hashes_for_spec,
    component_upstream,
    fit_or_load_component,
    load_component,
    prune_component_cache,
    reusable_slots,
    save_component,
    transitive_dependents,
    upstream_component_hashes,
)
from fplt.models.composite import CompositePredictor
from fplt.models.spec import ModelSpec, load_model_specs
from fplt.models.spec_identity import spec_hash
from fplt.schemas.manifests import RunManifest
from fplt.schemas.predictions import PredictionSchema
from fplt.types import GWKey
from tests.builders import add_declared_sources, build_league
from tests.unit.test_data_model_schemas import _run_kwargs

_AS_OF = GWKey("2024-25", 1)
_HORIZON = [GWKey("2024-25", 1)]
_KEYS = ["target_season", "target_gw", "player_key", "fixture_id"]


def _layered_small() -> ModelSpec:
    """dc_layered_v4 with a cheap sim count for unit tests."""
    base = load_model_specs()["dc_layered_v4"]
    return base.model_copy(
        update={"params": {**base.params, "n_sims": 40, "mc_backend": "python"}}
    )


def _minutes_arm(base: ModelSpec, blend: float) -> ModelSpec:
    minutes = base.components["minutes"].model_copy(
        update={
            "params": {
                **base.components["minutes"].params,
                "logistic_blend": blend,
            }
        }
    )
    return base.model_copy(
        update={"components": {**base.components, "minutes": minutes}}
    )


def _sorted(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.sort(_KEYS)


def test_run_manifest_accepts_component_run_type() -> None:
    """RunType gains ``component`` (#405 / AGENTS.md §7)."""
    manifest = RunManifest.model_validate(
        _run_kwargs(run_type="component", tags={"component": "minutes"})
    )
    assert manifest.run_type == "component"
    assert manifest.tags["component"] == "minutes"


def test_dependency_graph_is_explicit() -> None:
    """Layered slots are declared; involvement has no upstream component."""
    assert set(LAYERED_COMPONENT_UPSTREAM) == set(LAYERED_COMPONENT_SLOTS)
    assert LAYERED_COMPONENT_UPSTREAM["involvement"] == ()
    assert LAYERED_COMPONENT_UPSTREAM["minutes"] == ()
    # Planned lineup multipliers that read minutes must list minutes upstream.
    with_lineup = {
        **LAYERED_COMPONENT_UPSTREAM,
        "lineup_multipliers": ("minutes",),
    }
    assert transitive_dependents("minutes", graph=with_lineup) == frozenset(
        {"lineup_multipliers"}
    )
    assert transitive_dependents("score") == frozenset()


def test_upstream_change_invalidates_downstream_cache_key() -> None:
    """A changed upstream hash changes the downstream cache key."""
    deadline = _AS_OF
    common = {
        "code_fingerprint": "f" * 64,
        "lockfile_hash": "d" * 64,
        "data_digest": "1" * 64,
        "deadline": deadline,
    }
    graph = {
        "score": (),
        "minutes": (),
        "involvement": (),
        "other": ("minutes",),
    }
    hashes_a = {
        "score": "1" * 64,
        "minutes": "2" * 64,
        "involvement": "3" * 64,
        "other": "4" * 64,
    }
    hashes_b = {**hashes_a, "minutes": "9" * 64}
    key_a = component_cache_key(
        component_spec_hash=hashes_a["other"],
        upstream_hashes=upstream_component_hashes("other", hashes_a, graph=graph),
        **common,
    )
    key_b = component_cache_key(
        component_spec_hash=hashes_b["other"],
        upstream_hashes=upstream_component_hashes("other", hashes_b, graph=graph),
        **common,
    )
    assert key_a != key_b
    # Unrelated score key is stable when only minutes changes.
    score_a = component_cache_key(
        component_spec_hash=hashes_a["score"],
        upstream_hashes=upstream_component_hashes("score", hashes_a, graph=graph),
        **common,
    )
    score_b = component_cache_key(
        component_spec_hash=hashes_b["score"],
        upstream_hashes=upstream_component_hashes("score", hashes_b, graph=graph),
        **common,
    )
    assert score_a == score_b
    assert "other" in transitive_dependents("minutes", graph=graph)


def test_reusable_slots_skips_changed_minutes() -> None:
    """A minutes arm reuses score / involvement / other from the control."""
    control = _layered_small()
    arm = _minutes_arm(control, blend=0.9)
    assert control.components["minutes"].params.get("logistic_blend") != 0.9
    assert reusable_slots(control, arm) == frozenset({"score", "involvement", "other"})
    assert reusable_slots(control, control) == frozenset(LAYERED_COMPONENT_SLOTS)


def test_reusable_slots_needs_the_same_training_seasons() -> None:
    """Equal component specs fitted on other seasons are different fits."""
    control = _layered_small()
    window = control.train_window.model_copy(update={"seasons_back": 1})
    arm = control.model_copy(update={"train_window": window})
    assert component_hashes_for_spec(arm) == component_hashes_for_spec(control)
    assert reusable_slots(control, arm) == frozenset()
    assert reusable_slots(arm, arm) == frozenset(LAYERED_COMPONENT_SLOTS)


def test_cache_round_trip_and_fit_or_load(tmp_path: Path) -> None:
    """save/load and fit_or_load_component hit after the first miss."""
    control = _layered_small()
    hashes = component_hashes_for_spec(control)
    calls = {"n": 0}

    def _fit() -> dict[str, str]:
        calls["n"] += 1
        return {"fitted": "score"}

    first, key, hit = fit_or_load_component(
        tmp_path,
        slot="score",
        component_spec=control.components["score"],
        component_hashes=hashes,
        lockfile_hash="e" * 64,
        data_digest="b" * 64,
        deadline=_AS_OF,
        fit=_fit,
    )
    assert hit is False
    assert calls["n"] == 1
    assert first == {"fitted": "score"}
    second, key2, hit2 = fit_or_load_component(
        tmp_path,
        slot="score",
        component_spec=control.components["score"],
        component_hashes=hashes,
        lockfile_hash="e" * 64,
        data_digest="b" * 64,
        deadline=_AS_OF,
        fit=_fit,
    )
    assert hit2 is True
    assert key2 == key
    assert second == first
    assert calls["n"] == 1
    assert load_component(tmp_path, key) == first
    with pytest.raises(FileExistsError):
        save_component(tmp_path, key, {"fitted": "other"})


def test_arm_reusing_cached_components_is_bit_identical(tmp_path: Path) -> None:
    """Cached unchanged components + refit minutes == full arm refit."""
    store = add_declared_sources(build_league(DataStore(tmp_path / "league")))
    view = PITData(store).view(_AS_OF)
    control_spec = _layered_small()
    arm_spec = _minutes_arm(control_spec, blend=0.85)

    control = CompositePredictor(control_spec)
    control.fit(view)

    full_arm = CompositePredictor(arm_spec)
    full_arm.fit(view)
    full_pred = _sorted(full_arm.predict(view, _HORIZON))

    reuse = reusable_slots(control_spec, arm_spec)
    assert reuse == frozenset({"score", "involvement", "other"})
    precomputed = {
        "score": control.score_model,
        "involvement": control.involvement_model,
        "other": control._other,
    }
    hooked = CompositePredictor(arm_spec)
    hooked.fit(view, precomputed=precomputed)
    hooked_pred = _sorted(hooked.predict(view, _HORIZON))
    assert hooked_pred.equals(full_pred)


def test_composite_hook_passes_schema_and_leakage(tmp_path: Path) -> None:
    """Contract suite behaviours (schema + leakage) hold with the hook."""
    store = add_declared_sources(build_league(DataStore(tmp_path / "league")))
    view = PITData(store).view(_AS_OF)
    spec = _layered_small()
    baseline = CompositePredictor(spec)
    baseline.fit(view)
    expected = _sorted(baseline.predict(view, _HORIZON))
    checked = PredictionSchema.validate(expected)
    assert isinstance(checked, pl.DataFrame)

    hooked = CompositePredictor(spec)
    hooked.fit(
        view,
        precomputed={
            "score": baseline.score_model,
            "minutes": baseline.minutes_model,
            "involvement": baseline.involvement_model,
            "other": baseline._other,
        },
    )
    after_hook = _sorted(hooked.predict(view, _HORIZON))
    assert after_hook.equals(expected)

    # Leakage: bump post-cutoff rows; predictions must not move.
    cutoff = store.deadline(_AS_OF)
    later = cutoff + timedelta(days=1)
    status = store.read("player_status").with_columns(
        pl.lit(later).cast(pl.Datetime("us", "UTC")).alias("available_at"),
        (pl.col("ep_next") + 5).alias("ep_next"),
    )
    store.write("player_status", status)
    stats = store.read("player_fixture_stats")
    bumped = stats.with_columns(
        pl.when(pl.col("available_at") > cutoff)
        .then(pl.col("total_points") + 1)
        .otherwise(pl.col("total_points"))
        .alias("total_points")
    )
    store.write("player_fixture_stats", bumped)
    view2 = PITData(store).view(_AS_OF)
    leaked = CompositePredictor(spec)
    leaked.fit(
        view2,
        precomputed={
            "score": baseline.score_model,
            "minutes": baseline.minutes_model,
            "involvement": baseline.involvement_model,
            "other": baseline._other,
        },
    )
    assert _sorted(leaked.predict(view2, _HORIZON)).equals(expected)


def test_unknown_slot_and_missing_upstream_raise() -> None:
    """Unknown slots and missing upstream hashes fail loudly."""
    with pytest.raises(UnknownComponentSlotError):
        component_upstream("not_a_slot")
    with pytest.raises(UnknownComponentSlotError):
        transitive_dependents("not_a_slot")
    with pytest.raises(UnknownComponentSlotError, match="not in the graph"):
        transitive_dependents(
            "score",
            graph={"score": (), "other": ("missing_parent",)},
        )
    with pytest.raises(KeyError, match="missing upstream"):
        upstream_component_hashes(
            "other",
            {"other": "a" * 64},
            graph={"other": ("minutes",), "minutes": ()},
        )
    assert component_upstream("score") == ()


def test_reusable_slots_memoises_shared_upstream() -> None:
    """Shared upstream is memoised; a broken upstream blocks dependents."""
    control = _layered_small()
    # Same hashes as control, but a graph where involvement + other share minutes.
    graph = {
        "score": (),
        "minutes": (),
        "involvement": ("minutes",),
        "other": ("minutes",),
    }
    assert reusable_slots(control, control, graph=graph) == frozenset(
        LAYERED_COMPONENT_SLOTS
    )
    arm = _minutes_arm(control, blend=0.99)
    assert reusable_slots(control, arm, graph=graph) == frozenset({"score"})


def test_transitive_dependents_skips_already_seen() -> None:
    """Diamond dependency: a shared grandchild is only collected once."""
    graph = {
        "score": (),
        "minutes": (),
        "involvement": ("score",),
        "other": ("score",),
        # Both parents push this child onto the stack; the second visit is skipped.
        "lineup": ("involvement", "other"),
    }
    assert transitive_dependents("score", graph=graph) == frozenset(
        {"involvement", "other", "lineup"}
    )


def test_cache_dir_rejects_bad_key_and_idempotent_save(tmp_path: Path) -> None:
    """Invalid keys raise; identical re-save is a no-op; meta is write-once."""
    with pytest.raises(ValueError, match="64 lowercase hex"):
        component_cache_dir(tmp_path, "not-a-digest")
    key = "a" * 64
    dest = save_component(tmp_path, key, {"x": 1}, meta={"slot": "score"})
    assert (dest / "meta.json").exists()
    # Identical payload returns the same path without raising.
    again = save_component(tmp_path, key, {"x": 1}, meta={"slot": "ignored"})
    assert again == dest
    assert load_component(tmp_path, key) == {"x": 1}
    # Miss path.
    assert load_component(tmp_path, "b" * 64) is None


def test_precomputed_unknown_slot_raises(tmp_path: Path) -> None:
    """CompositePredictor.fit rejects unknown precomputed slots."""
    store = add_declared_sources(build_league(DataStore(tmp_path / "league")))
    view = PITData(store).view(_AS_OF)
    model = CompositePredictor(_layered_small())
    with pytest.raises(ValueError, match="unknown component slots"):
        model.fit(view, precomputed={"not_a_slot": object()})


def test_component_hashes_require_all_slots() -> None:
    """component_hashes_for_spec refuses a incomplete layered spec."""
    base = _layered_small()
    broken = base.model_copy(update={"components": {"score": base.components["score"]}})
    with pytest.raises(KeyError, match="missing components"):
        component_hashes_for_spec(broken)
    assert len(component_hashes_for_spec(base)) == 4
    assert all(len(h) == 64 for h in component_hashes_for_spec(base).values())
    assert (
        spec_hash(base.components["score"]) == component_hashes_for_spec(base)["score"]
    )


def test_code_fingerprint_change_misses_cache(tmp_path: Path) -> None:
    """B6a: a different code fingerprint is a different cache entry."""
    control = _layered_small()
    hashes = component_hashes_for_spec(control)
    common: dict[str, Any] = {
        "slot": "score",
        "component_spec": control.components["score"],
        "component_hashes": hashes,
        "lockfile_hash": "e" * 64,
        "data_digest": "c" * 64,
        "deadline": _AS_OF,
    }
    _, key_a, hit_a = fit_or_load_component(
        tmp_path, fit=lambda: {"v": 1}, code_fingerprint="1" * 64, **common
    )
    _, key_b, hit_b = fit_or_load_component(
        tmp_path, fit=lambda: {"v": 2}, code_fingerprint="2" * 64, **common
    )
    assert (hit_a, hit_b) == (False, False)
    assert key_a != key_b
    # Default fingerprint is the component kind's real code fingerprint.
    _, key_default, _ = fit_or_load_component(tmp_path, fit=lambda: {"v": 3}, **common)
    expected = component_cache_key(
        component_spec_hash=spec_hash(control.components["score"]),
        upstream_hashes={},
        code_fingerprint=component_code_fingerprint(control.components["score"].kind),
        lockfile_hash="e" * 64,
        data_digest="c" * 64,
        deadline=_AS_OF,
    )
    assert key_default == expected
    meta = json.loads(
        (component_cache_dir(tmp_path, key_default) / "meta.json").read_text()
    )
    assert meta["code_fingerprint"] == component_code_fingerprint(
        control.components["score"].kind
    )


def test_prune_component_cache_keeps_recent_and_hit_entries(tmp_path: Path) -> None:
    assert prune_component_cache(tmp_path, max_age_days=1) == 0
    old_key, fresh_key, hit_key = "1" * 64, "2" * 64, "3" * 64
    for key in (old_key, fresh_key, hit_key):
        save_component(tmp_path, key, {"k": key}, meta={"k": key})
    now = time.time()
    stale = now - 30 * 86_400
    for key in (old_key, hit_key):
        state = component_cache_dir(tmp_path, key) / "state.pkl"
        os.utime(state, (stale, stale))
    # A hit refreshes the mtime, so the entry survives the prune.
    assert load_component(tmp_path, hit_key) == {"k": hit_key}
    # An entry dir without state.pkl (interrupted write) is pruned too.
    broken = component_cache_dir(tmp_path, "4" * 64)
    broken.mkdir(parents=True)
    (broken / "meta.json").write_text("{}")
    assert prune_component_cache(tmp_path, max_age_days=14, now=now) == 2
    assert not component_cache_dir(tmp_path, old_key).exists()
    assert not broken.exists()
    assert component_cache_dir(tmp_path, fresh_key).is_dir()
    assert component_cache_dir(tmp_path, hit_key).is_dir()
    with pytest.raises(ValueError, match="max_age_days"):
        prune_component_cache(tmp_path, max_age_days=-1)


def test_cli_exp_cache_key_and_prune(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from fplt.cli import main
    from fplt.settings import get_settings

    main(["exp", "cache", "--key"])
    out = capsys.readouterr().out
    assert out.strip() == f"key={registered_components_fingerprint()}"
    save_component(tmp_path, "5" * 64, {"x": 1})
    state = component_cache_dir(tmp_path, "5" * 64) / "state.pkl"
    os.utime(state, (0, 0))
    monkeypatch.setenv("FPLT_DATA_DIR", str(tmp_path))
    get_settings.cache_clear()  # settings were loaded before the env was set
    main(["exp", "cache", "--prune-days", "1"])
    assert "pruned=1" in capsys.readouterr().out
    main(["exp", "cache", "--prune-days", "1", "--data-dir", str(tmp_path)])
    assert "pruned=0" in capsys.readouterr().out
    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "cache"])
    assert excinfo.value.code == 2
    with pytest.raises(SystemExit) as excinfo:
        main(["exp", "cache", "--prune-days", "-2"])
    assert excinfo.value.code == 2


def test_cache_key_carries_version_and_data_digest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """v2 keys: a data-digest or key-version change is a different entry."""
    common: dict[str, Any] = {
        "component_spec_hash": "1" * 64,
        "upstream_hashes": {},
        "code_fingerprint": "f" * 64,
        "lockfile_hash": "d" * 64,
        "deadline": _AS_OF,
    }
    key = component_cache_key(data_digest="a" * 64, **common)
    assert component_cache_key(data_digest="b" * 64, **common) != key
    monkeypatch.setattr(component_cache, "COMPONENT_CACHE_KEY_VERSION", 1)
    assert component_cache_key(data_digest="a" * 64, **common) != key
