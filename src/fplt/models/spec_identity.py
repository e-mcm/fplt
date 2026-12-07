"""Spec identity: ``spec_hash``, registry lock, and ``specs/sha=`` store.

``spec_hash`` is the sha256 of the resolved ModelSpec: ``extends`` /
``overrides`` already applied by the loader, ``name`` excluded (recursively),
canonical JSON. Names stay human labels; the lock file pins released names to
hashes so an in-place edit fails CI (data-model §3.7 / rollout B8).

Hash scheme v2 (``SPEC_HASH_VERSION``, B3a): fields that existed when v2 was
introduced (``HASH_BASELINE_FIELDS`` per typed component kind, plus the
``ModelSpec`` / ``TrainWindow`` baseline sets below) are always written, filled
with their defaults, exactly as v1 did, so every v1 hash, and so every locked
hash, reproduces unchanged. A field added after that enters the payload only
when it differs from its default. A kind's ``PARAM_SCHEMA_VERSIONS`` entry
above 1 is written as ``params_schema``. Net effect: adding a default-off param
neither drifts released hashes nor forces a new component kind.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field

from fplt.models.component_params import (
    PARAMS_BY_KIND,
    param_schema_version,
    params_for_hash,
)
from fplt.models.spec import ModelSpec, TrainWindow, load_model_specs

_LOCK_SCHEMA_VERSION = 1

SPEC_HASH_VERSION = 2
"""Identity scheme: v2 = frozen baseline fields plus non-default additions."""

# ``ModelSpec`` / ``TrainWindow`` fields present when hash v2 was introduced:
# always written (v1 behaviour). A field added later is written only when it
# differs from its default. Never add to these sets.
_BASELINE_SPEC_FIELDS = frozenset(
    {
        "kind",
        "params",
        "components",
        "features",
        "train_window",
        "refit",
        "refit_every",
        "seed",
    }
)
_BASELINE_TRAIN_WINDOW_FIELDS = frozenset({"seasons_back", "time_decay"})


def drop_new_defaults(
    dump: dict[str, Any], defaults: dict[str, Any], baseline: frozenset[str]
) -> dict[str, Any]:
    """Return ``dump`` without non-baseline keys whose value equals the default.

    Args:
        dump: JSON-mode mapping (a spec node or its train window).
        defaults: JSON-mode defaults for the same model.
        baseline: Keys always kept (the frozen v1 field set).

    Returns:
        A new mapping keeping baseline keys and non-default values.
    """
    return {
        key: value
        for key, value in dump.items()
        if key in baseline or key not in defaults or value != defaults[key]
    }


def _spec_defaults() -> dict[str, Any]:
    dump = ModelSpec(name="_", kind="_").model_dump(mode="json")
    dump.pop("name", None)
    return dump


def resolved_spec_payload(spec: ModelSpec) -> dict[str, Any]:
    """Return the nameless payload used for ``spec_hash`` (hash scheme v2).

    Component kinds in ``PARAMS_BY_KIND`` get params validated; baseline
    fields are written with defaults filled, later fields only when they
    differ from the default (``params_for_hash``). Nested component ``name``
    fields are dropped the same way as the top-level name. Top-level predictor
    params (e.g. ``dc_layered`` ``n_sims``) stay as written until those kinds
    gain typed params models. Non-baseline ``ModelSpec`` / ``TrainWindow``
    fields at their default are dropped.

    Args:
        spec: A loaded (already extends-resolved) ``ModelSpec``.

    Returns:
        A JSON-serialisable mapping suitable for hashing or the specs store.
    """
    dump: dict[str, Any] = spec.model_dump(mode="json")
    dump.pop("name", None)
    kind = str(dump["kind"])
    if kind in PARAMS_BY_KIND:
        raw_params_obj: object = dump.get("params", {})
        if not isinstance(raw_params_obj, dict):
            raise TypeError(f"params for kind {kind!r} must be a mapping")
        dump["params"] = params_for_hash(kind, cast(dict[str, Any], raw_params_obj))
    schema_version = param_schema_version(kind)
    if schema_version != 1:
        dump["params_schema"] = schema_version
    components_obj: object = dump.get("components", {})
    if not isinstance(components_obj, dict):
        raise TypeError("components must be a mapping")
    components: dict[str, Any] = {}
    for slot_obj, child in cast(dict[str, Any], components_obj).items():
        child_spec = ModelSpec.model_validate(child)
        components[str(slot_obj)] = resolved_spec_payload(child_spec)
    dump["components"] = components
    window_defaults = TrainWindow().model_dump(mode="json")
    dump["train_window"] = drop_new_defaults(
        cast(dict[str, Any], dump["train_window"]),
        window_defaults,
        _BASELINE_TRAIN_WINDOW_FIELDS,
    )
    return drop_new_defaults(dump, _spec_defaults(), _BASELINE_SPEC_FIELDS)


def canonical_spec_json(payload: dict[str, Any]) -> str:
    """Canonical JSON for hashing: sorted keys, compact separators."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def spec_hash(spec: ModelSpec) -> str:
    """Sha256 of the fully resolved, name-excluded ModelSpec payload.

    Args:
        spec: Model to identify.

    Returns:
        64-character lowercase hex digest.
    """
    raw = canonical_spec_json(resolved_spec_payload(spec))
    return hashlib.sha256(raw.encode()).hexdigest()


def specs_dir(data_dir: Path) -> Path:
    """Content-addressed resolved-spec root: ``data_dir/specs/``."""
    return data_dir / "specs"


def spec_store_path(data_dir: Path, digest: str) -> Path:
    """Path for one resolved spec: ``data_dir/specs/sha=<digest>.json``."""
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(f"spec_hash must be 64 lowercase hex chars, got {digest!r}")
    return specs_dir(data_dir) / f"sha={digest}.json"


def write_resolved_spec(data_dir: Path, spec: ModelSpec) -> Path:
    """Write the resolved payload under ``specs/sha=<hash>.json`` (write-once).

    When the file already exists with identical bytes, returns that path. A
    colliding path with different content raises ``FileExistsError``.

    Args:
        data_dir: Local data root (``$FPLT_DATA_DIR``).
        spec: Spec whose resolved payload is stored.

    Returns:
        The path that was written or already matched.

    Raises:
        FileExistsError: Path exists with different content.
        ValueError: Hash / payload inconsistency (should not happen).
    """
    digest = spec_hash(spec)
    payload = resolved_spec_payload(spec)
    text = canonical_spec_json(payload) + "\n"
    path = spec_store_path(data_dir, digest)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != text:
            raise FileExistsError(
                f"specs store collision at {path}: content differs from {digest}"
            )
        return path
    path.write_text(text, encoding="utf-8")
    return path


def load_resolved_spec(data_dir: Path, digest: str) -> dict[str, Any]:
    """Load a previously stored resolved-spec payload.

    Args:
        data_dir: Local data root.
        digest: ``spec_hash`` key.

    Returns:
        The JSON object written by ``write_resolved_spec``.

    Raises:
        FileNotFoundError: No file for ``digest``.
        ValueError: File is not a JSON object.
    """
    path = spec_store_path(data_dir, digest)
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return cast(dict[str, Any], loaded)


def duplicate_hash_groups(name_to_hash: dict[str, str]) -> dict[str, list[str]]:
    """Map each shared ``spec_hash`` to the sorted names that resolve to it.

    Args:
        name_to_hash: Registry ``name → spec_hash``.

    Returns:
        Only groups with two or more names, keyed by hash.
    """
    buckets: dict[str, list[str]] = {}
    for name, digest in name_to_hash.items():
        buckets.setdefault(digest, []).append(name)
    return {
        digest: sorted(names) for digest, names in buckets.items() if len(names) > 1
    }


def registry_hashes(
    specs: dict[str, ModelSpec] | None = None,
) -> dict[str, str]:
    """Compute ``name → spec_hash`` for every registered ModelSpec.

    Args:
        specs: Specs keyed by name. Defaults to ``load_model_specs()``.

    Returns:
        Sorted-by-name mapping of name to digest.
    """
    loaded = specs if specs is not None else load_model_specs()
    return {name: spec_hash(spec) for name, spec in sorted(loaded.items())}


def default_registry_lock_path() -> Path:
    """Committed lock path: ``configs/models/registry.lock.yaml``."""
    root = Path(__file__).resolve().parents[3]
    return root / "configs" / "models" / "registry.lock.yaml"


def load_registry_lock(path: Path | None = None) -> dict[str, str]:
    """Load the committed ``name → spec_hash`` lock file.

    Args:
        path: Lock file. Defaults to ``configs/models/registry.lock.yaml``.

    Returns:
        The ``hashes`` mapping.

    Raises:
        FileNotFoundError: Lock file missing.
        ValueError: Empty, wrong shape, or bad digests.
    """
    lock_path = path if path is not None else default_registry_lock_path()
    raw_obj = yaml.safe_load(lock_path.read_text(encoding="utf-8"))
    if not isinstance(raw_obj, dict):
        raise ValueError(f"{lock_path.name} must contain a mapping")
    raw = cast(dict[str, Any], raw_obj)
    hashes_obj = raw.get("hashes")
    if not isinstance(hashes_obj, dict) or not hashes_obj:
        raise ValueError(f"{lock_path.name} must set a non-empty hashes mapping")
    out: dict[str, str] = {}
    for name_obj, digest_obj in cast(dict[Any, Any], hashes_obj).items():
        if not isinstance(name_obj, str) or not name_obj:
            raise ValueError(f"{lock_path.name}: hash keys must be non-empty strings")
        if not isinstance(digest_obj, str) or len(digest_obj) != 64:
            raise ValueError(
                f"{lock_path.name}: hashes[{name_obj!r}] must be a 64-char sha256"
            )
        if any(c not in "0123456789abcdef" for c in digest_obj):
            raise ValueError(
                f"{lock_path.name}: hashes[{name_obj!r}] must be lowercase hex"
            )
        out[name_obj] = digest_obj
    return out


def render_registry_lock(name_to_hash: dict[str, str]) -> str:
    """Render a lock file body for ``name_to_hash``.

    Args:
        name_to_hash: Mapping to pin.

    Returns:
        YAML text including a short header comment.
    """
    payload = {
        "schema_version": _LOCK_SCHEMA_VERSION,
        "hashes": {name: name_to_hash[name] for name in sorted(name_to_hash)},
    }
    body = yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)
    header = (
        "# ModelSpec identity lock (rollout B8 / data-model §3.7).\n"
        "# name → spec_hash of the fully resolved spec (defaults filled, name\n"
        "# excluded). CI fails if a released name's hash changes — pick a new\n"
        "# name instead of editing in place. Regenerate via\n"
        "# fplt.models.spec_identity.write_registry_lock().\n"
    )
    return header + body


def write_registry_lock(
    path: Path | None = None,
    *,
    specs: dict[str, ModelSpec] | None = None,
) -> Path:
    """Write (overwrite) the committed registry lock from current specs.

    Args:
        path: Destination. Defaults to ``configs/models/registry.lock.yaml``.
        specs: Specs to hash. Defaults to ``load_model_specs()``.

    Returns:
        The path written.
    """
    lock_path = path if path is not None else default_registry_lock_path()
    lock_path.write_text(render_registry_lock(registry_hashes(specs)), encoding="utf-8")
    return lock_path


def check_registry_lock(
    *,
    specs: dict[str, ModelSpec] | None = None,
    lock_path: Path | None = None,
) -> None:
    """Fail if any registered name's ``spec_hash`` drifted from the lock.

    Also fails when the live registry and lock disagree on the set of names
    (added or removed YAML without updating the lock).

    Args:
        specs: Live specs. Defaults to ``load_model_specs()``.
        lock_path: Lock file path.

    Raises:
        AssertionError: Drift, missing names, or extra lock entries.
    """
    live = registry_hashes(specs)
    pinned = load_registry_lock(lock_path)
    missing = sorted(set(live) - set(pinned))
    extra = sorted(set(pinned) - set(live))
    drifted = sorted(
        name for name, digest in live.items() if pinned.get(name) != digest
    )
    problems: list[str] = []
    if missing:
        problems.append(f"names missing from lock: {missing}")
    if extra:
        problems.append(f"lock names with no YAML: {extra}")
    if drifted:
        problems.append(f"spec_hash drifted for: {drifted}")
    if problems:
        raise AssertionError(
            "; ".join(problems) + ". Update configs/models/registry.lock.yaml via "
            "write_registry_lock() in the same PR as the intentional change."
        )


# --- model_id alias map (F1 migration, design §5.2, decision 2) -------------

_MODEL_ID = r"^[0-9a-f]{16}$"
_SPEC_HASH = r"^[0-9a-f]{64}$"


class ModelIdAlias(BaseModel):
    """One row of the append-only ``configs/models/model_id_aliases.yaml``.

    A spec's identity moves once, when its YAML gains ``data_sources`` (F1).
    The row records the id and hash before and after that move so readers
    that key history by ``model_id`` / ``spec_hash`` stay continuous.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    old_model_id: str = Field(pattern=_MODEL_ID)
    old_spec_hash: str = Field(pattern=_SPEC_HASH)
    new_model_id: str = Field(pattern=_MODEL_ID)
    new_spec_hash: str = Field(pattern=_SPEC_HASH)


def default_model_id_aliases_path() -> Path:
    """Committed alias map: ``configs/models/model_id_aliases.yaml``."""
    return default_registry_lock_path().parent / "model_id_aliases.yaml"


def load_model_id_aliases(path: Path | None = None) -> list[ModelIdAlias]:
    """Load the alias map rows, in file order.

    Args:
        path: Alias file. Defaults to ``configs/models/model_id_aliases.yaml``.

    Returns:
        The rows (empty before the F1 migration).

    Raises:
        ValueError: Wrong shape, an invalid row, a name or old ``model_id``
            listed twice, an old ``spec_hash`` mapped to two new ones, or a
            row whose old and new identity are equal.
    """
    alias_path = path if path is not None else default_model_id_aliases_path()
    raw_obj = yaml.safe_load(alias_path.read_text(encoding="utf-8"))
    rows_obj = (
        cast(dict[str, Any], raw_obj).get("aliases")
        if isinstance(raw_obj, dict)
        else None
    )
    if not isinstance(rows_obj, list):
        raise ValueError(f"{alias_path.name} must set an aliases list")
    rows = [ModelIdAlias.model_validate(row) for row in cast(list[Any], rows_obj)]
    for field in ("name", "old_model_id"):
        values = [getattr(row, field) for row in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"{alias_path.name}: a {field} appears twice")
    # Names that hashed alike before F1 (known aliases) share an old spec_hash;
    # they must move together, so canonical_model_id stays a function.
    new_by_old: dict[str, str] = {}
    for row in rows:
        if new_by_old.setdefault(row.old_spec_hash, row.new_spec_hash) != (
            row.new_spec_hash
        ):
            raise ValueError(
                f"{alias_path.name}: old_spec_hash {row.old_spec_hash} maps to "
                "two new spec_hashes"
            )
    for row in rows:
        if (
            row.old_model_id == row.new_model_id
            or row.old_spec_hash == row.new_spec_hash
        ):
            raise ValueError(f"{alias_path.name}: {row.name!r} did not move")
    return rows


def canonical_model_id(
    ident: str, aliases: Sequence[ModelIdAlias] | None = None
) -> str:
    """Resolve an old ``model_id`` (or ``spec_hash``) to the current one.

    Readers that key history by ``model_id`` / ``spec_hash`` call this so a
    spec's runs before and after its F1 move read as one history.

    Args:
        ident: A ``model_id`` or a ``spec_hash``.
        aliases: Alias rows. Defaults to the committed alias map.

    Returns:
        The new id (or hash) when ``ident`` is an aliased old one, else
        ``ident`` unchanged.
    """
    rows = aliases if aliases is not None else load_model_id_aliases()
    for row in rows:
        if ident == row.old_model_id:
            return row.new_model_id
        if ident == row.old_spec_hash:
            return row.new_spec_hash
    return ident


def without_data_sources(spec: ModelSpec) -> ModelSpec:
    """Return ``spec`` with ``data_sources`` cleared on every node.

    That is the spec as it was before its F1 move, so its ``model_id`` and
    ``spec_hash`` are the alias row's old ones.
    """
    return spec.model_copy(
        update={
            "data_sources": {},
            "components": {
                slot: without_data_sources(child)
                for slot, child in spec.components.items()
            },
        }
    )


def behaviour_hash(spec: ModelSpec) -> str:
    """Return the ``spec_hash`` of ``spec`` with ``data_sources`` cleared.

    The loop's sameness checks (keep-mint dedup, no-op and inert arms,
    duplicate proposals, eval-to-proposal matching) compare this, not
    ``spec_hash`` or ``model_id``. Declarations scope reads and never change
    predictions: a read outside them raises and a missed floor fails the run,
    so two specs that differ only in ``data_sources`` predict the same and
    count as one arm (owner decision 2026-12-07). ``model_id`` and
    ``spec_hash`` still include ``data_sources``.
    """
    return spec_hash(without_data_sources(spec))


def expected_model_id_alias(
    name: str, spec: ModelSpec, pre_f1: ModelSpec | None = None
) -> ModelIdAlias:
    """Return the alias row the F1 move of ``spec`` must record.

    Args:
        name: Registry name of the spec.
        spec: The live (moved) spec.
        pre_f1: The spec as it was before the move, for a spec whose move
            also changed something other than ``data_sources`` (an owner-
            sanctioned param change in the same move). ``None`` takes the
            pre-move spec to be ``spec`` with ``data_sources`` cleared.

    Returns:
        The row: old id and hash from the pre-move spec, new from ``spec``.
    """
    old = without_data_sources(spec) if pre_f1 is None else pre_f1
    return ModelIdAlias(
        name=name,
        old_model_id=old.model_id,
        old_spec_hash=spec_hash(old),
        new_model_id=spec.model_id,
        new_spec_hash=spec_hash(spec),
    )


def check_model_id_aliases(
    *,
    specs: dict[str, ModelSpec] | None = None,
    lock_path: Path | None = None,
    aliases_path: Path | None = None,
    baseline: Mapping[str, str] | None = None,
    pre_f1_specs: Mapping[str, ModelSpec] | None = None,
) -> None:
    """Fail unless the alias map records exactly each spec's F1 move.

    Every row must equal ``expected_model_id_alias`` for its registered spec
    (so an edit to any field of a row fails), and the lock must pin the new
    hash. With ``baseline`` (``name → spec_hash`` before the migration), a
    name whose hash changed since then must have a row recording exactly that
    pair.

    Args:
        specs: Live specs. Defaults to ``load_model_specs()``.
        lock_path: Registry lock. Defaults to the committed lock.
        aliases_path: Alias map. Defaults to the committed alias map.
        baseline: Pre-migration hashes, or ``None`` to skip that check.
        pre_f1_specs: Frozen pre-move specs by name, for specs whose move
            also changed params (``expected_model_id_alias`` ``pre_f1``).

    Raises:
        AssertionError: A row does not match, or a hash moved without a row.
    """
    live = specs if specs is not None else load_model_specs()
    pinned = load_registry_lock(lock_path)
    rows = load_model_id_aliases(aliases_path)
    problems: list[str] = []
    for row in rows:
        spec = live.get(row.name)
        if spec is None:
            problems.append(f"alias {row.name!r} names no registered spec")
            continue
        pre_f1 = (pre_f1_specs or {}).get(row.name)
        expected = expected_model_id_alias(row.name, spec, pre_f1)
        if row != expected:
            problems.append(f"alias {row.name!r} must be {expected.model_dump()}")
        if pinned.get(row.name) != row.new_spec_hash:
            problems.append(f"lock must pin {row.name!r} to its new_spec_hash")
    recorded = {(row.name, row.old_spec_hash, row.new_spec_hash) for row in rows}
    for name, before in sorted((baseline or {}).items()):
        if name in live and (now := spec_hash(live[name])) != before:
            if (name, before, now) not in recorded:
                problems.append(f"spec_hash of {name!r} moved without an alias row")
    if problems:
        raise AssertionError(
            "; ".join(problems) + ". Append the row from "
            "expected_model_id_alias() to configs/models/model_id_aliases.yaml; "
            "never edit an existing row."
        )
