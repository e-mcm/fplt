"""Patched ModelSpec arms: ``{base: <spec name>, patch: {...}}`` (B3c).

An experiment arm that tests one param change does not need its own ModelSpec
YAML or registry-lock entry. ``SpecPatch`` names a registered base spec and a
patch; ``materialise_patch`` builds the arm in memory. The arm's name is
deterministic, ``<base>__p<12 hex>`` over the base name and the canonical
patch, so the same patch always yields the same ``name``, ``model_id``
(artifact paths, ``seed_for`` streams) and ``spec_hash`` (manifests, run
reuse, results registry). A ModelSpec file and lock entry are minted only on
promotion (``fplt spec mint`` → ``mint_patched_arm``).

Patch keys are either nested mappings (deep-merged like ``extends``
``overrides``) or dotted paths relative to the ModelSpec, e.g.
``components.involvement.params.penalty_bonus: 0.0``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from fplt.models.spec import ModelSpec, deep_merge, load_model_specs
from fplt.models.spec_identity import (
    behaviour_hash,
    canonical_spec_json,
    default_registry_lock_path,
    load_registry_lock,
    render_registry_lock,
    spec_hash,
)

PATCH_NAME_SEPARATOR = "__p"


class SpecPatchError(ValueError):
    """A patched arm cannot be materialised."""


class SpecPatch(BaseModel):
    """An in-memory experiment arm: a registered base spec plus a patch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base: str = Field(min_length=1)
    patch: dict[str, Any] = Field(min_length=1)

    @field_validator("base")
    @classmethod
    def _base_is_plain_name(cls, value: str) -> str:
        """Reject a patched name as base (patch the registered spec instead)."""
        if is_patched_name(value):
            raise ValueError(
                f"base {value!r} is itself a patched arm; patch its registered base"
            )
        return value

    @field_validator("patch")
    @classmethod
    def _patch_keys_valid(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Reject identity keys and empty dotted segments."""
        expanded = expand_patch(value)
        forbidden = sorted({"name", "extends", "overrides"} & set(expanded))
        if forbidden:
            raise ValueError(f"patch may not set {forbidden}")
        return value

    @property
    def name(self) -> str:
        """Deterministic arm name: ``<base>__p<sha256(base, patch)[:12]>``."""
        return patched_spec_name(self.base, self.patch)


def expand_patch(patch: Mapping[str, Any]) -> dict[str, Any]:
    """Expand dotted keys into nested mappings (nested values kept as-is).

    Args:
        patch: Mapping whose keys may be dotted paths.

    Returns:
        A nested mapping equivalent to ``patch``.

    Raises:
        ValueError: An empty path segment, or a path set twice / both as a
            leaf and as a parent.
    """
    out: dict[str, Any] = {}
    for key, value in patch.items():
        parts = str(key).split(".")
        if any(not part for part in parts):
            raise ValueError(f"patch key {key!r} has an empty path segment")
        node = out
        for part in parts[:-1]:
            child = node.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"patch key {key!r} conflicts with a leaf value")
            node = cast(dict[str, Any], child)
        leaf = parts[-1]
        if leaf in node:
            raise ValueError(f"patch key {key!r} is set more than once")
        node[leaf] = value
    return out


def patched_spec_name(base: str, patch: Mapping[str, Any]) -> str:
    """Return the deterministic name of ``base`` patched with ``patch``.

    The digest covers the base name and the expanded patch in canonical JSON,
    so dotted and nested spellings of the same patch share a name.
    """
    payload = {"base": base, "patch": expand_patch(patch)}
    digest = hashlib.sha256(canonical_spec_json(payload).encode()).hexdigest()
    return f"{base}{PATCH_NAME_SEPARATOR}{digest[:12]}"


def is_patched_name(name: str) -> bool:
    """True when ``name`` has the shape ``patched_spec_name`` produces."""
    base, sep, digest = name.rpartition(PATCH_NAME_SEPARATOR)
    return (
        bool(base and sep)
        and len(digest) == 12
        and all(c in "0123456789abcdef" for c in digest)
    )


def materialise_patch(patch: SpecPatch, specs: Mapping[str, ModelSpec]) -> ModelSpec:
    """Build the patched arm's ``ModelSpec`` in memory.

    Args:
        patch: Base name plus patch.
        specs: Registered specs (``load_model_specs()``).

    Returns:
        The arm, named ``patch.name``.

    Raises:
        SpecPatchError: Unknown base, invalid result (pydantic or typed
            component params), or a no-op patch (same ``behaviour_hash`` as
            base: a patch of ``data_sources`` alone predicts the same).
    """
    try:
        base = specs[patch.base]
    except KeyError:
        raise SpecPatchError(f"patch base ModelSpec {patch.base!r} not found") from None
    merged = deep_merge(base.model_dump(mode="json"), expand_patch(patch.patch))
    merged["name"] = patch.name
    try:
        arm = ModelSpec.model_validate(merged)
        digest = behaviour_hash(arm)
    except ValueError as exc:  # pydantic ValidationError is a ValueError
        raise SpecPatchError(f"patch on {patch.base!r} is invalid: {exc}") from exc
    if digest == behaviour_hash(base):
        raise SpecPatchError(
            f"patch on {patch.base!r} does not change what the spec predicts "
            "(no-op arm)"
        )
    return arm


def render_minted_spec(patch: SpecPatch, name: str) -> str:
    """Render the ModelSpec YAML that promotes ``patch`` to a registered spec.

    The file is an ``extends`` fork of the base with the expanded patch as its
    ``overrides``, so it resolves to the same spec (and ``spec_hash``) as the
    in-memory arm, with ``name`` swapped.

    Args:
        patch: The patched arm.
        name: New registered name (must not be a patched name).

    Returns:
        YAML text.

    Raises:
        SpecPatchError: ``name`` looks like a patched name.
    """
    if not name or is_patched_name(name):
        raise SpecPatchError(f"minted name {name!r} must be a plain spec name")
    body = {"name": name, "extends": patch.base, "overrides": expand_patch(patch.patch)}
    header = (
        f"# Minted from patched arm {patch.name} (fplt spec mint).\n"
        f"# base={patch.base}; resolves to the same spec_hash as the arm.\n"
    )
    return header + yaml.safe_dump(body, sort_keys=False, default_flow_style=False)


@dataclass(frozen=True)
class MintedSpec:
    """Files written by ``mint_patched_arm``."""

    spec_path: Path
    lock_path: Path
    spec_hash: str


def mint_patched_arm(
    patch: SpecPatch,
    name: str,
    *,
    models_dir: Path | None = None,
    lock_path: Path | None = None,
) -> MintedSpec:
    """Promote a patched arm: write its ModelSpec YAML and pin it in the lock.

    The new file is an ``extends`` fork (``render_minted_spec``). After
    writing it the registry is reloaded and the minted spec must hash exactly
    like the in-memory arm; otherwise the file is removed and nothing is
    pinned. Existing lock entries are kept as they are (no re-hash).

    Args:
        patch: Patched arm to promote.
        name: New registered ModelSpec name.
        models_dir: Registry folder (default ``configs/models``).
        lock_path: Lock file (default ``configs/models/registry.lock.yaml``).

    Returns:
        Paths written and the pinned ``spec_hash``.

    Raises:
        FileExistsError: ``<name>.yaml`` exists or ``name`` is registered.
        SpecPatchError: Bad name, unmaterialisable patch, or hash mismatch.
    """
    folder = (
        models_dir if models_dir is not None else default_registry_lock_path().parent
    )
    lock = lock_path if lock_path is not None else folder / "registry.lock.yaml"
    specs = load_model_specs(folder)
    if name in specs:
        raise FileExistsError(f"ModelSpec {name!r} is already registered")
    target = folder / f"{name}.yaml"
    if target.exists():
        raise FileExistsError(target)
    expected = spec_hash(materialise_patch(patch, specs))
    text = render_minted_spec(patch, name)
    target.write_text(text, encoding="utf-8")
    try:
        minted = load_model_specs(folder)[name]
        digest = spec_hash(minted)
        if digest != expected:
            raise SpecPatchError(
                f"minted {name!r} hashes {digest[:12]} but the arm hashes "
                f"{expected[:12]}; not pinned"
            )
    except Exception:
        target.unlink()
        raise
    pinned = load_registry_lock(lock)
    pinned[name] = digest
    lock.write_text(render_registry_lock(pinned), encoding="utf-8")
    return MintedSpec(spec_path=target, lock_path=lock, spec_hash=digest)


__all__ = [
    "MintedSpec",
    "PATCH_NAME_SEPARATOR",
    "SpecPatch",
    "SpecPatchError",
    "expand_patch",
    "is_patched_name",
    "materialise_patch",
    "mint_patched_arm",
    "patched_spec_name",
    "render_minted_spec",
]
