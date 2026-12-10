"""Model identity: a YAML-loadable spec and a class registry."""

from __future__ import annotations

import copy
import functools
import hashlib
import inspect
import json
import os
import subprocess
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal, cast

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from fplt.types import GWKey
from fplt.utils.process import run_command

_EXTENDS_KEYS = frozenset({"name", "extends", "overrides"})


class TrainWindow(BaseModel):
    """How much history a fit is allowed to see.

    ``seasons_back`` is enforced by walk-forward / PIT season filtering.
    ``time_decay`` is an optional calendar rate λ (inverse days): trainers that
    honour it weight rows by ``exp(-λ × days_before_as_of)``. Default ``None``
    keeps equal weights (backwards compatible). Dixon–Coles uses its own
    ``xi`` instead — do not also set ``time_decay`` on a DC score spec unless
    you intentionally want a second decay path (currently ignored by DC).
    """

    model_config = ConfigDict(frozen=True)

    seasons_back: int = 4
    time_decay: float | None = None


class DataSource(BaseModel):
    """One staged table a spec reads and its coverage floors (F1, design §5.2).

    ``columns`` must exist in ``STAGED_SCHEMAS[table]``. A floor is the share
    of expected entities with a non-null value that phase needs: per training
    season for ``train_coverage``, per predicted GW for ``predict_coverage``.
    ``None`` means that phase does not read the source (it is not a floor of
    0), so at least one floor is set.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    columns: list[str]
    train_coverage: float | None = Field(None, gt=0, le=1)
    predict_coverage: float | None = Field(None, gt=0, le=1)

    @model_validator(mode="after")
    def _one_phase_reads(self) -> DataSource:
        if self.train_coverage is None and self.predict_coverage is None:
            raise ValueError(
                "data source must set train_coverage or predict_coverage "
                "(None means that phase does not read it)"
            )
        return self


class ModelSpec(BaseModel):
    """Everything that distinguishes one fitted model from another.

    ``data_sources`` (F1) maps each staged table the node reads to a
    ``DataSource``. It is dumped only when non-empty, so ``model_id`` and
    ``spec_hash`` stay unchanged for specs that do not declare it (hash
    scheme v2: a later field is written only when it is not the default).
    """

    model_config = ConfigDict(frozen=True)

    name: str
    kind: str
    params: dict[str, Any] = Field(default_factory=dict)
    components: dict[str, ModelSpec] = Field(default_factory=dict)
    features: list[str] = Field(default_factory=list)
    train_window: TrainWindow = Field(default_factory=TrainWindow)
    refit: Literal["every_gw", "every_n_gw", "never"] = "every_gw"
    refit_every: int = 1
    seed: int = 0
    data_sources: dict[str, DataSource] = Field(
        default_factory=dict[str, DataSource], exclude_if=lambda value: not value
    )

    def __setstate__(self, state: dict[Any, Any]) -> None:
        """Unpickle, filling fields added since ``state`` was pickled.

        Saved predictor artifacts pickle their specs. Pydantic restores only
        the pickled ``__dict__``, so an artifact saved before a field existed
        (``data_sources`` before F1) loaded a spec without that attribute and
        every scoped ``fit`` / ``predict`` raised ``AttributeError`` (ops-tick,
        2026-12-07). A missing field takes its default, which is what
        validating the old spec's JSON gives, so ``model_id`` is unchanged.

        Raises:
            TypeError: The pickle lacks a field that has no default.
        """
        super().__setstate__(state)
        values = vars(self)
        for name, field in type(self).model_fields.items():
            if name in values:
                continue
            if field.is_required():
                raise TypeError(
                    f"pickled ModelSpec lacks required field {name!r}; "
                    "refit the artifact"
                )
            values[name] = field.get_default(call_default_factory=True)

    @property
    def model_id(self) -> str:
        """Short hash of this spec plus the installed package version.

        Changing a parameter, component, feature version, window, or package
        version changes the id. Artifacts are addressed by this id.
        """
        payload = {
            "spec": self.model_dump(mode="json"),
            "version": _package_version(),
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


_REGISTRY: dict[str, type[Any]] = {}


def _check_capability(kind: str, cls: type[Any]) -> None:
    """Raise ``TypeError`` unless ``cls`` declares its read capability (F2).

    ``can_read`` is the set of staged tables the kind may read; ``must_read``
    (default empty) the tables it cannot run without (design §5.2).
    """
    for attr, required in (("can_read", True), ("must_read", False)):
        value: object = getattr(cls, attr, None if required else frozenset[str]())
        if not isinstance(value, frozenset) or not all(
            isinstance(table, str) for table in cast(frozenset[object], value)
        ):
            raise TypeError(
                f"kind {kind!r}: {cls.__qualname__} must declare "
                f"{attr}: ClassVar[frozenset[str]] (design §5.2, F2)"
            )


# Methods whose first argument is the view a model or component reads (F3).
_VIEW_METHODS: tuple[str, ...] = ("fit", "predict", "sample")
_SCOPED_MARK = "__fplt_scoped_view__"


def _scope_view_methods(cls: type[Any]) -> None:
    """Make ``cls``'s view methods read through ``scope_view`` (F3, design §4.4).

    Each of ``fit`` / ``predict`` / ``sample`` that ``cls`` has (own or
    inherited) is replaced on ``cls`` by a wrapper that narrows its view to
    ``self.spec``'s resolved ``data_sources`` before the body runs. Doing it at
    registration means no caller can hand a model the full view. A method that
    is already wrapped is left alone, so registering a class twice or under a
    second kind wraps once.
    """
    for name in _VIEW_METHODS:
        method = getattr(cls, name, None)
        if method is None or getattr(method, _SCOPED_MARK, False):
            continue
        setattr(cls, name, _scoped_method(method))


def _scoped_method(method: Callable[..., Any]) -> Callable[..., Any]:
    # F4 (design §5.2): fit checks the train floors; predict and sample check
    # the predict floors on the GWs their next argument (horizon or rows) asks.
    phase = "fit" if method.__name__ == "fit" else "predict"
    params = list(inspect.signature(method).parameters)
    asked_name = params[2] if len(params) > 2 else None

    @functools.wraps(method)
    def wrapper(self: Any, view: Any, *args: Any, **kwargs: Any) -> Any:
        from fplt.models.data_sources import scope_view

        asked = args[0] if args else kwargs.get(asked_name or "")
        scoped = scope_view(view, self.spec, phase=phase, asked=asked)
        return method(self, scoped, *args, **kwargs)

    setattr(wrapper, _SCOPED_MARK, True)
    return wrapper


def register_model(kind: str) -> Any:
    """Register a predictor class under ``kind`` for YAML specs.

    The class's ``fit`` / ``predict`` / ``sample`` then read through a view
    scoped to the instance's ``spec`` (F3, ``scope_view``).

    Raises:
        TypeError: The class does not declare ``can_read`` (or declares a
            ``can_read`` / ``must_read`` that is not a ``frozenset[str]``).
        ValueError: Another class is already registered under ``kind``.
    """

    def decorate(cls: type[Any]) -> type[Any]:
        _check_capability(kind, cls)
        if kind in _REGISTRY and _REGISTRY[kind] is not cls:
            raise ValueError(f"model kind {kind!r} is already registered")
        _scope_view_methods(cls)
        _REGISTRY[kind] = cls
        return cls

    return decorate


def get_model(kind: str) -> type[Any]:
    """Return the class registered for ``kind``."""
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise KeyError(f"no model registered for kind {kind!r}") from None


def registered_kinds() -> list[str]:
    """Sorted registry keys. The contract suite parametrises over these."""
    return sorted(_REGISTRY)


_COMPONENTS: dict[str, type[Any]] = {}


def register_component(kind: str) -> Any:
    """Register a component class under ``kind``.

    Components are not points predictors, so they stay out of the contract
    suite that walks ``registered_kinds``. Their view methods are scoped like
    a predictor's (``register_model``).

    Raises:
        TypeError: The class does not declare ``can_read`` (or declares a
            ``can_read`` / ``must_read`` that is not a ``frozenset[str]``).
        ValueError: Another class is already registered under ``kind``.
    """

    def decorate(cls: type[Any]) -> type[Any]:
        _check_capability(kind, cls)
        if kind in _COMPONENTS and _COMPONENTS[kind] is not cls:
            raise ValueError(f"component kind {kind!r} is already registered")
        _scope_view_methods(cls)
        _COMPONENTS[kind] = cls
        return cls

    return decorate


def get_component(kind: str) -> type[Any]:
    """Return the component class registered for ``kind``."""
    try:
        return _COMPONENTS[kind]
    except KeyError:
        raise KeyError(f"no component registered for kind {kind!r}") from None


def registered_components() -> list[str]:
    """Sorted component registry keys."""
    return sorted(_COMPONENTS)


def kind_class(kind: str) -> type[Any]:
    """Return the model or component class registered for ``kind``.

    Raises:
        KeyError: Neither registry has ``kind``.
    """
    cls = _REGISTRY.get(kind, _COMPONENTS.get(kind))
    if cls is None:
        raise KeyError(f"no model or component registered for kind {kind!r}")
    return cls


@functools.lru_cache(maxsize=1024)
def _parse_spec_yaml(text: str) -> object:
    """Parse one spec file's YAML, cached on its text.

    ``load_model_specs`` reloads the whole folder on every pipeline resolve and
    hash, many times per experiment, and pure-Python parsing was ~90% of its
    cost. Keying on the text means an edited file is parsed again. libyaml's
    ``CSafeLoader`` builds the same objects as ``yaml.safe_load``, ~6x faster.
    Callers must copy the result: it is shared across calls.
    """
    return yaml.load(text, Loader=yaml.CSafeLoader)


def load_model_specs(directory: Path | None = None) -> dict[str, ModelSpec]:
    """Load every YAML model spec from ``directory``.

    Files may set ``extends: <parent_name>`` with an ``overrides`` mapping.
    The loader resolves the parent first (which may itself extend another
    spec, so chains of any depth work), then deep-merges the override dict
    onto a copy of the resolved parent and validates with ``ModelSpec``.
    ``extends`` / ``overrides`` are loader keys, not ``ModelSpec`` fields.

    Args:
        directory: Folder of ``*.yaml`` files. Defaults to ``configs/models``.

    Returns:
        Specs keyed by ``name``, in file order.

    Raises:
        FileNotFoundError: ``directory`` does not exist.
        ValueError: A file is empty, not a mapping, repeats a name, has a
            missing ``extends`` target, sits on an ``extends`` cycle, or
            mixes ``extends`` with unexpected top-level keys.
        DataSourcesError: A spec that declares ``data_sources`` breaks the F2
            rules (``fplt.models.data_sources.validate_data_sources``).
    """
    folder = directory if directory is not None else _default_specs_dir()
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    raw_by_path: list[tuple[Path, dict[str, Any]]] = []
    raw_by_name: dict[str, dict[str, Any]] = {}
    for path in sorted(folder.glob("*.yaml")):
        # Identity lock and alias map live beside ModelSpec YAMLs; not specs.
        if path.name.endswith(".lock.yaml") or path.name == "model_id_aliases.yaml":
            continue
        loaded_raw = copy.deepcopy(_parse_spec_yaml(path.read_text(encoding="utf-8")))
        if not isinstance(loaded_raw, dict):
            raise ValueError(f"{path.name} must contain a mapping")
        raw = cast(dict[str, Any], loaded_raw)
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"{path.name} must set a non-empty string name")
        if name in raw_by_name:
            raise ValueError(f"duplicate model spec name {name!r}")
        raw_by_name[name] = raw
        raw_by_path.append((path, raw))

    loaded: dict[str, ModelSpec] = {}
    sources = {str(raw["name"]): path.name for path, raw in raw_by_path}
    for path, raw in raw_by_path:
        resolved = _resolve_extends(raw, raw_by_name, path.name, sources=sources)
        spec = ModelSpec.model_validate(resolved)
        loaded[spec.name] = spec
    specs = _expand_forecast_combine_members(loaded)
    for spec in specs.values():
        if declares_data_sources(spec):
            from fplt.models.data_sources import validate_data_sources

            validate_data_sources(spec)
    return specs


def declares_data_sources(spec: ModelSpec) -> bool:
    """Return whether any node in ``spec``'s tree declares ``data_sources``."""
    return bool(spec.data_sources) or any(
        declares_data_sources(child) for child in spec.components.values()
    )


# Kinds whose YAML names member ModelSpecs under ``params.members``.
_MEMBER_KINDS = frozenset({"forecast_combine", "stacked_gbm"})


def _expand_forecast_combine_members(
    loaded: dict[str, ModelSpec],
) -> dict[str, ModelSpec]:
    """Fold ``params.members`` name lists into ``components`` for ensembles.

    Ensemble YAMLs (``forecast_combine``, ``stacked_gbm``) list member ModelSpec
    names under ``params.members``. After every file is validated, those names
    are resolved into ``components`` so the ensemble ``model_id`` includes the
    full member specs. Explicit ``components`` on such a spec are left alone
    when ``members`` is absent.

    Args:
        loaded: Specs keyed by name.

    Returns:
        The same mapping with ensemble members expanded.

    Raises:
        ValueError: Unknown member, self-reference, a member that is itself an
            ensemble kind, or empty ``members``.
    """
    expanded: dict[str, ModelSpec] = {}
    for name, spec in loaded.items():
        if spec.kind not in _MEMBER_KINDS:
            expanded[name] = spec
            continue
        members_raw = spec.params.get("members")
        if members_raw is None:
            if not spec.components:
                raise ValueError(
                    f"{name}: {spec.kind} needs params.members or components"
                )
            expanded[name] = spec
            continue
        if not isinstance(members_raw, list) or not members_raw:
            raise ValueError(f"{name}: params.members must be a non-empty list")
        components: dict[str, ModelSpec] = {}
        for member_obj in cast(list[object], members_raw):
            if not isinstance(member_obj, str) or not member_obj:
                raise ValueError(f"{name}: members entries must be non-empty strings")
            member_name = member_obj
            if member_name == name:
                raise ValueError(f"{name}: cannot list itself in params.members")
            try:
                member = loaded[member_name]
            except KeyError:
                raise ValueError(
                    f"{name}: params.members names unknown ModelSpec {member_name!r}"
                ) from None
            if member.kind in _MEMBER_KINDS:
                raise ValueError(
                    f"{name}: member {member_name!r} cannot be {member.kind}"
                )
            components[member_name] = member
        # Drop members from params so identity is carried by components only.
        params = {key: value for key, value in spec.params.items() if key != "members"}
        expanded[name] = spec.model_copy(
            update={"components": components, "params": params}
        )
    return expanded


def deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``overrides`` onto a copy of ``base``.

    Nested dicts merge recursively. Non-dict values (including lists) in
    ``overrides`` replace the base value. A nested mapping that sets a
    different ``kind`` than the base replaces that node wholesale so component
    params do not leak across kinds. Used by the ModelSpec ``extends`` loader;
    not OmegaConf.

    Args:
        base: Parent mapping (not mutated).
        overrides: Values to layer on top.

    Returns:
        A new merged dict.
    """
    return _deep_merge(copy.deepcopy(base), overrides)


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        existing = base.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            existing_map = cast(dict[str, Any], existing)
            value_map = cast(dict[str, Any], value)
            if "kind" in value_map and existing_map.get("kind") != value_map.get(
                "kind"
            ):
                # Replacing a ModelSpec-shaped node (different ``kind``) must not
                # deep-merge params: parent keys like ``xg_blend`` would otherwise
                # leak onto ``involvement_shares`` and break ``extra="forbid"``.
                base[key] = copy.deepcopy(value_map)
            else:
                _deep_merge(existing_map, value_map)
        else:
            base[key] = copy.deepcopy(value)
    return base


def _resolve_extends(
    raw: dict[str, Any],
    raw_by_name: dict[str, dict[str, Any]],
    source: str,
    *,
    sources: dict[str, str] | None = None,
    _stack: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Resolve an ``extends`` / ``overrides`` chain into a ModelSpec dict.

    The parent is resolved recursively before this file's overrides are
    merged, so ``leaf -> mid -> base`` applies ``mid`` then ``leaf`` on top of
    ``base``. A name seen twice on the walk is a cycle.

    Args:
        raw: YAML mapping for one file.
        raw_by_name: All raw specs in the directory, keyed by ``name``.
        source: Filename used in error messages.
        sources: ``name → filename`` for parent error messages.
        _stack: Names already on the current walk (cycle detection).

    Returns:
        A mapping suitable for ``ModelSpec.model_validate``.

    Raises:
        ValueError: Missing parent, ``extends`` cycle, ``overrides`` without
            ``extends``, or unexpected top-level keys on a fork.
    """
    if "extends" not in raw:
        if "overrides" in raw:
            raise ValueError(f"{source}: 'overrides' requires 'extends'")
        return raw

    extra = set(raw) - _EXTENDS_KEYS
    if extra:
        keys = ", ".join(sorted(repr(k) for k in extra))
        raise ValueError(
            f"{source}: extends forks may only set name/extends/overrides;"
            f" unexpected keys: {keys}"
        )

    name = str(raw["name"])
    stack = (*_stack, name)
    parent_name = raw["extends"]
    if not isinstance(parent_name, str) or not parent_name:
        raise ValueError(f"{source}: extends must be a non-empty parent name")
    if parent_name in stack:
        chain = " -> ".join((*stack, parent_name))
        raise ValueError(f"{source}: extends cycle ({chain})")
    try:
        parent_raw = raw_by_name[parent_name]
    except KeyError:
        raise ValueError(
            f"{source}: extends target {parent_name!r} not found"
        ) from None
    parent_source = (sources or {}).get(parent_name, f"{parent_name}.yaml")
    parent = _resolve_extends(
        parent_raw, raw_by_name, parent_source, sources=sources, _stack=stack
    )

    overrides_raw = raw.get("overrides")
    if overrides_raw is None:
        overrides_raw = {}
    if not isinstance(overrides_raw, dict):
        raise ValueError(f"{source}: overrides must be a mapping")
    overrides = cast(dict[str, Any], overrides_raw)

    merged = deep_merge(parent, overrides)
    merged.pop("extends", None)
    merged.pop("overrides", None)
    merged["name"] = name
    return merged


def artifact_dir(data_dir: Path, spec: ModelSpec, as_of: GWKey) -> Path:
    """Directory for one fitted spec: ``artifacts/<model_id>/as_of=...``."""
    stamp = f"as_of={as_of.season}_gw{as_of.gw:02d}"
    return data_dir / "artifacts" / spec.model_id / stamp


def write_identity(dest: Path, spec: ModelSpec) -> None:
    """Write ``spec.json``, ``git_sha.txt``, and optional MC provenance.

    When the spec (or ``FPLT_MC_BACKEND``) selects the native Monte Carlo
    backend, also writes ``mc_provenance.json`` with ``fplt_mc.build_info()``
    and the env override, matching audit.json provenance fields.

    Args:
        dest: Artifact directory for one spec and gameweek.
        spec: The spec being recorded.

    Raises:
        FileExistsError: Either identity file is already present.
    """
    dest.mkdir(parents=True, exist_ok=True)
    spec_path = dest / "spec.json"
    sha_path = dest / "git_sha.txt"
    if spec_path.exists() or sha_path.exists():
        raise FileExistsError(f"artifact already exists at {dest}")
    payload = json.dumps(spec.model_dump(mode="json"), sort_keys=True, indent=2)
    spec_path.write_text(payload + "\n", encoding="utf-8")
    sha_path.write_text(git_sha() + "\n", encoding="utf-8")
    backend = str(spec.params.get("mc_backend", "python")).strip().lower()
    env_override = os.environ.get("FPLT_MC_BACKEND", "").strip()
    if backend == "native" or env_override.lower() == "native":
        from fplt.models.simulation_native import native_provenance

        prov_path = dest / "mc_provenance.json"
        prov_path.write_text(
            json.dumps(native_provenance(), sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )


def save_spec(data_dir: Path, spec: ModelSpec, as_of: GWKey) -> Path:
    """Write ``spec.json`` and ``git_sha.txt`` for this spec and gameweek.

    Args:
        data_dir: Root that contains ``artifacts/``. Usually ``$FPLT_DATA_DIR``.
        spec: The spec being recorded.
        as_of: Gameweek the artifact belongs to.

    Returns:
        The directory that was written.

    Raises:
        FileExistsError: Either identity file is already present.
    """
    dest = artifact_dir(data_dir, spec, as_of)
    write_identity(dest, spec)
    return dest


def git_sha() -> str:
    """Current ``HEAD`` commit, or ``unknown`` when git cannot answer."""
    try:
        completed = run_command(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _default_specs_dir() -> Path:
    return Path(__file__).resolve().parents[3] / "configs" / "models"


def _package_version() -> str:
    """Return the installed ``fplt`` version, or ``0.0.0`` when it is missing.

    A successful lookup is cached for the process. ``model_id`` asks on every
    spec load, and ``importlib.metadata.version`` stats package metadata each
    call. The YAML text is already cached (``_parse_spec_yaml``); this is the
    remaining per-load stat. A missing distribution is not cached, so a later
    lookup still sees an install. Tests that replace ``version`` clear
    ``_installed_package_version``.
    """
    try:
        return _installed_package_version()
    except PackageNotFoundError:
        return "0.0.0"


@functools.lru_cache(maxsize=1)
def _installed_package_version() -> str:
    return version("fplt")
