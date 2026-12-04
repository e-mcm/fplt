"""Load, write and migrate the one experiment register (model review B2c).

``configs/experiments/register.yaml`` (``ExperimentRegister``, schema v2)
replaces the idea-only register (v1) and ``configs/evals/results/registry.yaml``.
Readers keep their views:

- ``loop.ideas.load_idea_register`` returns the idea rows (records with a
  ``spec``) as an ``IdeaRegister``.
- ``backtest.results_registry.load_results_registry`` returns the written
  calls (records with ``written``) as a ``ResultsRegistry``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import yaml

from fplt.schemas.experiment_register import (
    WRITTEN_TO_STATUS,
    ExperimentRecord,
    ExperimentRegister,
)
from fplt.schemas.loop_ideas import IdeaEntry, IdeaRegister

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_REGISTER = _REPO_ROOT / "configs" / "experiments" / "register.yaml"

# Fields an idea-register row and an experiment record share by name.
_IDEA_FIELDS = (
    "hypothesis",
    "gap_ids",
    "spec",
    "status",
    "base",
    "pipeline_hashes",
    "experiment_id",
    "decided_at",
    "reason",
)


def default_experiment_register_path() -> Path:
    """Return the repo-default ``configs/experiments/register.yaml`` path."""
    return _DEFAULT_REGISTER


def load_experiment_register(path: Path | None = None) -> ExperimentRegister:
    """Load and validate the experiment register.

    Args:
        path: Register YAML. Defaults to ``configs/experiments/register.yaml``.

    Returns:
        Validated ``ExperimentRegister``.

    Raises:
        FileNotFoundError: The file does not exist.
        ValueError: Not a YAML mapping, an old ``schema_version``, or invalid.
    """
    source = default_experiment_register_path() if path is None else path
    if not source.is_file():
        raise FileNotFoundError(f"experiment register not found: {source}")
    try:
        loaded = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {source.name}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ValueError(f"{source.name} must contain a mapping")
    return ExperimentRegister.model_validate(loaded)


def write_experiment_register(register: ExperimentRegister, path: Path) -> None:
    """Write ``register`` to ``path``, keeping the file's leading ``#`` comments.

    Unset and default fields are left out so the file stays readable;
    ``schema_version`` is always written first.

    Args:
        register: Register to write.
        path: Destination YAML.
    """
    header: list[str] = []
    if path.is_file():
        header = [
            line
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.startswith("#")
        ]
    payload = {
        "schema_version": register.schema_version,
        **register.model_dump(mode="json", exclude_none=True, exclude_defaults=True),
    }
    body = yaml.safe_dump(
        payload,
        sort_keys=False,
        allow_unicode=True,
        width=100,
    )
    path.write_text("".join(f"{line}\n" for line in header) + body, encoding="utf-8")


def idea_register_view(register: ExperimentRegister) -> IdeaRegister:
    """Return the idea rows (records with a ``spec``) as an ``IdeaRegister``."""
    ideas = [
        IdeaEntry(
            idea_id=record.id,
            **{name: getattr(record, name) for name in _IDEA_FIELDS},
        )
        for record in register.entries
        if record.spec is not None
    ]
    return IdeaRegister(ideas=ideas)


def with_idea_rows(
    register: ExperimentRegister, ideas: IdeaRegister
) -> ExperimentRegister:
    """Return ``register`` with each idea row's fields replaced from ``ideas``.

    Records are matched by id; written calls and record order are kept. An
    idea row without a record (one ``fplt loop ideas sync`` seeded, B4) is
    appended as a new record.

    Args:
        register: Current register.
        ideas: Updated idea rows (``idea_register_view`` after edits).

    Returns:
        The updated register.
    """
    by_id = {entry.idea_id: entry for entry in ideas.ideas}
    known = {record.id for record in register.entries}
    entries = [
        record.model_copy(
            update={name: getattr(by_id[record.id], name) for name in _IDEA_FIELDS}
        )
        if record.id in by_id
        else record
        for record in register.entries
    ]
    entries.extend(
        ExperimentRecord(
            id=entry.idea_id,
            **{name: getattr(entry, name) for name in _IDEA_FIELDS},
        )
        for entry in ideas.ideas
        if entry.idea_id not in known
    )
    return register.model_copy(update={"entries": entries})


def migrate_registers(
    results: Mapping[str, Any], ideas: Mapping[str, Any] | None = None
) -> ExperimentRegister:
    """Merge a v1 results registry and a v1 idea register into one register.

    Every idea row becomes a record under its ``idea_id``. Every written call
    becomes a record under its ``id`` with the call under ``written`` (its
    ``experiment_id`` moves to the record) and ``status`` set to the closest
    runner status (``WRITTEN_TO_STATUS``). A call whose id matches an idea is
    attached to that idea, which keeps its own status.

    Args:
        results: Parsed ``configs/evals/results/registry.yaml`` (v1).
        ideas: Parsed v1 idea register (``schema_version: 1``, ``ideas``).

    Returns:
        The validated v2 ``ExperimentRegister``.

    Raises:
        ValueError: An input row fails validation.
    """
    records: dict[str, dict[str, Any]] = {}
    for raw in cast(list[Mapping[str, Any]], (ideas or {}).get("ideas") or []):
        row = dict(raw)
        records[str(row.pop("idea_id"))] = row
    for raw in cast(list[Mapping[str, Any]], results.get("entries") or []):
        call = dict(raw)
        entry_id = str(call.pop("id"))
        experiment_id = call.pop("experiment_id", None)
        row = records.setdefault(
            entry_id, {"status": WRITTEN_TO_STATUS[str(call["verdict"])]}
        )
        if experiment_id is not None:
            row.setdefault("experiment_id", experiment_id)
        row["written"] = call
    entries = [
        ExperimentRecord.model_validate({"id": entry_id, **row})
        for entry_id, row in records.items()
    ]
    return ExperimentRegister(
        description=str(results.get("description") or ""), entries=entries
    )


__all__ = [
    "default_experiment_register_path",
    "idea_register_view",
    "load_experiment_register",
    "migrate_registers",
    "with_idea_rows",
    "write_experiment_register",
]
