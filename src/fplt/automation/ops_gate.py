"""Cheap ops live gate: config ``live:`` + ``OPS_PAUSE`` + ``force_live``.

Stdlib-only so ``scripts/ops_live_gate.py`` can load this module before
``uv sync`` (ops-tick / ops-catchup gate). Library tests import the same
functions via the normal package path.
"""

from __future__ import annotations

from pathlib import Path


def gate_decision(live: bool, paused: bool, force_live: bool) -> tuple[bool, str]:
    """Decide whether an ops workflow should run planning.

    Enabled when ``(live and not paused) or force_live``. ``force_live``
    wins over pause (manual dispatch override).

    Args:
        live: ``live: true`` from the checked-out ``production.yaml``.
        paused: Repo variable ``OPS_PAUSE`` is the string ``true``.
        force_live: ``workflow_dispatch`` input ``force_live`` is true.

    Returns:
        ``(enabled, reason)`` where reason is one of ``force_live``,
        ``live (config)``, ``paused (OPS_PAUSE)``, or ``not live``.
    """
    if force_live:
        return True, "force_live"
    if live and not paused:
        return True, "live (config)"
    if paused:
        return False, "paused (OPS_PAUSE)"
    return False, "not live"


def read_live_flag(text: str) -> bool:
    """Parse a top-level ``live:`` bool from production YAML text.

    A missing key means not live. Only exact YAML bool tokens
    ``true`` / ``false`` (case-insensitive) are accepted on the top-level
    ``live:`` line; other values raise ``ValueError``.

    Args:
        text: Full contents of ``configs/ops/production.yaml``.

    Returns:
        The parsed boolean, or ``False`` when the key is absent.

    Raises:
        ValueError: ``live:`` is present but not a YAML bool token.
    """
    for raw_line in text.splitlines():
        if not raw_line or raw_line[0].isspace():
            continue
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if not stripped.startswith("live:"):
            continue
        value = stripped.split(":", 1)[1].strip()
        # Drop an inline comment ("true  # go live").
        if "#" in value:
            value = value.split("#", 1)[0].strip()
        token = value.lower()
        if token == "true":
            return True
        if token == "false":
            return False
        raise ValueError(f"live must be a boolean (true/false), got {value!r}")
    return False


def read_live_flag_from_path(path: Path) -> bool:
    """Read ``live:`` from a production YAML file path.

    Args:
        path: Path to ``production.yaml``.

    Returns:
        Parsed ``live`` flag (missing key → ``False``).

    Raises:
        FileNotFoundError: The path does not exist.
        ValueError: ``live:`` is present but not a bool token.
    """
    if not path.is_file():
        raise FileNotFoundError(f"production ops config not found: {path}")
    return read_live_flag(path.read_text(encoding="utf-8"))


def paused_from_env(raw: str | None) -> bool:
    """Return True when ``OPS_PAUSE`` is the string ``true`` (case-sensitive).

    Args:
        raw: Value of the ``OPS_PAUSE`` repo variable / env.

    Returns:
        True only for exact ``true``.
    """
    return raw == "true"


def force_live_from_input(raw: str | bool | None) -> bool:
    """Parse a workflow ``force_live`` input / env string to bool.

    Args:
        raw: Boolean, or string form from GHA (``true`` / ``false``).

    Returns:
        True when the input requests a force override.
    """
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    return str(raw).strip().lower() == "true"
