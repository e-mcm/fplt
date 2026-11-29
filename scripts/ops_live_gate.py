#!/usr/bin/env python3
"""Decide whether ops-tick / ops-catchup should run (before uv sync).

Stdlib-only. Loads ``src/fplt/automation/ops_gate.py`` by path so the
workflow gate does not need installed deps. Writes ``enabled`` /
``reason`` to ``--github-output`` (or ``$GITHUB_OUTPUT``) and logs which
input decided.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path


def _load_ops_gate():
    """Import ops_gate without going through ``fplt.automation`` package init."""
    root = Path(__file__).resolve().parents[1]
    module_path = root / "src" / "fplt" / "automation" / "ops_gate.py"
    spec = importlib.util.spec_from_file_location("fplt_ops_gate", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load ops_gate from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> int:
    """Parse CLI flags, decide the gate, write GITHUB_OUTPUT, exit 0."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/ops/production.yaml"),
        help="Path to production.yaml (default: configs/ops/production.yaml)",
    )
    parser.add_argument(
        "--paused",
        default="",
        help="OPS_PAUSE repo variable value (enabled when exactly 'true')",
    )
    parser.add_argument(
        "--force-live",
        default="false",
        help="workflow_dispatch force_live input (true/false)",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Path to GITHUB_OUTPUT (default: $GITHUB_OUTPUT when set)",
    )
    args = parser.parse_args(argv)

    ops_gate = _load_ops_gate()
    live = ops_gate.read_live_flag_from_path(args.config)
    paused = ops_gate.paused_from_env(args.paused)
    force_live = ops_gate.force_live_from_input(args.force_live)
    enabled, reason = ops_gate.gate_decision(live, paused, force_live)

    enabled_s = "true" if enabled else "false"
    print(
        f"ops gate: reason={reason} "
        f"(live={live}, paused={paused}, force_live={force_live}) "
        f"→ enabled={enabled_s}",
        flush=True,
    )

    out_path = args.github_output
    if out_path is None:
        env_out = os.environ.get("GITHUB_OUTPUT")
        out_path = Path(env_out) if env_out else None
    if out_path is not None:
        with out_path.open("a", encoding="utf-8") as handle:
            handle.write(f"enabled={enabled_s}\n")
            handle.write(f"reason={reason}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
