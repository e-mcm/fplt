"""CLI wiring for ``fplt exp cache`` (B6b): component-cache key and pruning.

``experiment.yml`` stays thin: it asks this command for the cache key (the
digest of every component's code fingerprint) before ``actions/cache``
restores ``component_cache/``, and prunes stale entries before the save.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from fplt.settings import get_settings


def add_exp_cache_parser(
    exp_sub: Any,
    log_flags: argparse.ArgumentParser,
) -> None:
    """Register ``fplt exp cache`` under the ``exp`` subparser."""
    cache = exp_sub.add_parser(
        "cache",
        parents=[log_flags],
        help=(
            "Component-cache helpers: print the code-fingerprint cache key "
            "and/or prune entries unused for N days (B6b)"
        ),
    )
    cache.add_argument(
        "--key",
        action="store_true",
        help="Print key=<digest of every component's code fingerprint>",
    )
    cache.add_argument(
        "--prune-days",
        type=float,
        metavar="DAYS",
        help="Delete component_cache entries not used or written for DAYS days",
    )
    cache.add_argument(
        "--data-dir",
        type=Path,
        help="Override FPLT_DATA_DIR (default: settings.data_dir)",
    )


def run_exp_cache_cli(args: argparse.Namespace) -> None:
    """Execute ``fplt exp cache``.

    Raises:
        SystemExit: Neither ``--key`` nor ``--prune-days`` was given (code 2),
            or ``--prune-days`` is negative (code 2).
    """
    from fplt.models.code_fingerprint import registered_components_fingerprint
    from fplt.models.component_cache import prune_component_cache

    if not args.key and args.prune_days is None:
        print("exp cache: pass --key and/or --prune-days", file=sys.stderr)
        raise SystemExit(2)
    if args.key:
        print(f"key={registered_components_fingerprint()}")
    if args.prune_days is not None:
        data_dir = (
            Path(args.data_dir)
            if args.data_dir is not None
            else get_settings().data_dir
        )
        try:
            removed = prune_component_cache(
                data_dir, max_age_days=float(args.prune_days)
            )
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            raise SystemExit(2) from exc
        print(f"pruned={removed}")


__all__ = ["add_exp_cache_parser", "run_exp_cache_cli"]
