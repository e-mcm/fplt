"""Shared builder-league copies for experiment-runner tests.

The synthetic league is built once per process. Each test copies that
directory, so a stage-1 run or a later write cannot leak into another test.
"""

from __future__ import annotations

import fcntl
import os
import pickle
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fplt.backtest.component_experiment import CacheStats
from fplt.data.store import DataStore
from tests.builders import add_declared_sources, build_league

_LEAGUE: Path | None = None


def build_once(name: str, build: Callable[[Path], None]) -> Path:
    """Build ``name`` once per pytest run; every worker then reuses it.

    ``build`` receives an empty directory and must leave the artefact there.
    A lock serialises the build across xdist workers. The directory is keyed
    by ``PYTEST_XDIST_TESTRUNUID`` so a later run does not reuse it.
    """
    run = os.environ.get("PYTEST_XDIST_TESTRUNUID") or f"pid{os.getpid()}"
    base = Path(tempfile.gettempdir()) / "fplt-exp-cache" / run
    root = base / name
    lock_path = base / f"{name}.lock"
    base.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            ready = root / ".ready"
            if not ready.is_file():
                if root.exists():
                    shutil.rmtree(root)
                root.mkdir()
                try:
                    build(root)
                except Exception:
                    shutil.rmtree(root, ignore_errors=True)
                    raise
                ready.write_text("ok", encoding="utf-8")
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return root


def dump_pickle(path: Path, obj: object) -> None:
    """Write ``obj`` for other workers of this pytest run."""
    path.write_bytes(pickle.dumps(obj))


def load_pickle(path: Path) -> Any:
    """Read an object written by ``dump_pickle``."""
    return pickle.loads(path.read_bytes())  # noqa: S301


def builder_league_template() -> Path:
    """Return the run-cached builder league.

    Callers must copy it before writing. xdist workers share one build.
    """
    global _LEAGUE
    if _LEAGUE is None:

        def build(root: Path) -> None:
            add_declared_sources(build_league(DataStore(root / "data")))

        _LEAGUE = build_once("builder-league", build) / "data"
    return _LEAGUE


def copy_tree(src: Path, dest: Path) -> Path:
    """Copy ``src`` to ``dest`` and return ``dest``."""
    shutil.copytree(src, dest)
    return dest


def builder_league_copy(dest: Path) -> Path:
    """Copy the shared builder league to ``dest`` (``dest`` must not exist)."""
    return copy_tree(builder_league_template(), dest)


def clone_cache(cache: CacheStats) -> CacheStats:
    """Copy hit and miss maps so tests do not share one mutable cache."""
    return CacheStats(
        hits=dict(cache.hits),
        misses=dict(cache.misses),
        reused_fit_fps=dict(cache.reused_fit_fps),
    )


def _stage1_source(kind: str) -> Path:
    """Data directory of a stage-1 template already built for this pytest run."""
    if kind == "minutes_blend":
        from tests.unit.test_component_experiment import (
            _minutes_blend_template,
        )

        source, _result = _minutes_blend_template()
    elif kind == "score_two_arm":
        from tests.unit.test_component_experiment import (
            _score_two_arm_template,
        )

        source, _result = _score_two_arm_template()
    elif kind == "minutes_stage1":
        from tests.unit.test_exp_run import _minutes_stage1_template

        source, _result = _minutes_stage1_template()
    else:
        raise ValueError(
            f"unknown stage-1 cache {kind!r}; expected minutes_blend, "
            "score_two_arm, or minutes_stage1"
        )
    return source


def stage1_data_copy(dest: Path, kind: str) -> Path:
    """Copy a shared stage-1 data directory, including its component cache.

    ``kind`` is ``minutes_blend``, ``score_two_arm``, or ``minutes_stage1``.
    The copy includes that run's experiment, so a later call with the same
    spec resumes it.
    """
    return copy_tree(_stage1_source(kind), dest)


def stage1_cache_copy(dest: Path, kind: str) -> Path:
    """Copy stage-1 fitted components without the experiment that wrote them.

    A later ``run_experiment`` / ``run_proposal_experiment`` on ``dest`` submits
    a new experiment and reuses the fits. ``kind`` matches ``stage1_data_copy``.
    """
    copied = stage1_data_copy(dest, kind)
    for name in ("experiments", "batches"):
        path = copied / name
        if path.exists():
            shutil.rmtree(path)
    return copied
