"""Guard: a per-test timeout fails that test instead of killing its xdist worker.

Bug kind ``workflow``: with ``timeout_method = "thread"`` pytest-timeout ends a
timed-out test's whole process with ``os._exit``. Under ``pytest-xdist`` that
showed up only as ``node down: Not properly terminated`` / ``worker crashed``,
with no stack, no mention of a timeout, and the worker's coverage lost (main CI
on the step 30 merge; PR 3a dropped to 79% total coverage). The signal method
raises inside the test, so the failure names the timeout and the worker lives.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


def _timeout_method() -> str:
    config = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return config["tool"]["pytest"]["ini_options"]["timeout_method"]


@pytest.mark.slow
def test_timeout_under_xdist_is_a_named_failure_not_a_worker_crash(
    tmp_path: Path,
) -> None:
    (tmp_path / "test_sleepy.py").write_text(
        "import time\n\n\ndef test_sleeps():\n    time.sleep(10)\n\n\n"
        "def test_after():\n    pass\n",
        encoding="utf-8",
    )
    result = subprocess.run(  # noqa: S603 — fixed argv, our own interpreter
        [
            sys.executable,
            "-m",
            "pytest",
            "-n",
            "1",
            "-p",
            "no:randomly",
            "-p",
            "no:cacheprovider",
            "--timeout=1",
            "-o",
            f"timeout_method={_timeout_method()}",
            "-o",
            "addopts=",
            "--rootdir",
            str(tmp_path),
            str(tmp_path / "test_sleepy.py"),
        ],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=60,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "Timeout" in output, output
    assert "crashed" not in output, output
    assert "node down" not in output, output
    assert "1 failed, 1 passed" in output, output
