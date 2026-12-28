"""TabICL tabular foundation model, run in an isolated subprocess.

TabICL v2 (soda-inria/tabicl, BSD-3-Clause, open weights) is a pre-trained
transformer that does classification and regression by in-context learning:
``fit`` keeps the training rows and ``predict`` reads them as context in one
forward pass. It needs torch, which stays out of the main lock: the runner
lives in ``external/tabicl/`` with its own ``uv`` environment, as OpenFPL's
does (``external/README.md``).

``classify`` and ``regress`` are the entry points the TabICL kinds use. It writes the
context and query matrices as ``.npy`` files to a temporary folder, runs
``external/tabicl/run.py`` and reads the result back. The pre-trained
checkpoint lives in ``external/tabicl/checkpoints/`` (gitignored); the
runner downloads it on first use, as OpenFPL's ensemble is cloned on first
predict.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np

from fplt.models.component_params import TabICLParams
from fplt.models.spec import ModelSpec
from fplt.types import GWKey
from fplt.utils.process import run_command
from fplt.utils.rng import seed_for

logger = logging.getLogger(__name__)

Task = Literal["classify", "regress"]
_RUNNER_DIR = Path("external") / "tabicl"
_CHECKPOINT_DIR = _RUNNER_DIR / "checkpoints"


class TabICLRunnerError(RuntimeError):
    """The TabICL runner failed or returned an output of the wrong shape."""


def context_rows(kickoff: np.ndarray, max_rows: int) -> np.ndarray:
    """Return the indices of the ``max_rows`` most recent training rows.

    TabICL's cost grows with the context, so a long training window is cut
    to its latest rows rather than sampled: the newest matches are the most
    like the deadline being predicted. Ties keep the input order (stable).

    Args:
        kickoff: Kickoff time of each training row.
        max_rows: Most rows to keep.

    Returns:
        Sorted row indices into ``kickoff``.
    """
    if kickoff.size <= max_rows:
        return np.arange(kickoff.size)
    order = np.argsort(kickoff, kind="stable")
    return np.sort(order[-max_rows:])


def runner_seed(spec: ModelSpec, as_of: GWKey) -> int:
    """Return TabICL's ``random_state`` for one deadline (``seed_for`` stream).

    TabICL shuffles features and classes across its ensemble members; the
    seed fixes those shuffles per model and deadline.
    """
    return int(seed_for(spec.model_id, as_of, 0).integers(2**31 - 1))


def classify(
    params: TabICLParams,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify ``x_test`` in context of ``(x_train, y_train)``.

    Args:
        params: Runner params (checkpoint, ensemble size, timeout, command).
        x_train: Context features, ``(n_train, n_features)``.
        y_train: Context class ids.
        x_test: Query features, ``(n_test, n_features)``.
        seed: TabICL ``random_state`` (``runner_seed``).

    Returns:
        ``(probabilities, classes)``: one probability column per sorted class
        label seen in ``y_train``, and those labels.

    Raises:
        TabICLRunnerError: The runner failed, timed out, or returned an output
            of the wrong shape.
    """
    out, classes = _run(params, "classify", x_train, y_train, x_test, seed)
    if classes is None or out.shape != (x_test.shape[0], classes.size):
        raise TabICLRunnerError(
            f"TabICL classify returned shape {out.shape} for {x_test.shape[0]} rows"
        )
    return out, classes


def regress(
    params: TabICLParams,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Regress ``x_test`` in context of ``(x_train, y_train)``.

    Args and raises as ``classify``.

    Returns:
        ``(n_test, 2)``: the predictive mean and standard deviation per row.
    """
    out, _ = _run(params, "regress", x_train, y_train, x_test, seed)
    if out.shape != (x_test.shape[0], 2):
        raise TabICLRunnerError(
            f"TabICL regress returned shape {out.shape} for {x_test.shape[0]} rows"
        )
    return out


def _run(
    params: TabICLParams,
    task: Task,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Write the matrices, run the runner, read ``out`` (and ``classes``)."""
    with tempfile.TemporaryDirectory(prefix="fplt-tabicl-") as tmp:
        folder = Path(tmp)
        np.save(folder / "x_train.npy", np.asarray(x_train, dtype=np.float64))
        np.save(folder / "y_train.npy", np.asarray(y_train))
        np.save(folder / "x_test.npy", np.asarray(x_test, dtype=np.float64))
        argv = [
            *_command(params),
            "--task",
            task,
            "--dir",
            str(folder),
            "--checkpoint-dir",
            str(_repo_root() / _CHECKPOINT_DIR),
            "--checkpoint",
            params.checkpoint,
            "--n-estimators",
            str(params.n_estimators),
            "--seed",
            str(seed),
        ]
        try:
            completed = run_command(
                argv,
                capture_output=True,
                text=True,
                check=False,
                timeout=params.timeout_seconds,
            )
        except subprocess.TimeoutExpired as exc:
            raise TabICLRunnerError(
                f"TabICL {task} timed out after {params.timeout_seconds}s"
            ) from exc
        if completed.returncode != 0:
            detail = completed.stderr.strip() or "no stderr"
            raise TabICLRunnerError(f"TabICL {task} runner failed: {detail}")
        out = _read(folder / "out.npy").astype(np.float64)
        classes = _read(folder / "classes.npy") if task == "classify" else None
    return out, classes


def _read(path: Path) -> np.ndarray:
    if not path.is_file():
        raise TabICLRunnerError(f"TabICL runner wrote no {path.name}")
    return np.load(path)


def _command(params: TabICLParams) -> list[str]:
    if params.command is not None:
        return list(params.command)
    root = _repo_root() / _RUNNER_DIR
    return [_runner_python(root), str(root / "run.py")]


def _runner_python(root: Path) -> str:
    """Return the runner interpreter, installing its environment on first use."""
    venv_python = root / ".venv" / "bin" / "python"
    if venv_python.is_file():
        return str(venv_python)
    logger.info("installing TabICL runner environment in %s", root)
    try:
        run_command(["uv", "sync", "--frozen"], cwd=root, check=True)
    except subprocess.CalledProcessError as exc:
        raise TabICLRunnerError(
            f"could not install the TabICL runner in {root}"
        ) from exc
    if not venv_python.is_file():
        raise TabICLRunnerError(f"TabICL runner has no interpreter at {venv_python}")
    return str(venv_python)


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]
