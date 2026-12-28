"""Stand-in TabICL runner: the context's label frequencies / moments per row.

Takes ``external/tabicl/run.py``'s arguments. A first argument before them
picks a failure mode: ``fail`` exits 1, ``noout`` writes nothing, ``short``
writes one row too few, ``noclasses`` writes no class labels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    """Write ``out.npy`` (and ``classes.npy``) as the real runner would."""
    argv = sys.argv[1:]
    mode = argv.pop(0) if argv and not argv[0].startswith("--") else "ok"
    parser = argparse.ArgumentParser()
    parser.add_argument("--task")
    parser.add_argument("--dir")
    args, _ = parser.parse_known_args(argv)
    if mode == "fail":
        sys.stderr.write("stub failure\n")
        raise SystemExit(1)
    folder = Path(args.dir)
    if mode == "noout":
        return
    y_train = np.load(folder / "y_train.npy")
    n_test = np.load(folder / "x_test.npy").shape[0] - (1 if mode == "short" else 0)
    if args.task == "classify":
        classes, counts = np.unique(y_train, return_counts=True)
        out = np.tile(counts / counts.sum(), (n_test, 1))
        if mode != "noclasses":
            np.save(folder / "classes.npy", classes)
    else:
        out = np.tile([y_train.mean(), y_train.std()], (n_test, 1))
    np.save(folder / "out.npy", out)


if __name__ == "__main__":
    main()
