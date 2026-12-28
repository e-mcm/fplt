"""Run TabICL in-context inference in an isolated interpreter.

TabICL (github.com/soda-inria/tabicl, BSD-3-Clause) "fits" by keeping the
training rows as context and predicts in one forward pass of a pre-trained
transformer, so one call here does both. The caller writes ``x_train.npy``,
``y_train.npy`` and ``x_test.npy`` into ``--dir``; this script writes
``out.npy`` there:

- ``classify``: ``(n_test, n_classes)`` probabilities, one column per sorted
  class label, and ``classes.npy`` with those labels.
- ``regress``: ``(n_test, 2)``, the predictive mean and standard deviation.

The checkpoint lives at ``--checkpoint-dir/--checkpoint``. When it is
missing it is downloaded once from Hugging Face (``jingang/TabICL``) to that
path; every later call reads the local file.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    """Read the context and query matrices, write predictions."""
    parser = argparse.ArgumentParser(description="TabICL fit + predict.")
    parser.add_argument("--task", choices=["classify", "regress"], required=True)
    parser.add_argument("--dir", required=True, help="Folder with the .npy inputs")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint file name")
    parser.add_argument("--n-estimators", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-jobs", type=int, default=-1)
    args = parser.parse_args(argv)

    import numpy as np

    folder = Path(args.dir)
    x_train = np.load(folder / "x_train.npy")
    y_train = np.load(folder / "y_train.npy")
    x_test = np.load(folder / "x_test.npy")
    options = {
        "n_estimators": args.n_estimators,
        "random_state": args.seed,
        "model_path": Path(args.checkpoint_dir) / args.checkpoint,
        "checkpoint_version": args.checkpoint,
        "device": "cpu",
        "n_jobs": args.n_jobs,
    }
    if args.task == "classify":
        from tabicl import TabICLClassifier

        classifier = TabICLClassifier(**options)
        classifier.fit(x_train, y_train)
        np.save(folder / "out.npy", classifier.predict_proba(x_test))
        np.save(folder / "classes.npy", np.asarray(classifier.classes_))
        return
    from tabicl import TabICLRegressor

    regressor = TabICLRegressor(**options)
    regressor.fit(x_train, y_train)
    moments = regressor.predict(x_test, output_type=["mean", "variance"])
    mean = np.asarray(moments["mean"], dtype=np.float64)
    sd = np.sqrt(np.clip(np.asarray(moments["variance"], dtype=np.float64), 0, None))
    np.save(folder / "out.npy", np.column_stack([mean, sd]))


if __name__ == "__main__":
    main()
