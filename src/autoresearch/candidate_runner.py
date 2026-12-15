"""Entry point that executes one step of one candidate model, in its own process.

    python candidate_runner.py fit <dir> <memory_mb>
    python candidate_runner.py predict <dir> <memory_mb>

`fit` reads `candidate.py` and `data.npz` from the directory and writes `model.pkl`.
`predict` reads `candidate.py`, `model.pkl`, and `batch.npz` and writes `predictions.npy`.

The candidate defines:

    def fit(fit_x, fit_y, feature_names) -> model          # any picklable object
    def predict(model, x, feature_names) -> predictions    # one per row of x

Neither step receives target outcomes, group names, partition names, or a path to the
study's data. Only candidate processes unpickle the model; the evaluator copies its bytes
and never loads them, so candidate code never runs inside the evaluator.

This file is the only harness code in the runner image, so it imports numpy and the
standard library alone.
"""

from __future__ import annotations

import importlib.util
import pickle
import random
import resource
import sys
import traceback
from pathlib import Path

import numpy as np

# The candidate is imported under this name in every process, so a class it defines
# pickles and unpickles by the same module path.
MODULE_NAME = "candidate"

# Seed for Python's and NumPy's global generators, set before every fit and every
# prediction batch. Final scoring refits each selected candidate, so a candidate that
# leaves `random_state` unset must refit to the model the search scored.
SEED = 20261104


def _load_candidate(path: Path):
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[MODULE_NAME] = module
    spec.loader.exec_module(module)
    for name in ("fit", "predict"):
        if not callable(getattr(module, name, None)):
            raise AttributeError("candidate.py must define fit(fit_x, fit_y, feature_names) "
                                 "and predict(model, x, feature_names)")
    return module


def _limit_memory(memory_mb: int) -> None:
    limit = memory_mb * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    except (ValueError, OSError):
        pass  # macOS does not enforce it; the container's own limit still applies


def step(mode: str, directory: Path) -> None:
    bundle = np.load(directory / ("data.npz" if mode == "fit" else "batch.npz"), allow_pickle=False)
    names = [str(name) for name in bundle["feature_names"]]
    module = _load_candidate(directory / "candidate.py")
    if mode == "predict":
        with (directory / "model.pkl").open("rb") as handle:
            model = pickle.load(handle)
    random.seed(SEED)
    np.random.seed(SEED)
    if mode == "fit":
        model = module.fit(bundle["fit_x"], bundle["fit_y"], names)
        with (directory / "model.pkl").open("wb") as handle:
            pickle.dump(model, handle, protocol=pickle.HIGHEST_PROTOCOL)
    else:
        predictions = np.asarray(module.predict(model, bundle["x"], names), dtype=np.float64).reshape(-1)
        np.save(directory / "predictions.npy", predictions)


def main(argv: list[str]) -> int:
    mode, directory, memory_mb = argv[1], Path(argv[2]), int(argv[3])
    if mode not in ("fit", "predict"):
        raise SystemExit(f"unknown mode {mode!r}; expected fit or predict")
    _limit_memory(memory_mb)
    try:
        step(mode, directory)
    except BaseException:  # noqa: BLE001
        # Every candidate failure exits 1, so Docker's own exit status 125 can only mean
        # that the container did not start.
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
