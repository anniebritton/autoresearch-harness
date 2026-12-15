"""Keep every test away from the real ledgers, token, containers, and network.

Tests that start containers run only with `AUTORESEARCH_DOCKER_TESTS=1`. Colima shares
only the home directory with its virtual machine, so an opted-in run keeps its state in a
fresh directory under the home directory and removes it afterwards.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from autoresearch import Cases, Study, brier
from autoresearch.final import UNLOCK_ENV_VAR

DOCKER_TESTS = os.environ.get("AUTORESEARCH_DOCKER_TESTS") == "1"

CONSTANT = """import numpy as np
def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))
def predict(model, x, feature_names):
    return np.full(len(x), model)
"""

# Predicts from the first feature, which carries the outcome in `toy_load`.
INFORMED = """import numpy as np
def fit(fit_x, fit_y, feature_names):
    return [float(fit_y[fit_x[:, 0] > 0].mean()), float(fit_y[fit_x[:, 0] <= 0].mean())]
def predict(model, x, feature_names):
    return np.where(x[:, 0] > 0, model[0], model[1])
"""


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    root = Path(tempfile.mkdtemp(prefix=".autoresearch-test-", dir=Path.home() if DOCKER_TESTS else tmp_path))
    monkeypatch.setenv("AUTORESEARCH_HOME", str(root))
    monkeypatch.delenv(UNLOCK_ENV_VAR, raising=False)
    yield root
    shutil.rmtree(root, ignore_errors=True)


def toy_load(partition: str) -> Cases:
    """Forty groups of three cases in two strata; the sign of feature `a` shifts the event rate."""
    rng = np.random.default_rng({"fit": 1, "validation": 2, "test": 3}[partition])
    x = rng.normal(size=(120, 2))
    y = (rng.random(120) < np.where(x[:, 0] > 0, 0.8, 0.1)).astype(float)
    groups = np.repeat([f"{partition}{i}" for i in range(40)], 3)
    return Cases(x=x, y=y, groups=groups, strata=np.where(np.arange(120) < 60, "n", "s"), order=np.tile([0, 1, 2], 40))


@pytest.fixture
def make_study(tmp_path):
    """Build a toy study, with any field replaced."""
    def make(**changes) -> Study:
        files = tmp_path / "study"
        files.mkdir(exist_ok=True)
        (files / "baseline.py").write_text(CONSTANT)
        defaults = dict(name="toy", target="the probability of an event", features={"a": "first", "b": "second"},
                        load=toy_load, metric=brier, baseline=files / "baseline.py", workers=4)
        return Study(**{**defaults, **changes})
    return make
