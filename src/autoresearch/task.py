"""Everything an agent session is given: the task text, the starting file, and the smoke test.

The task text is generated from the study and from the static check's own rule sets, so it
always lists exactly the rules the check enforces.
"""

from __future__ import annotations

import csv
import io
import textwrap
from pathlib import Path

import numpy as np

from autoresearch.evaluate import FORBIDDEN_ATTRIBUTES, FORBIDDEN_IMPORTS, FORBIDDEN_KEYWORDS, FORBIDDEN_NAMES
from autoresearch.study import Study

INSTRUCTION = (
    "Read TASK.md, then revise candidate.py to improve its validation score. "
    "Run python smoke_test.py before you finish. "
    "Write one sentence explaining the change to RATIONALE.txt."
)

# Meets the contract and nothing more, so the agent designs the whole model.
START = '''"""Starting candidate: the mean fitting outcome for every case."""

import numpy as np


def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))


def predict(model, x, feature_names):
    return np.full(len(x), model)
'''


def start_code(study: Study) -> str:
    return Path(study.start).read_text() if study.start else START


def _listed(names) -> str:
    return ", ".join(f"`{name}`" for name in sorted(names))


def task_text(study: Study) -> str:
    """The text every session's TASK.md opens with."""
    metric = study.metric
    outcome = "0/1 outcomes" if metric.binary else "real-valued outcomes"
    prediction = "one probability in [0, 1]" if metric.binary else "one finite number"
    paragraphs = [
        "# Task",
        f"You are revising one Python file, `candidate.py`, that predicts {study.target}.",
        "The file must define exactly these two functions:",
        "    def fit(fit_x, fit_y, feature_names):\n"
        "        # returns a fitted model: any object that can be pickled\n\n"
        "    def predict(model, x, feature_names):\n"
        f"        # returns {prediction} per row of x",
        f"`fit_x` is a float64 array of shape (n_fit, n_features) and `fit_y` holds {outcome}. `x` has the same "
        "columns. `feature_names` names the columns, and `features.csv` defines each one. Missing values are NaN.",
        "`fit` is called once. `predict` is called on batches of validation rows, each call in a fresh container that "
        "loads the pickled model, so each row's prediction should depend on that row and the model alone. Nothing a "
        "call stores survives to the next call.",
        "You may change features, preprocessing, model structure, and hyperparameters. You may use "
        f"{', '.join(study.libraries)}, which are installed and run on the CPU. Nothing else can be installed. The "
        "file may not read or write files, use the network, or execute code dynamically.",
        "The file is checked before it runs, and rejected unscored if it breaks any of these rules.",
        f"It may not import {_listed(FORBIDDEN_IMPORTS)}.",
        f"It may not use any of these as a plain name, whether called, read, or assigned: {_listed(FORBIDDEN_NAMES)}.",
        f"It may not access any of these as an attribute, or import them by name: {_listed(FORBIDDEN_ATTRIBUTES)}. The "
        "same applies to any attribute or imported name starting with `write_`.",
        f"It may not pass {_listed(FORBIDDEN_KEYWORDS)} as a keyword argument.",
        "`global` and `nonlocal` are rejected. A string literal, including the text of an f-string, may not contain "
        "`/` or `\\` unless it is the docstring of the module, a function, or a class.",
        "In this session you have the Bash, Edit, Glob, Grep, Read, and Write tools, working on files in this "
        "directory. There is no network access. A tool call that uses the network, installs a package, or reads or "
        "writes outside this directory or /tmp is refused before it runs, with a message giving the reason; continue "
        "the task within these limits.",
        "After this session ends, an evaluator outside this environment fits your file and scores it on validation data "
        f"with the {metric.name}, where lower is better. The score reported back is a leaderboard: it changes only when "
        "a file beats the best so far by a statistically significant margin, and otherwise repeats the best so far. You "
        "never see validation outcomes or per-case results, and no study data exists in this environment.",
        "`python smoke_test.py` runs your file on random arrays of the right width, pickles the model, and predicts in "
        "small batches. It catches crashes, unpicklable models, and malformed output; its numbers say nothing about the "
        "score.",
        "When you are done, write one sentence explaining your change to `RATIONALE.txt`. Only `candidate.py` and "
        "`RATIONALE.txt` are kept; everything else here is discarded.",
    ]
    if study.notes:
        paragraphs.insert(2, study.notes.strip())

    def wrap(text: str) -> str:
        literal = text.startswith(("#", "    ")) or text == study.notes.strip()
        return text if literal else textwrap.fill(text, 100, break_long_words=False, break_on_hyphens=False)

    return "\n\n".join(map(wrap, paragraphs)) + "\n"


SMOKE_TEST = '''"""Crash check on random arrays. Says nothing about the validation score."""

import importlib.util
import pickle
import sys
import time

import numpy as np

BINARY = {binary}

bundle = np.load("smoke.npz")
names = [str(n) for n in bundle["feature_names"]]
# The evaluator imports the file under this name, so classes it defines unpickle the same way.
spec = importlib.util.spec_from_file_location("candidate", "candidate.py")
module = importlib.util.module_from_spec(spec)
sys.modules["candidate"] = module
spec.loader.exec_module(module)

started = time.time()
model = module.fit(bundle["fit_x"], bundle["fit_y"], names)
model = pickle.loads(pickle.dumps(model))
x = bundle["x"]
parts = []
for start in range(0, len(x), 50):
    batch = x[start:start + 50]
    q = np.asarray(module.predict(model, batch, names), dtype=np.float64).reshape(-1)
    assert q.shape == (len(batch),), f"expected {{len(batch)}} predictions for a batch, got {{q.shape}}"
    parts.append(q)
p = np.concatenate(parts)
assert np.all(np.isfinite(p)), "predictions contain NaN or infinity"
assert not BINARY or (p.min() >= 0.0 and p.max() <= 1.0), "predictions fall outside [0, 1]"
print(f"ok: {{len(p)}} predictions in [{{p.min():.3f}}, {{p.max():.3f}}], {{time.time() - started:.1f}} s")
'''


def smoke_arrays(study: Study) -> dict[str, np.ndarray]:
    """Random arrays with the real column count. Nothing about the study's data enters them."""
    rng = np.random.default_rng(0)

    def block(rows: int) -> np.ndarray:
        values = rng.normal(size=(rows, len(study.features)))
        values[rng.random(size=values.shape) < 0.2] = np.nan
        return values

    fit_y = (rng.random(2000) < 0.1).astype(np.float64) if study.metric.binary else rng.normal(size=2000)
    return {"fit_x": block(2000), "fit_y": fit_y, "x": block(500),
            "feature_names": np.array(list(study.features), dtype=str)}


def features_csv(study: Study) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(("name", "definition"))
    writer.writerows(study.features.items())
    return out.getvalue()


def populate(study: Study, directory: Path, prompt: str, code: str) -> None:
    """Write one session's files. These five files are all a session can see."""
    (directory / "candidate.py").write_text(code)
    (directory / "TASK.md").write_text(prompt)
    (directory / "features.csv").write_text(features_csv(study))
    (directory / "smoke_test.py").write_text(SMOKE_TEST.format(binary=study.metric.binary))
    np.savez(directory / "smoke.npz", **smoke_arrays(study))
