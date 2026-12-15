"""The evaluator: the fixed, non-AI side of the loop.

The evaluator owns the data, the partitions, the outcomes, and the score. Candidate code
owns one thing, a model, and runs in separate processes: one fits from the fitting
features and outcomes, and others predict the target cases in batches, each holding at
most one case per group, each in a fresh process with its own copy of the model. Target
outcomes are never written anywhere a candidate process can read.

Only the runner container (`isolation="docker"`) is a boundary. `isolation="process"` runs
candidate code as the invoking user, which can read and write the host's files; it is for
developing a study, and no run or final scoring accepts it from the command line.
"""

from __future__ import annotations

import ast
import io
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from autoresearch import containers, nulls
from autoresearch.study import Cases, Study, check_disjoint, load_cases

# ------------------------------------------------------------- static check
#
# The task text lists these same sets (`task.task_text`), so the agent is never rejected
# by a rule it was not shown.

FORBIDDEN_IMPORTS = frozenset({
    "os", "sys", "io", "glob", "pathlib", "shutil", "subprocess", "socket", "urllib", "requests", "http",
    "ftplib", "importlib", "pickle", "sqlite3", "ctypes", "multiprocessing", "tempfile", "builtins", "runpy",
    "pkgutil", "autoresearch", "pyarrow", "fastparquet", "atexit",
})

FORBIDDEN_NAMES = frozenset({
    "open", "eval", "exec", "compile", "__import__", "globals", "vars", "__builtins__", "__file__", "chr",
    "getattr", "setattr", "input", "memoryview",
})

# pandas and numpy stay importable, so their readers and writers are rejected by name.
# Writers matter because outside the container a file written in one prediction batch can
# be read in a later one.
FORBIDDEN_ATTRIBUTES = frozenset({
    "read_text", "read_bytes", "system", "popen", "glob", "iglob", "listdir", "walk",
    "read_parquet", "read_csv", "read_table", "read_pickle", "read_feather", "read_hdf", "read_json",
    "read_excel", "read_orc", "read_sql", "load", "loadtxt", "genfromtxt", "fromfile", "memmap",
    "save", "savez", "savez_compressed", "savetxt", "tofile", "dump",
    "to_pickle", "to_csv", "to_parquet", "to_feather", "to_hdf", "to_json", "to_excel", "to_orc", "to_sql",
    "to_stata", "to_xml", "to_html", "to_latex", "to_markdown",
    # LightGBM, XGBoost, and CatBoost model files.
    "dump_model", "load_model", "save_binary", "save_model",
})
FORBIDDEN_KEYWORDS = frozenset({"model_file", "train_dir"})


def _forbidden_attribute(name: str) -> bool:
    return name in FORBIDDEN_ATTRIBUTES or name.startswith("write_")


def static_check(source: str) -> str | None:
    """Reject a candidate that reaches outside its arrays; return the reason, or None.

    A cheap, deterministic gate, not a sandbox: a determined candidate can defeat it. The
    runner container is the control that does not depend on it.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return f"candidate does not parse: {exc}"

    # Docstrings are prose, so a slash in one is not a path.
    docstrings = set()
    for owner in ast.walk(tree):
        if isinstance(owner, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and owner.body:
            first = owner.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    return f"forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] in FORBIDDEN_IMPORTS:
                return f"forbidden import from: {node.module}"
            for alias in node.names:
                if alias.name in FORBIDDEN_NAMES or _forbidden_attribute(alias.name):
                    return f"forbidden import: {alias.name} from {node.module}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"forbidden name: {node.id}"
        elif isinstance(node, ast.Attribute) and _forbidden_attribute(node.attr):
            return f"forbidden attribute access: .{node.attr}"
        elif isinstance(node, ast.keyword) and node.arg in FORBIDDEN_KEYWORDS:
            return f"forbidden keyword argument: {node.arg}"
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            if "/" in node.value or "\\" in node.value:
                return f"string literal contains a path separator: {node.value[:60]!r}"
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            # The visible form of carrying state between batches. A module-level list
            # defeats this rule; the fresh process per batch is what stops it.
            return f"forbidden statement: {type(node).__name__.lower()} {', '.join(node.names)}"
    return None


# ------------------------------------------------------------------ batches


def group_batches(groups: np.ndarray, seed: int) -> list[np.ndarray]:
    """Split target rows into prediction batches holding at most one case per group.

    Handed every target case at once, a candidate can link a case to a later case of the
    same group by content and read its outcome off that case's features. Shuffling rows
    does not stop this; separating the cases does.

    There are as many batches as the largest group has cases. Each group's cases go to a
    random subset of the batches rather than to the first ones in order, so a small batch
    does not reveal that its members belong to large groups.

    Returns row indices per batch, each batch in random order.
    """
    rng = np.random.default_rng(seed)
    _, codes = np.unique(np.asarray(groups), return_inverse=True)
    n_batches = int(np.bincount(codes).max())
    batch_of = np.empty(len(codes), dtype=np.int64)
    by_group = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    for rows in by_group:
        batch_of[rows] = rng.choice(n_batches, size=len(rows), replace=False)
    batches = [rng.permutation(np.flatnonzero(batch_of == b)) for b in range(n_batches)]
    return [batch for batch in batches if len(batch)]


# ------------------------------------------------------------------- Ladder


@dataclass
class LadderStep:
    released: float
    improved: bool
    threshold: float


class Ladder:
    """Parameter-free Ladder mechanism (Blum & Hardt 2015, Algorithm 2).

    Repeatedly releasing a validation score lets an adaptive search fit the validation
    outcomes. The Ladder releases a new score only when a submission beats the current
    best by more than one standard error of the paired per-case loss difference;
    otherwise it repeats the previous release, so a submission that does not improve
    reveals only that.

    Three limits. The paper's formal guarantee (Theorem 3.1) is for the fixed-step
    version, not this one. The standard error treats cases as independent, so with
    grouped cases it is too small and the Ladder releases more readily than its rule
    suggests; the final intervals resample groups and do not share this. And the paper
    scored 0/1 error, so this version compares against the unrounded best, because a
    continuous loss compared against a best rounded upward would let an identical
    resubmission count as an improvement.

    Released scores are rounded to `unit / n`. `unit` is 1 for a loss bounded by 1, as in
    the paper, and the typical size of a loss otherwise.

    The first submission always becomes the best, however bad it is, so a run submits its
    starting file first. A selected candidate is then one that beat the starting file by
    the same rule as any other, and not merely the first that ran.
    """

    # A submission that changes one case's loss sits exactly on the threshold; the
    # tolerance keeps floating-point error from tipping it over.
    TOLERANCE = 1e-12

    def __init__(self, unit: float = 1.0) -> None:
        self.unit = unit
        self.best_losses: np.ndarray | None = None
        self.released = float("nan")

    def submit(self, losses: np.ndarray) -> LadderStep:
        losses = np.asarray(losses, dtype=np.float64)
        n = len(losses)
        reference = np.zeros(n) if self.best_losses is None else self.best_losses
        difference = losses - reference
        threshold = float(np.std(difference, ddof=1) / np.sqrt(n))
        improved = self.best_losses is None or float(np.mean(difference)) < -threshold - self.TOLERANCE * self.unit
        if improved:
            self.best_losses = losses
            self.released = float(round(float(np.mean(losses)) / self.unit * n) / n * self.unit)
        return LadderStep(self.released, improved, threshold)

    def restore(self, losses: np.ndarray, released: float) -> None:
        """Resume from a logged best: its stored per-case losses and the value released then."""
        self.best_losses = np.asarray(losses, dtype=np.float64)
        self.released = released


def ladder_unit(study: Study, fit: Cases) -> float:
    """1 for a bounded loss; otherwise the fitting-partition loss of the best constant."""
    if study.metric.bounded:
        return 1.0
    constant = np.full(len(fit), float(study.metric.constant(fit.y)))
    return float(np.mean(study.metric.losses(fit.y, constant))) or 1.0


# ---------------------------------------------------------------- evaluator


@dataclass
class Failure:
    """Why a candidate produced no predictions. Never shown to the agent beyond its status."""

    status: str
    stderr: str = ""
    detail: dict = field(default_factory=dict)


@dataclass
class Fitted:
    """A fitted candidate: its source and its pickled model, as files the harness owns."""

    candidate: Path
    model: Path
    isolation: str


@dataclass
class Result:
    """Outcome of scoring one candidate on validation. Stays on the evaluator's side."""

    status: str
    score: float | None
    wall_seconds: float
    stderr: str = ""
    detail: dict = field(default_factory=dict)
    losses: np.ndarray | None = field(default=None, repr=False)


def _read_predictions(data: bytes, rows: int) -> np.ndarray | Failure:
    """A returned prediction file as an array. Its content is candidate-controlled."""
    try:
        values = np.load(io.BytesIO(data), allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        return Failure("invalid_output", detail={"reason": f"{type(exc).__name__}: {exc}"[:200]})
    if not isinstance(values, np.ndarray) or values.dtype != np.float64:
        return Failure("invalid_output", detail={"reason": "predictions.npy is not a float64 array"})
    if values.shape != (rows,):
        return Failure("invalid_shape", detail={"returned": list(values.shape), "expected": [rows]})
    return values


class Evaluator:
    """Holds the open partitions of one study and scores candidates on validation.

    With `null_replicate` set, the outcomes of both partitions are null labels
    (`nulls.generate`) and everything else is unchanged.
    """

    def __init__(self, study: Study, null_replicate: int | None = None) -> None:
        self.study = study
        self.null_replicate = null_replicate
        fit, validation = load_cases(study, "fit"), load_cases(study, "validation")
        check_disjoint(fit=fit, validation=validation)
        self.fit_cases = self.label(fit, "fit")
        self.validation = self.label(validation, "validation")

    def label(self, cases: Cases, partition: str) -> Cases:
        """The cases with this evaluator's outcomes: the real ones, or a null replicate's."""
        if self.null_replicate is None:
            return cases
        return nulls.relabel(cases, self.null_replicate, partition, self.study.seed)

    def fit(self, candidate: Path, directory: Path, isolation: str = "docker") -> Fitted | Failure:
        """Check and fit one candidate, keeping its source and model in `directory`."""
        source = Path(candidate).read_text()
        rejection = static_check(source)
        if rejection is not None:
            return Failure("rejected_static_check", detail={"reason": rejection})
        directory.mkdir(parents=True, exist_ok=True)
        fitted = Fitted(directory / "candidate.py", directory / "model.pkl", isolation)
        # Fit and every prediction use this copy, whatever happens to the original.
        fitted.candidate.write_text(source)
        bundle = directory / "data.npz"
        np.savez(bundle, fit_x=self.fit_cases.x, fit_y=self.fit_cases.y, feature_names=self._names())
        outcome = containers.run_step(self.study, "fit", {"candidate.py": fitted.candidate, "data.npz": bundle},
                                      self.study.fit_timeout_seconds, isolation)
        if outcome.output is None:
            return Failure("timeout" if outcome.timed_out else "error", outcome.stderr[-2000:], {"step": "fit"})
        fitted.model.write_bytes(outcome.output)
        return fitted

    def predict(self, fitted: Fitted, cases: Cases) -> np.ndarray | Failure:
        """Predict cases in group-separated batches, each in a fresh process. Row order is kept."""
        study = self.study
        batches = group_batches(cases.groups, study.seed)
        predictions = np.full(len(cases), np.nan)
        deadline = time.time() + study.fit_timeout_seconds
        failures: list[Failure] = []
        stop = threading.Event()

        def run(rows: np.ndarray) -> None:
            if stop.is_set():
                return
            try:
                with tempfile.TemporaryDirectory(prefix="autoresearch-batch-") as temporary:
                    bundle = Path(temporary) / "batch.npz"
                    np.savez(bundle, x=cases.x[rows], feature_names=self._names())
                    remaining = max(1, int(deadline - time.time()))
                    outcome = containers.run_step(
                        study, "predict",
                        {"candidate.py": fitted.candidate, "model.pkl": fitted.model, "batch.npz": bundle},
                        remaining, fitted.isolation)
                if outcome.output is None:
                    values = Failure("timeout" if outcome.timed_out else "error", outcome.stderr[-2000:],
                                     {"step": "predict"})
                else:
                    values = _read_predictions(outcome.output, len(rows))
                if isinstance(values, Failure):
                    failures.append(values)
                    stop.set()
                else:
                    predictions[rows] = values
            except BaseException:
                # A host failure, such as a full disk. It ends the scoring rather than
                # being recorded against the candidate.
                stop.set()
                raise

        with ThreadPoolExecutor(max_workers=study.workers) as pool:
            for done in [pool.submit(run, rows) for rows in batches]:
                done.result()
        if failures:
            return failures[0]
        if not np.all(np.isfinite(predictions)):
            return Failure("invalid_values", detail={"non_finite": int((~np.isfinite(predictions)).sum())})
        if study.metric.binary and (predictions.min() < 0.0 or predictions.max() > 1.0):
            return Failure("out_of_range", detail={"min": float(predictions.min()), "max": float(predictions.max())})
        with np.errstate(over="ignore"):
            if not np.isfinite(np.mean(study.metric.losses(cases.y, predictions))):
                return Failure("invalid_values", detail={"reason": "the score is not finite"})
        return predictions

    def score(self, candidate: Path, isolation: str = "docker") -> Result:
        """Fit and score one candidate on validation."""
        started = time.time()

        def failed(failure: Failure) -> Result:
            return Result(failure.status, None, time.time() - started, failure.stderr, failure.detail)

        with tempfile.TemporaryDirectory(prefix="autoresearch-fit-") as temporary:
            fitted = self.fit(candidate, Path(temporary), isolation)
            if isinstance(fitted, Failure):
                return failed(fitted)
            predictions = self.predict(fitted, self.validation)
        if isinstance(predictions, Failure):
            return failed(predictions)
        losses = self.study.metric.losses(self.validation.y, predictions)
        return Result("ok", float(np.mean(losses)), time.time() - started, losses=losses)

    def _names(self) -> np.ndarray:
        return np.array(list(self.study.features), dtype=str)
