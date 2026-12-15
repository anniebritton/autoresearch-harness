"""What a user writes: one `Study`, in one Python file.

A study names its data, its features, its metric, and its frozen baseline. Everything
else in this package is fixed code that reads those choices. The study file must define
a module-level `study`.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

OPEN_PARTITIONS = ("fit", "validation")


class LockedPartitionError(RuntimeError):
    """Raised when code asks for a locked partition outside a recorded final scoring."""


def home() -> Path:
    """Where ledgers, final scores, the agent token, and container scratch space live.

    Outside every study repository, so a coding assistant working in one does not find
    locked results there, and under the home directory, which is what colima shares with
    its virtual machine by default.
    """
    return Path(os.environ.get("AUTORESEARCH_HOME", Path.home() / ".autoresearch"))


# ------------------------------------------------------------------ metrics


@dataclass(frozen=True)
class Metric:
    """A score that is the mean of one loss per case, lower being better.

    The per-case form is required: the Ladder's paired test and every interval work on
    case-level loss differences. A metric with no such form (ROC area, R-squared) cannot
    be used here; report it separately from the saved predictions.
    """

    name: str
    loss: Callable[[np.ndarray, np.ndarray], np.ndarray]  # (outcomes, predictions) -> one loss per case
    binary: bool  # outcomes are 0/1 and predictions are probabilities
    bounded: bool = False  # every loss lies in [0, 1]
    constant: Callable[[np.ndarray], float] = np.mean  # the best constant prediction, given outcomes

    def losses(self, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        out = np.asarray(self.loss(np.asarray(y, float), np.asarray(p, float)), dtype=np.float64)
        if out.shape != np.shape(y):
            raise ValueError(f"metric {self.name!r} returned shape {out.shape}, not one loss per case")
        return out


def _log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


brier = Metric("Brier score", lambda y, p: (p - y) ** 2, binary=True, bounded=True)
log_loss = Metric("log loss", _log_loss, binary=True)
squared_error = Metric("mean squared error", lambda y, p: (p - y) ** 2, binary=False)
absolute_error = Metric("mean absolute error", lambda y, p: np.abs(p - y), binary=False, constant=np.median)


# -------------------------------------------------------------------- cases


@dataclass(frozen=True)
class Cases:
    """One partition's cases, row-aligned.

    `groups` names the unit within which cases depend on each other: a storm, a patient,
    a station, a site. It decides three things. No group may appear in two partitions, no
    prediction batch holds two cases of one group, and every interval resamples whole
    groups. Left out, every case is its own group, which claims the cases are independent.

    `strata` (optional) splits cases into classes with different base rates, such as a
    basin or a clinic. The reference forecast is a constant per stratum, and null labels
    move only within a stratum.

    `order` (optional) sorts cases within a group, usually by time. Only null labels use
    it. Left out, row order is used.
    """

    x: np.ndarray
    y: np.ndarray
    groups: np.ndarray | None = None
    strata: np.ndarray | None = None
    order: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.y)


@dataclass(frozen=True)
class Study:
    """The fixed choices of one study. Decide them before the first agent run."""

    # Lowercase letters, digits, and hyphens. Names the image tags and the ledger, so it
    # must be unique among the studies on one computer.
    name: str
    # What a prediction is, as a noun phrase the agent reads: "the probability that ...".
    target: str
    # Each column of `x`, in order, with the definition and units the agent reads.
    features: dict[str, str]
    # Returns the cases of "fit", "validation", or one of `locked`. Called for a locked
    # partition only inside a recorded final scoring.
    load: Callable[[str], Cases]
    metric: Metric
    # The frozen comparison model, a candidate file. The agent never sees it.
    baseline: Path

    locked: tuple[str, ...] = ("test",)
    # Earliest UTC time, "YYYY-MM-DDTHH:MM:SSZ", at which a locked partition may be scored.
    not_before: dict[str, str] = field(default_factory=dict)
    # The file every run starts from; None is a stub that predicts the mean fitting outcome.
    start: Path | None = None
    # Anything else the agent should know. Never put a score, a sample size, or an event
    # rate here or in `target` or `features`: every session reads them.
    notes: str = ""

    # A hash-pinned requirements file for the images, and the libraries it offers, as the
    # agent is told them. None is this package's own numpy, pandas, scipy, scikit-learn.
    requirements: Path | None = None
    libraries: tuple[str, ...] = ("numpy", "pandas", "scipy", "scikit-learn")

    model: str = "claude-opus-5-5"
    max_rounds: int = 150
    patience: int = 50  # stop after this many consecutive rounds without a released improvement
    # "recent": the last three attempts and the current best, with code. "full": every
    # attempt's score and rationale, with the current best's code only.
    history: str = "recent"

    session_timeout_seconds: int = 1200
    fit_timeout_seconds: int = 900  # fitting and the whole prediction phase each get this
    memory_mb: int = 4096
    workers: int = 6  # prediction batches running at once
    seed: int = 20260101  # batches, null labels, scripted search, and intervals

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", self.name):
            raise ValueError("study name must be lowercase letters, digits, and single hyphens")
        if not self.locked or set(self.locked) & set(OPEN_PARTITIONS):
            raise ValueError("a study needs at least one locked partition, named neither 'fit' nor 'validation'")
        for partition in self.locked:
            if not re.fullmatch(r"[A-Za-z0-9_-]+", partition):
                raise ValueError(f"partition name {partition!r} must be letters, digits, hyphens, and underscores")
        for partition, when in self.not_before.items():
            if partition not in self.locked:
                raise ValueError(f"not_before names {partition!r}, which is not a locked partition")
            datetime.strptime(when, "%Y-%m-%dT%H:%M:%SZ")
        if self.history not in ("recent", "full"):
            raise ValueError("history must be 'recent' or 'full'")
        if min(self.max_rounds, self.patience, self.workers) < 1:
            raise ValueError("max_rounds, patience, and workers must be at least 1")
        for name in self.features:
            # The static check rejects these characters in string literals, so a candidate
            # could not name such a column.
            if "/" in name or "\\" in name:
                raise ValueError(f"feature name {name!r} may not contain a slash")
        for label, path in (("baseline", self.baseline), ("start", self.start), ("requirements", self.requirements)):
            if path is not None and not Path(path).is_file():
                raise FileNotFoundError(f"{label} file {path} does not exist")

    @property
    def root(self) -> Path:
        """The directory holding the study's files, taken from the baseline's."""
        return Path(self.baseline).resolve().parent

    @property
    def state_dir(self) -> Path:
        return home() / "studies" / self.name


def load_study(path: Path) -> Study:
    """Import a study file and return its `study`."""
    import sys

    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location("autoresearch_study", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load a study from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))  # so a study can import its own data module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    study = getattr(module, "study", None)
    if not isinstance(study, Study):
        raise TypeError(f"{path} must define `study`, an autoresearch.Study")
    return study


def load_cases(study: Study, partition: str, unlocked: bool = False) -> Cases:
    """Load one partition and check it. `final.score_final` is the only caller that unlocks."""
    if partition not in (*OPEN_PARTITIONS, *study.locked):
        raise ValueError(f"unknown partition {partition!r}")
    if partition in study.locked and not unlocked:
        raise LockedPartitionError(
            f"partition {partition!r} is locked; `autoresearch final` scores it once, on the record")
    raw = study.load(partition)
    x, y = np.asarray(raw.x, dtype=np.float64), np.asarray(raw.y, dtype=np.float64)
    if y.ndim != 1 or len(y) < 2:
        raise ValueError(f"{partition}: y must be one outcome per case, with at least two cases")
    if x.shape != (len(y), len(study.features)):
        raise ValueError(f"{partition}: x has shape {x.shape}, expected {(len(y), len(study.features))}")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{partition}: y holds missing or infinite outcomes; drop those cases in `load`")
    if np.any(np.isinf(x)):
        raise ValueError(f"{partition}: x holds infinite values; use NaN for missing")
    if study.metric.binary and not np.all(np.isin(y, (0.0, 1.0))):
        raise ValueError(f"{partition}: {study.metric.name} needs outcomes of 0 and 1")
    if partition == "fit":
        empty = [name for name, column in zip(study.features, x.T) if np.all(np.isnan(column))]
        if empty:
            # An empty column breaks some model families and not others, so the search
            # would be steered by it.
            raise ValueError(f"fit: no observed value in {', '.join(empty)}; remove these features")

    def column(values, name: str, default: np.ndarray) -> np.ndarray:
        values = default if values is None else np.asarray(values)
        if values.dtype.kind == "f" and np.all(np.isfinite(values)) and np.all(values == np.round(values)):
            # So group 7 read as an integer in one partition and as 7.0 in another is one group.
            values = values.astype(np.int64)
        if values.shape != y.shape:
            raise ValueError(f"{partition}: {name} must have one entry per case")
        return values

    groups = column(raw.groups, "groups", np.array([f"{partition}-{i}" for i in range(len(y))])).astype(str)
    strata = column(raw.strata, "strata", np.full(len(y), "all")).astype(str)
    order = column(raw.order, "order", np.arange(len(y)))
    for name, values in (("groups", groups), ("strata", strata)):
        # Each of these would silently become one large group or stratum.
        missing = np.isin(np.char.lower(values), ("nan", "none", "nat", "<na>", ""))
        if missing.any():
            raise ValueError(f"{partition}: {int(missing.sum())} cases have a missing value in {name}")
    if np.any(order != order):
        raise ValueError(f"{partition}: order holds missing values")
    # Ranks sort the same way and, unlike dates and times, in every numpy function.
    order = np.unique(order, return_inverse=True)[1]
    return Cases(x=x, y=y, groups=groups, strata=strata, order=order)


def check_disjoint(**partitions: Cases) -> None:
    """Refuse partitions that share a group."""
    names = list(partitions)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            shared = np.intersect1d(partitions[first].groups, partitions[second].groups)
            if len(shared):
                raise ValueError(f"{len(shared)} group(s) appear in both {first} and {second}, such as {shared[0]!r}")


def fingerprint(cases: Cases) -> str:
    """SHA-256 of a partition's arrays, so a change in what `load` returns is noticed."""
    digest = hashlib.sha256()
    for values in (cases.x, cases.y):
        digest.update(np.ascontiguousarray(values).tobytes())
    for values in (cases.groups, cases.strata, cases.order):
        digest.update("\x00".join(map(str, values)).encode())
    return digest.hexdigest()


def reference_predictions(study: Study, fit: Cases, cases: Cases) -> np.ndarray:
    """The reference forecast: the best constant of each stratum in the fitting partition.

    A stratum the fitting partition does not hold gets the pooled constant.
    """
    pooled = float(study.metric.constant(fit.y))
    constants = {s: float(study.metric.constant(fit.y[fit.strata == s])) for s in np.unique(fit.strata)}
    return np.array([constants.get(s, pooled) for s in cases.strata], dtype=np.float64)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
