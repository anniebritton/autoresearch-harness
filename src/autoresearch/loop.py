"""The search loop.

Each attempt starts from the current best file and a prompt rendered from the append-only
log, so what a session sees is a pure function of the log and the kept candidate files. No
conversation carries over. An attempt is scored outside the session, the Ladder decides
what score is released, and the record is appended before the next attempt starts.

Attempt 0 is the starting file itself. It proves the scoring path before any session is
spent, and it gives the Ladder a first best (`evaluate.Ladder`).

A run directory holds one run: `manifests.jsonl`, `attempts.jsonl`, every candidate as
`candidate_<index>.py`, the case losses of each Ladder improvement as
`ladder_best_<index>.npy`, the prompts, and the session transcripts. None of it is ever
mounted in a container.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field, fields
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoresearch import containers, task
from autoresearch.agents import Backend
from autoresearch.evaluate import Evaluator, Ladder, ladder_unit, static_check
from autoresearch.provenance import append_jsonl, code_version, read_jsonl, sha256_file, sha256_text
from autoresearch.study import Study, fingerprint, utc_now

# A provider limit fails every later session in seconds; stopping keeps the log from
# filling with attempts that measured nothing.
MAX_CONSECUTIVE_AGENT_ERRORS = 3


@dataclass
class Attempt:
    index: int
    status: str
    rationale: str = ""
    score: float | None = None  # for the investigator; a session sees only `released`
    released: float | None = None
    ladder_improved: bool = False
    ladder_threshold: float | None = None
    ladder_losses_sha256: str = ""
    code_sha256: str = ""
    error: str = ""
    agent_seconds: float = 0.0
    scoring_seconds: float = 0.0
    null_replicate: int | None = None
    meta: dict = field(default_factory=dict)


def candidate_path(workdir: Path, index: int) -> Path:
    return Path(workdir) / f"candidate_{index:04d}.py"


def losses_path(workdir: Path, index: int) -> Path:
    return Path(workdir) / f"ladder_best_{index:04d}.npy"


def ladder_best(attempts: list[Attempt]) -> Attempt | None:
    """The attempt that last raised the Ladder: the current best, as a session sees it."""
    return next((a for a in reversed(attempts) if a.ladder_improved), None)


# ----------------------------------------------------------------- history

# Exception types a failed attempt may show under the "full" history. A candidate controls
# its own error text and could write data values into it, so only a name from this fixed
# list is ever shown.
SHOWN_EXCEPTIONS = frozenset({
    "ValueError", "TypeError", "KeyError", "IndexError", "AttributeError", "NameError", "ImportError",
    "ModuleNotFoundError", "ZeroDivisionError", "MemoryError", "RuntimeError", "NotImplementedError",
})


def exception_type(error: str) -> str | None:
    """The exception type on a traceback's last line, if it is a listed name."""
    lines = [line for line in error.splitlines() if line.strip()]
    match = re.fullmatch(r"([A-Za-z]+)(?::.*)?", lines[-1]) if lines else None
    return match.group(1) if match and match.group(1) in SHOWN_EXCEPTIONS else None


def render_history(attempts: list[Attempt], codes: dict[int, str], metric: str, mode: str = "recent",
                   window: int = 3) -> str:
    """Render prior attempts into prompt text, by a fixed rule.

    "recent" shows the last `window` attempts and the current best, each with its code.
    "full" shows every attempt, with the current best's code only. Either way an attempt
    shows the Ladder's released score and never its raw score, and an audit-failed attempt
    shows nothing but that, so nothing it found reaches a later session.
    """
    best = ladder_best(attempts)
    shown = attempts
    if mode == "recent":
        shown = attempts[-window:]
        if best is not None and best not in shown:
            shown = [best, *shown]
    lines = []
    for attempt in shown:
        if attempt.status == "audit_failed":
            lines += [f"--- attempt {attempt.index} ---", "status: audit_failed", ""]
            continue
        if attempt.status != "ok":
            score = "failed"
        elif attempt.index == 0:
            score = f"{attempt.released:.6g}, the starting file"
        elif attempt.ladder_improved:
            score = f"{attempt.released:.6g}, a significant improvement and the new best"
        else:
            score = f"{attempt.released:.6g}, the unchanged best; this attempt did not improve on it significantly"
        lines.append(f"--- attempt {attempt.index} (validation {metric}: {score}) ---")
        lines.append(f"rationale: {attempt.rationale}")
        if attempt.status != "ok":
            lines.append(f"status: {attempt.status}")
            if mode == "full" and attempt.status == "error" and exception_type(attempt.error):
                lines.append(f"exception: {exception_type(attempt.error)}")
        code = codes.get(attempt.index)
        if code and (mode == "recent" or attempt is best):
            lines.append("code:\n```python\n" + code.strip() + "\n```")
        lines.append("")
    return "\n".join(lines)


def build_prompt(study: Study, attempts: list[Attempt], codes: dict[int, str]) -> str:
    history = render_history(attempts, codes, study.metric.name, study.history)
    return f"{task.task_text(study)}\n\nPrior attempts:\n\n{history}\n\nPropose the next revision."


# ------------------------------------------------------------------ resume


def read_attempts(workdir: Path) -> list[Attempt]:
    known = {item.name for item in fields(Attempt)}
    attempts = [Attempt(**{k: v for k, v in record.items() if k in known})
                for record in read_jsonl(Path(workdir) / "attempts.jsonl")]
    if [a.index for a in attempts] != list(range(len(attempts))):
        raise RuntimeError(f"{workdir}/attempts.jsonl does not hold one run with consecutive indices")
    return attempts


def kept_codes(workdir: Path, attempts: list[Attempt]) -> dict[int, str]:
    """Every kept candidate's source, checked against the hash in its record."""
    codes = {}
    for attempt in attempts:
        path = candidate_path(workdir, attempt.index)
        if not attempt.code_sha256 and not path.exists():
            continue  # the session raised before returning a file
        if not path.exists() or sha256_file(path) != attempt.code_sha256:
            raise RuntimeError(f"{path.name} is missing or no longer matches its logged hash")
        codes[attempt.index] = path.read_text()
    return codes


def stored_losses(workdir: Path, attempt: Attempt) -> np.ndarray:
    """A Ladder best's per-case losses, checked against its record."""
    path = losses_path(workdir, attempt.index)
    if not path.exists() or sha256_file(path) != attempt.ladder_losses_sha256:
        raise RuntimeError(f"{path.name} is missing or no longer matches its logged hash")
    return np.load(path, allow_pickle=False)


# A resumed run must be the same run. The round budget may be extended.
RESUME_KEYS = ("study", "backend", "model", "history", "patience", "null_replicate", "isolation", "metric",
               "metric_sha256", "limits", "task_sha256", "start_sha256", "data_sha256", "seed", "harness_version")


def metric_fingerprint(study: Study, y: np.ndarray) -> str:
    """Hash of the metric's losses on fixed predictions, so an edited loss under the same name is noticed."""
    p = np.random.default_rng(0).random(len(y))
    if not study.metric.binary:
        p = y.mean() + (p - 0.5) * 4 * (y.std() or 1.0)
    return hashlib.sha256(study.metric.losses(y, p).tobytes()).hexdigest()


def check_resume(first: dict, current: dict) -> None:
    changed = [key for key in RESUME_KEYS if first.get(key) != current.get(key)]
    if (first.get("containers") or {}).get("images") != (current.get("containers") or {}).get("images"):
        changed.append("container images")
    if changed:
        raise RuntimeError(f"resuming would change {', '.join(changed)} from the run's first manifest; use a new workdir")


# --------------------------------------------------------------------- run


def run(
    study: Study, backend: Backend, workdir: Path, rounds: int | None = None, null_replicate: int | None = None,
    resume: bool = False, isolation: str = "docker",
) -> list[Attempt]:
    """Run the search for up to `rounds` attempts after the starting file, appending each to the log.

    A workdir that already holds a run is refused unless `resume` is set. Resuming checks
    every kept file against its logged hash, restores the Ladder from the best's stored
    case losses, and continues from the next index. Candidate files are never overwritten.

    A candidate's failure is logged and the search continues. A host failure, such as a
    full disk or a stopped Docker daemon, raises and ends the run, which can be resumed.
    """
    workdir, rounds = Path(workdir), study.max_rounds if rounds is None else rounds
    if (workdir / "attempts.jsonl").exists() and not resume:
        raise RuntimeError(f"{workdir} already holds a run; pass --resume to continue it, or use a new workdir")
    if isolation == "docker":
        containers.require_current(study, "runner")
    evaluator = Evaluator(study, null_replicate)
    start = task.start_code(study)
    if static_check(start):
        raise ValueError(f"the starting file fails the static check: {static_check(start)}")

    manifest = {
        "study": study.name, "backend": backend.name, "model": study.model if backend.name == "headless" else None,
        "metric": study.metric.name, "metric_sha256": metric_fingerprint(study, evaluator.fit_cases.y),
        "limits": {"session_seconds": study.session_timeout_seconds, "fit_seconds": study.fit_timeout_seconds,
                   "memory_mb": study.memory_mb},
        "history": study.history, "rounds": rounds, "patience": study.patience,
        "null_replicate": null_replicate, "isolation": isolation, "seed": study.seed, "resume": resume,
        "task_sha256": sha256_text(task.task_text(study) + task.features_csv(study)), "start_sha256": sha256_text(start),
        "data_sha256": {"fit": fingerprint(evaluator.fit_cases), "validation": fingerprint(evaluator.validation)},
        "containers": containers.describe(study) if isolation == "docker" else None,
        "harness_version": version("autoresearch-harness"), "study_code": code_version(study.root),
        "started_utc": utc_now(),
    }
    manifests = read_jsonl(workdir / "manifests.jsonl")
    if manifests:
        check_resume(manifests[0], manifest)
    attempts = read_attempts(workdir)
    kept = kept_codes(workdir, attempts)
    # Only a file that was submitted for scoring is ever shown.
    codes = {i: code for i, code in kept.items()
             if attempts[i].status not in ("agent_error", "audit_failed", "interrupted")}
    ladder = Ladder(ladder_unit(study, evaluator.fit_cases))
    best = ladder_best(attempts)
    if best is not None:
        ladder.restore(stored_losses(workdir, best), best.released)
    append_jsonl(workdir / "manifests.jsonl", manifest)

    def record(attempt: Attempt) -> None:
        attempt.null_replicate = null_replicate
        attempts.append(attempt)
        append_jsonl(workdir / "attempts.jsonl", asdict(attempt))

    def keep(index: int, code: str) -> str:
        with candidate_path(workdir, index).open("x") as handle:
            handle.write(code)
        return sha256_file(candidate_path(workdir, index))

    def score(attempt: Attempt, code: str) -> Attempt:
        """Score a kept candidate and fill in its record."""
        codes[attempt.index] = code
        result = evaluator.score(candidate_path(workdir, attempt.index), isolation)
        attempt.status, attempt.score = result.status, result.score
        attempt.scoring_seconds = round(result.wall_seconds, 2)
        attempt.error = result.stderr[-400:] or (json.dumps(result.detail) if result.detail else "")
        if result.status == "ok":
            step = ladder.submit(result.losses)
            attempt.released, attempt.ladder_improved = step.released, step.improved
            attempt.ladder_threshold = step.threshold if math.isfinite(step.threshold) else None
            if step.improved:
                path = losses_path(workdir, attempt.index)
                np.save(path, result.losses, allow_pickle=False)
                attempt.ladder_losses_sha256 = sha256_file(path)
        return attempt

    if not attempts:
        path = candidate_path(workdir, 0)
        # An interrupted first scoring leaves the starting file, which is the same file.
        sha = sha256_file(path) if path.exists() and path.read_text() == start else keep(0, start)
        first = score(Attempt(0, "", "the starting file", code_sha256=sha), start)
        if first.status != "ok":
            path.unlink()
            raise RuntimeError(f"the starting file could not be scored ({first.status}): {first.error}")
        record(first)

    orphan = candidate_path(workdir, len(attempts))
    if orphan.exists():
        # Left by a run that ended while scoring it. Logged, kept, and never scored.
        record(Attempt(len(attempts), "interrupted", code_sha256=sha256_file(orphan)))

    def stop_reason() -> str | None:
        recent = attempts[1:][-study.patience:]
        if len(recent) == study.patience and not any(a.ladder_improved for a in recent):
            return f"{study.patience} consecutive rounds without a Ladder improvement"
        recent = attempts[-MAX_CONSECUTIVE_AGENT_ERRORS:]
        # A resume starts the count again, or a run stopped by a provider limit could not continue.
        if len(attempts) - first_index >= MAX_CONSECUTIVE_AGENT_ERRORS and all(a.status == "agent_error" for a in recent):
            return f"{MAX_CONSECUTIVE_AGENT_ERRORS} consecutive sessions failed; the last: {recent[-1].error}"
        return None

    first_index = len(attempts)
    reason = None
    while len(attempts) <= rounds:
        reason = stop_reason()
        if reason:
            break
        index = len(attempts)
        prompt = build_prompt(study, attempts, codes)
        (workdir / f"prompt_{index:04d}.txt").write_text(prompt)
        started = time.time()
        try:
            proposal = backend.propose(prompt, index, codes[ladder_best(attempts).index])
        except Exception as exc:  # noqa: BLE001  a provider or parsing failure is a logged outcome
            record(Attempt(index, "agent_error", error=f"{type(exc).__name__}: {exc}"[:400],
                           agent_seconds=round(time.time() - started, 2)))
            continue
        # One newline form, so the code a resumed run reads back is the code this run shows.
        proposal.code = proposal.code.replace("\r\n", "\n").replace("\r", "\n")
        attempt = Attempt(index, proposal.status, proposal.rationale, error=proposal.error[:400], meta=proposal.meta,
                          agent_seconds=round(time.time() - started, 2), code_sha256=keep(index, proposal.code))
        record(score(attempt, proposal.code) if proposal.status == "ok" else attempt)
    (workdir / "stopped.json").write_text(json.dumps(
        {"attempts": len(attempts) - 1, "reason": reason or f"reached {rounds} rounds", "utc": utc_now()}, indent=2) + "\n")
    return attempts


def selected(workdir: Path) -> Attempt | None:
    """A run's selected candidate: its last Ladder improvement, or None if nothing beat the starting file."""
    attempts = read_attempts(workdir)
    kept_codes(workdir, attempts)
    best = ladder_best(attempts)
    return best if best is not None and best.index > 0 else None
