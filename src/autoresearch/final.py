"""Final scoring: the one place a locked partition is read.

`score_final` fits each selected candidate and the frozen baseline once, and the same
fitted models predict validation and the locked partition, so both halves of the estimand
describe one model. Everything that can fail without locked data runs first: the static
checks, the fits, the validation predictions, and the comparison of each refit with the
losses the Ladder stored for that file. Only then is the session written to the ledger
and the locked partition loaded.

The ledger is an append-only file outside the study's directory. A session entry spends
each of its candidates on that partition and label set, whatever happens next: a second
scoring of the same code is refused. The baseline is not spent, but it must be the same
code in every session. A session that ended with no output can be released, with a reason,
by `acknowledge`.

The ledger records access; it does not prevent it. Whoever holds the computer can read the
locked data with other code, or delete the ledger. Each output names the ledger it was
written under.
"""

from __future__ import annotations

import ast
import fcntl
import json
import os
import re
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np

from autoresearch import analysis, containers, loop
from autoresearch.evaluate import Evaluator, Failure, static_check
from autoresearch.provenance import append_jsonl, code_version, read_jsonl, sha256_file, sha256_text
from autoresearch.study import (
    Cases, LockedPartitionError, Study, check_disjoint, fingerprint, load_cases, reference_predictions, utc_now,
)

# Must hold a non-empty reason before a locked partition is loaded. It makes opening the
# partition a deliberate act and records why; it is not an access control.
UNLOCK_ENV_VAR = "AUTORESEARCH_UNLOCK"

# The only boundary final scoring uses. The tests substitute "process" to run this code
# without containers; nothing else changes it.
ISOLATION = "docker"

# Largest per-case difference between a refit's losses and the Ladder's stored losses that
# still counts as the same model, relative to the largest stored loss.
REPRODUCTION_TOLERANCE = 1e-9


class FinalScoringError(RuntimeError):
    """A final scoring that was refused."""


# ------------------------------------------------------------------- ledger


def ledger_path(study: Study) -> Path:
    return study.state_dir / "ledger.jsonl"


@contextmanager
def ledger_lock(study: Study):
    """One final scoring at a time, so a check and the entry that follows it cannot interleave."""
    study.state_dir.mkdir(parents=True, exist_ok=True)
    with (study.state_dir / "ledger.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def code_hashes(path: Path) -> dict[str, str]:
    """The file's own hash, and its syntax tree's, which ignores whitespace and comments."""
    source = Path(path).read_text()
    return {"source": sha256_text(source), "syntax": sha256_text(ast.dump(ast.parse(source)))}


def _same_code(a: dict, b: dict) -> bool:
    # Either match suffices: the syntax tree's text can change with the Python version.
    return a["source"] == b["source"] or a["syntax"] == b["syntax"]


def check_ledger(study: Study, hashes: dict[str, dict], partition: str, label_set: str) -> None:
    """Refuse a candidate already scored on this partition and label set, or a changed baseline."""
    ledger = read_jsonl(ledger_path(study))
    released = {entry["session"] for entry in ledger if entry["event"] == "acknowledged"}
    for entry in ledger:
        if entry["event"] != "opened" or entry["partition"] != partition or entry["session"] in released:
            continue
        if not _same_code(entry["candidates"]["baseline"], hashes["baseline"]):
            raise FinalScoringError(f"the baseline differs from the one scored on {partition} in {entry['session']}; "
                                    "the baseline is frozen")
        if entry["label_set"] != label_set:
            continue
        for name, code in hashes.items():
            if name != "baseline" and any(_same_code(code, spent) for other, spent in entry["candidates"].items()
                                          if other != "baseline"):
                raise FinalScoringError(f"{name} was already scored on {partition} with {label_set} labels in "
                                        f"{entry['session']}; a locked partition is scored once per candidate")


def acknowledge(study: Study, session: str, reason: str) -> dict:
    """Release the candidates of a session that ended before it wrote any output.

    The investigator attests that nothing from the session was seen. The entry is a record,
    not an erasure: the session's own entry stays.
    """
    if not reason.strip():
        raise ValueError("acknowledging a session requires a reason")
    with ledger_lock(study):
        ledger = [entry for entry in read_jsonl(ledger_path(study)) if entry["session"] == session]
        if not ledger:
            raise FinalScoringError(f"the ledger {ledger_path(study)} has no session {session!r}")
        if any(entry["event"] in ("completed", "acknowledged") for entry in ledger):
            raise FinalScoringError(f"session {session} completed or was already acknowledged")
        if output_path(study, session).exists():
            raise FinalScoringError(f"session {session} wrote {output_path(study, session)}; its scoring counts")
        event = {"event": "acknowledged", "session": session, "reason": reason.strip(), "utc": utc_now()}
        append_jsonl(ledger_path(study), event)
    return event


def output_path(study: Study, session: str) -> Path:
    return study.state_dir / "final" / f"{session}.npz"


# ------------------------------------------------------------------ scoring


def check_open(study: Study, partition: str) -> str:
    """Refuse a locked scoring that may not happen now; return the recorded reason."""
    reason = os.environ.get(UNLOCK_ENV_VAR, "").strip()
    if not reason:
        raise LockedPartitionError(f"{partition!r} is locked: set {UNLOCK_ENV_VAR} to the reason for opening it. "
                                   "Each candidate is scored on it once")
    if utc_now() < study.not_before.get(partition, ""):
        raise LockedPartitionError(f"{partition!r} may not be scored before {study.not_before[partition]}")
    if study.state_dir.resolve().is_relative_to(study.root):
        raise LockedPartitionError(f"locked results may not be written inside the study's directory ({study.root})")
    return reason


def reproduces_ladder(path: Path, losses: np.ndarray) -> bool | None:
    """Whether a refit gives the validation losses the Ladder stored for this file; None if none are stored."""
    match = re.fullmatch(r"candidate_(\d{4})\.py", Path(path).name)
    stored = loop.losses_path(Path(path).parent, int(match.group(1))) if match else None
    if stored is None or not stored.exists():
        return None
    before = np.load(stored, allow_pickle=False)
    scale = float(np.max(np.abs(before)))
    return before.shape == losses.shape and bool(np.max(np.abs(before - losses)) <= REPRODUCTION_TOLERANCE * scale)


def score_final(
    study: Study, candidates: dict[str, Path], partition: str, null_replicate: int | None = None,
    accept_refit: bool = False, n_resamples: int = analysis.RESAMPLES,
) -> dict:
    """Score selected candidates beside the frozen baseline on validation and `partition`.

    `partition` is a locked partition, or "validation" to rehearse without one. Writes
    `<session>.npz`, the case-level predictions and losses, and `<session>.json`, their
    summary, and returns the summary.
    """
    locked = partition in study.locked
    if not locked and partition != "validation":
        raise ValueError(f"unknown partition {partition!r}")
    for name in candidates:
        if not re.fullmatch(r"[A-Za-z0-9-]+", name) or name in ("baseline", "reference"):
            raise ValueError(f"candidate name {name!r} must be letters, digits, and hyphens, and neither 'baseline' "
                             "nor 'reference'")
    paths = {"baseline": Path(study.baseline), **{name: Path(path) for name, path in candidates.items()}}
    for name, path in paths.items():
        rejection = static_check(path.read_text())
        if rejection:
            raise FinalScoringError(f"{name} fails the static check: {rejection}")
    hashes = {name: code_hashes(path) for name, path in paths.items()}
    label_set = "real" if null_replicate is None else f"null-{null_replicate}"
    session = f"{partition}-{label_set}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
    reason = check_open(study, partition) if locked else None

    with ledger_lock(study), tempfile.TemporaryDirectory(prefix="autoresearch-final-") as temporary:
        if locked:
            check_ledger(study, hashes, partition, label_set)
        if ISOLATION == "docker":
            containers.require_current(study, "runner")
        evaluator = Evaluator(study, null_replicate)

        # No locked data exists in this process until every candidate has passed this block.
        fitted, predictions, reproduced = {}, {"validation": {}, "locked": {}}, {}
        for name, path in paths.items():
            fitted[name] = evaluator.fit(path, Path(temporary) / name, ISOLATION)
            result = fitted[name]
            if not isinstance(result, Failure):
                result = evaluator.predict(result, evaluator.validation)
            if isinstance(result, Failure):
                raise FinalScoringError(f"{name} could not be scored on validation ({result.status}); nothing was "
                                        f"opened or spent. {result.detail} {result.stderr[-600:]}")
            predictions["validation"][name] = result
            reproduced[name] = reproduces_ladder(path, study.metric.losses(evaluator.validation.y, result))
            if reproduced[name] is False and not accept_refit:
                raise FinalScoringError(
                    f"{name} refits to a different model than the one the search scored, so the locked partition would "
                    "test a model the search did not select; nothing was opened or spent. Pass --accept-refit to "
                    "score the refit anyway, which the output records")

        parts = {"validation": evaluator.validation}
        failures = {}
        if locked:
            append_jsonl(ledger_path(study), {
                "event": "opened", "session": session, "partition": partition, "label_set": label_set,
                "candidates": hashes, "reason": reason, "utc": utc_now(), "study_code": code_version(study.root)})
            cases = load_cases(study, partition, unlocked=True)
            check_disjoint(fit=evaluator.fit_cases, validation=evaluator.validation, **{partition: cases})
            parts["locked"] = evaluator.label(cases, partition)
            for name in paths:
                result = evaluator.predict(fitted[name], parts["locked"])
                if isinstance(result, Failure):
                    failures[name] = {"status": result.status, "detail": result.detail, "stderr": result.stderr[-600:]}
                else:
                    predictions["locked"][name] = result

        description = {
            "study": study.name, "session": session, "partition": partition, "label_set": label_set,
            "metric": study.metric.name, "seed": study.seed, "isolation": ISOLATION, "unlock_reason": reason,
            "candidates": {name: {"path": str(path), **hashes[name], "reproduces_ladder": reproduced[name]}
                           for name, path in paths.items()},
            "failures": failures,
            "data_sha256": {"fit": fingerprint(evaluator.fit_cases), **{k: fingerprint(v) for k, v in parts.items()}},
            "images": containers.image_ids(study) if ISOLATION == "docker" else None,
            "ledger": str(ledger_path(study)), "harness_version": version("autoresearch-harness"),
            "study_code": code_version(study.root), "scored_utc": utc_now(),
        }
        output = output_path(study, session)
        _write_cases(output, study, evaluator.fit_cases, parts, predictions, description)
        if locked:
            append_jsonl(ledger_path(study), {"event": "completed", "session": session, "failures": sorted(failures),
                                              "output_sha256": sha256_file(output), "utc": utc_now()})

    # After the predictions are on disk, so a failure here loses nothing: `summarize` can be rerun.
    summary = summarize(output, n_resamples)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


def _write_cases(output: Path, study: Study, fit: Cases, parts: dict[str, Cases], predictions: dict,
                 description: dict) -> None:
    arrays = {"description": np.array(json.dumps(description))}
    for part, cases in parts.items():
        reference = reference_predictions(study, fit, cases)
        arrays |= {f"{part}.y": cases.y, f"{part}.groups": cases.groups, f"{part}.strata": cases.strata,
                   f"{part}.prediction.reference": reference,
                   f"{part}.loss.reference": study.metric.losses(cases.y, reference)}
        for name, values in predictions[part].items():
            arrays |= {f"{part}.prediction.{name}": values, f"{part}.loss.{name}": study.metric.losses(cases.y, values)}
    output.parent.mkdir(parents=True, exist_ok=True)
    # Renamed into place, so the case file exists only when it is whole and `acknowledge`
    # can tell a session that wrote its output from one that died writing it.
    partial = output.with_suffix(".partial")
    with partial.open("xb") as handle:
        np.savez(handle, **arrays)
    partial.rename(output)


# ------------------------------------------------------------------ summary


def summarize(path: Path, n_resamples: int = analysis.RESAMPLES) -> dict:
    """Every result of one final scoring, computed from its saved case file alone."""
    with np.load(path, allow_pickle=False) as saved:
        data = {key: saved[key] for key in saved.files}
    description = json.loads(str(data["description"]))
    seed = description["seed"]
    parts = [part for part in ("validation", "locked") if f"{part}.y" in data]

    def loss(part: str, name: str, rows) -> np.ndarray | None:
        values = data.get(f"{part}.loss.{name}")
        return None if values is None else values[rows]

    def compare(name: str, rows: dict) -> dict:
        """One model on the given rows of each partition: scores, paired differences, and the estimand."""
        out = {}
        for part in parts:
            own, groups = loss(part, name, rows[part]), data[f"{part}.groups"][rows[part]]
            if own is None or not len(own):
                out[part] = None
                continue
            out[part] = {"score": float(own.mean())}
            for other in ("reference", "baseline"):
                against = loss(part, other, rows[part])
                if other != name and against is not None:
                    out[part][f"minus_{other}"] = analysis.paired_difference(own, against, groups, seed, n_resamples)
        if name != "baseline" and len(parts) == 2 and all(out[p] and "minus_baseline" in out[p] for p in parts):
            pair = [{"selected": loss(p, name, rows[p]), "baseline": loss(p, "baseline", rows[p]),
                     "groups": data[f"{p}.groups"][rows[p]]} for p in parts]
            out["shrinkage"] = analysis.difference_in_differences(*pair, seed, n_resamples)
            out["shrinkage"]["leave_one_group_out"] = analysis.leave_one_group_out(*pair)
        return out

    everything = {part: slice(None) for part in parts}
    strata = sorted(set().union(*(data[f"{part}.strata"].tolist() for part in parts)))
    results = {}
    for name in description["candidates"]:
        results[name] = compare(name, everything)
        if len(strata) > 1:
            results[name]["by_stratum"] = {
                s: compare(name, {part: data[f"{part}.strata"] == s for part in parts}) for s in strata}
        last = results[name][parts[-1]]
        if description["label_set"] != "real" and name != "baseline" and last:
            # Null outcomes hold nothing to find, so an interval wholly below zero is a false claim.
            upper = last["minus_reference"]["upper"]
            results[name]["false_claim"] = upper is not None and upper < 0
    counts = {part: {"cases": len(data[f"{part}.y"]), "groups": len(np.unique(data[f"{part}.groups"]))} for part in parts}
    return {**description, "case_file": str(path), "counts": counts,
            "bootstrap": {"resamples": n_resamples, "level": analysis.LEVEL}, "results": results}
