"""A run is one append-only record: resumable, reproducible, and silent about raw scores."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest

from autoresearch import agents, brier, loop, task
from autoresearch.agents import Proposal
from autoresearch.evaluate import Evaluator, Result
from autoresearch.loop import Attempt
from autoresearch.provenance import read_jsonl


class ContentEvaluator(Evaluator):
    """Scores a candidate by its text alone, without running it."""

    scored = 0

    def score(self, candidate, isolation="docker"):
        ContentEvaluator.scored += 1
        digest = hashlib.sha256(candidate.read_bytes()).digest()
        losses = 0.05 + np.frombuffer(digest * 4, dtype=np.uint8)[:60] / 5000.0
        return Result("ok", float(losses.mean()), 0.0, losses=losses)


class FlatEvaluator(Evaluator):
    def score(self, candidate, isolation="docker"):
        return Result("ok", 0.06, 0.0, losses=np.full(50, 0.06))


@pytest.fixture
def run(make_study, monkeypatch):
    monkeypatch.setattr(loop, "Evaluator", ContentEvaluator)
    ContentEvaluator.scored = 0

    def go(workdir, rounds, backend=None, study=None, **options):
        study = study or make_study()
        return loop.run(study, backend or agents.ScriptedBackend(study), workdir, rounds, isolation="process", **options)
    return go


def _comparable(workdir):
    drop = {"agent_seconds", "scoring_seconds"}
    return [{k: v for k, v in record.items() if k not in drop} for record in read_jsonl(workdir / "attempts.jsonl")]


def test_attempt_zero_is_the_starting_file_and_rounds_count_after_it(run, make_study, tmp_path):
    attempts = run(tmp_path / "r", 3)
    assert [a.index for a in attempts] == [0, 1, 2, 3]
    assert attempts[0].ladder_improved
    assert (tmp_path / "r" / "candidate_0000.py").read_text() == task.start_code(make_study())


def test_a_resumed_run_equals_an_uninterrupted_one(run, tmp_path):
    run(tmp_path / "whole", 6)
    run(tmp_path / "split", 2)
    before = ContentEvaluator.scored
    run(tmp_path / "split", 6, resume=True)
    assert ContentEvaluator.scored - before == 4, "the Ladder is restored from stored losses, not by rescoring"
    assert _comparable(tmp_path / "split") == _comparable(tmp_path / "whole")
    for index in range(7):
        name = f"prompt_{index:04d}.txt"
        if index:
            assert (tmp_path / "split" / name).read_text() == (tmp_path / "whole" / name).read_text()


def test_windows_line_endings_do_not_change_a_resumed_prompt(run, tmp_path):
    class Windows:
        name = "windows"

        def propose(self, prompt, index, start_code):
            return Proposal(f"a = {index}\r\nb = 1\r\n", "x")

    run(tmp_path / "whole", 2, Windows())
    run(tmp_path / "split", 1, Windows())
    run(tmp_path / "split", 2, Windows(), resume=True)
    prompts = [(tmp_path / name / "prompt_0002.txt").read_bytes() for name in ("whole", "split")]
    assert prompts[0] == prompts[1]


def test_a_second_run_in_one_workdir_is_refused(run, tmp_path):
    run(tmp_path / "r", 2)
    with pytest.raises(RuntimeError, match="--resume"):
        run(tmp_path / "r", 2)


@pytest.mark.parametrize("name", ["candidate_0001.py", "ladder_best_0000.npy"])
def test_a_kept_file_that_changed_refuses_the_resume(run, tmp_path, name):
    run(tmp_path / "r", 2)
    path = tmp_path / "r" / name
    if not path.exists():
        pytest.skip("not written by this run")
    with path.open("ab") as handle:
        handle.write(b"\n")
    # Only the current best's losses are read back, so make the changed file the best.
    log = tmp_path / "r" / "attempts.jsonl"
    records = read_jsonl(log)
    for record in records[1:]:
        record["ladder_improved"] = False
    log.write_text("".join(json.dumps(record) + "\n" for record in records))
    with pytest.raises(RuntimeError, match="logged hash"):
        run(tmp_path / "r", 4, resume=True)


@pytest.mark.parametrize("change", [{"seed": 5}, {"patience": 7}, {"history": "full"}, {"notes": "new text"},
                                    {"features": {"a": "changed", "b": "second"}}, {"fit_timeout_seconds": 1},
                                    {"memory_mb": 64}, {"session_timeout_seconds": 1},
                                    {"metric": replace(brier, loss=lambda y, p: np.abs(p - y))}])
def test_a_resume_that_would_change_the_run_is_refused(run, make_study, tmp_path, change):
    run(tmp_path / "r", 2)
    with pytest.raises(RuntimeError, match="first manifest"):
        run(tmp_path / "r", 4, study=make_study(**change), resume=True)


def test_a_resume_on_other_labels_or_other_data_is_refused(run, make_study, tmp_path):
    from conftest import toy_load

    run(tmp_path / "r", 2)
    with pytest.raises(RuntimeError, match="null_replicate"):
        run(tmp_path / "r", 4, null_replicate=0, resume=True)

    def changed(partition):
        cases = toy_load(partition)
        cases.x[0, 0] += 1
        return cases

    with pytest.raises(RuntimeError, match="data_sha256"):
        run(tmp_path / "r", 4, study=make_study(load=changed), resume=True)


def test_a_candidate_left_by_an_interrupted_run_is_logged_kept_and_never_scored(run, tmp_path):
    run(tmp_path / "r", 2)
    orphan = tmp_path / "r" / "candidate_0003.py"
    orphan.write_text("partial = True\n")
    attempts = run(tmp_path / "r", 4, resume=True)
    assert attempts[3].status == "interrupted" and orphan.read_text() == "partial = True\n"
    assert "partial" not in (tmp_path / "r" / "prompt_0004.txt").read_text()


def test_patience_stops_the_run(run, make_study, monkeypatch, tmp_path):
    monkeypatch.setattr(loop, "Evaluator", FlatEvaluator)
    attempts = run(tmp_path / "r", 20, study=make_study(patience=5))
    assert len(attempts) == 6
    assert "5 consecutive rounds" in json.loads((tmp_path / "r" / "stopped.json").read_text())["reason"]
    assert loop.selected(tmp_path / "r") is None, "the starting file is never a selected candidate"


def test_failing_sessions_stop_the_run_and_a_resume_tries_again(run, tmp_path):
    class Failing:
        name = "failing"

        def propose(self, prompt, index, start_code):
            raise RuntimeError("rate limited")

    assert len(run(tmp_path / "r", 10, Failing())) == 4
    assert "rate limited" in json.loads((tmp_path / "r" / "stopped.json").read_text())["reason"]
    assert len(run(tmp_path / "r", 10, Failing(), resume=True)) == 7


def test_an_audit_failed_proposal_is_kept_but_never_scored_or_shown(run, tmp_path):
    class Breaking:
        name = "breaking"

        def propose(self, prompt, index, start_code):
            return Proposal("SECRET_CODE = 1\n", "SECRET finding", "audit_failed" if index == 1 else "agent_error", "e")

    run(tmp_path / "r", 2, Breaking())
    assert ContentEvaluator.scored == 1
    assert (tmp_path / "r" / "candidate_0001.py").exists()
    assert "SECRET" not in (tmp_path / "r" / "prompt_0002.txt").read_text()


def test_a_starting_file_that_cannot_be_scored_stops_the_run_before_any_session(run, make_study, monkeypatch, tmp_path):
    class Broken(Evaluator):
        def score(self, candidate, isolation="docker"):
            return Result("error", None, 0.0, "boom")

    class NeverAsked:
        name = "never"

        def propose(self, *args):
            raise AssertionError("a session was started")

    monkeypatch.setattr(loop, "Evaluator", Broken)
    with pytest.raises(RuntimeError, match="starting file could not be scored"):
        run(tmp_path / "r", 2, NeverAsked())
    assert not (tmp_path / "r" / "attempts.jsonl").exists()


# ----------------------------------------------------------------- prompts

ATTEMPTS = [
    Attempt(0, "ok", "the starting file", score=0.0912345, released=0.0912, ladder_improved=True),
    Attempt(1, "ok", "better", score=0.0712345, released=0.0712, ladder_improved=True),
    Attempt(2, "ok", "a hair better", score=0.0711999, released=0.0712),
    Attempt(3, "error", "broke", error="Traceback\nValueError: outcome 17 is 1"),
    Attempt(4, "error", "broke again", error="Traceback\nOutcome17Is1: x"),
    Attempt(5, "ok", "worse", score=0.0812345, released=0.0712),
]
CODES = {i: f"# code {i}" for i in range(6)}


@pytest.mark.parametrize("mode", ["recent", "full"])
def test_history_never_shows_a_raw_score_or_an_error_message(mode):
    text = loop.render_history(ATTEMPTS, CODES, "Brier score", mode)
    for hidden in ("0.0711999", "0.0812345", "0.0712345", "outcome 17", "Outcome17"):
        assert hidden not in text
    assert "# code 1" in text, "the current best is always shown"


def test_recent_shows_the_window_and_full_shows_every_attempt():
    recent = loop.render_history(ATTEMPTS, CODES, "Brier score", "recent")
    full = loop.render_history(ATTEMPTS, CODES, "Brier score", "full")
    assert "attempt 2 " not in recent and "# code 5" in recent
    assert all(f"attempt {i} " in full for i in range(6)) and "# code 5" not in full
    assert "exception: ValueError" in full and "exception: ValueError" not in recent


def test_the_task_text_lists_every_rule_the_static_check_enforces(make_study):
    from autoresearch import evaluate

    text = task.task_text(make_study(notes="NOTE: one."))
    for names in (evaluate.FORBIDDEN_IMPORTS, evaluate.FORBIDDEN_NAMES, evaluate.FORBIDDEN_ATTRIBUTES,
                  evaluate.FORBIDDEN_KEYWORDS):
        assert all(f"`{name}`" in text for name in names)
    assert "NOTE: one." in text and "the probability of an event" in text


def test_a_session_directory_holds_nothing_about_the_data(make_study, tmp_path):
    from conftest import toy_load

    directory = tmp_path / "work"
    directory.mkdir()
    task.populate(make_study(), directory, "prompt", "code")
    assert sorted(path.name for path in directory.iterdir()) == [
        "TASK.md", "candidate.py", "features.csv", "smoke.npz", "smoke_test.py"]
    with np.load(directory / "smoke.npz") as smoke:
        for partition in ("fit", "validation"):
            assert not np.isin(toy_load(partition).x, smoke["fit_x"]).any()
        assert len(smoke["fit_y"]) != 120


@pytest.mark.parametrize("binary", [True, False])
def test_the_smoke_test_passes_the_starting_file_and_catches_a_bad_one(make_study, tmp_path, binary):
    import subprocess
    import sys

    from autoresearch import brier, squared_error

    directory = tmp_path / "work"
    directory.mkdir()
    study = make_study(metric=brier if binary else squared_error)
    task.populate(study, directory, "", task.start_code(study))
    command = [sys.executable, "smoke_test.py"]
    assert subprocess.run(command, cwd=directory, capture_output=True, text=True).stdout.startswith("ok:")
    (directory / "candidate.py").write_text(task.START.replace("len(x), model", "len(x), np.nan"))
    assert subprocess.run(command, cwd=directory, capture_output=True).returncode != 0
