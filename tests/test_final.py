"""Final scoring opens a locked partition on the record, once per candidate, after everything else passed."""

from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import CONSTANT, INFORMED, toy_load

from autoresearch import Cases, agents, cli, containers, final, loop, squared_error
from autoresearch.evaluate import Evaluator
from autoresearch.provenance import read_jsonl
from autoresearch.study import LockedPartitionError


@pytest.fixture
def scored(make_study, tmp_path, monkeypatch):
    """`score_final` on candidate sources, with loads of every partition recorded."""
    monkeypatch.setattr(final, "ISOLATION", "process")
    monkeypatch.setenv(final.UNLOCK_ENV_VAR, "test reason")
    loads = []

    def load(partition):
        loads.append(partition)
        return toy_load(partition)

    def go(partition="test", study=None, n_resamples=200, **options):
        sources = options.pop("sources", {"agent": INFORMED})
        paths = {}
        for name, source in sources.items():
            paths[name] = tmp_path / f"{name}.py"
            paths[name].write_text(source)
        return final.score_final(study or make_study(load=load), paths, partition, n_resamples=n_resamples, **options)

    go.loads = loads
    go.study = make_study(load=load)
    return go


def _events(study):
    return [entry["event"] for entry in read_jsonl(final.ledger_path(study))]


def test_a_scoring_reports_both_partitions_and_the_shrinkage(scored):
    summary = scored()
    agent = summary["results"]["agent"]
    cases = toy_load("test")
    validation = toy_load("validation")
    fit = toy_load("fit")
    informed = lambda c: np.where(c.x[:, 0] > 0, fit.y[fit.x[:, 0] > 0].mean(), fit.y[fit.x[:, 0] <= 0].mean())  # noqa: E731
    d = [np.mean((informed(c) - c.y) ** 2) - np.mean((fit.y.mean() - c.y) ** 2) for c in (validation, cases)]
    assert agent["validation"]["minus_baseline"]["difference"] == pytest.approx(d[0])
    assert agent["locked"]["minus_baseline"]["difference"] == pytest.approx(d[1])
    assert agent["shrinkage"]["estimand"] == pytest.approx(d[1] - d[0])
    assert set(agent["by_stratum"]) == {"n", "s"}
    assert _events(scored.study) == ["opened", "completed"]
    saved = final.output_path(scored.study, summary["session"])
    assert final.summarize(saved, 200)["results"] == summary["results"], "the case file alone reproduces the summary"
    assert json.loads(saved.with_suffix(".json").read_text())["results"] == summary["results"]


def test_a_second_scoring_of_the_same_code_is_refused(scored):
    scored()
    before = scored.loads.count("test")
    for source in (INFORMED, INFORMED.replace("import numpy as np", "import numpy as np  # a new comment")):
        with pytest.raises(final.FinalScoringError, match="already scored"):
            scored(sources={"renamed": source})
    assert scored.loads.count("test") == before, "a refusal reads nothing"
    scored(sources={"other": INFORMED.replace("> 0", "> 0.1")})


def test_a_changed_baseline_is_refused(scored, make_study, tmp_path):
    scored()
    changed = tmp_path / "study" / "other_baseline.py"
    changed.write_text(INFORMED)
    with pytest.raises(final.FinalScoringError, match="baseline is frozen"):
        scored(study=make_study(baseline=changed), sources={"other": CONSTANT})


def test_a_locked_partition_needs_a_reason_and_its_time(scored, make_study, monkeypatch):
    with pytest.raises(LockedPartitionError, match="may not be scored before"):
        scored(study=make_study(not_before={"test": "2999-01-01T00:00:00Z"}))
    monkeypatch.delenv(final.UNLOCK_ENV_VAR)
    with pytest.raises(LockedPartitionError, match=final.UNLOCK_ENV_VAR):
        scored()
    assert "test" not in scored.loads


def test_results_may_not_be_written_inside_the_study(scored, make_study, monkeypatch):
    monkeypatch.setenv("AUTORESEARCH_HOME", str(make_study().root / "state"))
    with pytest.raises(LockedPartitionError, match="inside the study"):
        scored()


@pytest.mark.parametrize("source, message", [
    (CONSTANT.replace("np.full(len(x), model)", "broken"), "could not be scored on validation"),
    ("import os\n" + CONSTANT, "static check"),
])
def test_a_candidate_that_fails_without_locked_data_opens_nothing(scored, source, message):
    with pytest.raises(final.FinalScoringError, match=message):
        scored(sources={"good": INFORMED, "bad": source})
    assert "test" not in scored.loads and _events(scored.study) == []


def test_a_refit_that_is_not_the_selected_model_opens_nothing_unless_accepted(scored, tmp_path):
    path = tmp_path / "candidate_0003.py"
    losses = np.zeros(120)
    np.save(tmp_path / "ladder_best_0003.npy", losses)
    path.write_text(INFORMED)
    with pytest.raises(final.FinalScoringError, match="refits to a different model"):
        final.score_final(scored.study, {"agent": path}, "test")
    assert "test" not in scored.loads
    summary = final.score_final(scored.study, {"agent": path}, "test", accept_refit=True, n_resamples=100)
    assert summary["candidates"]["agent"]["reproduces_ladder"] is False


def test_a_candidate_that_fails_only_on_locked_data_is_recorded_and_spent(scored):
    """A model can break on locked rows alone, for instance on an unseen range."""
    limit = float(max(toy_load("validation").x[:, 1].max(), toy_load("fit").x[:, 1].max()))
    assert toy_load("test").x[:, 1].max() > limit, "the fixture needs a test row outside the open range"
    source = INFORMED.replace("    return np.where", f"    assert x[:, 1].max() <= {limit!r}\n    return np.where")
    summary = scored(sources={"fragile": source, "agent": INFORMED})
    assert summary["failures"]["fragile"]["status"] == "error"
    assert summary["results"]["fragile"]["locked"] is None and "shrinkage" not in summary["results"]["fragile"]
    assert summary["results"]["agent"]["shrinkage"]
    with pytest.raises(final.FinalScoringError, match="already scored"):
        scored(sources={"fragile": source})


def test_a_session_that_died_is_spent_until_acknowledged(scored, make_study):
    def load(partition):
        if partition == "test":
            raise MemoryError("killed")
        return toy_load(partition)

    with pytest.raises(MemoryError):
        scored(study=make_study(load=load))
    session = read_jsonl(final.ledger_path(scored.study))[0]["session"]
    with pytest.raises(final.FinalScoringError, match="already scored"):
        scored()
    with pytest.raises(ValueError, match="reason"):
        final.acknowledge(scored.study, session, " ")
    final.acknowledge(scored.study, session, "the loader ran out of memory; nothing was seen")
    scored()
    assert _events(scored.study) == ["opened", "acknowledged", "opened", "completed"]


def test_a_session_with_output_cannot_be_released(scored):
    session = scored()["session"]
    with pytest.raises(final.FinalScoringError, match="completed"):
        final.acknowledge(scored.study, session, "try again")
    ledger = final.ledger_path(scored.study)  # a process killed between the case file and the ledger entry
    ledger.write_text(ledger.read_text().splitlines()[0] + "\n")
    with pytest.raises(final.FinalScoringError, match="its scoring counts"):
        final.acknowledge(scored.study, session, "try again")


def test_a_locked_partition_sharing_a_group_is_refused(scored, make_study):
    load = lambda p: toy_load("fit" if p == "test" else p)  # noqa: E731
    with pytest.raises(ValueError, match="both fit and test"):
        scored(study=make_study(load=load))


def test_a_rehearsal_reads_no_locked_partition_and_needs_no_reason(scored, monkeypatch):
    monkeypatch.delenv(final.UNLOCK_ENV_VAR)
    summary = scored("validation")
    assert "test" not in scored.loads and _events(scored.study) == []
    assert summary["results"]["agent"]["validation"]["minus_baseline"]["difference"] < 0


def test_null_labels_have_their_own_ledger_key_and_a_false_claim_flag(scored):
    scored()
    summary = scored(null_replicate=0, n_resamples=10_000)
    agent = summary["results"]["agent"]
    assert agent["false_claim"] == (agent["locked"]["minus_reference"]["upper"] < 0)
    assert agent["false_claim"] is False
    with pytest.raises(final.FinalScoringError, match="already scored"):
        scored(null_replicate=0)


def test_the_cli_takes_a_runs_selected_candidate_only_on_matching_labels(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifests.jsonl").write_text(json.dumps({"null_replicate": 3, "isolation": "docker"}) + "\n")
    with pytest.raises(ValueError, match="null replicate 3"):
        cli._selected_from(run, None)
    (run / "manifests.jsonl").write_text(json.dumps({"null_replicate": None, "isolation": "process"}) + "\n")
    with pytest.raises(ValueError, match="runner container"):
        cli._selected_from(run, None)


def test_the_cli_refuses_a_run_whose_selected_losses_are_missing(make_study, tmp_path):
    study, run = make_study(), tmp_path / "run"

    class Informed:
        name = "informed"

        def propose(self, prompt, index, start_code):
            return agents.Proposal(INFORMED, "x")

    loop.run(study, Informed(), run, 1, isolation="process")
    manifest = run / "manifests.jsonl"
    manifest.write_text(manifest.read_text().replace('"isolation": "process"', '"isolation": "docker"'))
    assert cli._selected_from(run, None).name == "candidate_0001.py"
    loop.losses_path(run, 1).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        cli._selected_from(run, None)


@pytest.mark.parametrize("name", ["baseline", "reference", "a.b"])
def test_a_candidate_may_not_take_a_reserved_name(scored, name):
    with pytest.raises(ValueError, match="candidate name"):
        scored(sources={name: INFORMED})


@pytest.mark.parametrize("unit", [1.0, 1e-5])
def test_the_refit_check_holds_in_any_units(make_study, tmp_path, unit):
    def load(partition):
        cases = toy_load(partition)
        return Cases(x=cases.x, y=cases.y * unit, groups=cases.groups)

    path = tmp_path / "candidate_0003.py"
    path.write_text(INFORMED)
    losses = Evaluator(make_study(load=load, metric=squared_error)).score(path, "process").losses
    np.save(tmp_path / "ladder_best_0003.npy", losses)
    assert final.reproduces_ladder(path, losses) is True
    assert final.reproduces_ladder(path, losses * 1.01) is False


def test_a_locked_prediction_that_overflows_is_that_candidates_failure_alone(scored, make_study):
    limit = float(max(toy_load("validation").x[:, 1].max(), toy_load("fit").x[:, 1].max()))
    source = INFORMED.replace("return np.where(", f"return np.where(x[:, 1] > {limit!r}, 1e200, 1) * np.where(")
    summary = scored(study=make_study(metric=squared_error), sources={"blown": source, "agent": INFORMED})
    assert summary["failures"]["blown"]["status"] == "invalid_values"
    assert summary["results"]["agent"]["shrinkage"]


def test_a_session_that_died_writing_its_output_can_be_released(scored, monkeypatch):
    real = np.savez

    def full_disk(target, **arrays):
        if hasattr(target, "write"):
            target.write(b"PK")
            raise OSError(28, "No space left on device")
        real(target, **arrays)

    monkeypatch.setattr(np, "savez", full_disk)
    with pytest.raises(OSError, match="No space"):
        scored()
    final.acknowledge(scored.study, read_jsonl(final.ledger_path(scored.study))[0]["session"], "the disk was full")


def test_docker_stopping_after_the_partition_opens_is_not_a_candidates_failure(scored, make_study, monkeypatch, tmp_path):
    """The docker command exits 1 when its daemon is gone, as a failing candidate does."""
    real, stopped = containers.run_step, []
    monkeypatch.setattr(containers, "run_step",
                        lambda *args: real(*args[:-1], "docker" if stopped else "process"))

    def load(partition):
        if partition == "test":
            stopped.append(True)
            monkeypatch.setenv("DOCKER_HOST", f"unix://{tmp_path}/no-daemon")
        return toy_load(partition)

    with pytest.raises(containers.ContainerError):
        scored(study=make_study(load=load))
    assert _events(scored.study) == ["opened"]
    final.acknowledge(scored.study, read_jsonl(final.ledger_path(scored.study))[0]["session"], "Docker stopped")
