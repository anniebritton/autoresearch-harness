"""The evaluator's boundary: what a candidate can reach, and what a score can reveal."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import CONSTANT, INFORMED

from autoresearch import Cases, absolute_error, agents, squared_error, task
from autoresearch.evaluate import Evaluator, Ladder, group_batches, ladder_unit, static_check
from autoresearch.study import load_cases


def _write(tmp_path, source):
    path = tmp_path / "candidate.py"
    path.write_text(source)
    return path


# ------------------------------------------------------------- static check


@pytest.mark.parametrize("source", [
    "import os\n", "from os import path\n", "import autoresearch.study\n", "import atexit\n",
    "from numpy import load\n", "from numpy import save as keep\n", "from pandas import read_csv\n",
    "import numpy as np\nnp.save('x', 1)\n", "import pandas as pd\npd.DataFrame().to_csv('x')\n",
    "import joblib\njoblib.dump(1, 'x')\n", "def f(p):\n    p.write_text('x')\n", "open('x')\n",
    "__builtins__['open']\n", "p = 'data/cases'\n", "p = f'data/{1}'\n", "def f():\n    global X\n",
    "def f(m):\n    m.save_model('x')\n", "f(train_dir='x')\n", "def broken(:\n", "x = '\x00'\n",
])
def test_static_check_rejects(source):
    assert static_check(source) is not None


def test_static_check_passes_a_slash_in_a_docstring_and_every_generated_candidate(make_study):
    assert static_check('"""linear/boosted"""\ndef f():\n    """a/b"""\n') is None
    for study in (make_study(), make_study(metric=squared_error)):
        assert static_check(task.start_code(study)) is None
        for index in range(30):
            assert static_check(agents.ScriptedBackend(study).propose("", index, "").code) is None


# ------------------------------------------------------------------ batches


def test_every_batch_holds_at_most_one_case_per_group_and_covers_every_row_once():
    groups = np.random.default_rng(5).integers(0, 40, size=500).astype(str)
    batches = group_batches(groups, seed=1)
    assert sorted(np.concatenate(batches).tolist()) == list(range(500))
    assert all(len(set(groups[batch])) == len(batch) for batch in batches)
    assert len(batches) == np.unique(groups, return_counts=True)[1].max()
    assert all(np.array_equal(a, b) for a, b in zip(batches, group_batches(groups, seed=1)))


# Each row's `level` is its group's level one step later than the row before, and the
# outcome is whether the level rises at the next step, so the next row holds the answer.
LINK = """import numpy as np
def fit(fit_x, fit_y, feature_names):
    return float(np.mean(fit_y))
def predict(model, x, feature_names):
    out = np.full(len(x), model)
    for i in range(len(x)):
        later = np.flatnonzero((x[:, 0] == x[i, 0] + 1) & (np.abs(x[:, 1] - x[i, 1]) < 1e-9))
        if len(later):
            out[i] = 0.99 if x[later[0], 2] > x[i, 2] else 0.01
    return out
"""


def _walks(partition):
    rng = np.random.default_rng(len(partition))
    rows, y, groups = [], [], []
    for g in range(30):
        place, level = rng.random(), np.cumsum(rng.normal(size=9))
        for t in range(8):
            rows.append([t, place, level[t]])
            y.append(float(level[t + 1] > level[t]))
            groups.append(f"{partition}{g}")
    return Cases(x=np.array(rows), y=np.array(y), groups=groups)


def test_linking_a_case_to_its_own_groups_later_case_gains_nothing(make_study, tmp_path):
    study = make_study(load=_walks, features={"t": "", "place": "", "level": ""})
    evaluator = Evaluator(study)
    namespace: dict = {}
    exec(LINK, namespace)
    x, y = evaluator.validation.x, evaluator.validation.y
    leaked = np.mean((namespace["predict"](0.5, x, []) - y) ** 2)
    linked = evaluator.score(_write(tmp_path, LINK), "process")
    control = evaluator.score(_write(tmp_path, CONSTANT), "process")
    assert leaked < 0.5 * control.score, "the fixture must make the leak large where it exists"
    assert np.array_equal(linked.losses, control.losses)


def test_predictions_return_to_their_own_rows_and_state_does_not_carry_over(make_study, tmp_path):
    evaluator = Evaluator(make_study(metric=squared_error))
    row_function = CONSTANT.replace("np.full(len(x), model)", "x[:, 1]")
    result = evaluator.score(_write(tmp_path, row_function), "process")
    expected = (evaluator.validation.x[:, 1] - evaluator.validation.y) ** 2
    assert np.array_equal(result.losses, expected)
    stateful = CONSTANT.replace("def fit", "CALLS = []\ndef fit").replace(
        "    return np.full(len(x), model)", "    CALLS.append(1)\n    return np.full(len(x), float(len(CALLS)))")
    result = evaluator.score(_write(tmp_path, stateful), "process")
    assert np.array_equal(result.losses, (1.0 - evaluator.validation.y) ** 2)


def test_a_refit_of_a_candidate_with_no_seed_of_its_own_is_the_same_model(make_study, tmp_path):
    source = CONSTANT.replace("float(np.mean(fit_y))", "float(np.random.random())").replace(
        "np.full(len(x), model)", "np.clip(model + 0.1 * np.random.random(len(x)), 0, 1)")
    evaluator = Evaluator(make_study())
    first, second = (evaluator.score(_write(tmp_path, source), "process") for _ in range(2))
    assert first.status == "ok" and np.array_equal(first.losses, second.losses)


@pytest.mark.parametrize("body, status", [
    ("np.full(len(x), 1.5)", "out_of_range"),
    ("np.full(len(x), np.nan)", "invalid_values"),
    ("np.zeros(len(x) + 1)", "invalid_shape"),
    ("undefined", "error"),
])
def test_a_bad_prediction_is_a_status_not_a_crash(make_study, tmp_path, body, status):
    result = Evaluator(make_study()).score(_write(tmp_path, CONSTANT.replace("np.full(len(x), model)", body)), "process")
    assert (result.status, result.score) == (status, None)


def test_an_infinite_loss_is_a_status_not_a_score(make_study, tmp_path):
    source = CONSTANT.replace("np.full(len(x), model)", "np.full(len(x), 1e200)")
    assert Evaluator(make_study(metric=squared_error)).score(_write(tmp_path, source), "process").status == "invalid_values"


def test_an_unpicklable_model_fails_at_fit(make_study, tmp_path):
    result = Evaluator(make_study()).score(
        _write(tmp_path, CONSTANT.replace("float(np.mean(fit_y))", "lambda: 0")), "process")
    assert result.status == "error" and result.detail["step"] == "fit" and "pickle" in result.stderr.lower()


def test_a_host_failure_is_raised_not_recorded_against_the_candidate(make_study, tmp_path, monkeypatch):
    from autoresearch import containers

    def full_disk(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr(containers, "run_step", full_disk)
    with pytest.raises(OSError, match="No space"):
        Evaluator(make_study()).score(_write(tmp_path, CONSTANT), "process")


# ------------------------------------------------------------------- Ladder


def test_the_ladder_releases_only_significant_improvements():
    rng = np.random.default_rng(0)
    ladder, first = Ladder(), rng.random(400)
    assert ladder.submit(first).improved
    released = ladder.released
    assert not ladder.submit(first).improved, "an identical resubmission is not an improvement"
    noisy = ladder.submit(first - 0.001 + rng.normal(0, 0.2, 400))
    assert not noisy.improved and noisy.released == released
    assert ladder.submit(first - 0.1).improved
    assert ladder.released == pytest.approx(first.mean() - 0.1, abs=1 / 400)


def test_a_first_submission_is_the_best_however_bad_so_the_starting_file_goes_first():
    ordinary, worse = np.linspace(1, 2, 100), np.linspace(2, 3, 100)
    assert Ladder().submit(worse).improved
    ladder = Ladder()
    ladder.submit(ordinary)
    assert not ladder.submit(worse).improved and ladder.best_losses is not worse


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_an_unbounded_loss_is_rounded_at_its_own_scale(make_study, scale):
    def load(partition):
        rng = np.random.default_rng(len(partition))
        return Cases(x=rng.normal(size=(200, 2)), y=scale * rng.normal(size=200))

    study = make_study(load=load, metric=absolute_error)
    ladder = Ladder(ladder_unit(study, load_cases(study, "fit")))
    losses = np.abs(load("validation").y)
    assert ladder.submit(losses).released == pytest.approx(losses.mean(), rel=0.01)


def test_a_null_evaluator_replaces_outcomes_and_nothing_else(make_study):
    real, null = Evaluator(make_study()), Evaluator(make_study(), null_replicate=0)
    for a, b in ((real.fit_cases, null.fit_cases), (real.validation, null.validation)):
        assert np.array_equal(a.x, b.x) and not np.array_equal(a.y, b.y) and a.y.sum() == b.y.sum()


def test_an_informed_candidate_beats_a_constant(make_study, tmp_path):
    evaluator = Evaluator(make_study())
    informed = evaluator.score(_write(tmp_path, INFORMED), "process").score
    assert informed < 0.8 * evaluator.score(_write(tmp_path, CONSTANT), "process").score
