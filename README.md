# Autoresearch Harness

A Python library for running a coding agent as an automated model search, and for testing whether what the search finds
holds up on data it never used.

In autoresearch, an agent edits one model file, a fixed program fits and scores it, and the process repeats.
Because the same validation score guides every step, it can become a poor measure of skill on new data.
This library runs that loop with the safeguards needed to measure the problem:

* the agent works in a container that holds no study data and can reach only its own model provider
* only a score that clears a significance rule is released to it
* a locked partition is scored once, beside a baseline that was never tuned

It was extracted from a study of autoresearch on tropical cyclone rapid intensification,
[tcri-autoresearch](https://github.com/anniebritton/tcri-autoresearch), and nothing in it is specific to that subject.

## What It Covers

* Supervised prediction from a table: one row per case, numeric features, one outcome
* A 0/1 outcome predicted as a probability, or a continuous outcome
* Any metric that is the mean of one loss per case: `brier`, `log_loss`, `squared_error`, and `absolute_error` are
  built in, and a custom `Metric` takes one function
* Cases that depend on each other within a group, such as a storm, a patient, or a site

It does not cover multiclass or multi-output prediction, image or text inputs, GPU training, or metrics with no
per-case form, such as ROC area.

## How It Works

1. **Start.**
   The starting file, a constant prediction by default, is scored as attempt 0.
2. **Propose.**
   A new agent session receives the task text, the history of released scores, and the current best file, and edits it.
   Nothing else carries over between sessions.
3. **Score.**
   The evaluator fits the file in one container and predicts validation cases in others, at most one case per group in
   each.
4. **Release.**
   The Ladder (Blum & Hardt 2015) releases a new score only if the file beats the best so far by more than one standard
   error of the paired difference.
   Otherwise the agent sees the previous best again.
5. **Repeat** until the round budget or the patience limit is reached.
6. **Test.**
   The selected file and the frozen baseline are scored once on the locked partition.

The main result is the shrinkage: how much of the selected model's advantage over the baseline on validation is gone on
the locked partition.
Subtracting the baseline's own change keeps a shift between the two partitions from being read as overfitting.

## Setup

You need Python 3.12 or later, [uv](https://docs.astral.sh/uv/), and Docker (colima works).
Each fit uses up to four CPUs; with fewer, fits take longer, so raise `fit_timeout_seconds` in the study file if they time out.
Agent runs also need a Claude subscription.

```sh
uv sync
uv run pytest
claude setup-token    # then save the token to ~/.autoresearch/oauth-token, chmod 600
```

## Try It

The scripted backend is a random search over scikit-learn models, so this example needs no token.

```sh
S=examples/clustered/study.py
uv run autoresearch check $S
uv run autoresearch build $S
uv run autoresearch run $S --backend scripted --workdir runs/scripted --rounds 5
uv run autoresearch final $S --partition validation --run scripted=runs/scripted
```

The last command rehearses the final scoring on validation and opens nothing.
To run the agent instead, use `--backend headless`.

## Define Your Study

A study is one Python file that defines `study`.

```python
from pathlib import Path

from autoresearch import Cases, Study, brier

FEATURES = {"age": "age at discharge, years", "stay": "length of stay, days"}


def load(partition: str) -> Cases:
    table = read_my_table(partition)            # "fit", "validation", or "test"
    return Cases(
        x=table[list(FEATURES)].to_numpy(),     # NaN for missing
        y=table["readmitted"].to_numpy(),
        groups=table["patient"],                # cases that depend on each other
        strata=table["clinic"],                 # optional: classes with different base rates
        order=table["date"],                    # optional: time order within a group
    )


study = Study(
    name="my-study",
    target="the probability that a patient is readmitted within 30 days",
    features=FEATURES,
    load=load,
    metric=brier,
    baseline=Path(__file__).parent / "baseline.py",
)
```

Four choices carry the result, and the library can check only part of each.

* **Partitions.**
  `load` decides them.
  Split on time or place if the model will be used at later times or in other places; a random split tests neither.
* **Groups.**
  Leaving `groups` out claims that every case is independent.
  If that is wrong, a candidate can read a case's outcome from a related case, and every interval is too narrow.
* **Features.**
  Every column must be known when the prediction would be made.
* **What the agent reads.**
  `target`, `features`, and `notes` reach every session, so they must hold no score, sample size, or event rate.
  Print them with `autoresearch task`.

`baseline.py` is a candidate file: `fit(fit_x, fit_y, feature_names)` and `predict(model, x, feature_names)`.
The other `Study` fields, such as the budget, the agent model, and extra libraries, are documented in
[`study.py`](src/autoresearch/study.py).

Each candidate uses as many prediction containers as the largest validation group has cases, so a group with thousands
of cases makes scoring slow.

## Run The Study

| Command | What it does |
| --- | --- |
| `check` | Loads the open partitions and reports their shape |
| `task` | Prints what every agent session is told |
| `build` | Builds the container images |
| `score` | Scores one file on validation |
| `run` | Runs a search; `--resume` continues one |
| `final` | Scores selected candidates on a locked partition, once |
| `acknowledge` | Releases a final session that died before writing any output |

A full comparison has three arms, each with its own work directory.

* **Agent:** `--backend headless`.
* **Scripted search:** `--backend scripted`, which shows how much an ordinary search overfits under the same rules.
* **Null labels:** `--null K`, which reassigns outcomes between groups so there is nothing to find.
  A null run whose selected model still beats the reference is a false claim.

Opening a locked partition needs a reason, which goes on the record:

```sh
AUTORESEARCH_UNLOCK="analysis plan registered 2027-01-15" \
  uv run autoresearch final $S --partition test --run agent=runs/agent-01 --run scripted=runs/scripted
```

Everything that can fail without the locked data runs first, so a broken candidate spends nothing.
Results and the ledger are written to `~/.autoresearch/studies/<name>/`, outside your repository.
In them, a negative difference means the candidate has the lower loss, and a positive shrinkage means its advantage
shrank.

## Limits

* The locked data are still on your computer.
  The ledger records each scoring, but it cannot stop you from reading the file another way.
* The agent's language model may have seen your locked outcomes in its training data.
  Only outcomes from after its training cutoff rule that out; `not_before` holds such a partition until a set time.
* One run is one draw from a random process.
  Repeat the agent arm to learn how much runs differ.

[`docs/safeguards.md`](docs/safeguards.md) lists what each safeguard stops, how it is tested, and what it does not cover.

## References

* Blum, A., and M. Hardt, 2015: The Ladder: A reliable leaderboard for machine learning competitions.
  *Proc. 32nd ICML*, PMLR 37, 1006-1014.
* Cameron, A. C., and D. L. Miller, 2015: A practitioner's guide to cluster-robust inference.
  *J. Hum. Resour.*, 50, 317-372, [doi:10.3368/jhr.50.2.317](https://doi.org/10.3368/jhr.50.2.317).
* Winkler, A. M., G. R. Ridgway, M. A. Webster, S. M. Smith, and T. E. Nichols, 2014: Permutation inference for the
  general linear model.
  *NeuroImage*, 92, 381-397, [doi:10.1016/j.neuroimage.2014.01.060](https://doi.org/10.1016/j.neuroimage.2014.01.060).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md), and report security problems as [`SECURITY.md`](SECURITY.md) describes.

## Citation

Cite the software with [`CITATION.cff`](CITATION.cff), which GitHub shows as "Cite this repository".

## License

[MIT](LICENSE), for the code and the documentation.

`autoresearch build` downloads Claude Code, which is not part of this repository and is covered by Anthropic's own terms.
Agent runs use your own Claude account under those terms.
