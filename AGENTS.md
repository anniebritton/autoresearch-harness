# AGENTS.md

Guidance for AI coding assistants working in this repository.

* Read [`README.md`](README.md) for what the library does and [`docs/safeguards.md`](docs/safeguards.md) for what each
  control stops.
* `src/autoresearch/` is the library: `study.py` is what a user writes, `evaluate.py` the scoring boundary and the Ladder,
  `loop.py` the search, `agents.py` the backends, `containers.py` and `images/` the sandboxes, `final.py` the locked
  scoring, `analysis.py` the intervals, `nulls.py` the null labels, and `audit.py` the transcript audit.
* Run `uv run pytest`, and after a change to `containers.py`, `images/`, or `candidate_runner.py` also
  `autoresearch build examples/clustered/study.py` and `AUTORESEARCH_DOCKER_TESTS=1 uv run pytest tests/test_containers.py`.
* A change to the dependencies needs a new `images/requirements.txt`; the command is in `pyproject.toml`.
* Keep it small: plain functions, no plugin or configuration layers, and no option that a study does not need.
* A session must never be shown a raw score, an error message, a count, or anything read from the data.
* Never set `AUTORESEARCH_UNLOCK` or run `final` on a locked partition of a real study; that is the investigator's act.
