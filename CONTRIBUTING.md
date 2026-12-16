# Contributing

Bug reports and small pull requests are welcome.
For a new feature, open an issue first, because the library is kept small on purpose.
Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Set Up

```sh
uv sync
uv run pytest
```

The container tests need Docker:

```sh
uv run autoresearch build examples/clustered/study.py
AUTORESEARCH_DOCKER_TESTS=1 uv run pytest tests/test_containers.py
```

## Before You Open A Pull Request

* Add a test that fails without your change.
* Update `docs/safeguards.md` if you change what a control stops or does not cover.
* Never put real study data, a session transcript, or a token in an issue, a test, or a commit.

Contributions are licensed under the repository's [MIT License](LICENSE).
