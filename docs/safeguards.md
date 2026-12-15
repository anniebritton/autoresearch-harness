# Safeguards

What each safeguard stops, how it is tested, and what it does not cover.
The container tests run only with `AUTORESEARCH_DOCKER_TESTS=1`, after `autoresearch build examples/clustered/study.py`.

## Isolation

The containers are the boundary.
The static check, the tool-call hook, and the transcript audit are pattern checks that a determined session could evade,
so do not cite them as isolation.

| Threat | Control | Test |
| --- | --- | --- |
| The agent reads study data or earlier runs | Its container mounts one new directory holding five files | `test_the_agent_container_holds_no_package_and_no_host_directory` |
| The agent looks up the answer online | Its network reaches only the model provider, through a proxy | `test_the_agent_container_reaches_only_the_model_provider` |
| The agent starts a second, unrestricted session | The token arrives on stdin, and the CLI is off the shell's path | `test_the_token_is_invisible_inside_the_agent_container` |
| A candidate reads the outcomes | The runner container has no network and mounts only that step's files | `test_the_runner_cannot_read_the_hosts_files_or_the_network` |
| A container plants a link to a host file | Returned files must be regular and under a size cap | `test_a_symlink_planted_by_the_runner_is_not_followed` |
| An old image runs without these controls | Images must hold the current files and requirements | `test_an_image_built_from_other_requirements_is_refused` |

## Scoring

| Threat | Control | Test |
| --- | --- | --- |
| A candidate reads a case's outcome from a later case of its group | Each prediction batch holds at most one case per group, in a new container | `test_linking_a_case_to_its_own_groups_later_case_gains_nothing` |
| Repeated scores reveal the validation outcomes | The Ladder releases only significant improvements | `test_the_ladder_releases_only_significant_improvements` |
| Raw scores or error messages reach the agent | History shows released scores and fixed status names | `test_history_never_shows_a_raw_score_or_an_error_message` |
| A full disk or stopped Docker is logged as a bad model | After a failed step the harness confirms that Docker still answers; a host error ends the run, which can be resumed | `test_docker_stopping_after_the_partition_opens_is_not_a_candidates_failure` |
| Null labels keep a signal the reference misses | Outcomes move only within the strata the reference uses, at random offsets | `test_a_group_level_feature_says_nothing_about_null_labels_when_groups_span_strata`, `test_a_trend_within_groups_of_equal_size_does_not_survive_in_null_labels` |

## Locked Partitions

| Threat | Control | Test |
| --- | --- | --- |
| A locked partition is loaded early | `load` is called for it only inside a recorded session | `test_a_locked_partition_is_not_loaded_without_an_unlock` |
| A candidate is scored twice | The ledger matches code, ignoring whitespace and comments | `test_a_second_scoring_of_the_same_code_is_refused` |
| A broken candidate spends its one scoring | Fits and validation predictions run before the partition opens | `test_a_candidate_that_fails_without_locked_data_opens_nothing` |
| The model tested is not the one selected | The refit's validation losses must match those the Ladder stored | `test_a_refit_that_is_not_the_selected_model_opens_nothing_unless_accepted` |

## Not Covered

* **Dependence you did not declare.**
  Batches and intervals use `groups` as given.
  Cases that are related across groups, such as two stations in one storm, still share batches.
* **Ladder guarantees.**
  The formal guarantee in Blum & Hardt (2015) is for a different version of the mechanism.
  This version's standard error also treats cases as independent, so with grouped cases it releases more readily than
  its rule suggests.
* **Small numbers of groups.**
  Group-bootstrap intervals are too narrow when groups are few.
  Every result reports its group count.
* **A small signal through failures.**
  A candidate sees fitting outcomes and one batch of validation features, and it can choose to fail.
  Later sessions see that it failed and, with `history="full"`, one of twelve exception names.
  Validation outcomes never reach it.
* **A disk that fills inside a container.**
  The candidate sees the error first, so it is logged as a failed candidate.
* **Nondeterministic candidates.**
  Python's and NumPy's global generators are seeded.
  A candidate that seeds itself from the clock can refit differently, and the final scoring then refuses it.
* **`score --process`.**
  It runs candidate code as you, with your files.
  Use it only to develop a study.
