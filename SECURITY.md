# Security

This library runs code written by a language model, so a way out of its containers is a security problem.

Report one privately through **Security > Report a vulnerability** on the GitHub repository, not in a public issue.
Include the steps that reproduce it.

In scope:

* agent or candidate code that reaches host files, the network, or the sign-in token
* a file returned by a container that makes the host read or run something

Not in scope, because [`docs/safeguards.md`](docs/safeguards.md) documents them:

* getting past the static check, the tool-call hook, or the transcript audit while still inside the container
* anything run with `score --process`, which has no isolation

Only the latest release receives fixes.
