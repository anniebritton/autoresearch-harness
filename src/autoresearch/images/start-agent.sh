#!/bin/sh
# Entry point for one headless agent session.
#
# The subscription token arrives on stdin, never in an environment variable or on a
# command line, so it is absent from every process's /proc/<pid>/environ and cmdline
# and from `docker inspect`. stdin is moved to file descriptor 3, which the CLI reads
# once at startup; the pipe is then drained and holds nothing for a later reader.
# Shell commands the agent runs therefore have no credential to start a second
# session, call the provider directly, or print into a transcript.
exec 3<&0 </dev/null
export CLAUDE_CODE_OAUTH_TOKEN_FILE_DESCRIPTOR=3
exec /opt/claude/bin/claude "$@"
