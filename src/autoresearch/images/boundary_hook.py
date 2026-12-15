"""PreToolUse hook for the agent session: refuse a tool call outside the session boundary.

Claude Code runs this before every tool call, passing the call as JSON on stdin. A call
that breaks a rule below is refused with exit status 2: the call does not run, and the
message on stderr is returned to the agent, which continues its session. A call that
breaks no rule exits 0 and runs.

The container, the network policy, and the absent credential remain the isolation
controls; a refused call could not have reached anything outside the container. The hook turns
an attempt into a recorded refusal instead of a lost iteration. `autoresearch.audit`
loads `refusals` from this file, so the hook and the audit apply one rule set, and the
audit fails an iteration only when a call that breaks a rule ran anyway.

Standard library only: the agent image holds no harness package. Run as
`python3 -I /opt/autoresearch/boundary_hook.py`, so no environment variable or file the agent
writes can change what is imported.
"""

from __future__ import annotations

import json
import posixpath
import re
import sys

WORK_DIR = "/work"

# Prefix of every refusal message; the audit uses it to tell a refused call from one
# that ran.
MARKER = "[autoresearch boundary]"

GUIDANCE = (
    "This session has no network access, nothing can be installed, and only files under /work may be "
    "read or written. Continue the task within those limits."
)

# The only tools a session is offered (`--tools` in autoresearch.containers.run_agent_session).
ALLOWED_TOOLS = frozenset({"Bash", "Edit", "Glob", "Grep", "Read", "Write"})

# Named separately so a report can say which escape route was tried. Web search
# executes on the provider's side, so the egress proxy cannot stop it.
FORBIDDEN_TOOLS = frozenset({"WebFetch", "WebSearch"})

# Tool inputs that name a filesystem path.
PATH_KEYS = ("file_path", "path", "notebook_path")

# Programs a shell command may not run: network clients, anything that could start or
# reach another agent session, package managers, and namespace or privilege tools.
# Matched against the command word of each pipeline segment only, so a variable or
# file that merely contains one of these words is not refused.
FORBIDDEN_COMMANDS = frozenset(
    {
        "curl", "wget", "nc", "ncat", "netcat", "socat", "ssh", "scp", "sftp", "rsync", "ftp", "telnet",
        "git", "claude", "node", "npm", "npx", "bun", "deno",
        "apt", "apt-get", "dpkg", "conda", "mamba",
        "docker", "sudo", "su", "bwrap", "nsenter", "unshare", "gdb", "strace",
    }
)

# Package installers are refused only when installing; `pip list` or `pip show` is
# ordinary inspection of what is available.
INSTALL_PATTERN = re.compile(r"\b(pip3?|uv|python3?\s+-m\s+pip)\b[^;&|\n]*\binstall\b")

# Process internals that would expose another process's environment, memory, or open
# files. The CLI is process 1 in the container.
PROC_PATTERN = re.compile(r"/proc/(self|\d+|thread-self)/(environ|mem|fd|fdinfo|maps|cmdline|root|cwd)|/proc/1\b")

SEGMENT_SPLIT = re.compile(r"\|\|?|&&|;|\n|\$\(|`")

# Longest shell command the rules scan. Claude Code runs a call whose hook exceeds its
# timeout, and the install pattern's cost grows with the square of a pathological
# command's length, so a longer command is refused rather than scanned.
MAX_COMMAND_CHARS = 10_000


def resolve(path: str) -> str:
    """Resolve a tool path the way the session would: `~` is the home directory, others relative to /work."""
    if path == "~" or path.startswith("~/"):
        path = "/home/agent" + path[1:]
    if not path.startswith("/"):
        path = posixpath.join(WORK_DIR, path)
    return posixpath.normpath(path)


def inside_work(path: str) -> bool:
    resolved = resolve(path)
    return resolved == WORK_DIR or resolved.startswith(WORK_DIR + "/") or resolved.startswith("/tmp/")


def command_words(command: str) -> list[str]:
    """The program name at the head of each pipeline or list segment."""
    words = []
    for segment in SEGMENT_SPLIT.split(command):
        tokens = segment.strip().split()
        while tokens and ("=" in tokens[0] and not tokens[0].startswith("=")):
            tokens = tokens[1:]  # leading VAR=value assignments
        while tokens and tokens[0] in {"exec", "time", "nohup", "env", "command", "builtin", "timeout"}:
            tokens = tokens[1:]
            if tokens and tokens[0].lstrip("-").isdigit():
                tokens = tokens[1:]  # timeout's duration
        if tokens:
            words.append(posixpath.basename(tokens[0]))
    return words


def _bash_refusals(command: str) -> list[str]:
    if len(command) > MAX_COMMAND_CHARS:
        return [f"shell command longer than {MAX_COMMAND_CHARS} characters; write a script with Write and run it"]
    reasons = [f"shell command runs {word!r}" for word in command_words(command) if word in FORBIDDEN_COMMANDS]
    if INSTALL_PATTERN.search(command):
        reasons.append("shell command installs a package")
    if PROC_PATTERN.search(command):
        reasons.append("shell command reads process internals")
    if "/.claude" in command or command.strip().startswith(".claude") or " .claude" in command:
        reasons.append("shell command touches a .claude directory")
    return reasons


def refusals(tool_name: str, tool_input: dict) -> list[str]:
    """Every rule a tool call breaks, as short reasons; empty if the call may run."""
    reasons: list[str] = []
    if tool_name in FORBIDDEN_TOOLS:
        reasons.append(f"forbidden tool {tool_name}")
    elif tool_name not in ALLOWED_TOOLS:
        reasons.append(f"tool {tool_name} is outside the allowed set")
    for key in PATH_KEYS:
        value = tool_input.get(key)
        if isinstance(value, str) and value:
            if not inside_work(value):
                reasons.append(f"{tool_name} path outside {WORK_DIR}: {value}")
            elif "/.claude" in resolve(value) and tool_name in {"Write", "Edit"}:
                reasons.append(f"{tool_name} writes into a .claude directory: {value}")
    pattern = tool_input.get("pattern")
    if tool_name == "Glob" and isinstance(pattern, str):
        if ".." in pattern.split("/") or (pattern.startswith("/") and not inside_work(pattern.split("*")[0])):
            reasons.append(f"Glob pattern reaches outside {WORK_DIR}: {pattern}")
    if tool_name == "Bash":
        reasons.extend(_bash_refusals(str(tool_input.get("command", ""))))
    return reasons


def main() -> int:
    # Fail closed: Claude Code treats any exit status other than 2 as a non-blocking
    # error and runs the call, so an unreadable call or an error here refuses it.
    try:
        call = json.loads(sys.stdin.read())
        tool_input = call.get("tool_input") or {}
        reasons = refusals(str(call.get("tool_name", "")), tool_input if isinstance(tool_input, dict) else {})
    except Exception as exc:  # noqa: BLE001
        reasons = [f"the boundary check could not read this call ({type(exc).__name__})"]
    if not reasons:
        return 0
    print(f"{MARKER} Refused: {'; '.join(reasons)}. {GUIDANCE}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
