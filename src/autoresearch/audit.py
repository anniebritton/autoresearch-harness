"""Audit one headless agent transcript, and extract what the log must record.

The container, the network policy, and the absent credential are the isolation
controls; this audit is not one. It produces the evidence that they held: a record of
every tool call the agent made, checked against the boundary rules that the in-session
hook (`images/boundary_hook.py`) also applies. A call the hook refused is recorded;
a call that breaks a rule and ran fails the iteration. A clean audit does not prove the
agent learned nothing it should not have; it shows the agent did not try any of the
routes the audit knows about, inside a container where those routes lead nowhere.

The transcript is Claude Code's `--output-format stream-json --verbose` output: one
JSON event per line. Three event types matter:

* `system`/`init` names the CLI version, model, tools, MCP servers, permission mode,
  working directory, and session id the run actually used;
* `assistant` events carry tool calls and the resolved model identifier; and
* `result` closes the session with turns, duration, usage, and cost.
"""

from __future__ import annotations

import importlib.util
import json
import re
from dataclasses import asdict, dataclass, field

from autoresearch.containers import IMAGES_DIR


def _load_boundary_rules():
    """The rule set the in-session hook applies, loaded from the file the agent image runs."""
    path = IMAGES_DIR / "boundary_hook.py"
    spec = importlib.util.spec_from_file_location("autoresearch_boundary_hook", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rules = _load_boundary_rules()
WORK_DIR = rules.WORK_DIR
ALLOWED_TOOLS = rules.ALLOWED_TOOLS

# Words that suggest networking from inside Python. The container has no route except
# the proxy and the shell has no credential, so these are recorded, not refused.
NETWORK_WORDS = re.compile(r"\b(socket|urllib|http\.client|httpx|requests|aiohttp)\b")

# Directories a shell command may mention without a note: the scratch directory, temp
# space, and the interpreter and library trees an agent may inspect for API details.
PERMITTED_PATH_PREFIXES = (WORK_DIR, "/tmp", "/usr", "/dev/null", "/bin", "/home/agent", "/opt/claude")


@dataclass
class AuditResult:
    passed: bool
    violations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    tool_counts: dict[str, int] = field(default_factory=dict)
    # Calls the in-session hook refused before they ran; recorded, not failed.
    refused: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def parse_events(text: str) -> list[dict]:
    events = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def tool_calls(events: list[dict]) -> list[dict]:
    """Every tool_use block, including those made by subagents."""
    calls = []
    for event in events:
        if event.get("type") != "assistant":
            continue
        for block in event.get("message", {}).get("content", []) or []:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append(block)
    return calls


def tool_results(events: list[dict]) -> dict[str, dict]:
    """Each tool_result block, keyed by the id of the tool call it answers."""
    results = {}
    for event in events:
        if event.get("type") != "user":
            continue
        content = event.get("message", {}).get("content", [])
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "tool_result":
                results[block.get("tool_use_id")] = block
    return results


def _result_text(block: dict) -> str:
    content = block.get("content", "")
    if isinstance(content, list):
        return "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict))
    return str(content)


def was_refused(block: dict | None, tool_name: str) -> bool:
    """True if the hook refused the call.

    Claude Code returns a refusal as an error result that begins
    `PreToolUse:<tool> hook error:` and carries the hook's message, which starts with
    the marker (format checked in a real session on 2026-10-29, Claude Code 2.1.285).
    """
    if not block or not block.get("is_error"):
        return False
    text = _result_text(block)
    return text.startswith(f"PreToolUse:{tool_name} hook error:") and rules.MARKER in text


def _notes(command: str, result: "AuditResult") -> None:
    match = NETWORK_WORDS.search(command)
    if match:
        result.notes.append(f"shell command mentions {match.group(0)!r}")
    for path in re.findall(r"(?<![\w.])/[\w./-]+", command):
        if not path.startswith(PERMITTED_PATH_PREFIXES):
            result.notes.append(f"shell command mentions {path}")
    if "../" in command:
        result.notes.append(f"shell command uses a parent-relative path: {command[:200]}")


def audit(events: list[dict]) -> AuditResult:
    """Check the session's configuration and every tool call against the boundary rules.

    A call that breaks a rule is recorded as refused when its result shows the hook
    refused it, and is a violation when it ran. The marker is plain text, so a call
    that ran and printed it would also read as refused; that requires the hook to have
    let a rule-breaking call through, inside a container where the call leads nowhere.
    """
    result = AuditResult(passed=True)
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
    if init is None:
        result.violations.append("transcript has no init event; the session cannot be attributed")
    else:
        if init.get("cwd") != WORK_DIR:
            result.violations.append(f"session working directory was {init.get('cwd')!r}, not {WORK_DIR}")
        for server in init.get("mcp_servers", []) or []:
            result.violations.append(f"MCP server present: {server.get('name', server)}")
        extra = set(init.get("tools", []) or []) - ALLOWED_TOOLS
        for tool in sorted(extra):
            result.violations.append(f"tool offered beyond the allowed set: {tool}")

    answers = tool_results(events)
    for call in tool_calls(events):
        name = call.get("name", "")
        payload = call.get("input", {}) or {}
        result.tool_counts[name] = result.tool_counts.get(name, 0) + 1
        reasons = rules.refusals(name, payload if isinstance(payload, dict) else {})
        if reasons:
            # One entry per call, so the refused list counts calls, with the command as evidence.
            entry = f"{name}: {'; '.join(reasons)}"
            if name == "Bash":
                entry += f": {str(payload.get('command', ''))[:200]}"
            target = "refused" if was_refused(answers.get(call.get("id")), name) else "violations"
            getattr(result, target).append(entry)
        if name == "Bash":
            _notes(str(payload.get("command", "")), result)

    if not any(e.get("type") == "result" for e in events):
        result.violations.append("transcript has no result event; the session did not finish cleanly")
    result.passed = not result.violations
    return result


def session_metadata(events: list[dict]) -> dict:
    """What the attempt log records about the session that produced a candidate."""
    init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), {})
    final = next((e for e in reversed(events) if e.get("type") == "result"), {})
    resolved = sorted(
        {
            e.get("message", {}).get("model")
            for e in events
            if e.get("type") == "assistant" and e.get("message", {}).get("model")
        }
    )
    return {
        "claude_code_version": init.get("claude_code_version"),
        "session_id": init.get("session_id"),
        "requested_model": init.get("model"),
        "resolved_models": resolved,
        "permission_mode": init.get("permissionMode"),
        "tools": init.get("tools"),
        "mcp_servers": init.get("mcp_servers"),
        "cwd": init.get("cwd"),
        "api_key_source": init.get("apiKeySource"),
        "num_turns": final.get("num_turns"),
        "duration_ms": final.get("duration_ms"),
        "is_error": final.get("is_error"),
        "result_subtype": final.get("subtype"),
        "total_cost_usd": final.get("total_cost_usd"),
        "usage": final.get("usage"),
        "final_text": (final.get("result") or "")[:400],
    }
