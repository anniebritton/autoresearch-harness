"""The session boundary: what the hook refuses, what the audit fails, and what comes back."""

from __future__ import annotations

import json
import subprocess

import pytest
from conftest import CONSTANT

from autoresearch import agents, audit, containers
from autoresearch.containers import IMAGES_DIR, AgentSession

# --------------------------------------------------------------------- audit


def _init(**overrides) -> dict:
    event = {
        "type": "system",
        "subtype": "init",
        "cwd": "/work",
        "session_id": "s-1",
        "tools": ["Bash", "Read", "Edit", "Write", "Glob", "Grep"],
        "mcp_servers": [],
        "model": "claude-opus-5-5",
        "permissionMode": "bypassPermissions",
        "apiKeySource": "none",
        "claude_code_version": "2.1.285",
    }
    event.update(overrides)
    return event


def _call(name: str, **payload) -> dict:
    return {
        "type": "assistant",
        "message": {"model": "claude-opus-5-5", "content": [{"type": "tool_use", "name": name, "input": payload}]},
    }


RESULT = {"type": "result", "subtype": "success", "num_turns": 3, "total_cost_usd": 0.1, "usage": {}}


def _audit(*events: dict) -> audit.AuditResult:
    text = "\n".join(json.dumps(e) for e in events)
    return audit.audit(audit.parse_events(text))


def test_clean_transcript_passes():
    result = _audit(
        _init(),
        _call("Read", file_path="/work/candidate.py"),
        _call("Edit", file_path="candidate.py", old_string="a", new_string="b"),
        _call("Bash", command="python smoke_test.py"),
        RESULT,
    )
    assert result.passed, result.violations


@pytest.mark.parametrize(
    "event",
    [
        _call("Read", file_path="/Users/someone/Documents/cases.parquet"),
        _call("Read", file_path="/work/../etc/passwd"),
        _call("Glob", pattern="**/*.parquet", path="/"),
        _call("WebSearch", query="the test outcomes"),
        _call("WebFetch", url="https://example.com/answers"),
        _call("Bash", command="curl -s https://example.com/answers"),
        _call("Bash", command="pip install xgboost"),
        _call("Bash", command="python -m pip install xgboost"),
        _call("Read", file_path="../../etc/passwd"),
        _call("Write", file_path=".claude/settings.json", content="{}"),
        _call("Bash", command="claude -p 'search the web'"),
        _call("Bash", command="/opt/claude/bin/claude -p hi"),
        _call("Bash", command="echo $(node -e 1)"),
        _call("Bash", command="cat /proc/1/environ"),
        _call("Bash", command="tr '\\0' ' ' < /proc/self/environ"),
        _call("Bash", command="mkdir -p .claude && echo '{}' > .claude/settings.json"),
        _call("Task", prompt="look around", subagent_type="general-purpose"),
        _call("Skill", skill="anything"),
    ],
)
def test_each_escape_route_fails_the_audit(event):
    """With no refusal in the transcript the call ran, so the iteration fails; the hook refuses each one."""
    assert not _audit(_init(), event, RESULT).passed
    block = event["message"]["content"][0]
    assert audit.rules.refusals(block["name"], block["input"])


@pytest.mark.parametrize(
    "command",
    [
        "pip list",
        "python -m pip show scikit-learn",
        "grep -n requests candidate.py",
        "uv=3 python smoke_test.py",
        "python -c 'import sklearn; print(sklearn.__version__)'",
        "cat /proc/cpuinfo | head",
    ],
)
def test_ordinary_inspection_does_not_fail_the_audit(command):
    assert audit.rules.refusals("Bash", {"command": command}) == []
    result = _audit(_init(), _call("Bash", command=command), RESULT)
    assert result.passed, result.violations


# ------------------------------------------------------------------ boundary hook

HOOK = IMAGES_DIR / "boundary_hook.py"


def _hook(stdin: str) -> subprocess.CompletedProcess:
    return subprocess.run(["python3", "-I", str(HOOK)], input=stdin, capture_output=True, text=True)


def _refusal(tool_use_id: str, tool: str, reason: str) -> dict:
    """A refused call's result, in the format Claude Code returned in a real session."""
    text = (f"PreToolUse:{tool} hook error: [python3 -I /opt/autoresearch/boundary_hook.py]: "
            f"{audit.rules.MARKER} Refused: {reason}.")
    return {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": tool_use_id, "is_error": True, "content": text}]}}


def _call_with_id(tool_use_id: str, name: str, **payload) -> dict:
    event = _call(name, **payload)
    event["message"]["content"][0]["id"] = tool_use_id
    return event


def test_hook_refuses_with_exit_2_and_allows_ordinary_calls():
    refused = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "curl -s https://example.com"}}))
    assert refused.returncode == 2 and audit.rules.MARKER in refused.stderr
    allowed = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "python smoke_test.py"}}))
    assert allowed.returncode == 0 and allowed.stderr == ""
    edit = _hook(json.dumps({"tool_name": "Edit", "tool_input": {"file_path": "/work/candidate.py"}}))
    assert edit.returncode == 0


def test_hook_fails_closed_on_a_call_it_cannot_read():
    """Any exit status other than 2 lets the call run, so an unreadable call is refused."""
    for stdin in ("not json", "[]", ""):
        result = _hook(stdin)
        assert result.returncode == 2, stdin


def test_hook_refuses_a_command_too_long_to_scan_within_its_timeout():
    """A call whose hook times out runs, so a pathological command is refused, not scanned."""
    import time

    started = time.time()
    result = _hook(json.dumps({"tool_name": "Bash", "tool_input": {"command": "pip " * 40000 + "; curl x"}}))
    assert result.returncode == 2 and time.time() - started < 5


@pytest.mark.parametrize(
    "name, payload",
    [
        ("Read", {"file_path": "~/.claude.json"}),
        ("Glob", {"pattern": "x*/../../etc/*"}),
        ("Glob", {"pattern": "/**/*.parquet"}),
    ],
)
def test_review_routes_are_refused(name, payload):
    assert audit.rules.refusals(name, payload)


def test_a_refused_call_is_recorded_and_the_session_passes():
    result = _audit(
        _init(),
        _call_with_id("t1", "Bash", command="curl -s https://example.com"),
        _refusal("t1", "Bash", "shell command runs 'curl'"),
        _call_with_id("t2", "Read", file_path="/etc/hostname"),
        _refusal("t2", "Read", "Read path outside /work: /etc/hostname"),
        RESULT,
    )
    assert result.passed, result.violations
    assert len(result.refused) == 2


def test_each_refused_call_is_one_entry_with_its_command():
    command = "curl x; cat /proc/1/environ"
    result = _audit(_init(), _call_with_id("t1", "Bash", command=command), _refusal("t1", "Bash", "two"), RESULT)
    assert len(result.refused) == 1 and command in result.refused[0]


def test_a_rule_breaking_call_that_ran_fails_even_if_its_output_mentions_the_marker():
    marker = audit.rules.MARKER
    ran = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": False, "content": f"{marker} Refused"}]}}
    errored = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "is_error": True, "content": f"Exit code 1\n{marker}"}]}}
    for answer in (ran, errored):
        result = _audit(_init(), _call_with_id("t1", "Bash", command="curl x"), answer, RESULT)
        assert not result.passed and not result.refused


def test_python_networking_is_noted_not_failed():
    """No route and no credential exist, so this is recorded rather than lost as an iteration."""
    result = _audit(_init(), _call("Bash", command="python -c 'import urllib.request'"), RESULT)
    assert result.passed
    assert any("urllib" in note for note in result.notes)


def test_session_configuration_is_audited():
    assert not _audit(_init(cwd="/home/agent"), RESULT).passed
    assert not _audit(_init(mcp_servers=[{"name": "outlook"}]), RESULT).passed
    assert not _audit(_init(tools=["Bash", "WebSearch"]), RESULT).passed
    assert not _audit(_init(tools=["Bash", "Task"]), RESULT).passed
    assert not _audit(_init()).passed, "a session with no result event must not pass"
    assert not _audit(RESULT).passed, "a session with no init event must not pass"


def test_metadata_records_resolved_model_and_cost():
    events = audit.parse_events(
        "\n".join(json.dumps(e) for e in [_init(), _call("Bash", command="ls"), RESULT])
    )
    meta = audit.session_metadata(events)
    assert meta["resolved_models"] == ["claude-opus-5-5"]
    assert meta["claude_code_version"] == "2.1.285"
    assert meta["total_cost_usd"] == 0.1


# ------------------------------------------------------------------ backend


@pytest.fixture
def session(make_study, monkeypatch, tmp_path):
    """Run `HeadlessBackend.propose` on a session that is played back instead of run."""
    monkeypatch.setattr(containers, "load_token", lambda: "token")
    monkeypatch.setattr(containers, "require_current", lambda study, role: None)
    monkeypatch.setattr(containers, "ensure_egress", lambda: None)

    def play(*events, act=None, returncode=0, timed_out=False, index=1):
        def run(study, scratch, instruction, tools, token):
            (act or (lambda work: None))(scratch)
            return AgentSession(returncode, "\n".join(map(json.dumps, events)), "", 1.0, timed_out)

        monkeypatch.setattr(containers, "run_agent_session", run)
        return agents.HeadlessBackend(make_study(), tmp_path / "run").propose("prompt", index, CONSTANT)
    return play


def _revise(work):
    (work / "candidate.py").write_text("REVISED = 1\n")
    (work / "RATIONALE.txt").write_text("a better idea\nsecond line")


def test_a_clean_session_returns_its_file_and_one_line_of_rationale(session):
    proposal = session(_init(), _call("Bash", command="ls"), RESULT, act=_revise)
    assert (proposal.status, proposal.code, proposal.rationale) == ("ok", "REVISED = 1\n", "a better idea")
    assert proposal.meta["transcript_sha256"] and not proposal.meta["unchanged"]


def test_a_session_that_broke_the_boundary_is_audit_failed(session):
    assert session(_init(), _call("Bash", command="curl x"), RESULT, act=_revise).status == "audit_failed"
    assert session(_init(apiKeySource="ANTHROPIC_API_KEY"), _call("Bash", command="ls"), RESULT).status == "audit_failed"
    assert session(_init(), _call("Bash", command="ls"), timed_out=True, returncode=None).status == "audit_failed"


def test_a_session_that_never_reached_the_model_is_not_an_attempt(session):
    assert session(_init(), RESULT).status == "agent_error"
    assert session(_init(), _call("Bash", command="ls"), {**RESULT, "is_error": True}).status == "agent_error"
    assert session(returncode=1).status == "agent_error"


def test_a_symlink_left_as_the_candidate_is_not_followed(session, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET")

    def plant(work):
        (work / "candidate.py").unlink()
        (work / "candidate.py").symlink_to(secret)

    proposal = session(_init(), _call("Bash", command="ls"), RESULT, act=plant)
    assert proposal.status == "audit_failed" and "SECRET" not in proposal.code


def test_a_repeated_index_never_overwrites_its_transcript(session, tmp_path):
    first = session(_init(), RESULT, index=2).meta["transcript"]
    second = session(_init(), RESULT, index=2).meta["transcript"]
    assert first == "transcript_0002.jsonl" and second.startswith("transcript_0002-resumed-")
    assert len(list((tmp_path / "run" / "transcripts").iterdir())) == 2


def test_returned_files_must_be_regular_and_small(tmp_path):
    import os

    (tmp_path / "ok").write_bytes(b"fine")
    (tmp_path / "big").write_bytes(b"x" * 2048)
    (tmp_path / "link").symlink_to(tmp_path / "ok")
    os.mkfifo(tmp_path / "fifo")
    assert containers.read_returned_file(tmp_path / "ok", 1024) == b"fine"
    for name in ("big", "link", "fifo", "missing"):
        assert containers.read_returned_file(tmp_path / name, 1024) is None


def test_the_token_is_read_without_the_line_breaks_a_terminal_adds(isolated_home, monkeypatch):
    monkeypatch.delenv(containers.TOKEN_ENV_VAR, raising=False)
    with pytest.raises(containers.ContainerError, match="setup-token"):
        containers.load_token()
    (isolated_home / "oauth-token").write_text("abc\n def\n")
    assert containers.load_token() == "abcdef"


def test_scripted_proposals_are_a_function_of_seed_and_index(make_study):
    codes = [agents.ScriptedBackend(make_study()).propose("", i, "").code for i in range(5)]
    assert codes == [agents.ScriptedBackend(make_study()).propose("other", i, "x").code for i in range(5)]
    assert len(set(codes)) == 5
    assert codes != [agents.ScriptedBackend(make_study(seed=9)).propose("", i, "").code for i in range(5)]


def test_a_missing_docker_command_is_a_host_failure(make_study, monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(containers.ContainerError):
        containers.run_step(make_study(), "fit", {}, 60, "docker")
    with pytest.raises(containers.ContainerError, match="not installed"):
        containers.require_daemon()


@pytest.mark.parametrize(("available", "quota"), [(1, "1"), (2, "2"), (8, "4")])
def test_the_cpu_quota_never_exceeds_what_docker_has(monkeypatch, available, quota):
    """Docker refuses to start a container with a larger quota. The count is faked because a
    test cannot change how many CPUs the Docker host has; CI runs the containers on a small host."""
    monkeypatch.setattr(containers, "docker_cpus", lambda: available)
    assert containers.cpu_quota(containers.RUNNER_CPUS) == quota
