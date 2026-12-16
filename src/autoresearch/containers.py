"""Container plumbing: the agent's sandbox, the runner's sandbox, and the network between.

The agent container runs one headless coding-agent session against a scratch directory.
The runner container executes one step of one candidate, a fit or the prediction of one
batch. Both are built from `images/Dockerfile`, neither contains this package or any study
data, and each run mounts exactly one host directory, which the harness created for it.

The computer running the evaluator still holds every partition. What keeps them out of
reach is that no container sees the host's files beyond its one mount, and that the agent
container reaches no network host except the model provider, through an allowlisting proxy.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from autoresearch.provenance import sha256_file
from autoresearch.study import Study, home

IMAGES_DIR = Path(__file__).with_name("images")
RUNNER = Path(__file__).with_name("candidate_runner.py")

NETWORK = "autoresearch-net"
EGRESS_CONTAINER = "autoresearch-egress"
EGRESS_IMAGE = "autoresearch-egress:latest"
EGRESS_PORT = 8888

TOKEN_ENV_VAR = "CLAUDE_CODE_OAUTH_TOKEN"

RUNNER_CPUS, AGENT_CPUS, AGENT_MEMORY = 4, 2, "4g"
# One iteration order for sets of strings in fit and in every batch; the runner image sets
# the same value.
HASH_SEED = "0"
# Largest file accepted back from a step: a pickled model, or one float64 per row.
MAX_BYTES = {"fit": 1024**3, "predict": 64 * 1024**2}
RETURNED = {"fit": "model.pkl", "predict": "predictions.npy"}


class ContainerError(RuntimeError):
    """Docker itself failed. Never a property of a candidate."""


def _docker(*args: str, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    # Without build attestations, which carry the build time, rebuilding unchanged files
    # gives the same image id, and a run recorded under that id can still be resumed.
    environment = {**os.environ, "BUILDX_NO_DEFAULT_ATTESTATIONS": "1"}
    try:
        done = subprocess.run(["docker", *args], capture_output=True, text=True, errors="replace", timeout=timeout,
                              env=environment)
    except FileNotFoundError as exc:
        raise ContainerError("the docker command is not installed") from exc
    except subprocess.TimeoutExpired as exc:
        raise ContainerError(f"docker {' '.join(args[:2])} did not finish within {timeout} s") from exc
    if check and done.returncode != 0:
        raise ContainerError(f"docker {' '.join(args[:2])} failed: {done.stderr.strip()[-600:]}")
    return done


def require_daemon() -> None:
    """Raise if Docker has stopped. The docker command exits 1 then, as a failing candidate does."""
    _docker("version", timeout=60)


@cache
def docker_cpus() -> int:
    return int(_docker("info", "--format", "{{.NCPU}}", timeout=60).stdout)


def cpu_quota(wanted: int) -> str:
    """`wanted`, or every CPU Docker has if that is fewer: Docker refuses a larger quota."""
    return str(min(wanted, docker_cpus()))


# ------------------------------------------------------------------- images


def image(study: Study, role: str) -> str:
    return EGRESS_IMAGE if role == "egress" else f"autoresearch-{study.name}-{role}:latest"


def requirements_file(study: Study) -> Path:
    return Path(study.requirements) if study.requirements else IMAGES_DIR / "requirements.txt"


def build_images(study: Study) -> dict[str, str]:
    """Build the study's runner and agent images and the shared egress image; return their ids."""
    with tempfile.TemporaryDirectory(prefix="autoresearch-build-") as temporary:
        context = Path(temporary)
        for source in IMAGES_DIR.iterdir():
            if source.is_file():
                shutil.copy2(source, context / source.name)
        shutil.copy2(RUNNER, context / RUNNER.name)
        shutil.copy2(requirements_file(study), context / "requirements.txt")
        for role in ("runner", "agent", "egress"):
            _docker("build", "--quiet", "--target", role, "--tag", image(study, role), str(context), timeout=3600)
    return image_ids(study)


def image_ids(study: Study) -> dict[str, str]:
    ids = {}
    for role in ("runner", "agent", "egress"):
        done = _docker("image", "inspect", "--format", "{{.Id}}", image(study, role), check=False)
        if done.returncode != 0:
            raise ContainerError(f"image {image(study, role)} is not available; run `autoresearch build` "
                                 f"({done.stderr.strip()[-200:]})")
        ids[role] = done.stdout.strip()
    return ids


def require_current(study: Study, role: str) -> None:
    """Refuse an image that does not hold this installation's files and the study's requirements.

    A stale runner fails every candidate, and a stale agent image runs sessions without the
    boundary hook.
    """
    files = {"/opt/autoresearch/requirements.txt": requirements_file(study)}
    if role == "runner":
        files["/opt/runner/candidate_runner.py"] = RUNNER
    else:
        files |= {f"/opt/autoresearch/{name}": IMAGES_DIR / name
                  for name in ("boundary_hook.py", "agent-settings.json", "start-agent.sh")}
    image_ids(study)
    for inside, source in files.items():
        done = _docker("run", "--rm", "--network", "none", "--entrypoint", "cat", image(study, role), inside, check=False)
        if done.returncode != 0 or done.stdout != source.read_text():
            raise ContainerError(f"the {role} image does not hold the current {source.name}; run `autoresearch build`")


def describe(study: Study) -> dict:
    """Image ids and network policy, for the run manifest."""
    # At 1 or above, the agent's shell commands cannot read the memory of the process that
    # holds the token. It is a property of the Docker host, not of the image.
    ptrace = _docker("run", "--rm", "--network", "none", "--entrypoint", "cat", image(study, "runner"),
                     "/proc/sys/kernel/yama/ptrace_scope", check=False).stdout.strip()
    return {
        "images": image_ids(study),
        "requirements_sha256": sha256_file(requirements_file(study)),
        "egress_allowlist": (IMAGES_DIR / "egress-allowlist.txt").read_text().split(),
        "ptrace_scope": ptrace or "unknown",
    }


def ensure_egress() -> None:
    """Create the internal network and start the allowlisting proxy, if they are not running."""
    if NETWORK not in _docker("network", "ls", "--format", "{{.Name}}").stdout.split():
        _docker("network", "create", "--internal", NETWORK)
    expected = _docker("image", "inspect", "--format", "{{.Id}}", EGRESS_IMAGE).stdout.strip()
    state = _docker("container", "inspect", "--format", "{{.State.Running}} {{.Image}}", EGRESS_CONTAINER, check=False)
    if state.returncode == 0:
        if state.stdout.split() == ["true", expected]:
            return
        _docker("rm", "--force", EGRESS_CONTAINER)
    _docker("run", "--detach", "--name", EGRESS_CONTAINER, "--network", "bridge", "--restart", "unless-stopped",
            EGRESS_IMAGE)
    _docker("network", "connect", NETWORK, EGRESS_CONTAINER)


# ------------------------------------------------------------ shared pieces


def new_scratch(prefix: str) -> Path:
    """A private directory for one container run. None is reused."""
    root = home() / "scratch"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f"{prefix}-{uuid.uuid4().hex[:12]}"
    path.mkdir(mode=0o700)
    return path


def container_user() -> str:
    """Containers run as the host user, so scratch directories can stay owner-only."""
    return f"{os.getuid()}:{os.getgid()}"


def read_returned_file(path: Path, max_bytes: int) -> bytes | None:
    """Read a file a container left behind, without following anything it planted.

    The container controls its mount, so a returned name can be a symlink to a host path, a
    FIFO that blocks, or a device. Only a regular file under `max_bytes` is read.
    """
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    with os.fdopen(descriptor, "rb") as handle:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode) or info.st_size > max_bytes:
            return None
        data = handle.read(max_bytes + 1)
    return data if len(data) <= max_bytes else None


HARDENING = ("--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--pids-limit", "512", "--read-only")


# ------------------------------------------------------------------- runner


@dataclass
class StepOutcome:
    output: bytes | None  # the returned file, when the step succeeded
    stderr: str
    timed_out: bool


def run_step(study: Study, mode: str, inputs: dict[str, Path], timeout_seconds: int, isolation: str) -> StepOutcome:
    """Run one fit or one prediction batch on copies of `inputs`, in its own directory.

    Under docker isolation the directory is the container's only mount, there is no network,
    and the container is discarded afterwards, so nothing passes from one batch to the next.
    """
    if isolation not in ("docker", "process"):
        raise ValueError(f"unknown isolation {isolation!r}")
    directory = new_scratch(mode)
    container = f"autoresearch-{directory.name}"
    try:
        for name, source in inputs.items():
            shutil.copy2(source, directory / name)
        memory = str(study.memory_mb)
        if isolation == "docker":
            command = [
                "docker", "run", "--rm", "--name", container, "--user", container_user(), "--network", "none",
                *HARDENING, "--tmpfs", "/tmp:rw,size=1g",
                "--memory", f"{memory}m", "--memory-swap", f"{memory}m", "--cpus", cpu_quota(RUNNER_CPUS),
                "--volume", f"{directory}:/io:rw", image(study, "runner"), mode, "/io", memory,
            ]
            environment = None
        else:
            # -P keeps this package's directory off the candidate's import path.
            command = [sys.executable, "-P", str(RUNNER), mode, str(directory), memory]
            environment = {**os.environ, "PYTHONHASHSEED": HASH_SEED}
        try:
            done = subprocess.run(command, cwd=directory, env=environment, capture_output=True, text=True,
                                  errors="replace", timeout=timeout_seconds)
        except FileNotFoundError as exc:
            raise ContainerError(f"{command[0]} could not be started") from exc
        except subprocess.TimeoutExpired:
            if isolation == "docker":
                require_daemon()
                _docker("kill", container, check=False)
            return StepOutcome(None, "", True)
        if isolation == "docker" and done.returncode != 0:
            require_daemon()
            if done.returncode == 125:
                raise ContainerError(f"the runner container did not start: {done.stderr.strip()[-600:]}")
        stderr = done.stderr
        if done.returncode == 137:
            stderr += "\nthe process was killed (exit 137); the memory limit is the likely cause"
        output = read_returned_file(directory / RETURNED[mode], MAX_BYTES[mode]) if done.returncode == 0 else None
        if done.returncode == 0 and output is None:
            stderr += f"\nthe step left no regular {RETURNED[mode]} under {MAX_BYTES[mode]} bytes"
        return StepOutcome(output, stderr, False)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


# -------------------------------------------------------------------- agent


@dataclass
class AgentSession:
    returncode: int | None
    stdout: str
    stderr: str
    wall_seconds: float
    timed_out: bool


def run_agent_session(study: Study, scratch: Path, instruction: str, tools: list[str], token: str) -> AgentSession:
    """Run one fresh headless Claude Code session against `scratch`, mounted as /work.

    The root filesystem is read-only and the home directory is an empty tmpfs, so no
    setting, memory, or note passes from one session to the next, and nothing from the
    investigator's own configuration is present.

    The token goes in on stdin and reaches the CLI as a file descriptor
    (`images/start-agent.sh`). It is in no environment variable, argument, or file, so the
    agent's shell commands cannot read it and cannot start a second session.
    """
    container = f"autoresearch-{scratch.name}"
    proxy = f"http://{EGRESS_CONTAINER}:{EGRESS_PORT}"
    uid, gid = container_user().split(":")
    command = [
        "docker", "run", "--rm", "--interactive", "--name", container, "--user", container_user(),
        "--network", NETWORK, *HARDENING, "--tmpfs", "/tmp:rw,size=1g",
        "--tmpfs", f"/home/agent:rw,size=512m,uid={uid},gid={gid},mode=0700", "--env", "HOME=/home/agent",
        "--memory", AGENT_MEMORY, "--cpus", cpu_quota(AGENT_CPUS), "--volume", f"{scratch}:/work:rw",
        "--env", f"HTTPS_PROXY={proxy}", "--env", f"HTTP_PROXY={proxy}",
        image(study, "agent"),
        "--print", instruction, "--model", study.model,
        "--output-format", "stream-json", "--verbose",
        "--permission-mode", "bypassPermissions",
        "--tools", *tools, "--disallowedTools", "WebFetch", "WebSearch",
        "--strict-mcp-config", "--setting-sources", "", "--settings", "/opt/autoresearch/agent-settings.json",
        "--no-session-persistence",
    ]
    # The docker CLI needs PATH and HOME to find its context. Nothing else from the
    # investigator's shell is passed, including any API key that happens to be set.
    environment = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(Path.home())}
    environment |= {k: os.environ[k] for k in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG") if k in os.environ}
    started = time.time()
    try:
        done = subprocess.run(command, input=token, capture_output=True, text=True, errors="replace",
                              timeout=study.session_timeout_seconds, env=environment)
    except subprocess.TimeoutExpired as exc:
        _docker("kill", container, check=False)
        partial = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return AgentSession(None, redact(partial, token), "", time.time() - started, True)
    return AgentSession(done.returncode, redact(done.stdout, token), redact(done.stderr, token),
                        time.time() - started, False)


def redact(text: str, token: str) -> str:
    return text.replace(token, "[REDACTED]") if token else text


def load_token() -> str:
    path = home() / "oauth-token"
    token = os.environ.get(TOKEN_ENV_VAR, "") or (path.read_text() if path.exists() else "")
    # A token holds no whitespace; copying one out of a terminal can insert a line break.
    token = "".join(token.split())
    if not token:
        raise ContainerError(f"no agent credential: run `claude setup-token`, then set {TOKEN_ENV_VAR} or write the "
                             f"token to {path} (chmod 600)")
    return token
