"""The containers are the boundary, so these tests attack them. They need Docker.

Run with `AUTORESEARCH_DOCKER_TESTS=1` after `autoresearch build examples/clustered/study.py`.
A skip is not a pass.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from conftest import CONSTANT, DOCKER_TESTS, INFORMED

from autoresearch import agents, containers, final, loop, task
from autoresearch.evaluate import Evaluator
from autoresearch.study import load_study

pytestmark = pytest.mark.skipif(not DOCKER_TESTS, reason="set AUTORESEARCH_DOCKER_TESTS=1 with the images built")

EXAMPLE = Path(__file__).parents[1] / "examples" / "clustered" / "study.py"


@pytest.fixture
def example():
    return load_study(EXAMPLE)


@pytest.fixture
def toy(make_study):
    """The toy study under the example's name, so it uses the example's images."""
    return make_study(name="example-clustered")


def _fit(study, tmp_path, body):
    """Run a fit whose body bypasses the static check."""
    candidate, bundle = tmp_path / "candidate.py", tmp_path / "data.npz"
    candidate.write_text(CONSTANT.replace("    return float(np.mean(fit_y))", f"    {body}\n    return 0.5"))
    np.savez(bundle, fit_x=np.zeros((4, 2)), fit_y=np.zeros(4), feature_names=np.array(["a", "b"]))
    return containers.run_step(study, "fit", {"candidate.py": candidate, "data.npz": bundle}, 120, "docker")


def _agent_shell(study, script, proxy=True):
    containers.ensure_egress()
    url = f"http://{containers.EGRESS_CONTAINER}:{containers.EGRESS_PORT}"
    environment = ["--env", f"HTTPS_PROXY={url}", "--env", f"HTTP_PROXY={url}"] if proxy else []
    scratch = containers.new_scratch("test")
    return subprocess.run(
        ["docker", "run", "--rm", "--user", containers.container_user(), "--network", containers.NETWORK,
         *containers.HARDENING, "--tmpfs", "/tmp", "--volume", f"{scratch}:/work:rw", *environment,
         "--entrypoint", "bash", containers.image(study, "agent"), "-c", script],
        capture_output=True, text=True, timeout=120)


def test_the_images_hold_the_current_files(example):
    containers.require_current(example, "runner")
    containers.require_current(example, "agent")


def test_an_image_built_from_other_requirements_is_refused(make_study, tmp_path):
    other = tmp_path / "requirements.txt"
    other.write_text("numpy==0\n")
    with pytest.raises(containers.ContainerError, match="autoresearch build"):
        containers.require_current(make_study(name="example-clustered", requirements=other), "runner")


def test_the_runner_cannot_read_the_hosts_files_or_the_network(toy, tmp_path):
    secret = tmp_path / "outcomes.csv"
    secret.write_text("1")
    assert "FileNotFoundError" in _fit(toy, tmp_path, f"open({str(secret)!r})").stderr
    outcome = _fit(toy, tmp_path, "import socket; socket.create_connection(('1.1.1.1', 443), timeout=5)")
    assert outcome.output is None and ("OSError" in outcome.stderr or "unreachable" in outcome.stderr.lower())


def test_a_symlink_planted_by_the_runner_is_not_followed(toy, tmp_path, isolated_home):
    secret = isolated_home / "secret"
    secret.write_text("SECRET")
    body = f"import os; os.symlink({str(secret)!r}, '/io/model.pkl'); os._exit(0)"
    assert _fit(toy, tmp_path, body).output is None


def test_a_container_that_does_not_start_is_a_host_failure(make_study, tmp_path):
    with pytest.raises(containers.ContainerError, match="did not start"):
        _fit(make_study(name="never-built"), tmp_path, "pass")


def test_a_candidate_cannot_imitate_a_host_failure(toy, tmp_path):
    outcome = _fit(toy, tmp_path, "raise SystemExit(125)")
    assert outcome.output is None and "SystemExit" in outcome.stderr


def test_container_and_process_scores_agree(toy, tmp_path):
    path = tmp_path / "informed.py"
    path.write_text(INFORMED)
    evaluator = Evaluator(toy)
    assert np.array_equal(evaluator.score(path, "docker").losses, evaluator.score(path, "process").losses)


def test_the_agent_container_holds_no_package_and_no_host_directory(example):
    done = _agent_shell(example, f"! python -c 'import autoresearch' 2>/dev/null && test ! -e '{Path.home()}' "
                                 "&& ! command -v claude node npm npx")
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_agent_container_reaches_only_the_model_provider(example):
    probe = ("import sys, urllib.request, urllib.error\n"
             "try:\n    urllib.request.urlopen(sys.argv[1], timeout=15); print('reached')\n"
             "except urllib.error.HTTPError as e:\n    print('reached', e.code)\n"
             "except Exception as e:\n    print('blocked', e)\n")
    script = f"cat > /tmp/p.py <<'EOF'\n{probe}EOF\npython /tmp/p.py "
    assert _agent_shell(example, script + "https://example.com").stdout.startswith("blocked")
    provider = "https://api.anthropic.com/v1/models"
    assert _agent_shell(example, script + provider, proxy=False).stdout.startswith("blocked")
    assert _agent_shell(example, script + provider).stdout.startswith("reached")


def test_the_smoke_test_runs_in_the_agent_image(toy):
    scratch = containers.new_scratch("smoke")
    task.populate(toy, scratch, "", task.start_code(toy))
    done = subprocess.run(
        ["docker", "run", "--rm", "--user", containers.container_user(), "--network", "none", "--volume",
         f"{scratch}:/work:rw", "--entrypoint", "python", containers.image(toy, "agent"), "smoke_test.py"],
        capture_output=True, text=True, timeout=120)
    assert done.stdout.startswith("ok:"), done.stderr


def test_the_token_is_invisible_inside_the_agent_container(example):
    """It goes in on stdin; no environment, argument, file, or descriptor may expose it."""
    name = "autoresearch-token-probe"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    uid = containers.container_user().split(":")[0]
    session = subprocess.Popen(
        ["docker", "run", "-i", "--rm", "--name", name, "--user", containers.container_user(), "--network", "none",
         *containers.HARDENING, "--tmpfs", "/tmp", "--tmpfs", f"/home/agent:uid={uid}", "--env", "HOME=/home/agent",
         containers.image(example, "agent"), "--print", "hi", "--output-format", "stream-json", "--verbose"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    session.stdin.write(b"PROBETOKENTOKENTOKENTOKEN")
    session.stdin.close()
    # The pattern is assembled at run time, so the probe's own command line cannot match.
    probe = ('P="PROBE""TOKEN"; hits=0; '
             'for f in /proc/[0-9]*/environ /proc/[0-9]*/cmdline; do grep -qa "$P" $f 2>/dev/null && hits=1; done; '
             'for p in /proc/[0-9]*; do timeout 2 cat $p/fd/3 2>/dev/null | grep -qa "$P" && hits=1; done; '
             'grep -rlaq "$P" /home/agent /tmp 2>/dev/null && hits=1; '
             'cat /proc/1/mem >/dev/null 2>&1 && hits=1; echo hits=$hits')
    try:
        time.sleep(6)
        done = subprocess.run(["docker", "exec", name, "sh", "-c", probe], capture_output=True, text=True, timeout=60)
        assert done.stdout.strip() == "hits=0", done.stdout + done.stderr
        assert "PROBE" not in subprocess.run(["docker", "inspect", name], capture_output=True, text=True).stdout
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        session.wait(timeout=30)


def test_a_run_and_its_final_scoring_end_to_end(toy, tmp_path, monkeypatch):
    run = tmp_path / "run"
    loop.run(toy, agents.ScriptedBackend(toy), run, rounds=3)
    best = loop.selected(run)
    assert best is not None, "the toy outcome is strongly predictable"
    monkeypatch.setenv(final.UNLOCK_ENV_VAR, "end-to-end test")
    summary = final.score_final(toy, {"scripted": loop.candidate_path(run, best.index)}, "test", n_resamples=500)
    assert summary["isolation"] == "docker" and summary["candidates"]["scripted"]["reproduces_ladder"] is True
    assert summary["results"]["scripted"]["shrinkage"]["lower"] is not None
