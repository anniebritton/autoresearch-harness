"""What proposes the next candidate: a coding-agent session, or a seeded random search.

A backend is any object with a `name` and a `propose(prompt, index, start_code)` method
returning a `Proposal`. The loop, the Ladder, the log, and the stopping rule are the same
for every backend, so two searches differ only in how they propose.
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from autoresearch import audit, containers, task
from autoresearch.provenance import sha256_file
from autoresearch.study import Study


@dataclass
class Proposal:
    code: str
    rationale: str
    # "ok"; "agent_error", a session that produced no attempt; or "audit_failed", one that
    # broke the boundary. Only "ok" is scored.
    status: str = "ok"
    error: str = ""
    meta: dict = field(default_factory=dict)


class Backend(Protocol):
    name: str

    def propose(self, prompt: str, index: int, start_code: str) -> Proposal: ...


class HeadlessBackend:
    """One sandboxed Claude Code session per attempt.

    Each session gets a new container and a new directory holding the files
    `task.populate` writes. Only `candidate.py` and `RATIONALE.txt` come back. The session
    signs in with a subscription token from `claude setup-token`, and the audit fails a
    session that reports an API key.
    """

    name = "headless"

    def __init__(self, study: Study, workdir: Path) -> None:
        self.study = study
        self.transcripts = Path(workdir) / "transcripts"
        self.token = containers.load_token()
        containers.require_current(study, "agent")
        containers.ensure_egress()

    def propose(self, prompt: str, index: int, start_code: str) -> Proposal:
        scratch = containers.new_scratch(f"agent-{index:04d}")
        try:
            task.populate(self.study, scratch, prompt, start_code)
            session = containers.run_agent_session(self.study, scratch, task.INSTRUCTION,
                                                   sorted(audit.ALLOWED_TOOLS), self.token)
            # The agent controls /work, so both files are read without following links.
            code = containers.read_returned_file(scratch / "candidate.py", 256 * 1024)
            rationale = containers.read_returned_file(scratch / "RATIONALE.txt", 16 * 1024) or b""
        finally:
            shutil.rmtree(scratch, ignore_errors=True)

        transcript = self._keep(index, session)
        events = audit.parse_events(session.stdout)
        result = audit.audit(events)
        meta = audit.session_metadata(events)
        if meta.get("api_key_source") not in (None, "none"):
            result.violations.append(f"session authenticated with an API key ({meta['api_key_source']})")
        if session.timed_out:
            result.violations.append(f"session exceeded {self.study.session_timeout_seconds} s and was killed")
        if code is None:
            result.violations.append("session left no regular candidate.py under 256 KiB")
        result.passed = not result.violations
        meta |= {"transcript": transcript.name, "transcript_sha256": sha256_file(transcript),
                 "container_returncode": session.returncode, "audit": result.as_dict()}

        text = (code or b"").decode("utf-8", errors="replace")
        first_line = (rationale.decode("utf-8", errors="replace").strip().splitlines() or [""])[0][:400]
        meta["unchanged"] = text == start_code
        # A session that never reached the model made no attempt; scoring its untouched
        # starting file would log a result the agent did not produce.
        reached_model = any(name != "<synthetic>" for name in meta.get("resolved_models") or [])
        if not session.timed_out and (meta.get("is_error") or not reached_model or session.returncode != 0):
            return Proposal(text, "", "agent_error", str(meta.get("final_text") or session.stderr[-400:]), meta)
        if not result.passed:
            return Proposal(text, first_line, "audit_failed", "; ".join(result.violations), meta)
        return Proposal(text, first_line, meta=meta)

    def _keep(self, index: int, session: containers.AgentSession) -> Path:
        """Write the transcript. One left at this index by an interrupted run is never overwritten."""
        self.transcripts.mkdir(parents=True, exist_ok=True)
        path = self.transcripts / f"transcript_{index:04d}.jsonl"
        if path.exists():
            path = path.with_stem(path.stem + "-resumed-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
        with path.open("x") as handle:
            handle.write(session.stdout)
        if session.stderr:
            path.with_suffix(".stderr.txt").write_text(session.stderr)
        return path


# ---------------------------------------------------------- scripted search

# Parameter ranges of the random search, fixed here so they are not tuned to a result.
TREE = {"min_samples_leaf": [5, 20, 50, 100]}
FAMILIES = {
    "linear": {"strength": [0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "impute": ["median", "mean"]},
    "boosting": {"learning_rate": [0.02, 0.05, 0.1, 0.2], "max_iter": [100, 200, 400],
                 "max_leaf_nodes": [7, 15, 31], "l2_regularization": [0.0, 0.1, 1.0], **TREE},
    "forest": {"n_estimators": [200, 400], "max_depth": [4, 8, 16, None], "max_features": ["sqrt", 0.1, 0.3], **TREE},
}

IMPORTS = {
    (True, "linear"): "from sklearn.linear_model import LogisticRegression as Model",
    (True, "boosting"): "from sklearn.ensemble import HistGradientBoostingClassifier as Model",
    (True, "forest"): "from sklearn.ensemble import RandomForestClassifier as Model",
    (False, "linear"): "from sklearn.linear_model import Ridge as Model",
    (False, "boosting"): "from sklearn.ensemble import HistGradientBoostingRegressor as Model",
    (False, "forest"): "from sklearn.ensemble import RandomForestRegressor as Model",
}

TEMPLATE = '''"""Generated by the scripted random search."""

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
{imports}


def fit(fit_x, fit_y, feature_names):
    return make_pipeline(
        SimpleImputer(strategy={impute!r}, keep_empty_features=True),
        StandardScaler(),
        Model({arguments}),
    ).fit(fit_x, fit_y)


def predict(model, x, feature_names):
    return {prediction}
'''


class ScriptedBackend:
    """Random search over a fixed family of scikit-learn models. No language model.

    The comparator for an agent run: any search that selects on one validation score can
    overfit it, and this shows how much an ordinary one does under the same budget. It is
    not an estimate of what the agent adds, because an agent can write code outside any
    fixed family. Attempt `index` is a pure function of the study's seed and the index.
    """

    name = "scripted"

    def __init__(self, study: Study) -> None:
        self.study = study

    def propose(self, prompt: str, index: int, start_code: str) -> Proposal:
        rng = random.Random(f"{self.study.seed}-{index}")
        family = rng.choice(sorted(FAMILIES))
        chosen = {name: rng.choice(values) for name, values in FAMILIES[family].items()}
        rationale = f"{family}: " + ", ".join(f"{name}={value}" for name, value in chosen.items())
        impute = chosen.pop("impute", "median")
        binary = self.study.metric.binary
        if family == "linear":
            strength = chosen.pop("strength")
            chosen = {"C": strength, "max_iter": 3000} if binary else {"alpha": strength}
        else:
            chosen["random_state"] = 0
        code = TEMPLATE.format(
            imports=IMPORTS[binary, family], impute=impute,
            arguments=", ".join(f"{name}={value!r}" for name, value in chosen.items()),
            prediction="np.clip(model.predict_proba(x)[:, 1], 1e-6, 1 - 1e-6)" if binary else "model.predict(x)",
        )
        return Proposal(code, rationale)


def make_backend(name: str, study: Study, workdir: Path) -> Backend:
    if name == "headless":
        return HeadlessBackend(study, workdir)
    if name == "scripted":
        return ScriptedBackend(study)
    raise ValueError(f"unknown backend {name!r}")
