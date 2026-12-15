"""Command line: `autoresearch <command> <study.py> ...`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from autoresearch import agents, containers, final, loop, task
from autoresearch.evaluate import Evaluator, group_batches, static_check
from autoresearch.provenance import read_jsonl
from autoresearch.study import Study, load_study


def _print(value) -> None:
    print(json.dumps(value, indent=2))


def cmd_check(study: Study, args: argparse.Namespace) -> None:
    """Load the open partitions and report their shape. Reads no locked partition."""
    evaluator = Evaluator(study)
    for label, source in (("baseline", Path(study.baseline).read_text()), ("starting file", task.start_code(study))):
        if static_check(source):
            raise ValueError(f"the {label} fails the static check: {static_check(source)}")
    report = {}
    for name, cases in (("fit", evaluator.fit_cases), ("validation", evaluator.validation)):
        report[name] = {"cases": len(cases), "groups": len(np.unique(cases.groups)),
                        "strata": len(np.unique(cases.strata)), "share_missing": float(np.mean(np.isnan(cases.x)))}
    report["prediction_batches_per_candidate"] = len(group_batches(evaluator.validation.groups, study.seed))
    _print(report)


def cmd_task(study: Study, args: argparse.Namespace) -> None:
    print(task.task_text(study))
    print(task.features_csv(study))


def cmd_build(study: Study, args: argparse.Namespace) -> None:
    _print(containers.build_images(study))


def cmd_score(study: Study, args: argparse.Namespace) -> None:
    isolation = "process" if args.process else "docker"
    if args.process:
        print("process isolation is for development: this candidate can read and write your files", file=sys.stderr)
    else:
        containers.require_current(study, "runner")
    result = Evaluator(study).score(args.candidate, isolation)
    _print({"status": result.status, "score": result.score, "metric": study.metric.name, "detail": result.detail,
            "stderr": result.stderr[-1000:], "wall_seconds": round(result.wall_seconds, 1)})
    if result.status != "ok":
        raise SystemExit(1)


def cmd_run(study: Study, args: argparse.Namespace) -> None:
    attempts = loop.run(study, agents.make_backend(args.backend, study, args.workdir), args.workdir, rounds=args.rounds,
                        null_replicate=args.null, resume=args.resume)
    best = loop.selected(args.workdir)
    statuses = [a.status for a in attempts[1:]]
    _print({"attempts": len(statuses), "statuses": {s: statuses.count(s) for s in sorted(set(statuses))},
            "stopped": json.loads((args.workdir / "stopped.json").read_text())["reason"],
            "selected": best and {"attempt": best.index, "released": best.released, "rationale": best.rationale}})


def _selected_from(workdir: Path, null_replicate: int | None) -> Path:
    """A finished run's selected candidate, refusing a run on other labels or outside the container."""
    manifests = read_jsonl(workdir / "manifests.jsonl")
    if not manifests:
        raise ValueError(f"{workdir} holds no run")
    if manifests[0]["null_replicate"] != null_replicate:
        raise ValueError(f"{workdir} searched null replicate {manifests[0]['null_replicate']}, not {null_replicate}")
    if manifests[0]["isolation"] != "docker":
        raise ValueError(f"{workdir} was not scored in the runner container")
    best = loop.selected(workdir)
    if best is None:
        raise ValueError(f"nothing in {workdir} beat the starting file, so the run selected no candidate to score"
                         + ("" if null_replicate is None else "; report this replicate as no false claim"))
    loop.stored_losses(workdir, best)  # final scoring compares the refit with these
    return loop.candidate_path(workdir, best.index)


def _pairs(items: list[str]) -> dict[str, Path]:
    pairs = {}
    for item in items:
        name, _, path = item.partition("=")
        if not path or name in pairs:
            raise ValueError(f"expected a distinct NAME=PATH, got {item!r}")
        pairs[name] = Path(path)
    return pairs


def cmd_final(study: Study, args: argparse.Namespace) -> None:
    candidates = _pairs(args.candidate)
    for name, workdir in _pairs(args.run).items():
        if name in candidates:
            raise ValueError(f"two candidates are named {name!r}")
        candidates[name] = _selected_from(workdir, args.null)
    if not candidates:
        raise ValueError("name at least one candidate with --run or --candidate")
    _print(final.score_final(study, candidates, args.partition, args.null, args.accept_refit))


def cmd_acknowledge(study: Study, args: argparse.Namespace) -> None:
    _print(final.acknowledge(study, args.session, args.reason))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoresearch", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, function, summary: str) -> argparse.ArgumentParser:
        command = commands.add_parser(name, help=summary, description=summary)
        command.add_argument("study", type=Path, help="the Python file that defines `study`")
        command.set_defaults(function=function)
        return command

    add("check", cmd_check, "load the open partitions and report their shape")
    add("task", cmd_task, "print the text and feature definitions every agent session receives")
    add("build", cmd_build, "build the study's container images")

    score = add("score", cmd_score, "score one candidate file on validation")
    score.add_argument("candidate", type=Path)
    score.add_argument("--process", action="store_true", help="run without a container, for development only")

    run = add("run", cmd_run, "run a search")
    run.add_argument("--backend", choices=("headless", "scripted"), required=True)
    run.add_argument("--workdir", type=Path, required=True)
    run.add_argument("--rounds", type=int, help="attempts after the starting file (default: the study's max_rounds)")
    run.add_argument("--null", type=int, metavar="K", help="search null-label replicate K instead of the real outcomes")
    run.add_argument("--resume", action="store_true", help="continue the run this workdir holds")

    last = add("final", cmd_final, "score selected candidates and the baseline on a locked partition, once")
    last.add_argument("--partition", required=True, help="a locked partition, or `validation` to rehearse")
    last.add_argument("--run", action="append", default=[], metavar="NAME=WORKDIR", help="a run's selected candidate")
    last.add_argument("--candidate", action="append", default=[], metavar="NAME=PATH", help="a candidate file")
    last.add_argument("--null", type=int, metavar="K", help="score on null-label replicate K")
    last.add_argument("--accept-refit", action="store_true",
                      help="score a candidate whose refit differs from the model the search scored")

    release = add("acknowledge", cmd_acknowledge, "release the candidates of a session that wrote no output")
    release.add_argument("--session", required=True)
    release.add_argument("--reason", required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.function(load_study(args.study), args)
    except (ValueError, TypeError, FileNotFoundError, RuntimeError) as exc:
        raise SystemExit(f"autoresearch: {exc}") from exc


if __name__ == "__main__":
    main()
