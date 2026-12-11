from __future__ import annotations

import argparse
import hashlib
import json
import math
import signal
import sys
from pathlib import Path

from .analysis import analyze
from .artifacts import condense, dumps, environment, load, save_finding
from .backends.catalog import PROJECTS, mappings, select
from .backends.reference import ReferenceBackend
from .contracts import Invalid
from .coverage import KINDS, meter
from .execution import avoids
from .export import observed, written
from .fuzzing.campaign import Campaign, run_campaign
from .generation import generate
from .ir import under
from .runner import Runner, RunResult
from .specs.core import REGISTRY


def add_command(commands, name, help):
    parser = commands.add_parser(name, help=help)
    parser.add_argument("projects", nargs="+", choices=tuple(PROJECTS),
                        help="one framework, or several to compare on their common components")
    parser.add_argument("--conditions", action=argparse.BooleanOptionalAction, default=True,
                        help="apply the framework-specific conditions; off, every well-formed test runs")
    parser.add_argument("--avoid", nargs="+", default=["all"], metavar="DEFECT",
                        help="the known defects of the frameworks to steer test cases away from: all (the default), "
                             "none, or their issues, as the catalog command lists them")
    return parser


def campaign_options(parser):
    """The options of a campaign."""
    parser.add_argument("--max-nodes", type=int, default=15)
    parser.add_argument("--min-nodes", type=int, default=1)
    parser.add_argument("--max-invocations", type=int, default=1, help="calls per case on one built workflow (1--5)")
    parser.add_argument("--min-invocations", type=int, default=1,
                        help="minimum calls; set equal to the maximum for a fixed budget")
    parser.add_argument("--swarm", action=argparse.BooleanOptionalAction, default=True,
                        help="draw each program from a random component subset")
    parser.add_argument("--resumes", action=argparse.BooleanOptionalAction, default=True,
                        help="let inputs resume a call that failed resumably, as an application continues a failed run")
    parser.add_argument("--require-model", action=argparse.BooleanOptionalAction, default=False,
                        help="every workflow contains a model node")
    parser.add_argument("--coverage", choices=KINDS,
                        help="measure what the test cases cover of the frameworks' code: statements and branches, "
                             "or edges in their calling contexts; requires the measurement extra")
    parser.add_argument("--max-seconds", type=float, help="wall-clock budget for the campaign")
    parser.add_argument("--max-cases", type=int, help="case budget for the campaign")
    parser.add_argument("--interval", type=float, default=60,
                        help="seconds between progress points, each a line on standard error and a refresh of "
                             "summary.json")
    parser.add_argument("--checkpoint", type=float, default=3600,
                        help="seconds between checkpoints of the statements and branches newly covered, "
                             "with --coverage statements")
    parser.add_argument("--timeout", type=float, default=5, help="per-execution budget in seconds")
    parser.add_argument("--hang-oracle", action=argparse.BooleanOptionalAction, default=True,
                        help="repeat a stalled or timed-out execution in a fresh worker; a repeated stall is a hang")
    parser.add_argument("--confirmation-share", type=float, default=0.25,
                        help="the most of the campaign's time those repetitions may take; "
                             "later suspects stay inconclusive")
    parser.add_argument("--stall-window", type=float,
                        help="seconds without CPU progress that make a first native execution stalled, "
                             "shorter than the timeout (default: 2, at most half the timeout)")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Spec-driven workflow correctness fuzzer")
    parser.add_argument("--corpus", type=Path, default=Path("corpus"))
    commands = parser.add_subparsers(dest="command", required=True)
    add_command(commands, "catalog", "list executable components and native options")
    gen = add_command(commands, "generate", "print a generated case and its inferred contracts")
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--max-nodes", type=int, default=15)
    gen.add_argument("--min-nodes", type=int, default=1)
    run = add_command(commands, "run", "a campaign: case i draws every decision from seed start_seed + i; "
                      "it ends with its report, condensed.tsv")
    campaign_options(run)
    run.add_argument("--start-seed", type=int, default=0)
    run.add_argument("--first-attempt", type=int, default=0,
                     help="start at this attempt, whose decisions come from start_seed + attempt, to replay a "
                          "part of a campaign; --max-cases then counts the attempts from it")
    replay = add_command(commands, "replay", "replay a saved finding or case")
    replay.add_argument("artifact", type=Path)
    replay.add_argument("--timeout", type=float, default=5)
    export = add_command(commands, "export", "write a saved test case as an application of the framework")
    export.add_argument("artifact", type=Path)
    export.add_argument("--out", type=Path, required=True, help="the application's file")
    export.add_argument("--timeout", type=float, default=5)
    condensed = commands.add_parser("condense", help="write a campaign's report again, as condensed.tsv: of each "
                                    "signature, the first test case met and others drawn at random")
    condensed.add_argument("--seed", type=int, default=0)
    condensed.add_argument("--keep", type=int, default=3, help="test cases kept of each signature")
    measure = add_command(commands, "coverage", "measure what saved test cases cover of the frameworks' code")
    measure.add_argument("--kind", choices=KINDS, required=True)
    measure.add_argument("--tests", type=Path, nargs="+", required=True, help="saved test cases, run in this order")
    measure.add_argument("--timeout", type=float, default=120,
                         help="per-execution budget in seconds, which alone stops a measured execution")
    args = parser.parse_args(argv)
    if hasattr(args, "timeout") and not 0 < args.timeout < math.inf:
        parser.error("timeout must be positive and finite")
    if args.command == "run":
        if args.max_seconds is None and args.max_cases is None:
            parser.error("set --max-seconds or --max-cases")
        if not all(0 < value < math.inf for value in (args.max_seconds, args.max_cases, args.interval)
                   if value is not None):
            parser.error("budgets and the interval must be positive and finite")
    if args.command == "condense":
        if args.keep < 1:
            parser.error("keep at least one test case of each signature")
        print(dumps({"condensed": len(condense(args.corpus, args.seed, args.keep)), "list": str(args.corpus / "condensed.tsv")}))
        return 0
    projects = tuple(args.projects)
    try:
        backends, registry = select(projects, REGISTRY)
        if not args.conditions:  # No condition in force: generation and inputs meet the inference rules alone.
            registry = under(registry, frozenset())
        known = {defect.issue for backend in backends for defect in getattr(backend, "defects", ())}
        if args.avoid != ["all"]:
            chosen = frozenset(args.avoid) - {"none"}
            if not chosen <= known:
                parser.error(f"unknown defects: {sorted(chosen - known)}; known: {sorted(known)}")
            for backend in backends:
                backend.avoid = chosen
        failed, note = False, None
        if args.command == "catalog":
            result = {backend.name: {
                "options": backend.options,
                "defects": {defect.issue: {"summary": defect.summary, "fixed_in": defect.fixed_in,
                                           "avoided": avoids(backend, defect.issue)}
                            for defect in getattr(backend, "defects", ())},
                "ops": {name: {"native": native, "parameters": list(registry[name].params),
                               "arity": registry[name].arity, "replies": registry[name].reply is not None,
                               "cacheable": registry[name].cacheable}
                        for name, native in mappings(backend, registry).items()}}
                for backend in backends}
        elif args.command == "generate":
            case = generate(registry, args.seed, args.max_nodes, args.min_nodes)
            info = analyze(case, registry)
            result = {"case": case.to_dict(), "contract": info.contract.to_dict(), "final_schema": info.final_schema,
                      "node_contracts": {uid: c.to_dict() for uid, c in info.node_contracts.items()}}
        elif args.command == "replay":
            checked = Runner(registry, backends, ReferenceBackend(), args.timeout, isolated=True).run(load(args.artifact))
            result = checked.to_dict()
            saved = save_finding(checked, args.corpus)
            if saved is not None:
                result["artifact"] = str(saved[1])
            failed, note = checked.decision.verdict != "passed", brief(checked)
        elif args.command == "export":
            runner = Runner(registry, backends, ReferenceBackend(), args.timeout, hang_oracle=False)
            try:
                result = written(runner, load(args.artifact), registry)
            finally:
                runner.close()
            args.out.write_text(result.pop("application"))
        elif args.command == "coverage":
            result = measured(Runner(registry, backends, ReferenceBackend(), args.timeout,
                                     meter=meter(projects, args.kind), stall_window=math.inf), args.tests)
            failed = not result["complete"]
        else:
            config = Campaign(
                max_nodes=args.max_nodes, min_nodes=args.min_nodes, max_invocations=args.max_invocations,
                min_invocations=args.min_invocations, resumes=args.resumes,
                require_model=args.require_model,
                swarm=args.swarm, max_seconds=args.max_seconds,
                max_cases=args.max_cases, interval=args.interval, checkpoint=args.checkpoint, start_seed=args.start_seed,
                first_attempt=args.first_attempt)
            runner = Runner(registry, backends, ReferenceBackend(), args.timeout, isolated=True,
                            meter=meter(projects, args.coverage) if args.coverage else None,
                            hang_oracle=args.hang_oracle, confirmation_share=args.confirmation_share,
                            stall_window=args.stall_window)
            # A campaign started in the background by a non-interactive shell inherits SIGINT ignored;
            # SIGINT and SIGTERM both stop it here, and it still writes its final summary.
            for stop in (signal.SIGINT, signal.SIGTERM):
                signal.signal(stop, stopping)
            summary = run_campaign(runner, config, args.corpus, progress)
            failed = exit_code(summary)
            if summary["harness_errors"]:
                note = f"errors of α-Smith itself: {len(summary['harness_errors'])}, see harness_errors in summary.json"
            # A campaign ends with its report; summary.json holds everything else that it recorded.
            result = {**counts(summary), "reported": len(condense(args.corpus, 0)),
                      "report": str(args.corpus / "condensed.tsv"), "summary": str(args.corpus / "summary.json")}
    except ImportError as exc:
        parser.error(f"install the selected framework or measurement extra: {exc}")
    except (Invalid, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(dumps(result))
    if note:
        print(note, file=sys.stderr)
    return int(failed)


def measured(runner: Runner, tests: list[Path]) -> dict:
    """The coverage of the test cases, each run once and stopped by its budget alone. The result says of each test
    case what it is (its file's digest), how its native executions ended and whether they returned a measurement,
    and names the environment measured in. It is complete if every test case was measured: one that is not a valid
    input, or whose worker returned no measurement, is missing and adds nothing. A finding is no failure of the
    measurement."""
    rows = []
    try:
        for path in tests:
            result = runner.run(load(path))
            rows.append({"test": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                         "verdict": result.decision.verdict, "measured": bool(result.measured),
                         "statuses": sorted({observation.status for observation in result.natives.values()})})
    finally:
        runner.close()
    missing = [row["test"] for row in rows if not row["measured"]]
    return {"tests": rows, "missing": missing, "complete": not missing, "timeout": runner.timeout,
            "environment": environment(), "coverage": runner.meter.snapshot(detail=True)}


def brief(checked: RunResult) -> str:
    """A replay's verdict for a reader, below its full record: for each framework whose run departs from the
    reference, the check that the run fails, the exception that it raises, its hang, or what it observed beside
    what the reference gives."""
    decision, lines = checked.decision, [f"verdict: {checked.decision.verdict}"]
    for name, native in checked.natives.items():
        difference = decision.reference_differential.get(name, "")
        message = native.error and " ".join(native.error.message.split())
        if message and name in decision.contract_violations:
            lines.append(f"{name} fails a check: {message}")
        elif message and name in decision.crashes:
            lines.append(f"{name} raises {native.error.exception}: {message}")
        elif name in decision.hangs:
            lines.append(f"{name} hangs")
        elif difference.endswith("mismatch"):
            lines += [f"{name}: {difference}", f"observed: {json.dumps(observed(native))}",
                      f"expected: {json.dumps(observed(checked.reference))}"]
    return "\n".join(lines)


def stopping(signum, frame):
    raise KeyboardInterrupt


def counts(summary: dict) -> dict:
    """How far a campaign is: the test cases run, their verdicts and the signatures of the failing ones."""
    return {"test_cases": summary["cases"], "verdicts": summary["outcomes"]["verdict"],
            "signatures": len(summary["findings"])}


def progress(summary: dict) -> str:
    """A progress point of a campaign in one line: the time and the counts so far."""
    return json.dumps({"elapsed_s": round(summary["duration_s"]), **counts(summary)}, sort_keys=True)


def exit_code(summary) -> int:
    """3 if α-Smith itself failed on some case, else 1 if any verdict is not passed, else 0."""
    if summary["harness_errors"]:
        return 3
    return int(any(count for verdict, count in summary["outcomes"]["verdict"].items() if verdict != "passed"))


if __name__ == "__main__":
    raise SystemExit(main())
