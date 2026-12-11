"""A campaign: test cases drawn, run and recorded one after another until a budget runs out.

Test case i is one workflow with one input, and every decision in it is drawn from `Random(start_seed + i)`, so
any test case of a campaign can be drawn again alone.
"""

import os
import sys
import traceback
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
from random import Random
from time import monotonic

from ..artifacts import environment, revision, save_finding, write_json
from ..contracts import Invalid, use_ints
from ..execution import STALL_WINDOW, avoided, stalls
from ..generation import generate_program, meet_conditions, sample_inputs
from ..ir import Case, under
from ..runner import Runner, RunResult
from .diagnostics import Diagnostics


# --- What a campaign is asked to do -----------------------------------------------------------------------------------

@dataclass(frozen=True)
class Campaign:
    max_nodes: int = 15
    min_nodes: int = 1
    max_invocations: int = 1  # Calls per case on one built workflow.
    swarm: bool = True  # Draw each program from a random component subset.
    max_seconds: float | None = None  # Wall-clock budget.
    max_cases: int | None = None  # Case budget (attempts, including rejected generations).
    interval: float = 60.0  # Seconds between progress points.
    checkpoint: float = 3600.0  # Seconds between implementation coverage checkpoints.
    start_seed: int = 0  # The seed of attempt 0.
    first_attempt: int = 0  # The first attempt: a later one replays a campaign from there.
    min_invocations: int = 1
    resumes: bool = True  # Inputs may resume a call that fails resumably, up to twice.
    require_model: bool = False  # Every workflow contains a model node.

    def __post_init__(self):
        if not (type(self.min_invocations) is int and type(self.max_invocations) is int
                and 1 <= self.min_invocations <= self.max_invocations <= 5):
            raise ValueError("invocations must be integers satisfying 1 <= min_invocations <= max_invocations <= 5")
        if not (type(self.min_nodes) is int and type(self.max_nodes) is int and 0 < self.min_nodes <= self.max_nodes):
            raise ValueError("node bounds must be integers satisfying 0 < min_nodes <= max_nodes")
        if type(self.resumes) is not bool:
            raise ValueError("resumes must be boolean")


# --- The framework options of a test case -----------------------------------------------------------------------------

CURSORS: dict[tuple, tuple[int, int]] = {}  # Options -> the first case index of the cycle last used, and the cycle.


def options_for(options: dict[str, tuple], index: int) -> dict:
    """The native options of case `index`: the rows of pairwise covering arrays in turn, a fresh array per cycle, so
    every two values of two options meet within each cycle and different combinations across cycles."""
    key = tuple((name, tuple(values)) for name, values in sorted(options.items()))
    # Campaigns ask in order, so the search goes on from the cycle the last case was in.
    start, cycle = CURSORS.get(key, (0, 0))
    if index < start:
        start, cycle = 0, 0
    while index >= start + len(rows := pairwise(key, cycle)):
        start, cycle = start + len(rows), cycle + 1
    CURSORS[key] = start, cycle
    return dict(rows[index - start])


@lru_cache(maxsize=16)
def pairwise(options: tuple[tuple[str, tuple], ...], cycle: int = 0) -> tuple[dict, ...]:
    """Rows in which every value of every option, and every two values of two options, occur
    (a greedy covering array of strength two, in the style of AETG). Ties are broken at random,
    seeded by the cycle, so no value, the default included, is favoured."""
    rng = Random(f"pairwise:{cycle}")

    def covered(row):
        items = list(row.items())
        return {frozenset([item]) for item in items} | {frozenset(pair) for pair in combinations(items, 2)}
    columns = [[(key, value) for value in values] for key, values in options]
    uncovered = {frozenset([item]) for column in columns for item in column}
    uncovered |= {frozenset(pair) for left, right in combinations(columns, 2) for pair in product(left, right)}
    rows = []
    while uncovered:
        row = dict(rng.choice(sorted(uncovered, key=lambda items: sorted(map(repr, items)))))
        for key, values in rng.sample(options, len(options)):
            if key not in row:  # A value meeting the most uncovered combinations with the row so far.
                gains = [sum(frozenset(combination) in uncovered
                             for combination in ([(key, value)], *(((key, value), item) for item in row.items())))
                         for value in values]
                row[key] = rng.choice([value for value, gain in zip(values, gains) if gain == max(gains)])
        rows.append(dict(sorted(row.items())))
        uncovered -= covered(row)
    return tuple(rows) or ({},)


# --- What a campaign records ------------------------------------------------------------------------------------------

@dataclass
class Measurements:
    """Outcomes, findings and coverage of one campaign."""
    directory: Path
    implementation: object = None  # Optional CodeCoverage of the frameworks' source.
    diagnostics: Diagnostics = field(default_factory=Diagnostics)
    outcomes: dict[str, Counter] = field(default_factory=lambda: defaultdict(Counter))
    calls: Counter = field(default_factory=Counter)
    progress: list[dict] = field(default_factory=list)
    findings: dict[str, dict] = field(default_factory=dict)
    scenarios: dict[str, set] = field(default_factory=dict)  # The scenario files kept under each signature.
    harness_errors: list[dict] = field(default_factory=list)  # Defects of α-Smith itself, never verdicts.
    stopped: bool = False  # Stopped from outside before its budget ran out.
    attempted: int = 0
    rejected: int = 0  # Attempts whose generation was rejected.
    rejections: Counter = field(default_factory=Counter)  # Rejected generations, by reason.
    # Generation and runner wall time, including rejected cases.
    timings: Counter = field(default_factory=Counter)
    started: float = field(default_factory=monotonic)
    last_point: float = field(default_factory=monotonic)
    checkpoints: int = 0  # Implementation coverage checkpoints written to coverage/.
    unmeasured: list[int] = field(default_factory=list)  # Attempts that ran, yet returned no coverage measurement.
    setup: dict = field(default_factory=environment)  # The code and distributions the campaign started with.

    def __post_init__(self):
        if self.directory.exists() and any(self.directory.iterdir()):
            raise ValueError(f"a campaign writes to a new or empty directory, not {self.directory}")

    @property
    def cases(self) -> int:
        return sum(self.outcomes["verdict"].values())

    def elapsed(self) -> float:
        return monotonic() - self.started

    def environment(self) -> dict:
        """The setup the campaign started with, and the revision now if the code changed under it."""
        now = revision()
        return self.setup if now == self.setup["revision"] else {**self.setup, "revision_changed_to": now}

    def exhausted(self, config: Campaign) -> bool:
        return ((config.max_seconds is not None and self.elapsed() >= config.max_seconds)
                or (config.max_cases is not None and self.attempted - config.first_attempt >= config.max_cases))

    def add(self, program, result: RunResult):
        if result.measured is False:
            self.unmeasured.append(self.attempted - 1)
        self.calls[len(result.case.inputs.calls)] += 1
        self.outcomes["verdict"][result.decision.verdict] += 1
        self.outcomes["native"].update(value.status for value in result.natives.values())
        if result.reference is not None:
            self.outcomes["reference"][result.reference.status] += 1
        self.outcomes["reference_differential"].update(result.decision.reference_differential.values())
        self.outcomes["framework_differential"].update(result.decision.framework_differential.values())
        self.outcomes["checks"]["+".join(result.checks) or "none"] += 1
        self.diagnostics.add(program, result)
        saved = save_finding(result, self.directory)
        if saved is not None:
            digest, path = saved
            finding = self.findings.setdefault(digest, {"verdict": result.decision.verdict, "first_artifact": str(path),
                                                        "first_seen_s": self.elapsed(), "first_case": self.cases,
                                                        "cases": 0})
            finding["cases"] += 1
            self.scenarios.setdefault(digest, set()).add(path.name)
            finding["scenarios"] = len(self.scenarios[digest])

    def buckets(self) -> dict[str, int]:
        """Signature buckets per verdict; a bucket is a coarse class, not a distinct bug."""
        return {f"{verdict}_buckets": sum(1 for finding in self.findings.values() if finding["verdict"] == verdict)
                for verdict in ("finding", "hang", "crash")}

    def point(self, runner: Runner, config: Campaign, *, force=False) -> dict | None:
        """Record a progress point and refresh summary.json every `interval` seconds (or now, finally)."""
        if not force and monotonic() - self.last_point < config.interval:
            return None
        self.last_point = monotonic()
        self.progress.append({"elapsed_s": self.elapsed(), "attempted": self.attempted, "cases": self.cases,
                              **self.buckets()})
        if self.implementation is not None:
            self.progress[-1]["implementation"] = self.implementation.snapshot()
            if force or self.elapsed() >= (self.checkpoints + 1) * config.checkpoint:
                self.checkpoints += 1
                write_json(self.directory / "coverage" / f"{self.checkpoints:03d}.json",
                           {"elapsed_s": self.elapsed(), "cases": self.cases,
                            "files": self.implementation.checkpoint()})
        return self.report(runner, config, final=force)

    def report(self, runner: Runner, config: Campaign, *, final=False) -> dict:
        summary = {
            "budget": asdict(config), "timeout_s": runner.timeout,
            "hang_oracle": runner.hang_oracle,
            "confirmation_share": runner.confirmation_share if runner.hang_oracle else None,
            "stall_window_s": runner.stall_window or min(STALL_WINDOW, runner.timeout / 2),  # Of first native runs.
            "unconfirmed_suspects": runner.workers.unconfirmed if runner.workers else 0,
            "recurring_stalls": runner.workers.recurring if runner.workers else 0,
            "confirmation_s": runner.workers.confirming if runner.workers else 0.0,
            "versions": {backend.name: backend.version for backend in runner.backends}, "environment": self.environment(),
            "conditions": sorted({item.name for spec in runner.registry.values() for item in spec.conditions}),
            "avoided": sorted(issue for backend in runner.backends for issue in avoided(backend)),
            "duration_s": self.elapsed(), "final": final,
            "generation": {"attempted": self.attempted, "rejected": self.rejected},
            "generation_rejections": dict(self.rejections), "timing_s": dict(self.timings),
            "cases": self.cases, **self.buckets(), "harness_errors": self.harness_errors, "stopped": self.stopped,
            # Judged observations; performed executions add repetitions of suspects and of lost workers.
            "executions": {"judged": (judged := sum(self.outcomes["native"].values())),
                           "performed": runner.workers.executions if runner.workers else judged},
            "worker_incidents": runner.workers.incidents if runner.workers else [],
            "calls_per_case": dict(sorted(self.calls.items())),
            "outcomes": {name: dict(counts) for name, counts in self.outcomes.items()},
            "diagnostics": self.diagnostics.summary(),
            "progress": self.progress, "findings": self.findings,
        }
        if self.implementation is not None:  # Coverage is complete if every attempt that ran was measured.
            summary["measurement"] = {"complete": not self.unmeasured, "unmeasured_attempts": self.unmeasured}
        if final and self.implementation is not None:
            summary["implementation"] = self.implementation.snapshot(detail=True)
        write_json(self.directory / "summary.json", summary)
        return summary


# --- One test case: drawn, run and recorded ---------------------------------------------------------------------------

REDRAWS = 20  # Workflows drawn again at most where every framework could only stall on a known defect.


def draw_case(runner: Runner, config: Campaign, rng, index: int) -> Case:
    """Test case `index`, every decision drawn from `rng`. A workflow is built under the inference rules with its
    frameworks' specific conditions in force, which every node meets as it is built, and its input resumes a
    failed call only where the conditions allow it. Values are drawn, and then the case's reference evaluated,
    within the runner's integers, whatever runner the process built since."""
    use_ints(runner.ints)
    free, options = under(runner.registry, frozenset()), options_for(runner.options, index)
    for _ in range(REDRAWS + 1):
        program = generate_program(runner.registry, rng, config.max_nodes, config.min_nodes,
                                   swarmed=config.swarm, need="model" if config.require_model else None)
        inputs = sample_inputs(program, free, rng, config.max_invocations,
                               min_calls=config.min_invocations, resuming=config.resumes)
        case = meet_conditions(Case(program, replace(inputs, config=options)), runner.registry)
        # A known deadlock spends a stall window and a confirmation on a case and shows nothing else, so
        # where every framework would deadlock, the configuration is kept and a program is drawn again.
        if not all(stalls(backend, case) for backend in runner.backends):
            break
    return case


def explore(runner: Runner, config: Campaign, measurements: Measurements, rng):
    """Generate one case from `rng`, run it and record it. A defect of the harness itself is recorded with its
    attempt (and its case, once there is one) and the campaign goes on. A case that was not recorded, because the
    harness failed or the campaign was stopped while it ran, left no measurement that counts, whatever it executed."""
    index, measurements.attempted = measurements.attempted, measurements.attempted + 1
    case, recorded = None, False
    try:
        try:
            started = monotonic()
            try:
                case = draw_case(runner, config, rng, index)
            finally:
                measurements.timings["generation"] += monotonic() - started
        except Invalid as rejected:
            measurements.rejected += 1
            measurements.rejections[str(rejected)] += 1
        else:
            started = monotonic()
            try:
                result = runner.run(case)
            finally:
                measurements.timings["execution"] += monotonic() - started
            measurements.add(case.program, result)
            recorded = True
    except Exception:
        measurements.harness_errors.append({"attempt": index, "case": case and case.to_dict(),
                                            "error": traceback.format_exc()})
    finally:
        if (case is not None and not recorded and measurements.implementation is not None
                and index not in measurements.unmeasured):
            measurements.unmeasured.append(index)


# --- The campaign -----------------------------------------------------------------------------------------------------

@contextmanager
def diverted(sink: Path):
    """Standard error into a file for a while, also of the processes started meanwhile: what the frameworks print as
    a campaign runs them, warnings and the errors of abandoned tasks, belongs to its record, not to its result.
    Yields the stream that standard error was, for what the campaign itself says meanwhile."""
    sys.stderr.flush()
    terminal = os.dup(2)
    with open(sink, "ab") as file:
        os.dup2(file.fileno(), 2)
    try:
        with open(terminal, "w", closefd=False) as stream:
            yield stream
    finally:
        sys.stderr.flush()
        os.dup2(terminal, 2)
        os.close(terminal)


def run_campaign(runner: Runner, config: Campaign, directory: Path, progress=None) -> dict:
    """Attempt i draws its decisions from Random(start_seed + i). `progress`, if given, puts the summary of each
    progress point in a line, which goes to the standard error that the campaign started with."""
    if config.max_seconds is None and config.max_cases is None:
        raise ValueError("a campaign needs max_seconds or max_cases")
    measurements = Measurements(directory, implementation=runner.meter)
    measurements.attempted = config.first_attempt
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with diverted(directory / "stderr.log") as terminal:
            while not measurements.exhausted(config):
                explore(runner, config, measurements, Random(config.start_seed + measurements.attempted))
                if (summary := measurements.point(runner, config)) and progress:
                    print(progress(summary), file=terminal, flush=True)
    except KeyboardInterrupt:  # Stopped from outside (SIGINT, or SIGTERM through the CLI): record how far it got.
        measurements.stopped = True
    finally:
        try:
            summary = measurements.point(runner, config, force=True)
        finally:
            runner.close()
    return summary
