"""One execution of a test case within a time budget, and the observation it leaves.

`observe` runs a test case on an executor (the reference or a framework's backend) and returns an `Observation`:
how the execution ended, the calls' outputs, the call that failed and the program failures behind it, the final
heap and the replies each node consumed. These are the paper's (theta, o, j, e, h, kappa). An observation is
checked against the workflow's contract here, and compared with the reference's in `oracles.py`.

In order: what an execution works on, what an executor is, the observation, the budget, how an exception is
classified, and `observe`.
"""

from __future__ import annotations

import asyncio
import gc
import signal
import sys
import threading
import traceback
from collections import Counter, deque
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass, field, fields
from math import isfinite
from pathlib import Path
from time import monotonic, process_time
from typing import Any, Literal, Protocol

from .analysis import Analysis
from .contracts import Heap, OutOfRange, SchemaViolation, failure_effects, matches, require
from .events import Event, Trace
from .ir import Case, Registry, State
from .protocol import Monitor


# --- What an execution works on ---------------------------------------------------------------------------------------

Status = Literal["ok", "declared_failure", "unexpected_exception", "schema_violation", "out_of_range",
                 "stalled", "timeout"]
SUSPECT = frozenset({"timeout", "stalled"})  # Statuses that prove nothing alone; `isolation` repeats them.


class Replies:
    """A node's k-th interaction with its environment (pause, model run, flaky execution) receives
    its k-th reply, cycling over all calls. A reply is consumed when it is delivered to the program:
    a pause's answer and a flaky outcome at once, a model's script when the run returns its answer,
    so a run interrupted and redone before returning reuses it. `seen` counts the delivered replies."""

    def __init__(self, replies: dict[str, tuple[Any, ...]]):
        self.replies, self.seen = replies, Counter()

    def upcoming(self, uid: str) -> Any:
        values = self.replies[uid]
        return values[self.seen[uid] % len(values)]

    def delivered(self, uid: str):
        self.seen[uid] += 1

    def next(self, uid: str) -> Any:
        """A reply delivered at once."""
        value = self.upcoming(uid)
        self.delivered(uid)
        return value


@dataclass
class ExecutionContext:
    """Durable call prefix and heap observation, including exceptional returns."""

    trace: Trace = field(default_factory=Trace)
    heap: Heap = field(default_factory=dict)
    replies: Replies = field(default_factory=lambda: Replies({}))  # The environment's replies to this execution.
    outputs: list[State] = field(default_factory=list)
    failed_call: int | None = None
    read_heap: Callable[[], Heap] | None = None
    config: dict[str, Any] = field(default_factory=dict)  # The options the execution actually used.

    @contextmanager
    def call(self, index: int):
        try:
            with self.trace.call(index):
                yield
        except BaseException:
            self.failed_call = index
            raise

    def record(self, output: State):
        if not isinstance(output, dict):
            raise SchemaViolation("an invocation must return a state mapping")
        self.outputs.append(dict(output))


# --- What an executor is: the reference, or a framework's backend -----------------------------------------------------

Options = dict[str, tuple[Any, ...]]  # Native build/run option -> allowed values; the first is the default.


class Executor(Protocol):
    name: str

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[State]: ...


class Backend(Executor, Protocol):
    version: str  # Installed framework version, recorded with every report.
    options: Options  # Semantics-preserving choices of native path, sampled as inputs.

    def effective(self, case: Case) -> dict[str, Any]: ...  # The options a case runs with.

    def check_registry(self, registry: Registry): ...

    # Optional: `defects`, the known defects of the framework, and `avoid`, the issues of those a campaign steers
    # test cases away from (None: all of them); see `Defect`.


@dataclass(frozen=True)
class Defect:
    """A known defect of a framework: a bug that is reported upstream and not fixed yet.

    Such a bug keeps firing: every test case that reaches it ends there, and whatever else the test case could have
    revealed stays hidden. So while the defect stands, a campaign steers test cases away from what triggers it. The
    code that does so asks `avoids` by the defect's issue, at the place where the trigger arises, and is all the
    code to remove once the defect is fixed (the practice of SQLancer's per-system `Bugs` classes).
    """

    issue: str  # The upstream issue, as repository#number.
    summary: str  # What triggers the defect, and what a campaign does instead.
    fixed_in: str | None = None  # The framework version that fixes it; from that version on it is avoided no more.
    stalls: Callable[[Any, Case], bool] | None = None  # Whether a test case could only stall on it: drawn again.


def released(version: str) -> tuple[int, ...]:
    """A version's numbers, to compare releases."""
    return tuple(int(part) for part in version.split(".") if part.isdigit())


def avoids(backend, issue: str) -> bool:
    """Whether the backend steers test cases away from a known defect: the defect stands in the installed version
    of the framework, and the campaign avoids it."""
    defect = next(item for item in backend.defects if item.issue == issue)
    standing = defect.fixed_in is None or released(backend.version) < released(defect.fixed_in)
    return standing and (backend.avoid is None or issue in backend.avoid)


def avoided(backend) -> list[str]:
    """The known defects that the backend steers test cases away from."""
    return [defect.issue for defect in getattr(backend, "defects", ()) if avoids(backend, defect.issue)]


def stalls(backend, case: Case) -> bool:
    """Whether a test case could only stall on a known defect that the backend avoids."""
    return any(defect.stalls is not None and avoids(backend, defect.issue) and defect.stalls(backend, case)
               for defect in getattr(backend, "defects", ()))

    # Optional, probed by isolated workers (isolation.py): `warm()` sets up what the framework builds on its first
    # run, outside every budget; `abandoned() -> bool` reports work an execution left running that only a fresh
    # worker is rid of, after a bounded wait, and retires the worker once its verdict is sent.


class Reference(Executor, Protocol):
    def check_registry(self, registry: Registry): ...


def check_config(config: dict[str, Any], options: Options) -> None:
    for key, value in config.items():
        require(key in options, f"unknown option: {key}")
        require(any(type(value) is type(v) and value == v for v in options[key]), f"invalid option value: {key}")


def settings(case: Case, options: Options) -> dict[str, Any]:
    """A backend's option values for one case, defaulting omitted options."""
    return {key: case.inputs.config.get(key, values[0]) for key, values in options.items()}


# --- The observation: what one execution leaves to judge --------------------------------------------------------------

@dataclass(frozen=True)
class Failure:
    exception: str
    message: str
    stack: str
    frames: list[tuple[str, str, int]]


@dataclass
class Observation:
    status: Status
    outputs: list[State] = field(default_factory=list)
    effects: list[str] = field(default_factory=list)
    error: Failure | None = None
    events: list[Event] = field(default_factory=list)
    heap: Heap = field(default_factory=dict)
    replies: dict[str, int] = field(default_factory=dict)  # Replies each node consumed from its environment.
    failed_call: int | None = None
    config: dict[str, Any] = field(default_factory=dict)  # Effective native options.
    # Outcomes of the attempts before this one, in order: "timeout" or "stalled" (suspect), "lost" (worker died).
    earlier: tuple[str, ...] = ()
    waits: list[tuple[str, str]] = field(default_factory=list)  # Where a stalled execution waited (`waiting`).

    def to_dict(self):
        # Export records without recursively copying malformed payloads; the JSON boundary handles cycles.
        result = {**vars(self), "error": asdict(self.error) if self.error else None,
                  "events": [{item.name: getattr(event, item.name) for item in fields(event)} for event in self.events]}
        result["heap"] = [{"address": list(address), "value": value}
                          for address, value in sorted(self.heap.items())]
        return result


# --- The budget: a deadline, and a check that the execution still makes progress --------------------------------------

class BudgetExceeded(BaseException):
    pass


class Stalled(BudgetExceeded):
    """No thread of the process used CPU for a while: every one of them is waiting.

    This alone only makes an execution suspect (a loaded machine or a wait on storage can
    look the same); `isolation` repeats it with a long budget in a fresh process.
    """


TICK = 0.5  # Seconds between budget checks.
# Source directories of measurement instrumentation. An expiry raised inside it could leave its
# locks held (between an acquire and the try that releases it), so it waits for the next tick.
SHIELDED: list[str] = []
STALL_WINDOW = 2.0  # Seconds without CPU progress that make a stall, at most half the budget, by default.
STALL_CPU = 0.01  # CPU seconds per wall second below which the process made no progress.
# CPU seconds of the child processes a backend runs its framework in, which count as the execution's progress.
CHILD_CPU: list[Callable[[], float]] = []


@contextmanager
def budget(seconds, stall=None):
    """Raise BudgetExceeded after `seconds`, or Stalled after `stall` seconds without CPU progress.

    Yields the expiry, once there is one, so that a caller judging an exception the body raised
    knows the budget ran out even if framework code replaced the expiry with an unrelated error."""
    if not isfinite(seconds) or seconds <= 0:
        raise ValueError("timeout must be positive and finite")
    if not hasattr(signal, "setitimer"):
        raise RuntimeError("execution budgets currently require POSIX setitimer")
    window, started = stall or min(STALL_WINDOW, seconds / 2), monotonic()
    progress = lambda: process_time() + sum(clock() for clock in CHILD_CPU)
    samples, expiry = deque([(started, progress())]), []

    def check(signum, frame):
        now, cpu = monotonic(), progress()
        if not expiry:
            while len(samples) > 1 and samples[1][0] <= now - window:
                samples.popleft()
            then, cpu_then = samples[0]
            if now - started >= seconds:
                expiry.append(BudgetExceeded("execution budget exhausted"))
            elif now - then >= window and cpu - cpu_then < STALL_CPU * (now - then):
                stalled = Stalled(f"no CPU progress for {now - then:.1f} s")
                try:
                    stalled.waits = waiting(frame)
                except Exception:  # Where it waited is evidence, never a reason to lose the stall.
                    stalled.waits = []
                expiry.append(stalled)
            samples.append((now, cpu))
        # An expiry repeats on every later tick: a single one may be swallowed (by a finalizer,
        # a weakref callback or framework code catching BaseException), and a swallowed expiry
        # would leave the execution without any deadline.
        if expiry and not (frame and frame.f_code.co_filename.startswith(tuple(SHIELDED))):
            raise type(expiry[0])(*expiry[0].args)

    previous_handler = signal.signal(signal.SIGALRM, check)
    previous_timer = signal.setitimer(signal.ITIMER_REAL, min(TICK, seconds), TICK)
    try:
        yield expiry
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        # A tick already sent may still be on its way to another thread, which would take it after this point:
        # under the default action it would end the process. Python-level handlers (including Atheris's) are
        # restored; any other disposition becomes SIG_IGN, which also discards an alarm still pending (POSIX).
        signal.signal(signal.SIGALRM, previous_handler if callable(previous_handler) else signal.SIG_IGN)
        if previous_timer[0] > 0:
            remaining = max(0.000001, previous_timer[0] - (monotonic() - started))
            signal.setitimer(signal.ITIMER_REAL, remaining, previous_timer[1])
    # The body may have swallowed every expiry and returned before the next tick.
    if expiry:
        raise type(expiry[0])(*expiry[0].args)


FRAMES, AWAITS = ("cr_frame", "gi_frame", "ag_frame"), ("cr_await", "gi_yieldfrom", "ag_await")


def waiting(interrupted) -> list[tuple[str, str]]:
    """Where every thread and every task of a stalled process waits: the innermost frame of each stack
    in a package (a framework's or α-Smith's), as file and function. Stacks only in the standard
    library, such as idle pool workers, wait for work, not for the execution. The calling thread is
    the one the stall check interrupted."""
    def innermost(frames):
        for frame in frames:
            if {"site-packages", "agentsmith"} & set(Path(frame.f_code.co_filename).parts):
                return located(frame.f_code.co_filename), frame.f_code.co_name
        return None

    def stack(frame):
        while frame is not None:
            yield frame
            frame = frame.f_back

    def awaiting(task):  # A suspended task's stack holds only its outermost coroutine.
        awaited, seen = task.get_coro(), set()
        while awaited is not None and id(awaited) not in seen:
            seen.add(id(awaited))
            if not any(hasattr(awaited, name) for name in FRAMES):  # An async generator's step, or a wrapper:
                driven = gc.get_referents(awaited)  # what it drives, a frame's owner or another step.
                awaited = next((item for item in driven if any(hasattr(item, name) for name in FRAMES)),
                               next((item for item in driven if hasattr(item, "send") and hasattr(item, "throw")), None))
                continue
            yield next(getattr(awaited, name) for name in FRAMES if hasattr(awaited, name))
            awaited = next((getattr(awaited, name) for name in AWAITS if hasattr(awaited, name)), None)
    found, loops = set(), set()
    for ident, frame in sys._current_frames().items():
        frames = list(stack(interrupted if ident == threading.get_ident() else frame))
        loops.update(item.f_locals["self"] for item in frames if item.f_code.co_name == "_run_once"
                     and isinstance(item.f_locals.get("self"), asyncio.AbstractEventLoop))
        found.add(innermost(frames))
    for loop in loops:  # A task waits in its innermost awaiting coroutine.
        found.update(innermost(reversed([frame for frame in awaiting(task) if frame]))
                     for task in asyncio.all_tasks(loop))
    return sorted(found - {None})


# --- How an exception is classified -----------------------------------------------------------------------------------

def cause(exc: BaseException | None, kind: type[BaseException]) -> BaseException | None:
    """An exception of `kind` behind `exc`, even if a task group or a framework error wraps it.

    Causes, contexts and group members form a graph that may contain cycles, so each
    exception is visited once.
    """
    pending, seen = [exc], set()
    while pending:
        current = pending.pop(0)
        if current is None or id(current) in seen:
            continue
        if isinstance(current, kind):
            return current
        seen.add(id(current))
        pending.extend(current.exceptions if isinstance(current, BaseExceptionGroup) else ())
        pending.append(current.__cause__ or current.__context__)
    return None


def expired(exc: BaseException | None) -> BudgetExceeded | None:
    return cause(exc, BudgetExceeded)


def outcome(expiry: BudgetExceeded) -> Status:
    return "stalled" if isinstance(expiry, Stalled) else "timeout"


def located(filename: str) -> str:
    """A frame's file within its package (langgraph/pregel/_loop.py, agentsmith/backends/adk/dynamic.py),
    so that a raise in α-Smith's own code is told apart from one in a framework."""
    parts = Path(filename).parts
    for anchor in ("site-packages", "agentsmith"):
        if anchor in parts:
            index = len(parts) - 1 - parts[::-1].index(anchor)
            return "/".join(parts[index + (anchor == "site-packages"):])
    return Path(filename).name


def failure(exc: BaseException) -> Failure:
    frames = traceback.extract_tb(exc.__traceback__)
    return Failure(f"{type(exc).__module__}.{type(exc).__qualname__}", str(exc), traceback.format_exc(),
                   [(located(frame.filename), frame.name, frame.lineno) for frame in frames[-4:]])


def classified(exc: BaseException, raises: frozenset) -> tuple[Status, frozenset | None]:
    """An exception's status: our own range and schema checks are recognized even when a framework
    wraps or groups them; a program failure is declared if the program lets it escape; anything
    else is unexpected (the framework's own exception, or a program failure escaping its handler)."""
    effects = failure_effects(exc)
    if cause(exc, OutOfRange):
        return "out_of_range", effects
    if cause(exc, SchemaViolation):
        return "schema_violation", effects
    return ("declared_failure" if effects and effects <= raises else "unexpected_exception"), effects


# --- One execution ----------------------------------------------------------------------------------------------------

def observe(executor: Executor, case: Case, analysis: Analysis, timeout: float, *, scope=nullcontext,
            stall=None) -> Observation:
    context, deadline = ExecutionContext(replies=Replies(case.inputs.replies)), []
    # Drivers report the framework's protocol to it.
    context.trace.monitor = Monitor(case.program.root, analysis.node_contracts)
    try:
        with budget(timeout, stall) as deadline, scope():
            outputs = executor.execute(case, analysis, context)
        if not isinstance(outputs, list):
            raise SchemaViolation("executor must return a list of states")
        result = Observation("ok", outputs=outputs)
    except (KeyboardInterrupt, SystemExit):
        raise
    except BaseException as exc:
        if expiry := expired(exc) or next(iter(deadline), None):
            waits = getattr(next(iter(deadline), expiry), "waits", [])
            result = Observation(outcome(expiry), error=failure(exc), waits=waits)
        else:
            status, effects = classified(exc, analysis.contract.raises)
            result = Observation(status, effects=sorted(effects or ()), error=failure(exc))
    # The final heap is read back from the native store after every return, under its own
    # budget and outside coverage measurement. A failing read cannot hide an execution
    # failure; it only turns an otherwise successful outcome into a violation or timeout.
    if context.read_heap is not None:
        reading = []
        try:
            with budget(timeout, stall) as reading:
                context.heap = context.read_heap()
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            if result.status in {"ok", "declared_failure"}:
                expiry = expired(exc) or next(iter(reading), None)
                # No program code runs here, so no failure of the program can be behind it.
                status = outcome(expiry) if expiry else classified(exc, frozenset())[0]
                result = Observation(status, error=failure(exc), waits=getattr(next(iter(reading), None), "waits", []))
    if result.status != "ok":
        result.outputs = list(context.outputs)
    result.failed_call = context.failed_call
    result.config = dict(context.config)
    result.events = list(context.trace.events)
    result.heap = dict(context.heap)
    result.replies = dict(context.replies.seen)
    if result.status in {"ok", "declared_failure"}:
        calls = case.inputs.calls
        complete = (len(result.outputs) == len(calls) and result.failed_call is None
                    if result.status == "ok" else
                    result.failed_call == len(result.outputs) < len(calls))
        states_valid = all(matches(analysis.final_schema, value, exact=True) for value in result.outputs)
        heap_valid = all(address in analysis.contract.memory.writes
                         and analysis.contract.memory.writes[address].accepts(value)
                         for address, value in result.heap.items())
        broken = [check for check, holds in (("the calls' outputs are incomplete", complete),
                                             ("a state is ill-typed", states_valid),
                                             ("a heap cell is invalid", heap_valid)) if not holds]
        if broken:  # Named first; a program failure the run ended with stays in the message and stack.
            result.status, earlier = "schema_violation", result.error
            result.error = Failure(f"{SchemaViolation.__module__}.SchemaViolation", "; ".join(
                broken + ([f"after {earlier.exception}: {earlier.message}"] if earlier else [])),
                earlier.stack if earlier else "", [])
    return result
