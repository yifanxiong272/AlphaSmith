"""Check one case. No generation, statistics or file I/O."""

from dataclasses import asdict, dataclass, field
from math import inf, isfinite
from typing import Any

from .analysis import Analysis, analyze
from .backends.catalog import integers
from .contracts import Invalid, use_ints
from .execution import Backend, Observation, Options, Reference, check_config, observe
from .ir import Case, Registry
from .isolation import Workers, merged
from .oracles import INVALID_REFERENCE, Decision, judge


@dataclass
class RunResult:
    case: Case
    versions: dict[str, str]
    decision: Decision
    analysis: Analysis | None = None
    reference: Observation | None = None
    natives: dict[str, Observation] = field(default_factory=dict)
    reason: str | None = None
    measured: bool | None = None  # Under a meter: whether the test case's executions returned a measurement.

    @property
    def checks(self) -> tuple[str, ...]:
        if not self.natives:
            return ()
        return ("contract", "reference", *(("cross_framework",) if len(self.natives) > 1 else ()))

    def to_dict(self):
        return {
            "case": self.case.to_dict(), "versions": self.versions,
            **asdict(self.decision), "reason": self.reason,
            "contract": self.analysis.contract.to_dict() if self.analysis else None,
            "final_schema": dict(self.analysis.final_schema) if self.analysis else None,
            "checks": list(self.checks),
            "reference": self.reference.to_dict() if self.reference else None,
            "natives": {name: value.to_dict() for name, value in self.natives.items()},
        }


@dataclass
class Runner:
    registry: Registry
    backends: tuple[Backend, ...]
    reference: Reference
    timeout: float = 5.0
    meter: Any = None  # Optional CodeCoverage of the frameworks' source, measured during native execution.
    # Native executions in a disposable worker process, with suspect ones confirmed. In-process
    # execution is for checks that inspect the process; an execution that hangs there leaves its
    # threads behind for good.
    isolated: bool = True
    # The hang oracle (isolated runs): a suspect execution repeated in a fresh worker with a long budget,
    # a repeated stall judged a hang. Off, a suspect stays inconclusive and costs only its first attempt.
    hang_oracle: bool = True
    # The share of the campaign's time within which confirmations may start (one may cross it).
    confirmation_share: float = 1.0
    # Seconds without CPU progress that make a first native execution stalled; None, the budget's default.
    # A short window is cheap where a stall recurs: the confirming run judges it with a long one.
    stall_window: float | None = None

    def __post_init__(self):
        if not isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        if self.meter is not None and not self.isolated:
            raise ValueError("implementation coverage is measured in worker processes only")
        if self.meter is not None:
            self.meter.preload()
        names = [backend.name for backend in self.backends]
        if not names or len(names) != len(set(names)):
            raise ValueError("runner needs one or more uniquely named backends")
        for backend in self.backends:
            backend.check_registry(self.registry)
        # Values are integers that every backend stores exactly; the range is this runner's, set again for each case.
        self.ints = integers(self.backends)
        use_ints(self.ints)
        self.reference.check_registry(self.registry)
        if not 0 < self.confirmation_share <= 1:
            raise ValueError("confirmation share must be in (0, 1]")
        if self.stall_window not in (None, inf) and not 0 < self.stall_window < self.timeout:
            raise ValueError("stall window must be positive and shorter than the timeout, or infinite for none")
        # A measured execution is never repeated: a confirming run would add its coverage to the test case's.
        self.hang_oracle = self.hang_oracle and self.meter is None
        self.workers = (Workers(self.backends, self.meter, self.hang_oracle, self.confirmation_share)
                        if self.isolated else None)

    @property
    def options(self) -> Options:
        return {key: values for backend in self.backends for key, values in backend.options.items()}

    def run(self, case: Case) -> RunResult:
        """Judge `case`: its reference observation, then each framework's."""
        result = RunResult(case, {backend.name: backend.version for backend in self.backends}, Decision("invalid"))
        use_ints(self.ints)  # Another runner in the process may have set its own.
        try:
            result.analysis = analyze(case, self.registry)
            # Options of frameworks this runner does not run are no concern of it, as in a replay
            # of a three-framework case on one of them.
            namespaces = {key.split(".")[0] for key in self.options}
            check_config({key: value for key, value in case.inputs.config.items()
                          if key.split(".")[0] in namespaces}, self.options)
        except Invalid as exc:
            result.reason = str(exc)
            return result
        result.reference = observe(self.reference, case, result.analysis, self.timeout)
        if result.reference.status in INVALID_REFERENCE:  # Not a valid input: no framework runs it.
            result.decision = judge({}, result.reference)
            return result
        arcs, measured = {}, True
        for backend in self.backends:
            result.natives[backend.name], executed = self.execute(backend, case, result.analysis)
            arcs, measured = merged(arcs, executed), measured and bool(executed)  # Each framework by itself.
        result.decision = judge(result.natives, result.reference)
        # Frameworks run valid cases only. An empty dictionary means no measurement arrived; the meter either
        # records that loss or leaves it out, never treating it as a measured empty test.
        if self.meter is not None:
            self.meter.merge(arcs)
            result.measured = measured
        return result

    def close(self):
        """End the worker, if any, within a bound; a later run starts a fresh one."""
        if self.workers is not None:
            self.workers.stop()

    def execute(self, backend: Backend, case: Case, analysis: Analysis) -> tuple[Observation, dict]:
        """An observation, and the coverage arcs it added when a worker measured them."""
        if self.workers is not None:
            return self.workers.observe(backend.name, case, analysis, self.timeout, self.stall_window)
        return observe(backend, case, analysis, self.timeout, stall=self.stall_window), {}
