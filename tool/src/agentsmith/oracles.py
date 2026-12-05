"""Pure decisions over contract-normalized observations."""

from dataclasses import dataclass, field
from itertools import combinations

from .execution import SUSPECT, Observation


@dataclass
class Decision:
    verdict: str
    contract_violations: list[str] = field(default_factory=list)
    reference_differential: dict[str, str] = field(default_factory=dict)
    framework_differential: dict[str, str] = field(default_factory=dict)
    hangs: list[str] = field(default_factory=list)  # Frameworks whose stall a confirming run repeated.
    # Non-program exception or worker-loss candidates; attribution needs triage.
    crashes: list[str] = field(default_factory=list)


# A reference that ends so makes the case invalid: the program is not a valid input.
INVALID_REFERENCE = frozenset({"unexpected_exception", "schema_violation", "out_of_range"})


def undecided(observation: Observation) -> bool:
    """A timeout or a stall: neither shows that the execution cannot end."""
    return observation.status in SUSPECT


def raised_by_framework(observation: Observation) -> bool:
    """An escaping exception with no recognized program effect, after contract normalization.

    This identifies a crash candidate, not its origin: an adapter defect can look the same.
    A recognized program failure outside the allowed effects is a contract violation instead.
    """
    return observation.status == "unexpected_exception" and not observation.effects


def compare(left: Observation, right: Observation) -> str:
    if undecided(left) or undecided(right):
        return "inconclusive"
    if left.status != right.status:
        return "termination_mismatch"
    if left.status == "declared_failure" and left.failed_call != right.failed_call:
        return "failure_position_mismatch"
    # The environment's replies feed the outputs, so a differing interaction comes first.
    if left.status in {"ok", "declared_failure"} and left.replies != right.replies:
        return "interaction_mismatch"
    if left.status in {"ok", "declared_failure"} and left.outputs != right.outputs:
        return "output_mismatch"
    if left.status in {"declared_failure", "unexpected_exception"} and left.effects != right.effects:
        return "failure_source_mismatch"
    if left.status in {"ok", "declared_failure"} and left.heap != right.heap:
        return "heap_mismatch"
    return "passed"


def judge(natives: dict[str, Observation], reference: Observation) -> Decision:
    """Natives are keyed by framework; each is compared with the reference, and every pair is reported."""
    violations = [name for name, result in natives.items() if result.status == "schema_violation"
                  or result.status == "unexpected_exception" and not raised_by_framework(result)]
    # A stall repeated in a fresh process with a long budget is a repeatable suspected hang: worth
    # keeping and studying, but waiting longer could still end it, so it is not a violation.
    hangs = [name for name, result in natives.items()
             if result.status == "stalled" and SUSPECT.intersection(result.earlier)]
    # Exception candidates use observe's contract-normalized status: allowed program failures
    # are not crashes. Worker loss is separate evidence, even when a repetition passes.
    raised = [name for name, result in natives.items() if raised_by_framework(result)]
    lost = [name for name, result in natives.items() if "lost" in result.earlier and name not in raised]
    reference_differential = {name: compare(result, reference) for name, result in natives.items()}
    # With a decided reference, frameworks that differ cannot both agree with it, so this adds nothing;
    # when the reference timed out or stalled, it is the only differential evidence left.
    framework_differential = {f"{left}~{right}": compare(natives[left], natives[right])
                              for left, right in combinations(sorted(natives), 2)}
    # A non-program exception explains every mismatch it takes part in; any other evidence about
    # the program's meaning is a finding, which a crash elsewhere must not hide.
    outcomes = (*(kind for name, kind in reference_differential.items() if name not in raised),
                *(kind for pair, kind in framework_differential.items() if not set(raised) & set(pair.split("~"))))
    # A program the reference cannot run within its contract, for instance one whose own arithmetic
    # leaves the value range, is not a valid input.
    if reference.status in INVALID_REFERENCE:
        verdict = "invalid"
    elif violations or any(outcome.endswith("mismatch") for outcome in outcomes):
        verdict = "finding"
    elif raised:
        verdict = "crash"
    elif hangs:
        verdict = "hang"
    elif lost:
        verdict = "crash"
    elif any(map(undecided, natives.values())) or "inconclusive" in outcomes:
        verdict = "inconclusive"
    else:
        verdict = "passed"
    return Decision(verdict, violations, reference_differential, framework_differential, hangs, raised + lost)
