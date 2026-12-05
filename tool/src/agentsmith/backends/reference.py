"""The reference semantics: what a workflow computes, evaluated directly on its tree.

Every component has one rule, a function from the node and the state it runs on to the update it produces (or a
program failure). A rule only evaluates: it keeps no checkpoint, schedules nothing and waits for nothing, so the
reference says what a run must produce and leaves how to get there to each framework's runtime. `Interpreter.eval`
applies a rule between two checks of the node's contract, and `ReferenceBackend.execute` evaluates the calls of a
test case in order on one heap and one set of reply counters, resuming a failed call as the input says.

In order: the rules of atoms, the rules of composites, what a resumed call keeps, and the interpreter.
"""

from __future__ import annotations

import operator
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import reduce

from ..analysis import Analysis, resumes, store_cell
from ..contracts import Heap, InjectedFailure, SchemaViolation, Type, conform, failure_effects, matches
from ..execution import ExecutionContext, Replies
from ..ir import Case, Node, Registry, State
from ..models import answer
from ..specs.core import MAP_LIMIT
from ..tools import evaluate


Rule = Callable[["Interpreter", Node, State], State]


# --- Atoms: one rule each, from the node and its state to its update --------------------------------------------------

def _add(vm, node, state):
    return {node.params["field"]: state[node.params["field"]] + node.params["delta"]}


def _assign(vm, node, state):
    return {node.params["dst"]: node.params["value"]}


def _render(vm, node, state):
    return {node.params["dst"]: str(state[node.params["src"]])}


def _length(vm, node, state):
    return {node.params["dst"]: len(state[node.params["src"]])}


def _put(vm, node, state):
    vm.heap[(node.params["namespace"], node.params["key"])] = state[node.params["src"]]
    return {}


def _get(vm, node, state):
    address = (node.params["namespace"], node.params["key"])
    return {node.params["dst"]: vm.heap.get(address, node.params["default"])}


def _store(vm, node, state):
    address = store_cell(node.uid)
    vm.heap[address] = state[node.params["src"]]
    return {node.params["dst"]: vm.heap[address]}


def _fail(vm, node, state):
    if state[node.params["predicate"]]:
        raise InjectedFailure(f"{node.uid}:user")
    return {node.params["field"]: state[node.params["field"]]}


def _flaky(vm, node, state):
    if vm.replies.next(node.uid):
        raise InjectedFailure(f"{node.uid}:user")
    return {node.params["field"]: state[node.params["field"]]}


def _request(vm, node, state):
    return {node.params["dst"]: vm.replies.next(node.uid)}


def _model(vm, node, state):
    agent = node.params["agent"]
    script = vm.replies.next(node.uid)
    return {agent["dst"]: answer(agent, script, {field: state[field] for field in agent["prompt"]})}


# --- Composites: a rule evaluates the children it needs ---------------------------------------------------------------

def _sequence(vm, node, state):
    left = vm.eval(node.children[0], state)
    right = vm.eval(node.children[1], {**state, **left})
    return {**left, **right}


def _choice(vm, node, state):
    """The choice's fields as the branch leaves them: a field only the other branch writes as it was."""
    current = {**state, **vm.eval(node.children[0 if state[node.params["predicate"]] else 1], state)}
    return {key: current[key] for key in vm.analysis.node_contracts[node.uid].outputs}


def _repeat(vm, node, state):
    updates = {}
    for _ in range(node.params["count"]):
        updates.update(vm.eval(node.children[0], {**state, **updates}))
    return updates


def _loop(vm, node, state):
    """The loop's fields as it leaves them: rewritten, or as they were if the body never ran."""
    current = dict(state)
    for _ in range(node.params["count"]):
        if not current[node.params["predicate"]]:
            break
        current.update(vm.eval(node.children[0], current))
    return {key: current[key] for key in vm.analysis.node_contracts[node.uid].outputs}


def side_by_side(runs) -> list[State]:
    """Runs a framework may schedule together, each evaluated to its end: one computing a value out of
    range (or failing otherwise) makes the case invalid whichever fails first; else a declared failure
    surfaces. Siblings of a failing run are free of observable effects, so evaluating them is invisible."""
    results, failures = [], []
    for run in runs:
        try:
            results.append(run())
        except Exception as exc:
            failures.append(exc)
    if failures:
        raise next((exc for exc in failures if not failure_effects(exc)), failures[0])
    return results


def _parallel(vm, node, state):
    updates = side_by_side(lambda child=child: vm.eval(child, state) for child in node.children)
    return {key: value for update in updates for key, value in update.items()}


def _map(vm, node, state):
    body, count, index = node.children[0], state[node.params["count"]], node.params["index"]
    updates = side_by_side(lambda i=i: vm.eval(body, {**state, index: i}) for i in range(max(0, min(count, MAP_LIMIT))))
    combine = {Type.INT: operator.add, Type.STR: operator.add, Type.BOOL: operator.or_}
    return {key: reduce(combine[dtype], (update[key] for update in updates), dtype.python_type())
            for key, dtype in vm.analysis.node_contracts[body.uid].outputs.items()}


def _retry(vm, node, state):
    body = node.children[0]
    for attempt in range(node.params["attempts"]):
        try:
            return vm.eval(body, state)
        except BaseException as exc:
            effects = failure_effects(exc)
            if not effects or not effects <= vm.analysis.node_contracts[body.uid].raises:
                raise
            if attempt == node.params["attempts"] - 1:
                raise


def _recover(vm, node, state):
    body, handler = node.children
    try:
        update = vm.eval(body, state)
    except BaseException as exc:
        effects = failure_effects(exc)
        if not effects or not effects <= vm.analysis.node_contracts[body.uid].raises:
            raise
        update = vm.eval(handler, state)
    current = {**state, **update}  # A field only the other child writes as it was.
    return {key: current[key] for key in vm.analysis.node_contracts[node.uid].outputs}


# --- A call that may be resumed: what it keeps of the work done before its failure ------------------------------------

def kept(rule: Rule) -> Rule:
    """An atom's rule in a call that may be resumed: the k-th run of the atom in the call ends as it ended
    before, with its update or with a program failure, consuming no reply and writing no heap cell again."""
    def run(vm, node, state):
        vm.runs[node.uid] += 1
        key = (node.uid, vm.runs[node.uid])
        if key not in vm.completed:
            try:
                vm.completed[key] = rule(vm, node, state)
            except Exception as exc:
                if failure_effects(exc):
                    vm.completed[key] = exc
                raise
        if isinstance(vm.completed[key], Exception):
            raise vm.completed[key]
        return vm.completed[key]
    return run


# --- The interpreter --------------------------------------------------------------------------------------------------

ATOMS: dict[str, Rule] = {
    "add": _add, "assign": _assign, "render": _render, "length": _length,
    "store": _store, "put": _put, "get": _get, "fail": _fail, "flaky": _flaky, "request": _request,
    "invoke": lambda vm, node, state: evaluate(node.params["call"], state),
    "model": _model,
}
RULES: dict[str, Rule] = {
    **{op: kept(rule) for op, rule in ATOMS.items()},
    "sequence": _sequence, "parallel": _parallel, "recover": _recover, "choice": _choice,
    "repeat": _repeat, "loop": _loop, "retry": _retry, "map": _map,
    "subgraph": lambda vm, node, state: vm.eval(node.children[0], state),
}


@dataclass
class Interpreter:
    analysis: Analysis
    rules: dict[str, Rule]
    heap: Heap
    replies: Replies
    completed: dict[tuple[str, int], State | Exception] = field(default_factory=dict)  # Atom runs of the call (`kept`).
    runs: Counter = field(default_factory=Counter)  # Atom runs of the current attempt at the call.

    def eval(self, node: Node, state: State) -> State:
        contract = self.analysis.node_contracts[node.uid]
        if not matches(contract.inputs, state):
            raise SchemaViolation(f"{node.uid}: reference input schema mismatch")
        update = self.rules[node.op](self, node, state)
        conform(contract.outputs, update, f"{node.uid}: reference update schema mismatch")
        return update


@dataclass
class ReferenceBackend:
    rules: dict[str, Rule] = field(default_factory=lambda: dict(RULES))
    name: str = "reference"

    def check_registry(self, registry: Registry):
        missing = set(registry) - set(self.rules)
        if missing:
            raise ValueError(f"missing reference semantics: {sorted(missing)}")

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[State]:
        vm = Interpreter(analysis, self.rules, context.heap, context.replies)
        for index, value in enumerate(case.inputs.calls):
            with context.call(index):
                vm.completed.clear()
                for used in range(case.inputs.resumes + 1):
                    vm.runs.clear()  # Each resumption runs the call again from its start.
                    try:
                        update = vm.eval(case.program.root, dict(value))
                        break
                    except Exception as exc:
                        if not resumes(exc, case, analysis, used):
                            raise
                        # The atom whose failure ended the call runs again. It lies outside every retry and
                        # recovery, so none of its failures was handled.
                        for key in [key for key, value in vm.completed.items()
                                    if isinstance(value, Exception) and f"{key[0]}:user" in failure_effects(exc)]:
                            del vm.completed[key]
                context.record({**value, **update})
        return context.outputs
