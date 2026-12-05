"""Generation of test cases: a workflow by construction, then its input.

`generate_tree` builds a workflow top down within a node budget and keeps a node only if contract inference accepts
it, with the registry's framework-specific conditions in force, so every workflow it returns is well formed for the
registry's frameworks. `generate_program` draws the initial schema and the tree. `sample_inputs` draws the calls'
initial states, the replies and the resumes, and `meet_conditions` lets an input resume a failed call only where the
framework-specific conditions allow it.
"""

from __future__ import annotations

from dataclasses import replace
from random import Random
from typing import Any

from .analysis import analyze, check_exclusions, infer_node, redone, resumable
from .contracts import INITIAL, Contract, Invalid, Schema, require, sample
from .ir import MAX_RESUMES, Case, Context, Inputs, Node, Program, Registry, SampledDomain, State


# --- Workflows: built top down, every node kept only if contract inference accepts it ---------------------------------

def reading(context: Context, params: dict, contract: Contract | None) -> tuple[bool, bool]:
    """Whether a node reads data, and whether it reads data written before it: a state field it
    names or takes as input, or a heap cell accessed before. A composite is judged by its own
    parameters only, so one that names no field is neutral."""
    named = {value for value in params.values() if isinstance(value, str) and value in context.state}
    inputs, cells = (set(contract.inputs), set(contract.memory.reads)) if contract else (set(), set())
    return bool(named or inputs or cells), bool((named | inputs) & context.updated.keys() or cells & context.heap.keys())


def generate_tree(rng: Random, context: Context, registry: Registry, budget: int, uid: str = "r",
                  attempts: list[int] | None = None, *, need: str | None = None) -> Node:
    """Attempts are shared by the whole tree, so failing subtrees cannot multiply the work. A needed component must
    occur in the tree: the obligation passes down to one child of each composite, and the atom it reaches is that
    component, so the rest of the tree is drawn as before."""
    context = replace(context, registry=registry)
    attempts = [512] if attempts is None else attempts
    candidates = [spec for spec in registry.values() if spec.arity + 1 <= budget
                  and (need is None or spec.arity or spec.name == need)]
    require(bool(candidates), "no eligible operator")
    expanding = [spec for spec in candidates if spec.arity]
    for attempt in range(64):
        require(attempts[0] > 0, "generation attempts exhausted")
        attempts[0] -= 1
        # Spend the structural budget before falling back to a single atom.
        # This policy depends only on arity, never on component names or failures.
        spec = rng.choice(expanding if expanding and attempt < 48 else candidates)
        try:
            params = {}
            for key, domain in spec.params.items():
                scope = replace(context, params=dict(params))
                if isinstance(domain, SampledDomain):
                    params[key] = domain.sample(rng, scope)
                else:
                    values = domain(scope)
                    require(bool(values), "empty parameter domain")
                    params[key] = rng.choice(values)
            node = Node(spec.name, params, uid=uid)
            # Dataflow preference: where data was written before, a node reading other data is drawn
            # half as often as one reading it, so reads meet earlier writes (puts, computed Booleans).
            contract = None if spec.arity else infer_node(node, context, registry, {})
            reads, recent = reading(context, params, contract)
            if (context.updated or context.heap) and reads and not recent and attempt < 48 and rng.getrandbits(1):
                continue
            children, contracts = [], []
            remaining = budget - 1
            carrier = rng.randint(0, spec.arity - 1) if need is not None and spec.arity else None
            for index in range(spec.arity):
                child_budget = rng.randint(1, remaining - (spec.arity - index - 1))  # Its siblings keep a node each.
                child_ctx = spec.child_context(context, node, tuple(contracts))
                child = generate_tree(rng, child_ctx, registry, child_budget, f"{uid}.{index}", attempts,
                                      need=need if index == carrier else None)
                children.append(child)
                contracts.append(infer_node(child, child_ctx, registry, {}))
                remaining -= sum(1 for _ in child.walk())
            node = replace(node, children=tuple(children))
            infer_node(node, context, registry, {})
            check_exclusions(node, registry)  # Of the subtree: one that fails would fail in every workflow around it.
            if not spec.effective(context, node, tuple(contracts)) and attempt < 48 and rng.getrandbits(1):
                continue
            return node
        except Invalid:
            continue
    raise Invalid("generation budget exhausted without a valid insertion")


def swarm(registry: Registry, rng: Random) -> Registry:
    """Swarm testing (Groce et al., ISSTA 2012): one program draws from a random subset of components."""
    kept = {name: spec for name, spec in registry.items() if rng.getrandbits(1)}
    return kept if any(spec.arity == 0 for spec in kept.values()) else registry


def generate_program(registry: Registry, rng: Random, max_nodes: int = 15, min_nodes: int = 1,
                     *, swarmed: bool = False, need: str | None = None) -> Program:
    """Every decision comes from `rng`. A needed component occurs in the workflow wherever the framework expresses
    it."""
    require(type(min_nodes) is int and type(max_nodes) is int and 0 < min_nodes <= max_nodes,
            "node bounds must be integers satisfying 0 < min_nodes <= max_nodes")
    schema = {name: dtype for dtype, names, required in INITIAL for name in names[:required + rng.randint(0, 2)]}
    context = Context(schema)
    need = need if need in registry else None  # A framework without the component draws as before.
    for _ in range(128):
        # A swarm subset is redrawn per attempt: some subsets cannot meet the size bounds. It keeps a needed component.
        active = swarm(registry, rng) if swarmed else registry
        if need is not None:
            active = {**active, need: registry[need]}
        try:
            root = generate_tree(rng, context, active, max_nodes, need=need)
            if sum(1 for _ in root.walk()) >= min_nodes:
                return Program(schema, root)
        except Invalid:
            pass
    raise Invalid("could not generate a workflow meeting the size bounds")


# --- Inputs: the calls' initial states, the replies and the resumes ---------------------------------------------------

def sample_replies(program: Program, registry: Registry, rng: Random) -> dict[str, tuple[Any, ...]]:
    return {node.uid: tuple(registry[node.op].reply.sample(rng, node) for _ in range(rng.randint(1, 3)))
            for node in program.root.walk() if registry[node.op].reply}


def sample_calls(schema: Schema, rng: Random, max_calls: int = 1, *, min_calls: int = 1) -> tuple[State, ...]:
    """The calls' initial states, drawn with replacement from a pool of states of random size, so that calls may
    repeat a state; every call owns its initial-state dictionary."""
    require(type(min_calls) is int and type(max_calls) is int and 1 <= min_calls <= max_calls <= 5,
            "calls must be integers satisfying 1 <= min_calls <= max_calls <= 5")
    states = [sample(schema, rng) for _ in range(rng.randint(1, max_calls))]
    return tuple(dict(rng.choice(states)) for _ in range(rng.randint(min_calls, max_calls)))


def sample_inputs(program: Program, registry: Registry, rng: Random, max_calls: int = 1,
                  *, min_calls: int = 1, resuming: bool = False) -> Inputs:
    """Sample initial states and per-node replies, and, if `resuming` and a call may fail resumably, how
    often a failed call is resumed; `meet_conditions` decides where the framework-specific conditions allow resuming.
    Repeating a state does not repeat or reset replies. Native options are left at their defaults; a
    campaign chooses them."""
    calls = sample_calls(program.schema, rng, max_calls, min_calls=min_calls)
    inputs = Inputs(calls, sample_replies(program, registry, rng))
    if resuming and analyze(Case(program, inputs), registry).contract.raises & resumable(program.root):
        return replace(inputs, resumes=rng.randint(0, MAX_RESUMES))  # Only a call that may fail resumably.
    return inputs


def meet_conditions(case: Case, registry: Registry) -> Case:
    """The framework-specific conditions in `registry` on the input of a test whose workflow meets them: where
    resuming a failed call may redo work observably (`redone`), the test resumes no call."""
    if not case.inputs.resumes:
        return case
    contracts: dict[str, Contract] = {}
    infer_node(case.program.root, Context(case.program.schema), registry, contracts)
    if redone(case.program.root, registry, contracts):
        return replace(case, inputs=replace(case.inputs, resumes=0))
    return case


# --- A test case from one seed ----------------------------------------------------------------------------------------

def generate(registry: Registry, seed: int, max_nodes: int = 15, min_nodes: int = 1) -> Case:
    """One program and one default single-call input."""
    program = generate_program(registry, Random(seed), max_nodes, min_nodes)
    case = Case(program, sample_inputs(program, registry, Random(f"inputs:{seed}")))
    analyze(case, registry)
    return case
