"""Workflows by contract-guided construction and by random generation (`rejection` here); no framework runs them.

    python generate.py OUT FRAMEWORK... [--seconds 30] [--seeds 5]

Both approaches build workflows of at most 30 nodes from the components that the framework executes, under the
inference rules alone, leaving out the framework-specific conditions, which would apply to both alike, and both place
a model node in every workflow, as every campaign does. Construction is α-Smith's generator. Random generation draws a
workflow by the grammar of the language alone and keeps it if the inference rules accept it. On each seed, each
approach runs for the same CPU time, of which only making the workflows counts.
OUT/<framework>/<approach>-<seed>.jsonl.gz holds the valid workflows in the order made, one per line as a test case
holds its program; OUT/runs.tsv gives per framework, approach and seed the CPU time, the workflows made (generated or
drawn) and the valid ones. A seed always makes the same workflows in the same order; the time decides how many.
"""

import argparse
import gzip
import json
from dataclasses import replace
from pathlib import Path
from random import Random
from time import process_time

from agentsmith.analysis import check_exclusions, infer_node
from agentsmith.backends.catalog import PROJECTS, select
from agentsmith.contracts import INITIAL, NAMES, Invalid, Type, require
from agentsmith.generation import generate_program, swarm
from agentsmith.ir import Context, Node, Program, SampledDomain, under
from agentsmith.specs.core import REGISTRY
from agentsmith.tools import FUNCTIONS, INTERCEPTORS

MAX_NODES, NEED = 30, "model"
SEED_BASE = 1500000000  # Seed i of a framework is SEED_BASE + 1000 * (its place in PROJECTS) + i.

# --- Rejection sampling's draw: the grammar alone ---------------------------------------------------------------------
# A parameter takes any of its literal values, a field position any name, and a tool any operation on untyped operands;
# no contract, type, available field or effect is consulted, and nothing is drawn again.

FIELDS = (*NAMES, *REGISTRY["map"].params["index"](Context({})))  # Every name that a field of a workflow can have.


def literal(rng):
    return rng.choice(tuple(Type)).sample(rng)


def raw_tool(rng) -> dict:
    op = rng.choice(tuple(FUNCTIONS))
    params, operands = {}, []
    for _ in range(len(FUNCTIONS[op][0] or (None, None))):
        if rng.getrandbits(1):
            operands.append(literal(rng))
        else:
            key = f"p{len(params)}"
            params[key] = rng.choice(tuple(Type))
            operands.append({"var": key})
    return {"params": params, "defaults": {key: literal(rng) for key in params if rng.getrandbits(1)},
            "body": {"op": op, "args": operands}}


def raw_call(rng) -> dict:
    tool = raw_tool(rng)
    args = {key: {"var": rng.choice(FIELDS)} if rng.getrandbits(1) else literal(rng)
            for key in tool["params"] if rng.getrandbits(1)}
    return {"tool": tool, "args": args, "dst": rng.choice(FIELDS)}


def raw_agent(rng) -> dict:
    return {"tools": [{"name": f"t{index}", "definition": raw_tool(rng)} for index in range(2)],
            "interceptor": rng.choice(INTERCEPTORS), "prompt": rng.sample(FIELDS, rng.randint(0, 2)),
            "dst": rng.choice(FIELDS)}


RAW = {"call": raw_call, "agent": raw_agent}  # The structured parameters, which have a shape of their own.


def draw_node(spec, rng, uid: str) -> Node:
    params = {}
    for key, domain in spec.params.items():
        if isinstance(domain, SampledDomain):
            params[key] = RAW[key](rng)
        else:
            values = domain(Context({}, params=dict(params)))  # With nothing available: literals, or new names.
            params[key] = rng.choice(FIELDS if set(values) <= set(NAMES) else values)
    return Node(spec.name, params, uid=uid)


def draw_tree(rng, registry, budget: int, uid: str = "r", need: str | None = None) -> Node:
    """A needed component is placed as construction places it: the need passes down to one child of each composite,
    and the atom that it reaches is that component."""
    candidates = [spec for spec in registry.values()
                  if spec.arity + 1 <= budget and (need is None or spec.arity or spec.name == need)]
    require(bool(candidates), "no eligible operator")
    spec = rng.choice([spec for spec in candidates if spec.arity] or candidates)
    children, remaining = [], budget - 1
    carrier = rng.randint(0, spec.arity - 1) if need is not None and spec.arity else None
    for index in range(spec.arity):
        child_budget = rng.randint(1, remaining - (spec.arity - index - 1))
        children.append(draw_tree(rng, registry, child_budget, f"{uid}.{index}", need if index == carrier else None))
        remaining -= sum(1 for _ in children[-1].walk())
    return replace(draw_node(spec, rng, uid), children=tuple(children))


def draw_program(registry, rng) -> Program:
    """`Invalid` only where a swarm subset leaves nothing to draw. A swarm subset keeps the needed component."""
    schema = {name: dtype for dtype, names, required in INITIAL for name in names[:required + rng.randint(0, 2)]}
    active, need = swarm(registry, rng), NEED if NEED in registry else None
    if need is not None:
        active = {**active, need: registry[need]}
    return Program(schema, draw_tree(rng, active, MAX_NODES, need=need))


# --- The two approaches -----------------------------------------------------------------------------------------------

def construction(registry, rng) -> Program | None:
    try:
        return generate_program(registry, rng, MAX_NODES, swarmed=True, need=NEED)
    except Invalid:
        return None


def rejection(registry, rng) -> Program | None:
    try:
        program = draw_program(registry, rng)
        infer_node(program.root, Context(program.schema), registry, {})
        check_exclusions(program.root, registry)
    except (Invalid, RecursionError):
        return None
    return program


APPROACHES = {"construction": construction, "rejection": rejection}


def registry_of(framework: str):
    return under(select((framework,), REGISTRY)[1], frozenset())  # The inference rules alone, without any condition.


def make(approach, registry, seed: int, enough) -> tuple[list[Program], int, float]:
    """The valid workflows of one approach from Random(seed), the workflows made and their CPU time, until
    `enough(made, seconds)`."""
    rng, valid, made, spent = Random(seed), [], 0, 0.0
    while not enough(made, spent):
        began = process_time()
        program = approach(registry, rng)
        spent += process_time() - began
        made += 1
        if program is not None:
            valid.append(program)
    return valid, made, spent


def save(out: Path, framework: str, name: str, seed: int, valid: list[Program], made: int, spent: float):
    folder = out / framework
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{name}-{seed}.jsonl.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as sink:
        sink.writelines(json.dumps(program.to_dict(), ensure_ascii=False).encode() + b"\n" for program in valid)
    table, new = out / "runs.tsv", not (out / "runs.tsv").exists()
    with open(table, "a") as sink:  # Appended to: CrewAI runs in an environment of its own.
        if new:
            sink.write("framework\tapproach\tseed\tcpu_seconds\tmade\tvalid\n")
        sink.write(f"{framework}\t{name}\t{seed}\t{spent:.3f}\t{made}\t{len(valid)}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, help="directory of the workflows and runs.tsv")
    parser.add_argument("frameworks", nargs="+", choices=tuple(PROJECTS), metavar="FRAMEWORK")
    parser.add_argument("--seconds", type=float, default=30.0, help="CPU seconds per seed and approach (30)")
    parser.add_argument("--seeds", type=int, default=5, help="seeds per framework (5)")
    args = parser.parse_args()
    if args.seconds <= 0 or args.seeds < 1:
        parser.error("seconds and seeds must be positive")
    for framework in args.frameworks:
        registry, first = registry_of(framework), SEED_BASE + 1000 * list(PROJECTS).index(framework)
        for seed in range(first, first + args.seeds):
            for name, approach in APPROACHES.items():
                save(args.out, framework, name, seed, *make(approach, registry, seed, lambda made, spent: spent >= args.seconds))
        print(framework, "done", flush=True)


if __name__ == "__main__":
    main()
