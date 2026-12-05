"""What holds of a workflow before it runs: its contracts, its validity, and what a run of it may do.

`infer_node` gives every node its contract, or raises `Invalid` where the workflow is ill formed or violates a
framework-specific condition; generation and replay both go through it, so a generated test case is valid by
construction and a replayed one is checked again. The structural predicates say what may happen in a run (which
failures a call may be resumed from, which node may complete before another, what resuming may redo); the
framework-specific conditions are stated with them. `analyze` checks a whole test case, the workflow with its input.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .contracts import Address, Contract, Invalid, Schema, compatible, failure_effects, matches, merge, plain_name, require
from .ir import MAX_RESUMES, Case, Context, Node, Registry, SampledDomain


# --- Contracts: inferred for every node, or the workflow is ill formed or violates a condition ------------------------

def infer_node(node: Node, context: Context, registry: Registry, contracts: dict[str, Contract]) -> Contract:
    context = replace(context, registry=registry)
    require(node.op in registry, f"unregistered op: {node.op}")
    require(node.uid not in contracts, f"duplicate node identity: {node.uid}")
    spec = registry[node.op]
    require(len(node.children) == spec.arity, f"wrong arity for {node.op}")
    require(set(node.params) == set(spec.params), f"wrong parameters for {node.op}")
    for index, (key, domain) in enumerate(spec.params.items()):
        # The parameters before this one in the specification's order, whatever order a file lists them in.
        earlier = {name: node.params[name] for name in list(spec.params)[:index]}
        value, scope = node.params[key], replace(context, params=earlier)
        accepted = (domain.accepts(value, scope) if isinstance(domain, SampledDomain)
                    else any(type(value) is type(v) and value == v for v in domain(scope)))
        require(accepted, f"invalid parameter {node.op}.{key}")
    children: list[Contract] = []
    for child in node.children:
        child_ctx = spec.child_context(context, node, tuple(children))
        children.append(infer_node(child, child_ctx, registry, contracts))
    contract = spec.infer(context, node, tuple(children))
    require(compatible(context.state, contract.inputs), f"missing or incompatible inputs for {node.op}")
    merge(context.state, contract.outputs)
    require(isinstance(contract.raises, frozenset), f"{node.op} must explicitly declare exception effects")
    # A well-formed node, which has a contract, then meets the frameworks' specific conditions or violates one.
    failed = next((item.name for item in spec.conditions if not item.holds(context, node, tuple(children))), None)
    require(failed is None, f"violates a framework-specific condition: {node.op} ({failed})")
    contracts[node.uid] = contract
    return contract


def check_exclusions(root: Node, registry: Registry):
    ops = {node.op for node in root.walk()}
    for node in root.walk():
        spec = registry[node.op]
        excluded = spec.excludes.union(*(item.excludes for item in spec.conditions if item.excluding(node, root))) & ops
        require(not excluded, f"{node.op} cannot share a program with {sorted(excluded)}")


# --- What a run may do: the structural facts that framework-specific conditions are stated with -----------------------

LOOPS = frozenset({"repeat", "loop"})  # Composites running their body at most `count` times.


def reruns(node: Node, contracts: dict[str, Contract] | None = None) -> int:
    """How often a composite may run each of its children: a loop up to `count` times, a retry up to `attempts`
    (once, where the `contracts` show that its body cannot fail)."""
    if node.op == "retry":
        return node.params["attempts"] if contracts is None or contracts[node.children[0].uid].raises else 1
    return node.params["count"] if node.op in LOOPS else 1


def pauses(node: Node) -> int:
    """Upper bound on pausing-node activations in one call, including nested workflows."""
    return 1 if node.op == "request" else reruns(node) * sum(pauses(child) for child in node.children)


def approvals(node: Node, replies: dict[str, tuple], runs: int = 1) -> dict[str, int]:
    """Upper bound, per model node, on the tool calls one call may ask to approve: each run of the
    node asks at most once per tool call of its longest script, and loops and retries rerun it."""
    if node.op == "model":
        return {node.uid: runs * max((sum(map(len, script["turns"])) for script in replies.get(node.uid, ())),
                                     default=0)}
    again = node.params["count"] if node.op in LOOPS else node.params["attempts"] if node.op == "retry" else 1
    return {uid: bound for child in node.children for uid, bound in approvals(child, replies, runs * again).items()}


def resumable(node: Node, guarded: bool = False) -> frozenset[str]:
    """The failures a failed call may be resumed from: those of atoms outside every retry and recovery.
    Resuming runs such an atom again and keeps what completed before it failed; a retry or recovery may
    run its body as one step, which some frameworks redo whole on resuming and others do not."""
    if not node.children:
        return frozenset() if guarded else frozenset({f"{node.uid}:user"})
    guarded = guarded or node.op in {"retry", "recover"}
    return frozenset().union(*(resumable(child, guarded) for child in node.children))


def may_precede(root: Node, first: str, then: str) -> bool:
    """Whether a run of node `first` may complete before a run of node `then` starts, within one run of `root`:
    `first` comes earlier in a sequence or is a recovery's body before its handler, runs beside `then` in a
    parallel, or a composite around both runs its body again (a repeat or loop of several iterations, a retry
    of several attempts, a map's instances)."""
    parent = {child.uid: node for node in root.walk() for child in node.children}

    def chain(uid):  # The node and its ancestors within `root`, innermost first.
        found = [uid]
        while found[-1] in parent:
            found.append(parent[found[-1]].uid)
        return found
    nodes, before, after = {node.uid: node for node in root.walk()}, chain(first), chain(then)
    common = next(uid for uid in before if uid in after)
    meet = nodes[common]
    if common not in (first, then):
        order = [child.uid for child in meet.children]
        earlier = order.index(before[before.index(common) - 1]) < order.index(after[after.index(common) - 1])
        if meet.op == "parallel" or meet.op in {"sequence", "recover"} and earlier:
            return True
    around = before[before.index(common) + (common in (first, then)):]
    return any(nodes[uid].op in LOOPS and nodes[uid].params["count"] > 1 or nodes[uid].op == "map"
               or nodes[uid].op == "retry" and nodes[uid].params["attempts"] > 1 for uid in around)


def store_cell(uid: str) -> Address:
    """A store's private heap cell: an address no other node has."""
    return (*uid.split("."), "value")


def restartable(body: Node, contract: Contract, registry: Registry, failures: frozenset[str] | None = None) -> bool:
    """Whether restarting `body` and resuming it from its failure are indistinguishable: it cannot fail, or no
    interaction with its environment may complete before one of its failures in the same attempt, and it reads
    no heap cell it may have written before, except a store's private cell, which the store writes before
    reading."""
    failures = contract.raises if failures is None else failures  # Those that restart it, all by default.
    if not failures:  # A body that cannot fail is never restarted.
        return True
    sources = [effect.removesuffix(":user") for effect in failures]

    def again(uid):  # A failure source runs again within an attempt, other than after it failed, in a loop or a map.
        return any(item.op in LOOPS and item.params["count"] > 1 or item.op == "map"
                   for item in body.walk() if uid.startswith(item.uid + "."))
    if any(may_precede(body, item.uid, source) if item.uid != source else again(source)
           for item in body.walk() if registry[item.op].reply for source in sources):
        return False  # An interaction may complete before a failure of the same attempt.
    private = {store_cell(item.uid) for item in body.walk() if item.op == "store"}
    return not (set(contract.memory.reads) & set(contract.memory.writes)) - private


def redone(root: Node, registry: Registry, contracts: dict[str, Contract]) -> bool:
    """Whether resuming a call may redo work observably where frameworks differ on what they redo (the
    resumption conditions of its components), beyond the failed atom, which every framework runs again."""
    sources = resumable(root) & contracts[root.uid].raises  # Failures a call may be resumed from.
    return any(not item.resumed(node, root, registry, contracts, sources)
               for node in root.walk() for item in registry[node.op].conditions)


def resumes(exc: BaseException, case: Case, analysis: Analysis, used: int) -> bool:
    """Whether the application resumes a call that raised `exc` after resuming it `used` times: the
    failure is declared and resumable, and the input resumes a call that often."""
    effects = failure_effects(exc)
    return bool(effects) and used < case.inputs.resumes and effects <= analysis.contract.raises & resumable(
        case.program.root)


# --- A whole test case: the workflow with its input -------------------------------------------------------------------

@dataclass(frozen=True)
class Analysis:
    contract: Contract
    final_schema: Schema
    node_contracts: dict[str, Contract]
    cacheable: frozenset[str]  # Nodes (with their subtrees) a native cache may skip.


def analyze(case: Case, registry: Registry) -> Analysis:
    program, inputs = case.program, case.inputs
    require(all(map(plain_name, program.schema)), "state fields are plain names")
    require(1 <= len(inputs.calls) <= 5, "a case has between one and five calls")
    require(all(matches(program.schema, value, exact=True) for value in inputs.calls),
            "call input does not match workflow schema")
    identities = [node.uid for node in program.root.walk()]
    require(len(identities) == len(set(identities)), "duplicate node identities")

    def check_identity(node, expected):
        require(node.uid == expected, f"noncanonical node identity: {node.uid}")
        for index, child in enumerate(node.children):
            check_identity(child, f"{expected}.{index}")
    check_identity(program.root, "r")
    contracts: dict[str, Contract] = {}
    try:
        contract = infer_node(program.root, Context(program.schema), registry, contracts)
    except RecursionError:
        raise Invalid("program nested too deeply") from None
    check_exclusions(program.root, registry)
    require(not inputs.resumes or not redone(program.root, registry, contracts),
            "a resumed call may redo work observably")
    answering = {node.uid: node for node in program.root.walk() if registry[node.op].reply}
    require(set(inputs.replies) == set(answering), "missing or extra replies")
    require(type(inputs.resumes) is int and 0 <= inputs.resumes <= MAX_RESUMES, "invalid resumes")
    for uid, node in answering.items():
        values, domain = inputs.replies[uid], registry[node.op].reply
        require(isinstance(values, tuple) and bool(values) and all(domain.accepts(v, node) for v in values),
                f"invalid replies: {uid}")
    # A cache hit skips a whole subtree, so every node in it must be skippable.
    cacheable = frozenset(node.uid for node in program.root.walk()
                          if all(registry[item.op].cacheable for item in node.walk())
                          and not contracts[node.uid].memory.schema)
    return Analysis(contract, merge(program.schema, contract.outputs), contracts, cacheable)
