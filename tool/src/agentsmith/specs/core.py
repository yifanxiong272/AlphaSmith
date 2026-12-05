"""The components of the language: its 12 atoms and 9 composites, each as an `OpSpec`.

A specification gives a component's parameters with the values they may take where the node stands, the rule that
infers its contract (I, O, E, R, D) from its parameters and its children's contracts, the state each child sees, and
the framework-specific conditions some frameworks need. A rule that raises `Invalid` gives the composition no
contract: it is ill formed. Nothing here runs a workflow; the reference and every framework's lowering do.

In order: parameter domains, the state a child sees, the inference rules, the framework-specific conditions, and the
components themselves (`SPECS`, by name in `REGISTRY`).
"""

from dataclasses import replace

from ..analysis import may_precede, pauses, restartable, store_cell
from ..contracts import Contract, MemoryEffects, Type, merge, preferred, require, writable
from ..ir import Condition, OpSpec, ReplyDomain, SampledDomain
from ..models import generate_agent, generate_script, infer_agent, valid_agent, valid_script
from ..tools import generate_call, infer_call, valid_call


# --- Parameter domains: the values a parameter may take in a context --------------------------------------------------

def choices(*values):
    return lambda context: values


def fields(dtype):
    return lambda context: tuple(key for key, value in context.state.items() if value == dtype)


def predicates(context):
    """Any Boolean field; one written before weighs double, so a choice or fail meeting computed data uses it."""
    return (*sorted(key for key, value in context.updated.items() if value == Type.BOOL), *fields(Type.BOOL)(context))


def destinations(dtype):
    return lambda context: tuple(writable(dtype, context.state, context.targets))


def rewritten(dtype):
    """A field of the type that a node reads and writes back."""
    return lambda context: tuple(preferred(list(fields(dtype)(context)), context.targets))


# --- Parameter domains of the shared heap cells that `put` and `get` access -------------------------------------------

NAMESPACES, KEYS = ("shared", "other"), ("a", "b")


DEFAULTS = (-7, 0, 13, False, True, "", "missing")


def accessed(context):
    """Shared cells read or written before this node, by type."""
    return {address: dtype for address, dtype in context.heap.items() if address[0] in NAMESPACES}


def cell_namespaces(context):
    """Any namespace; one accessed before weighs double, so a get often meets a put, in this call or,
    as the store outlives a call, in the next one."""
    return (*sorted({namespace for namespace, _ in accessed(context)}), *NAMESPACES)


def cell_keys(context):
    return (*sorted(key for namespace, key in accessed(context) if namespace == context.params["namespace"]), *KEYS)


def cell_type(context):
    return accessed(context).get((context.params["namespace"], context.params["key"]))


def put_sources(context):
    """A field of the cell's type if it was accessed before (any other would conflict), else any."""
    return tuple(key for key, dtype in context.state.items() if cell_type(context) in (None, dtype))


def read_defaults(context):
    """A default of the cell's type if it was accessed before (any other would conflict), else any."""
    return tuple(value for value in DEFAULTS if cell_type(context) is None or cell_type(context).accepts(value))


def default_type(value):
    return next(t for t in Type if t.accepts(value))


# --- The state a child sees -------------------------------------------------------------------------------------------

def sequence_context(context, node, previous):
    return replace(context, state=merge(context.state, *(c.outputs for c in previous)),
                   updated=merge(context.updated, *(c.outputs for c in previous)),
                   heap=merge(context.heap, *(c.memory.schema for c in previous)))


def branch_context(context, node, previous):
    """The second branch of a choice or recover is generated knowing what the first one writes."""
    return replace(context, targets=previous[0].outputs) if previous else context


def loop_context(context, node, previous):
    """A loop's body is generated knowing that writing the predicate decides when the loop ends."""
    return replace(context, targets={node.params["predicate"]: Type.BOOL})


def map_context(context, node, previous):
    return replace(context, state=merge(context.state, {node.params["index"]: Type.INT}))


# --- Inference rules of atoms -----------------------------------------------------------------------------------------

def pure(inputs, outputs):
    return Contract(inputs, outputs, frozenset())


def store_infer(context, node, children):
    address = store_cell(node.uid)
    return Contract({node.params["src"]: Type.INT}, {node.params["dst"]: Type.INT}, frozenset(),
                    MemoryEffects({address: Type.INT}, {address: Type.INT}))


def put_infer(context, node, children):
    src = node.params["src"]
    address = (node.params["namespace"], node.params["key"])
    return Contract({src: context.state[src]}, {}, frozenset(),
                    MemoryEffects(writes={address: context.state[src]}))


def get_infer(context, node, children):
    dtype = default_type(node.params["default"])
    address = (node.params["namespace"], node.params["key"])
    return Contract({}, {node.params["dst"]: dtype}, frozenset(), MemoryEffects(reads={address: dtype}))


# --- Inference rules of composites ------------------------------------------------------------------------------------

def sequence_infer(context, node, children):
    first, second = children
    inputs = merge(first.inputs, {k: v for k, v in second.inputs.items() if k not in first.outputs})
    return Contract(inputs, merge(first.outputs, second.outputs), first.raises | second.raises,
                    first.memory.union(second.memory))


def passed(left, right):
    """The fields only one of two alternatives writes: when the other runs, they keep their values, so the
    composite reads them, and the state has the same fields whichever alternative ran."""
    return {key: dtype for key, dtype in merge(left.outputs, right.outputs).items()
            if (key in left.outputs) != (key in right.outputs)}


def choice_infer(context, node, children):
    left, right = children
    return Contract(merge({node.params["predicate"]: Type.BOOL}, left.inputs, right.inputs, passed(left, right)),
                    merge(left.outputs, right.outputs), left.raises | right.raises, left.memory.union(right.memory))


def recovery_infer(context, node, children):
    body, handler = children
    # All declared effects of THIS body are caught; handler effects are not.
    return Contract(merge(body.inputs, handler.inputs, passed(body, handler)), merge(body.outputs, handler.outputs),
                    handler.raises, body.memory.union(handler.memory))


def consumes_replies(context, node):
    """Whether a subtree interacts with its environment: a pause, a model run or a flaky execution. Each advances a
    reply counter, a store location of the contract's footprint that inference does not track, so this checks it."""
    return any(context.registry[item.op].reply for item in node.walk())


def parallel_infer(context, node, children):
    left, right = children
    # Branches write disjoint fields and do not interfere on the heap or the reply counters (Bernstein's conditions).
    require(set(left.outputs).isdisjoint(right.outputs), "parallel branches write one field")
    require(left.memory.independent(right.memory), "parallel branches interfere on the heap")
    # Whether the sibling of a failing branch completes, is cancelled or never starts is left open by the classical
    # semantics (each framework documents its own policy), so at most one branch may fail, beside a sibling with no
    # observable effect.

    def quiet(branch, contract):
        return not contract.memory.writes and not consumes_replies(context, branch)
    require(not (left.raises and right.raises), "both parallel branches may fail")
    require((not left.raises or quiet(node.children[1], right)) and (not right.raises or quiet(node.children[0], left)),
            "a parallel branch may fail beside a sibling with observable effects")
    return Contract(merge(left.inputs, right.inputs), merge(left.outputs, right.outputs), left.raises | right.raises,
                    left.memory.union(right.memory))


def repeat_infer(context, node, children):
    return children[0]


def loop_infer(context, node, children):
    """The body's inputs and the predicate; and its outputs, which a loop running no time passes on."""
    body, = children
    return Contract(merge(body.inputs, {node.params["predicate"]: Type.BOOL}, body.outputs), body.outputs,
                    body.raises, body.memory)


MAP_LIMIT = 3  # Instances of a map at most; a larger count is clamped, a negative one runs none.


def map_infer(context, node, children):
    """Instances run side by side as copies of one body: their footprints must not interfere (no heap write, no
    reply consumed, since a reply counter is part of the store) and they may fail only alike (one failure source)."""
    body, = children
    require(not body.memory.writes and not consumes_replies(context, node.children[0]),
            "a map body writes the heap or consumes replies")
    require(len(body.raises) <= 1, "a map body has several failure sources")
    inputs = {key: dtype for key, dtype in body.inputs.items() if key != node.params["index"]}
    return Contract(merge(inputs, {node.params["count"]: Type.INT}), body.outputs, body.raises, body.memory)


# --- Framework-specific conditions, each named after the documented behavior that needs it ----------------------------

def forked(node) -> bool:
    """Whether a graph runs a branch as one node of the fork's step, on the state at the fork: an atom, a nested
    graph (a subgraph, a retry, a map, whose instances are sent the state at the fork), or a recovery whose
    handler is atomic (an error handler receives the failed node's input)."""
    return (not node.children or node.op in {"subgraph", "retry", "map"}
            or node.op == "recover" and not node.children[1].children)


# The reference evaluates both branches on the state at the fork. Frameworks that run a graph in synchronized
# steps (LangGraph's graph API, LangGraph.js) run a branch's later steps after its sibling has written, so a
# branch running over several steps reads no field its sibling writes.
COMPOSITE_READS = Condition("composite-reads", lambda context, node, children: all(
    forked(branch) or set(sibling.outputs).isdisjoint(contract.inputs)
    for branch, contract, sibling in ((node.children[0], children[0], children[1]),
                                      (node.children[1], children[1], children[0]))))


# Frameworks whose parallel branches share one mutable state (CrewAI's flow state) let a branch read whatever its
# sibling wrote before, so no branch reads a field its sibling writes.
SHARED_READS = Condition("shared-reads", lambda context, node, children: all(
    set(sibling.outputs).isdisjoint(contract.inputs) for contract, sibling in ((children[0], children[1]),
                                                                              (children[1], children[0]))))


# A retry reruns its whole body in most frameworks, as the reference does, but ADK resumes it from the failed
# node, so restarting the body and resuming it from its failure must be indistinguishable: the body interacts
# with its environment only through its one failure source, run once per attempt (not under a repeat in the
# body), and reads no heap cell an earlier attempt could have written, except a store's private cell, which the
# store writes before reading.
RETRY_RESTARTABLE = Condition("retry-restartable", lambda context, node, children:
                              restartable(node.children[0], children[0], context.registry))


# A retry runs its body again after a failure, pausing again where the body pauses, but LlamaIndex retries single
# steps, so it retries a composite body as a nested workflow, whose waits are not its parent's: no such body pauses
# where the retry takes effect (a body that cannot fail, or a single attempt, runs once, in the workflow itself).
RETRIED_STEPS = Condition("retried-steps", lambda context, node, children: (
    not node.children[0].children or not pauses(node.children[0])
    or not (children[0].raises and node.params["attempts"] > 1)))


# Resuming a call reruns its failed atom. Like the reference, most frameworks keep a failure that a retry or
# recovery handled before, but Microsoft's functional workflows replay it in both and LangGraph's functional
# recoveries in theirs, so no reply decides a failure that a retry or recovery handles before a failure the
# call may be resumed from.
def handled(name):
    return Condition(name, resumed=lambda node, root, registry, contracts, sources: node.op == "retry" and (
        node.params["attempts"] < 2) or not any(  # A single attempt handles nothing.
        registry[item.op].reply and contracts[item.uid].raises
        and any(may_precede(root, item.uid, source.removesuffix(":user")) for source in sources)
        for item in node.children[0].walk()))


RESUMED_RETRIED, RESUMED_RECOVERED = handled("resumed-retried-failures"), handled("resumed-recovered-failures")


# Resuming a call inside a nested workflow continues it in most frameworks, as in the reference, but Microsoft's
# graph workflows, LlamaIndex's nested workflows, LangGraph's child graphs without a checkpointer and CrewAI's
# nested flows run it again from its start, which must be indistinguishable.
RESUMED_NESTED = Condition("resumed-nested", resumed=lambda node, root, registry, contracts, sources: (
    not contracts[node.uid].raises & sources
    or restartable(node.children[0], contracts[node.children[0].uid], registry, contracts[node.uid].raises & sources)))


# Resuming after a pause keeps a failure that a retry or recovery handled before in most frameworks, as the
# reference does, but Microsoft's functional workflows replay it in both and LangGraph's functional recoveries in
# theirs, which makes a failed service call before the pause again, so no unreliable service a retry or recovery
# handles may run before a request there.
def handled_flaky(node) -> bool:
    """Whether a retry or recovery handles a flaky failure: one in its body, which a retry runs again."""
    return (node.op == "recover" or node.params["attempts"] > 1) and any(
        item.op == "flaky" for item in node.children[0].walk())


def flaky_before(node, root, pausing) -> bool:
    """Whether a flaky failure that `node` handles may run before one of the `pausing` nodes."""
    return handled_flaky(node) and any(may_precede(root, item.uid, pause) for pause in pausing
                                       for item in node.children[0].walk() if item.op == "flaky")


def flaky_before_pause(node, root) -> bool:
    return flaky_before(node, root, [item.uid for item in root.walk() if item.op == "request"])


RETRIED_FLAKY, RECOVERED_FLAKY = (Condition(name, excludes=frozenset({"request"}), excluding=flaky_before_pause)
                                  for name in ("retried-flaky-without-pause", "recovered-flaky-without-pause"))


# --- The components ---------------------------------------------------------------------------------------------------

SPECS = (
    OpSpec("add", {"field": rewritten(Type.INT), "delta": choices(-3, -1, 0, 1, 5)},
           lambda c, n, _: pure({n.params["field"]: Type.INT}, {n.params["field"]: Type.INT})),
    OpSpec("assign", {"dst": destinations(Type.INT), "value": choices(-7, 0, 13)},
           lambda c, n, _: pure({}, {n.params["dst"]: Type.INT})),
    OpSpec("render", {"src": fields(Type.INT), "dst": destinations(Type.STR)},
           lambda c, n, _: pure({n.params["src"]: Type.INT}, {n.params["dst"]: Type.STR})),
    OpSpec("length", {"src": fields(Type.STR), "dst": destinations(Type.INT)},
           lambda c, n, _: pure({n.params["src"]: Type.STR}, {n.params["dst"]: Type.INT})),
    OpSpec("invoke", {"call": SampledDomain(lambda rng, c: generate_call(rng, c.state, c.targets),
                                             lambda call, c: valid_call(call, c.state))},
           lambda c, n, _: infer_call(n.params["call"], c.state)),
    # A model run: the program registers tools; the model's replies (one script per run) are inputs.
    OpSpec("model", {"agent": SampledDomain(lambda rng, c: generate_agent(rng, c.state, c.targets),
                                            lambda value, c: valid_agent(value, c.state))},
           lambda c, n, _: infer_agent(n.params["agent"], c.state),
           reply=ReplyDomain(lambda rng, n: generate_script(rng, n.params["agent"]),
                             lambda script, n: valid_script(script, n.params["agent"])), cacheable=False),
    OpSpec("request", {"dst": destinations(Type.INT)},
           lambda c, n, _: pure({}, {n.params["dst"]: Type.INT}),
           reply=ReplyDomain(lambda rng, n: Type.INT.sample(rng), lambda value, n: Type.INT.accepts(value)),
           cacheable=False),
    OpSpec("store", {"src": fields(Type.INT), "dst": destinations(Type.INT)},
           store_infer),
    OpSpec("put", {"namespace": cell_namespaces, "key": cell_keys,
                   "src": put_sources},
           put_infer),
    OpSpec("get", {"namespace": cell_namespaces, "key": cell_keys, "default": read_defaults,
                   "dst": lambda c: destinations(default_type(c.params["default"]))(c)},
           get_infer),
    # Fails when its predicate holds, else passes its field through.
    OpSpec("fail", {"field": rewritten(Type.INT), "predicate": predicates},
           lambda c, n, _: Contract({n.params["predicate"]: Type.BOOL, n.params["field"]: Type.INT},
                                   {n.params["field"]: Type.INT}, frozenset((f"{n.uid}:user",)))),
    # An unreliable external service: whether each execution fails is the environment's reply.
    # Frameworks that redo handled failures when a pause is resumed keep a handled one away from requests.
    OpSpec("flaky", {"field": rewritten(Type.INT)},
           lambda c, n, _: Contract({n.params["field"]: Type.INT}, {n.params["field"]: Type.INT},
                                    frozenset((f"{n.uid}:user",))),
           reply=ReplyDomain(lambda rng, n: bool(rng.getrandbits(1)), lambda value, n: type(value) is bool),
           cacheable=False),
    OpSpec("sequence", {}, sequence_infer, arity=2, child_context=sequence_context),
    # Takes effect when its body may fail.
    OpSpec("recover", {}, recovery_infer, arity=2, child_context=branch_context,
           effective=lambda c, n, children: bool(children[0].raises),
           conditions=(RESUMED_RECOVERED, RECOVERED_FLAKY)),
    OpSpec("subgraph", {}, lambda c, n, children: children[0], arity=1, conditions=(RESUMED_NESTED,)),
    OpSpec("parallel", {}, parallel_infer, arity=2,
           conditions=(COMPOSITE_READS, SHARED_READS)),
    OpSpec("choice", {"predicate": predicates}, choice_infer, arity=2, child_context=branch_context),
    OpSpec("repeat", {"count": choices(1, 2, 3)}, repeat_infer, arity=1),
    # While the predicate holds, at most `count` times: a loop whose exit depends on the data.
    # Takes effect on the data when its body rewrites its predicate and the predicate is checked again.
    OpSpec("loop", {"count": choices(1, 2, 3), "predicate": predicates}, loop_infer, arity=1,
           child_context=loop_context,
           effective=lambda c, n, children: n.params["predicate"] in children[0].outputs and n.params["count"] > 1),
    # One instance per index below the count, on the same state plus the index; their updates are
    # combined field by field in index order: ints added, strings concatenated, Booleans or-ed.
    OpSpec("map", {"count": fields(Type.INT), "index": lambda c: tuple(name for name in ("i", "j", "k")
                                                                       if name not in c.state)},
           map_infer, arity=1, child_context=map_context),
    # Up to `attempts` runs in total; only declared failures are retried, without delay.
    # Takes effect when its body may fail and it may run again.
    OpSpec("retry", {"attempts": choices(1, 2, 3)}, lambda c, n, children: children[0], arity=1,
           conditions=(RETRY_RESTARTABLE, RETRIED_STEPS, RESUMED_RETRIED, RETRIED_FLAKY),
           effective=lambda c, n, children: bool(children[0].raises) and n.params["attempts"] > 1),
)


REGISTRY = {spec.name: spec for spec in SPECS}
