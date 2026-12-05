"""IR-to-graph recipes and scoped continuations; no execution or oracle logic."""

from __future__ import annotations

import inspect
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypedDict

from langgraph.channels.delta import DeltaChannel
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.runtime import Runtime
from langgraph.types import CachePolicy, Command, Overwrite, RetryPolicy, Send

from ...analysis import LOOPS, Analysis
from ...contracts import SchemaViolation, Type, project
from ...events import Trace
from ...functions import chosen, combined, instances
from ...ir import Node, Program
from ..native import declared
from .actions import ActionFactory, checked_action


# --- State channels ---------------------------------------------------------------------------------------------------

def _schema(name, fields, collectors=(), delta=False):
    # Plain fields use LangGraph's default last-value channels, which reject two
    # writes to one field in a superstep; parallel branches never write the same field.
    # A map's instances all report to one collector, a channel with a reducer: a BinaryOperatorAggregate, or a
    # DeltaChannel, whose checkpoints keep the writes and replay them through the reducer.
    channel = Annotated[list, DeltaChannel(_collected)] if delta else Annotated[list, _collect]
    return TypedDict(name, {**{key: dtype.python_type for key, dtype in fields.items()},
                            **dict.fromkeys(collectors, channel)})


def _collect(collected: list, reported: list | None) -> list:
    """A map's instance results; reporting None starts a new collection."""
    return [] if reported is None else [*collected, *reported]


def _collected(collected: list, reports: list) -> list:
    """`_collect` over a batch of reports, as a DeltaChannel reduces them."""
    for reported in reports:
        collected = _collect(collected, reported)
    return collected


def _visible(state: dict) -> dict:
    return {key: value for key, value in state.items() if not key.startswith("_")}  # Hidden channels are not fields.


# --- Composites: one recipe per composite, which lays out its children with the framework's own control flow ----------

def _sequence(compiler, node, tail):
    left = compiler.emit(node.children[0], tail=False)
    right = compiler.emit(node.children[1], tail=tail)
    compiler.builder.add_edge(left[1], right[0])
    return left[0], right[1]


def _parallel(compiler, node, tail):
    branches = [compiler.emit(child, tail=False) for child in node.children]
    start, end = compiler.name(node, "fork"), compiler.name(node, "join")
    compiler.builder.add_node(start, lambda state: {})
    compiler.add_exit(end, tail)
    for entry, _ in branches:
        compiler.builder.add_edge(start, entry)
    compiler.builder.add_edge([exit for _, exit in branches], end)
    return start, end


def _choice(compiler, node, tail):
    start, end = compiler.name(node, "choose"), compiler.name(node, "join")
    left = compiler.emit(node.children[0], tail=False)
    right = compiler.emit(node.children[1], tail=False)
    compiler.add_exit(end, tail)
    compiler.route(start, lambda state: {}, lambda state: left[0] if chosen(node, state) else right[0],
                   (left[0], right[0]))
    compiler.builder.add_edge(left[1], end)
    compiler.builder.add_edge(right[1], end)
    return start, end


def _repeat(compiler, node, tail):
    counter = compiler.channel(node)
    start, tick, end = (compiler.name(node, suffix) for suffix in ("start", "tick", "done"))
    body = compiler.emit(node.children[0], tail=False)
    compiler.builder.add_node(start, lambda state: {counter: 0})
    compiler.add_exit(end, tail)
    compiler.builder.add_edge(start, body[0])
    compiler.builder.add_edge(body[1], tick)
    compiler.route(tick, lambda state: {counter: state[counter] + 1},
                   lambda state: body[0] if state[counter] < node.params["count"] else end, (body[0], end))
    return start, end


def _loop(compiler, node, tail):
    """Enter and go round while the predicate holds and the count allows, as a back edge would."""
    counter = compiler.channel(node)
    start, tick, end = (compiler.name(node, suffix) for suffix in ("start", "tick", "done"))
    body = compiler.emit(node.children[0], tail=False)
    compiler.add_exit(end, tail)

    def proceed(state):
        return body[0] if state[counter] < node.params["count"] and chosen(node, state) else end
    compiler.route(start, lambda state: {counter: 0}, proceed, (body[0], end))
    compiler.builder.add_edge(body[1], tick)
    compiler.route(tick, lambda state: {counter: state[counter] + 1}, proceed, (body[0], end))
    return start, end


def _map(compiler, node, tail):
    """Send one task per instance to a node running the body's compiled graph; join in index order."""
    body, collector = node.children[0], compiler.channel(node)
    graph, outputs = compiler.child_graph(body), compiler.analysis.node_contracts[body.uid].outputs
    start, run, end = (compiler.name(node, suffix) for suffix in ("map", "instance", "combine"))

    def combine(state):
        updates = [update for _, update in sorted(state[collector], key=lambda result: result[0])]
        return compiler.finish(state, {**combined(node.uid, outputs, updates), collector: compiler.cleared()}, tail)

    compiler.builder.add_node(start, lambda state: {collector: compiler.cleared()})
    if compiler.asynchronous:  # The body graph runs on the framework's async loop under an async API.
        async def instance(state):
            return {collector: [(state[node.params["index"]], await graph.ainvoke(state))]}
    else:
        def instance(state):
            return {collector: [(state[node.params["index"]], graph.invoke(state))]}
    compiler.builder.add_node(run, instance, timeout=compiler.timeout)
    compiler.builder.add_node(end, combine, defer=compiler.defer)
    compiler.builder.add_conditional_edges(
        start, lambda state: [Send(run, item) for item in instances(node, _visible(state))] or end, [run, end])
    compiler.builder.add_edge(run, end)
    return start, end


def _subgraph(compiler, node, tail):
    entry, exit = compiler.name(node), compiler.name(node, "return")
    compiler.builder.add_node(entry, compiler.child_graph(node.children[0], return_target=exit), timeout=compiler.timeout)
    compiler.builder.add_edge(entry, exit)
    compiler.add_exit(exit, tail)
    return entry, exit


def _error_handler(action, caught):
    """Adapt LangGraph's failure context; undeclared errors always propagate.

    A handler resumed after a pause receives its failure as the string LangGraph checkpointed.
    That failure was checked when the handler first ran, and the handler reads no failure, so
    a resumption that should not happen shows in the reference differential. An asynchronous
    action makes an asynchronous handler, which LangGraph awaits.
    """
    def check_failure(error: NodeError):
        if not isinstance(error.error, str) and not declared(error.error, caught):
            if isinstance(error.error, BaseException):
                raise error.error
            raise SchemaViolation("error handler received an invalid failure context")

    if inspect.iscoroutinefunction(action):
        async def arecovery(state: dict, error: NodeError, runtime: Runtime) -> Command:
            check_failure(error)
            return await action(state, runtime)
        return arecovery

    def recovery(state: dict, error: NodeError, runtime: Runtime) -> Command:
        check_failure(error)
        return action(state, runtime)
    return recovery


def _recover(compiler, node, tail):
    """The body is one node whose error handler catches its declared failures: an atomic handler runs in
    the error handler, and a composite one is routed to, its nodes beside the body's."""
    body, handler = node.children
    entry, exit = compiler.name(node), compiler.name(node, "recover")
    if handler.op in compiler.actions:
        action, destinations = compiler.action(handler, tail=tail, destination=exit, role="handler"), (exit,)
    else:
        routed = compiler.emit(handler, tail=False)
        action, destinations = lambda state, runtime: Command(goto=routed[0]), (exit, routed[0])
        compiler.builder.add_edge(routed[1], exit)
    recovery = _error_handler(action, compiler.analysis.node_contracts[body.uid].raises)
    compiler.builder.add_node(entry, compiler.materialize(body), error_handler=recovery,
                              retry_policy=RetryPolicy(max_attempts=1), destinations=destinations,
                              timeout=compiler.timeout)
    compiler.builder.add_edge(entry, exit)
    compiler.add_exit(exit, tail)
    return entry, exit


def child_graphs(root):
    """The subtrees compiled as graphs of their own: subgraph and map bodies, composite recovery and retry bodies."""
    return [node.children[0] for node in root.walk()
            if node.op in {"subgraph", "map"} or node.op in {"recover", "retry"} and node.children[0].children]


def retrying(node, analysis):
    """The native policy of a retry: its attempts, no delay, and only the body's declared failures."""
    raises = analysis.node_contracts[node.children[0].uid].raises
    return RetryPolicy(max_attempts=node.params["attempts"], initial_interval=0, jitter=False,
                       retry_on=lambda exc: declared(exc, raises))


def _retry(compiler, node, tail):
    entry, exit = compiler.name(node), compiler.name(node, "retried")
    compiler.builder.add_node(entry, compiler.materialize(node.children[0]),
                              retry_policy=retrying(node, compiler.analysis), timeout=compiler.timeout)
    compiler.builder.add_edge(entry, exit)
    compiler.add_exit(exit, tail)
    return entry, exit


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "subgraph": _subgraph,
              "recover": _recover, "choice": _choice, "repeat": _repeat, "loop": _loop, "retry": _retry, "map": _map}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

@dataclass
class Compiler:
    program: Program
    analysis: Analysis
    actions: dict[str, ActionFactory]
    composites: dict[str, Callable]
    trace: Trace
    store: Any = None
    cache: Any = None
    lowering: str = "structured"
    routing: str = "edges"
    asynchronous: bool = False  # Invoked through ainvoke or astream.
    child_checkpointer: bool | None = None  # A child graph's own compile(checkpointer=...).
    defer: bool = False  # Join and exit nodes run once nothing else is pending.
    step_timeout: float | None = None
    timeout: Any = None  # A TimeoutPolicy of every node running the program's components.
    delta: bool = False  # Maps collect in DeltaChannels rather than BinaryOperatorAggregates.
    overwrite: bool = False  # A map's collection is cleared by an Overwrite, bypassing the reducer, rather than by None.
    return_target: str | None = None
    output_node: Node | None = None
    builder: StateGraph = field(init=False, repr=False)

    def __post_init__(self):
        output_fields = (self.analysis.final_schema if self.output_node is None
                         else self.analysis.node_contracts[self.output_node.uid].outputs)
        output = _schema("GeneratedOutput", output_fields)
        nodes = list(self.program.root.walk())
        counters = {self.channel(item): Type.INT for item in nodes if item.op in LOOPS}
        indices = {item.params["index"]: Type.INT for item in nodes if item.op == "map"}
        collectors = [self.channel(item) for item in nodes if item.op == "map"]
        self.builder = StateGraph(_schema("GeneratedState", {**self.analysis.final_schema, **counters, **indices},
                                          collectors, self.delta), output_schema=output)

    @staticmethod
    def name(node, suffix="node"):
        return f"{node.uid.replace('.', '_')}_{suffix}"

    def cleared(self):
        """The write that clears a map's collection."""
        return Overwrite([]) if self.overwrite else None

    @staticmethod
    def channel(node):
        """A node's own state channel (a loop counter, a map's collector); fields never start with `_`."""
        return f"_agentsmith_{node.op}_{node.uid.replace('.', '_')}"

    def child_graph(self, node, *, return_target=None):
        # A fresh builder also gives composed recovery bodies an isolated failure
        # boundary. They have no parent continuation; explicit subgraphs do.
        child = replace(self, output_node=node, return_target=return_target)
        return child.compile(node, checkpointer=self.child_checkpointer)

    def materialize(self, node):
        """Produce a node action or a compiled workflow accepted by add_node."""
        return self.timed(self.action(node)) if node.op in self.actions else self.child_graph(node)

    def timed(self, action):
        """Under a node timeout, an action as an async node: LangGraph times only those."""
        if self.timeout is None or inspect.iscoroutinefunction(action):
            return action

        async def node(state: dict, runtime: Runtime):
            return action(state, runtime)
        return node

    def finish(self, state, update, tail, destination=None):
        """Encode continuation only after the payload's update has been checked."""
        if tail and self.return_target is not None and self.lowering == "direct-return":
            successor = {**dict(state), **update}
            fields = self.analysis.node_contracts[self.output_node.uid].outputs
            return Command(update=project(fields, successor, f"{self.output_node.uid}: returned state"),
                           goto=self.return_target, graph=Command.PARENT)
        if destination is not None:
            return Command(update=update, goto=destination)
        return update

    def route(self, name, update, successor, targets):
        """A node writing `update`, then going to `successor` of the updated state: through a
        conditional edge, or through the node's own Command(goto)."""
        if self.routing == "command":
            def node(state):
                written = update(state)
                return Command(update=written, goto=successor({**state, **written}))
            self.builder.add_node(name, node, destinations=targets)
        else:
            self.builder.add_node(name, update)
            self.builder.add_conditional_edges(name, successor, list(targets))

    def add_exit(self, name, tail):
        self.builder.add_node(name, lambda state: self.finish(state, {}, tail), defer=self.defer)

    def action(self, node, tail=False, *, destination=None, role="node"):
        action = self.actions[node.op](node)
        return checked_action(action, self.analysis.node_contracts[node.uid], node.uid, self.trace,
                              lambda state, update: self.finish(state, update, tail, destination), role=role,
                              asynchronous=self.asynchronous)

    def emit(self, node, tail=False):
        if node.op in self.actions:
            return self.emit_action(node, tail=tail)
        return self.composites[node.op](self, node, tail)

    def emit_action(self, node, *, tail=False):
        name = self.name(node)
        cacheable = self.cache is not None and node.uid in self.analysis.cacheable
        self.builder.add_node(name, self.timed(self.action(node, tail)), cache_policy=CachePolicy() if cacheable else None,
                              timeout=self.timeout)
        return name, name

    def compile(self, node, *, checkpointer=None):
        entry, exit = self.emit(node, tail=True)
        self.builder.add_edge(START, entry)
        self.builder.add_edge(exit, END)
        graph = self.builder.compile(store=self.store, cache=self.cache, checkpointer=checkpointer)
        graph.step_timeout = self.step_timeout
        return graph
