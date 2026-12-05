"""Programs as CrewAI Flows of generated methods.

Every node becomes methods triggered by the completion of others, so the flow's listeners are
the program's control flow: a sequence listens to its first part, a parallel's branches listen to
the same trigger and their join is `and_` of both, a choice is a router whose labels start its
branches, joined by `or_`, and a loop is a router sending its body's label again, counting its
iterations in the flow state. The methods read and write the flow's one shared state, a dict or a
Pydantic model, which keeps each program field under a key of its own. CrewAI recovers and retries no
listener, so a recovery is a router running its body as a nested flow, whose label starts the handler,
and a retry, a map and, by option, a subgraph run
their body as nested flows inside one method. A request is a method under `@human_feedback`, whose
listener receives the reply, or by option a method calling `Flow.ask`; a nested flow's pause is not its
parent's, so a subgraph that may pause is inlined.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import prod
from typing import Any

from crewai.flow import HumanFeedbackPending, HumanFeedbackProvider, human_feedback
from crewai.flow.flow import Flow, and_, listen, or_, router, start
from crewai.flow.flow_config import flow_config
from crewai.flow.persistence import persist
from crewai.flow.runtime import FlowState
from crewai.tools import tool
from pydantic import create_model

from ...analysis import LOOPS, Analysis, pauses
from ...contracts import InjectedFailure, SchemaViolation
from ...events import Trace
from ...execution import Replies
from ...functions import FUNCTIONS, chosen, combined, instances
from ...ir import Node
from ...tools import arguments, build_callable, tool_name
from ..native import checked_span, checked_update, component, declared
from .tools import model_payload


# --- Atoms: one payload per atom, from the state to its update --------------------------------------------------------

Payload = Callable[[dict], Any]  # state -> update, or an awaitable one (a model run).


def _function(factory):
    def action(node, compiler) -> Payload:
        return factory(node)
    action.__name__ = factory.__name__
    return action


def _invoke(node, compiler) -> Payload:
    call = node.params["call"]
    native = tool(tool_name(node.uid))(build_callable(call["tool"], tool_name(node.uid)))
    return lambda state: {call["dst"]: native.run(**arguments(call["args"], state))}


def _flaky(node, compiler) -> Payload:
    def payload(state):
        if compiler.replies.next(node.uid):
            raise InjectedFailure(f"{node.uid}:user")
        return {node.params["field"]: state[node.params["field"]]}
    return payload


def _store(node, compiler) -> Payload:
    address = (*node.uid.split("."), "value")

    def payload(state):
        compiler.heap[address] = state[node.params["src"]]
        return {node.params["dst"]: compiler.heap[address]}
    return payload


def _put(node, compiler) -> Payload:
    def payload(state):
        compiler.heap[(node.params["namespace"], node.params["key"])] = state[node.params["src"]]
        return {}
    return payload


def _get(node, compiler) -> Payload:
    def payload(state):
        return {node.params["dst"]: compiler.heap.get((node.params["namespace"], node.params["key"]),
                                                      node.params["default"])}
    return payload


ACTIONS: dict[str, Callable[[Node, Any], Payload]] = {
    **{name: _function(factory) for name, factory in FUNCTIONS.items()},
    "invoke": _invoke, "model": model_payload, "flaky": _flaky, "store": _store, "put": _put, "get": _get,
    "request": lambda node, compiler: None,  # A method under `@human_feedback`; see Compiler.request.
}


# --- The keys of the flow state, and the ways a request gets its reply ------------------------------------------------

MEMORY = {"store", "put", "get"}


def key(name: str) -> str:
    """A program field's key in the flow state: prefixed, so that it never meets CrewAI's own `id`, a name a
    Pydantic model reserves (`model_config`) or a loop's counter."""
    return "f_" + name


def counter(node: Node) -> str:
    """The state key counting a loop's iterations, which no program field's key starts like."""
    return node.uid.replace(".", "_") + "_count"


class Paused(HumanFeedbackProvider):
    """Asks for the reply elsewhere: the flow pauses, CrewAI saves it, and the reply resumes a restored one."""

    def request_feedback(self, context, flow):
        raise HumanFeedbackPending(context=context)


@dataclass
class Answering(HumanFeedbackProvider):
    """Collects the reply while the flow waits."""

    trace: Trace
    replies: Replies

    def request_feedback(self, context, flow):
        uid, identity = component(context.method_name), f"{context.flow_id}:{context.method_name}"
        self.trace.protocol("pause", (uid, identity))
        self.trace.protocol("answer", identity)
        return str(self.replies.next(uid))


@dataclass
class Asking:
    """The application's input provider for `Flow.ask`: it answers at once. `Flow.ask` turns a provider's error into
    no reply, so the error is kept for the asking method to raise."""

    trace: Trace
    replies: Replies
    error: BaseException | None = None

    def request_input(self, message, flow, metadata=None):
        from crewai.flow.flow_context import current_flow_method_name
        uid, identity = message, f"{flow.flow_id}:{current_flow_method_name.get('unknown')}"
        try:
            self.trace.protocol("pause", (uid, identity))
            self.trace.protocol("answer", identity)
            return str(self.replies.next(uid))
        except Exception as exc:
            self.error = exc
            raise


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

@dataclass
class Compiler:
    analysis: Analysis
    program: Node  # The program's root, whose nodes every nested flow's state may hold fields of.
    trace: Trace
    replies: Replies
    heap: dict  # The application's store of heap cells, outside the flow.
    methods: str = "async"  # Methods are coroutines, or plain functions CrewAI runs on worker threads.
    state: str = "dict"  # The flow state: a dict, or a Pydantic model of the program's fields.
    nested: bool = False  # Subgraphs that cannot pause run as nested flows.
    feedback: str = "pause"  # A request pauses the flow, its provider collects the reply while it waits, or it asks.
    persistence: Any = None  # Where `@persist` saves every flow's state after each method; none: no `@persist`.
    persist_scope: str = "class"  # `@persist` on each flow class, or on each of its methods.
    cache: bool = True  # Whether agents cache tool results.
    namespace: dict = field(default_factory=dict)  # The flow class's methods.

    def name(self, node: Node, role: str) -> str:
        return f"{node.uid.replace('.', '_')}_{role}"

    def __post_init__(self):
        """The keys of every field a state of the program may hold, and of the loops' counters."""
        found = {name: dtype for schema in (self.analysis.final_schema, *(contract.inputs for contract in
                 self.analysis.node_contracts.values())) for name, dtype in schema.items()}
        self.names = {key(name): name for name in found}
        self.fields = {**{key(name): dtype.python_type for name, dtype in found.items()},
                       **{counter(node): int for node in self.program.walk() if node.op in LOOPS}}

    @staticmethod
    def items(flow: Flow) -> dict:
        """The flow state's values, by their keys there."""
        return dict(flow.state) if isinstance(flow.state, dict) else vars(flow.state)

    def read(self, flow: Flow) -> dict:
        """The program's fields in the flow state."""
        items = self.items(flow)
        return {name: items[stored] for stored, name in self.names.items() if items.get(stored) is not None}

    def encoded(self, state: dict) -> dict:
        """A state of the program as the flow state holds it."""
        return {key(name): value for name, value in state.items()}

    def write(self, flow: Flow, update: dict):
        """A program update into the flow state."""
        self.store(flow, self.encoded(update))

    @staticmethod
    def store(flow: Flow, values: dict):
        """Values into the flow state, by their keys there."""
        for stored, value in values.items():
            if isinstance(flow.state, dict):
                flow.state[stored] = value
            else:
                setattr(flow.state, stored, value)

    def method(self, name: str, decorators, function):
        """A flow method running `function(flow, received)`: a coroutine, or a plain function on a thread."""
        if self.methods == "async":
            async def run(flow, received=None):
                return await function(flow, received)
        else:  # CrewAI runs it on a worker thread, which has no event loop of its own.
            def run(flow, received=None):
                return asyncio.run(function(flow, received))
        run.__name__ = run.__qualname__ = name
        if self.persistence is not None and self.persist_scope == "methods":
            run = persist(self.persistence)(run)
        for decorate in reversed(decorators):
            run = decorate(run)
        self.namespace[name] = run
        return name

    async def wait(self, uid: str, state: dict):
        if self.trace.delay:
            await asyncio.sleep(self.trace.delay(uid, state))

    def child(self, node: Node) -> type[Flow]:
        """A nested flow running `node` from a state to a state; its methods are its own."""
        return replace(self, namespace={}).compile(node)

    async def run_nested(self, flow: type[Flow], state: dict) -> dict:
        """A nested flow's final state from `state`: awaited in a coroutine method, else kicked off on a thread."""
        instance = flow()
        if self.methods == "async":
            await instance.kickoff_async(inputs=self.encoded(state))
        else:
            await asyncio.to_thread(instance.kickoff, inputs=self.encoded(state))
        return self.read(instance)

    def compile(self, root: Node) -> type[Flow]:
        self.method("r_begin", [start()], lambda flow, received: asyncio.sleep(0))
        self.emit(root, "r_begin")
        # A loop's router runs once more than its body, per run of every enclosing loop's body: a bound on any
        # method's runs, above CrewAI's default.
        bound = max(100, prod(item.params["count"] + 1 for item in root.walk() if item.op in LOOPS))
        if self.state == "model":
            model = create_model("ProgramState", __base__=FlowState,
                                 **{name: (dtype | None, None) for name, dtype in self.fields.items()})
            base = Flow[model]
        else:
            base = Flow
        # The bound is the class's default, so that flows CrewAI restores (`from_pending`, `from_checkpoint`) keep it.
        flow = type("ProgramFlow", (base,), {**self.namespace, "max_method_calls": bound,
                                             "__annotations__": {"max_method_calls": int}})
        if self.persistence is not None and self.persist_scope == "class":
            flow = persist(self.persistence)(flow)
        return flow

    def emit(self, node: Node, trigger) -> Any:
        """Lower `node` to methods started by `trigger`; return the trigger of its completion."""
        if node.op == "request":
            return self.request(node, trigger)
        if node.op in ACTIONS:
            return self.leaf(node, trigger)
        return COMPOSITES[node.op](self, node, trigger)

    def leaf(self, node: Node, trigger):
        payload, contract = ACTIONS[node.op](node, self), self.analysis.node_contracts[node.uid]

        async def run(flow, received):
            state = self.read(flow)
            await self.wait(node.uid, state)
            with checked_span(node.uid, contract, self.trace, state):
                update = payload(state)
                self.write(flow, checked_update(node.uid, contract, await update if inspect.isawaitable(update) else update))
        return self.method(self.name(node, "run"), [listen(trigger)], run)

    def request(self, node: Node, trigger):
        """A method whose output is reviewed, and its listener writing the reply it receives; or, under `ask`, one
        method asking the application's input provider and writing its reply."""
        contract = self.analysis.node_contracts[node.uid]
        if self.feedback == "ask":
            async def asked(flow, received):
                state = self.read(flow)
                provider = flow_config.input_provider
                reply = flow.ask(node.uid)
                if reply is None and isinstance(provider, Asking) and provider.error is not None:
                    error, provider.error = provider.error, None
                    raise error
                if not isinstance(reply, str) or not reply.lstrip("-").isdigit():
                    raise SchemaViolation(f"{node.uid}: Flow.ask returned no reply: {reply!r}")
                await self.wait(node.uid, state)
                with checked_span(node.uid, contract, self.trace, state):
                    self.write(flow, checked_update(node.uid, contract, {node.params["dst"]: int(reply)}))
            return self.method(self.name(node, "run"), [listen(trigger)], asked)
        provider = Paused() if self.feedback == "pause" else Answering(self.trace, self.replies)
        asked = self.method(self.name(node, "ask"),
                            [listen(trigger), human_feedback(message=node.uid, provider=provider)],
                            lambda flow, received: asyncio.sleep(0))

        async def run(flow, received):
            if not isinstance(getattr(received, "feedback", None), str) or not received.feedback.lstrip("-").isdigit():
                raise SchemaViolation(f"{node.uid}: the listener received no reply: {received!r}")
            state = self.read(flow)
            await self.wait(node.uid, state)
            with checked_span(node.uid, contract, self.trace, state):
                self.write(flow, checked_update(node.uid, contract, {node.params["dst"]: int(received.feedback)}))
        return self.method(self.name(node, "run"), [listen(asked)], run)


# --- Composites: one recipe per composite, which lays out its children with the framework's own control flow ----------

def _sequence(c: Compiler, node: Node, trigger):
    return c.emit(node.children[1], c.emit(node.children[0], trigger))


def _parallel(c: Compiler, node: Node, trigger):
    return and_(*(c.emit(child, trigger) for child in node.children))


def _choice(c: Compiler, node: Node, trigger):
    labels = c.name(node, "then"), c.name(node, "else")

    async def route(flow, received):
        return labels[0] if chosen(node, c.read(flow)) else labels[1]
    c.method(c.name(node, "route"), [router(trigger)], route)
    return or_(*(c.emit(child, label) for child, label in zip(node.children, labels)))


def _looping(c: Compiler, node: Node, trigger, again: Callable[[dict], bool]):
    """An entry resetting the counter, and a router after it and after each iteration."""
    count, body, done = counter(node), c.name(node, "body"), c.name(node, "done")

    async def enter(flow, received):
        c.store(flow, {count: 0})
    entered = c.method(c.name(node, "enter"), [listen(trigger)], enter)

    async def test(flow, received):
        iterations = c.items(flow)[count]
        if iterations < node.params["count"] and again(c.read(flow)):
            c.store(flow, {count: iterations + 1})
            return body
        return done
    c.method(c.name(node, "test"), [router(or_(entered, c.emit(node.children[0], body)))], test)
    return done


def _repeat(c: Compiler, node: Node, trigger):
    return _looping(c, node, trigger, lambda state: True)


def _loop(c: Compiler, node: Node, trigger):
    return _looping(c, node, trigger, lambda state: chosen(node, state))


def _map(c: Compiler, node: Node, trigger):
    body = c.child(node.children[0])
    outputs = c.analysis.node_contracts[node.children[0].uid].outputs

    async def fan(flow, received):
        starts = instances(node, c.read(flow))
        if c.methods == "async":
            results = await asyncio.gather(*(c.run_nested(body, item) for item in starts))
        else:
            results = [await c.run_nested(body, item) for item in starts]
        c.write(flow, combined(node.uid, outputs, results))
    return c.method(c.name(node, "map"), [listen(trigger)], fan)


def _run_nested(c: Compiler, node: Node, trigger, role: str):
    body = c.child(node.children[0])
    outputs = c.analysis.node_contracts[node.uid].outputs

    async def run(flow, received):
        c.write(flow, {key: value for key, value in (await c.run_nested(body, c.read(flow))).items() if key in outputs})
    return c.method(c.name(node, role), [listen(trigger)], run)


def _subgraph(c: Compiler, node: Node, trigger):
    if not c.nested or pauses(node):
        return c.emit(node.children[0], trigger)
    return _run_nested(c, node, trigger, "run")


def _retry(c: Compiler, node: Node, trigger):
    """Up to `attempts` runs of the body as a nested flow from the retry's own state, on its declared failures only."""
    body, raises = c.child(node.children[0]), c.analysis.node_contracts[node.children[0].uid].raises
    outputs = c.analysis.node_contracts[node.uid].outputs

    async def attempt(flow, received):
        state = c.read(flow)
        for attempt in range(node.params["attempts"]):
            try:
                final = await c.run_nested(body, state)
                break
            except Exception as exc:
                if not declared(exc, raises) or attempt == node.params["attempts"] - 1:
                    raise
        c.write(flow, {key: value for key, value in final.items() if key in outputs})
    return c.method(c.name(node, "attempt"), [listen(trigger)], attempt)


def _recover(c: Compiler, node: Node, trigger):
    """A router running the body as a nested flow: its label continues after the recovery, or starts the
    handler on the state the recovery started from."""
    body, raises = c.child(node.children[0]), c.analysis.node_contracts[node.children[0].uid].raises
    outputs = c.analysis.node_contracts[node.uid].outputs
    labels = c.name(node, "ok"), c.name(node, "caught")

    async def attempt(flow, received):
        try:
            final = await c.run_nested(body, c.read(flow))
        except Exception as exc:
            if not declared(exc, raises):
                raise
            return labels[1]
        c.write(flow, {key: value for key, value in final.items() if key in outputs})
        return labels[0]
    c.method(c.name(node, "try"), [router(trigger)], attempt)
    return or_(labels[0], c.emit(node.children[1], labels[1]))


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice, "repeat": _repeat, "loop": _loop,
              "map": _map, "subgraph": _subgraph, "retry": _retry, "recover": _recover}
