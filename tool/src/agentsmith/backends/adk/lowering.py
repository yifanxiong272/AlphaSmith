"""Lower IR structure to ADK Workflow graphs; nodes carry the state as their input/output."""

import asyncio
import inspect
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import wraps
from typing import Any

from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.adk.events.request_input import RequestInput
from google.adk.workflow import START, FunctionNode, JoinNode, RetryConfig, Workflow
from google.adk.workflow import node as native_node
from google.genai import types

from ...analysis import Analysis
from ...contracts import InjectedFailure, SchemaViolation
from ...events import Trace
from ...execution import Replies
from ...functions import FUNCTIONS, chosen, combined, instances
from ...ir import Node
from ...models import render
from ..native import checked_span, checked_update, joined
from .tools import invoke_call, model_run


# --- Atoms: one payload per atom, from the state to its update --------------------------------------------------------

Payload = Callable[[dict[str, Any], Any, Any], Awaitable[dict[str, Any]]]  # (state, context, reply) -> update


SCOPES = {"session": "", "user": "user:", "app": "app:"}  # ADK's state prefixes; temp: ends with the invocation.


def key(address: tuple[str, ...], scope: str = "session") -> str:
    """Session-state key of a heap address in one of ADK's state scopes."""
    return SCOPES[scope] + "agentsmith/" + "/".join(address)


def _function(factory):
    @wraps(factory)  # Report the shared function as the native binding.
    def action(node, compiler) -> Payload:
        function = factory(node)

        async def payload(state, ctx, reply):
            return function(state)
        return payload
    return action


def _invoke(node, compiler) -> Payload:
    native = invoke_call(node)

    async def payload(state, ctx, reply):
        return await native(state, ctx)
    return payload


def _model(node, compiler) -> Payload:
    agent, run = node.params["agent"], model_run(node, approval=bool(compiler.option.get("adk.tool_approval")),
                                                 callbacks=bool(compiler.option.get("adk.agent_callbacks")),
                                                 output_key=bool(compiler.option.get("adk.output_key")))

    async def payload(state, ctx, reply):
        prompt = render({field: state[field] for field in agent["prompt"]})
        answer = await run(ctx, compiler.replies.upcoming(node.uid), prompt)
        compiler.replies.delivered(node.uid)
        return {agent["dst"]: answer}
    return payload


def _request(node, compiler) -> Payload:
    async def payload(state, ctx, reply):
        return {node.params["dst"]: reply}
    return payload


def _flaky(node, compiler) -> Payload:
    field_ = node.params["field"]

    async def payload(state, ctx, reply):
        if compiler.replies.next(node.uid):
            raise InjectedFailure(f"{node.uid}:user")
        return {field_: state[field_]}
    return payload


async def write(ctx, compiler, cell: str, value):
    """Write a heap cell: into the session state, or as the JSON text of the next version of an artifact."""
    if compiler.artifacts:
        await ctx.save_artifact(cell, types.Part.from_text(text=json.dumps(value)))
    else:
        ctx.state[cell] = value


async def read(ctx, compiler, cell: str, default=None):
    if not compiler.artifacts:
        return ctx.state.get(cell, default)
    part = await ctx.load_artifact(cell)
    return default if part is None else json.loads(part.text)


def _store(node, compiler) -> Payload:
    cell = compiler.cell((*node.uid.split("."), "value"))

    async def payload(state, ctx, reply):
        await write(ctx, compiler, cell, state[node.params["src"]])
        return {node.params["dst"]: await read(ctx, compiler, cell)}
    return payload


def _put(node, compiler) -> Payload:
    cell = compiler.cell((node.params["namespace"], node.params["key"]))

    async def payload(state, ctx, reply):
        await write(ctx, compiler, cell, state[node.params["src"]])
        return {}
    return payload


def _get(node, compiler) -> Payload:
    cell = compiler.cell((node.params["namespace"], node.params["key"]))

    async def payload(state, ctx, reply):
        return {node.params["dst"]: await read(ctx, compiler, cell, node.params["default"])}
    return payload


ACTIONS: dict[str, Callable[[Node, Any], Payload]] = {
    **{name: _function(factory) for name, factory in FUNCTIONS.items()},
    "invoke": _invoke, "model": _model, "request": _request, "flaky": _flaky,
    "store": _store, "put": _put, "get": _get,
}
RUN_NODE = {"invoke", "model"}  # Payloads calling ctx.run_node, which requires rerun_on_resume.
HEAP = {"store", "put", "get"}


# --- The forms of a node function that ADK accepts --------------------------------------------------------------------

def coroutines(artifacts: bool) -> set[str]:
    """The actions whose functions stay coroutines whatever `adk.functions` says: their payloads await, or (flaky)
    draw their outcome from reply counters that functions on pool threads would share; where artifacts hold the
    heap, its actions await the artifact service too."""
    return RUN_NODE | {"flaky"} | (HEAP if artifacts else set())


def completed(coroutine):
    """The value of a coroutine that returns without suspending, run in the calling thread."""
    try:
        coroutine.send(None)
    except StopIteration as stop:
        return stop.value
    coroutine.close()
    raise SchemaViolation("a synchronous node's payload suspended")


def fields(function):
    """A node function of (ctx, node_input) over the state, taking the state's fields as keyword parameters instead,
    as FunctionNode binds them under `parameter_binding="node_input"`; of the same kind, which ADK runs it by. ADK
    finds the context by its annotation and binds no field named as a parameter, so the parameters take names
    reserved for adapters."""
    if inspect.isasyncgenfunction(function):
        async def bound(_ctx: Context, **_state):
            async for item in function(_ctx, _state):
                yield item
    elif inspect.iscoroutinefunction(function):
        async def bound(_ctx: Context, **_state):
            return await function(_ctx, _state)
    elif inspect.isgeneratorfunction(function):
        def bound(_ctx: Context, **_state):
            yield from function(_ctx, _state)
    else:
        def bound(_ctx: Context, **_state):
            return function(_ctx, _state)
    return bound


def styled(function, style: str):
    """A synchronous node function of (ctx, node_input), as it is or as a generator yielding its result once."""
    if style == "sync":
        return function

    def generate(ctx, node_input):
        yield function(ctx, node_input)
    # ADK binds the input by its annotation; not by functools.wraps, whose __wrapped__ ADK unwraps to the function.
    generate.__annotations__ = function.__annotations__
    return generate


# --- Composites: one recipe per composite, which lays out its children with the framework's own control flow ----------

def _sequence(compiler, node):
    left, right = compiler.emit(node.children[0]), compiler.emit(node.children[1])
    compiler.edges.append((left[1], right[0]))
    return left[0], right[1]


def _parallel(compiler, node):
    branches = [compiler.emit(child) for child in node.children]
    fork, join = compiler.relay(compiler.name(node, "fork")), JoinNode(name=compiler.name(node, "join"))
    outputs = [compiler.analysis.node_contracts[child.uid].outputs for child in node.children]
    exits = [exit.name for _, exit in branches]

    def merge(node_input: dict):
        if set(node_input) != set(exits):
            raise SchemaViolation(f"{node.uid}: join received {sorted(node_input)}")
        return joined(node.uid, [node_input[name] for name in exits], outputs)

    merged = FunctionNode(func=merge, name=compiler.name(node, "merge"))
    compiler.edges.append((fork, tuple(entry for entry, _ in branches)))
    compiler.edges.extend((exit, join) for _, exit in branches)
    compiler.edges.append((join, merged))
    return fork, merged


def _choice(compiler, node):
    left, right = compiler.emit(node.children[0]), compiler.emit(node.children[1])

    def route(ctx, node_input: dict):
        return compiler.emitted(ctx, node_input, chosen(node, node_input))

    router = FunctionNode(func=route, name=compiler.name(node, "choice"))
    join = compiler.relay(compiler.name(node, "join"))
    compiler.edges.append((router, {True: left[0], False: right[0]}))
    compiler.edges.extend(((left[1], join), (right[1], join)))
    return router, join


def _repeat(compiler, node):
    """The iteration count travels with the state, so concurrent runs of one loop (map instances)
    and replays each keep their own; fields never start with an underscore."""
    body = compiler.emit(node.children[0])
    counter, count = f"_agentsmith_repeat_{node.uid}", node.params["count"]

    def start(node_input: dict):
        return {**node_input, counter: 0}

    def tick(ctx, node_input: dict):
        state = {**node_input, counter: node_input[counter] + 1}
        return compiler.emitted(ctx, state, state[counter] < count)

    def done(node_input: dict):
        return {key: value for key, value in node_input.items() if key != counter}

    entry = FunctionNode(func=start, name=compiler.name(node, "start"))
    latch = FunctionNode(func=tick, name=compiler.name(node, "tick"))
    leave = FunctionNode(func=done, name=compiler.name(node, "done"))
    compiler.edges.extend(((entry, body[0]), (body[1], latch), (latch, {True: body[0], False: leave})))
    return entry, leave


def _loop(compiler, node):
    """Enter and go round while the predicate holds and the count allows; the count travels with
    the state, as a repeat's does."""
    body = compiler.emit(node.children[0])
    counter, count = f"_agentsmith_loop_{node.uid}", node.params["count"]

    def advanced(ctx, state: dict):
        return compiler.emitted(ctx, state, state[counter] < count and chosen(node, state))

    def start(ctx, node_input: dict):
        return advanced(ctx, {**node_input, counter: 0})

    def tick(ctx, node_input: dict):
        return advanced(ctx, {**node_input, counter: node_input[counter] + 1})

    def done(node_input: dict):
        return {key: value for key, value in node_input.items() if key != counter}

    entry = FunctionNode(func=start, name=compiler.name(node, "start"))
    latch = FunctionNode(func=tick, name=compiler.name(node, "tick"))
    leave = FunctionNode(func=done, name=compiler.name(node, "done"))
    compiler.edges.extend(((entry, {True: body[0], False: leave}), (body[1], latch),
                           (latch, {True: body[0], False: leave})))
    return entry, leave


def mapped(node: Node, compiler, instance: Callable, name: str) -> Callable:
    """A map: its instances run as one parallel worker over their states; outputs come in input order."""
    worker = native_node(instance, name=name, rerun_on_resume=True, parallel_worker=True,
                         max_parallel_workers=compiler.option.get("adk.concurrency"))
    outputs = compiler.analysis.node_contracts[node.children[0].uid].outputs

    async def run(ctx, node_input: dict):
        items = instances(node, node_input)
        results = await ctx.run_node(worker, node_input=items) if items else []
        return {**node_input, **combined(node.uid, outputs, results)}
    return run


def _map(compiler, node):
    body = compiler.nested().compile(node.children[0], compiler.name(node, "body"))

    async def instance(ctx, node_input: dict):
        return await ctx.run_node(body, node_input=node_input)
    run = mapped(node, compiler, instance, compiler.name(node, "instances"))
    entry = FunctionNode(func=run, name=compiler.name(node, "map"), rerun_on_resume=True)
    return entry, entry


def _subgraph(compiler, node):
    child = compiler.nested().compile(node.children[0], compiler.name(node, "workflow"),
                                      retry=retrying(node, compiler.backoff))
    return child, child


def _retry(compiler, node):
    if compiler.retried_action(node):
        action = compiler.action(node.children[0], retrying(node, compiler.backoff))
        return action, action
    return _subgraph(compiler, node)


def retrying(node: Node, backoff: bool = False) -> RetryConfig | None:
    """A retry's native policy, None for any other node: its attempts, injected failures only, and no delay, or
    a negligible one growing by a jittered exponential backoff up to a cap."""
    if node.op != "retry":
        return None
    delays = dict(initial_delay=0.001, backoff_factor=2.0, max_delay=0.004, jitter=0.5) if backoff else dict(
        initial_delay=0, jitter=0)
    return RetryConfig(max_attempts=node.params["attempts"], exceptions=[InjectedFailure], **delays)


COMPOSITES = {"sequence": _sequence, "parallel": _parallel, "choice": _choice, "retry": _retry,
              "repeat": _repeat, "loop": _loop, "subgraph": _subgraph, "map": _map}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

@dataclass
class Compiler:
    analysis: Analysis
    trace: Trace
    replies: Replies = field(default_factory=lambda: Replies({}))
    option: dict = field(default_factory=dict)  # The backend's effective options.
    edges: list[tuple] = field(default_factory=list)
    root: bool = True  # The root workflow's compiler, whose input arrives as the run's message; nested ones get the state.

    def nested(self):
        """A compiler of a nested workflow, with the same options."""
        return type(self)(self.analysis, self.trace, self.replies, self.option, root=False)

    def cell(self, address: tuple[str, ...]) -> str:
        return key(address, self.option.get("adk.scope") or "session")

    def retried_action(self, node: Node) -> bool:
        """Whether a retry's policy goes on its body, a single action, rather than on a nested workflow."""
        return node.op == "retry" and self.option.get("adk.retry") == "node" and node.children[0].op in ACTIONS

    @property
    def artifacts(self) -> bool:
        """Whether artifacts, rather than the session state, hold the heap's cells (under the state's keys)."""
        return self.option.get("adk.heap") == "artifact"

    @property
    def backoff(self) -> bool:
        """Whether retries wait by an exponential backoff rather than not at all."""
        return self.option.get("adk.retry_delay") == "backoff"

    @property
    def timeout(self) -> float | None:
        """The timeout of action nodes and nested workflows, if any; it is set never to fire."""
        return self.option.get("adk.timeout")

    @staticmethod
    def name(node: Node, suffix="node"):
        return f"n_{node.uid.replace('.', '_')}_{suffix}"

    async def checked(self, node: Node, payload: Payload, state: dict, ctx, reply=None) -> dict:
        contract = self.analysis.node_contracts[node.uid]
        if self.trace.delay:
            await asyncio.sleep(self.trace.delay(node.uid, state))
        with checked_span(node.uid, contract, self.trace, state):
            return {**state, **checked_update(node.uid, contract, await payload(state, ctx, reply))}

    def settled(self, node: Node, payload: Payload, state: dict, ctx, reply=None) -> dict:
        """`checked` within a synchronous function: the payload completes without suspending, and the schedule's
        wait blocks the thread the function runs on."""
        contract = self.analysis.node_contracts[node.uid]
        if self.trace.delay:
            time.sleep(self.trace.delay(node.uid, state))
        with checked_span(node.uid, contract, self.trace, state):
            return {**state, **checked_update(node.uid, contract, completed(payload(state, ctx, reply)))}

    def style(self, node: Node) -> str | None:
        """How an action's functions are written if not as coroutines: plain functions, which ADK runs on its
        tool thread pool when one is configured, or generators, each step of which it runs there."""
        style = self.option.get("adk.functions")
        return style if style not in (None, "async") and node.op not in coroutines(self.artifacts) else None

    def stateful(self, func, **kwargs) -> FunctionNode:
        """A FunctionNode over a function of (ctx, node_input) whose input is the state, bound by the state
        (`parameter_binding="state"`, which passes `node_input` through), or by the input's fields."""
        if self.option.get("adk.binding") != "fields":
            return FunctionNode(func=func, **kwargs)
        return FunctionNode(func=fields(func), parameter_binding="node_input", **kwargs)

    def emitted(self, ctx, output, *route):
        """A node's result: returned, as an Event when it routes, or set on its context (`ctx.output`,
        `ctx.route`), which ADK documents as the output's source of truth and emits once the function returns."""
        if self.option.get("adk.emit") != "context":
            return Event(route=route[0], output=output) if route else output
        if route:
            ctx.route = route[0]
        ctx.output = output

    @staticmethod
    def answer(node: Node, reply) -> Any:
        if not isinstance(reply, dict) or set(reply) != {"value"}:
            raise SchemaViolation(f"{node.uid}: invalid resume input")
        return reply["value"]

    def action(self, node: Node, retry: RetryConfig | None = None):
        payload, style = ACTIONS[node.op](node, self), self.style(node)
        if node.op == "request":
            counter = key(("pause", *node.uid.split(".")))
            reused = self.option.get("adk.interrupt_ids") == "reused"

            def asked(ctx):
                """The pause's request, or else its reply: a distinct interrupt id per pause, or one id for every
                pause of the node, which ADK matches by count; the node reruns on resume and finds its reply
                under that id."""
                interrupt_id = node.uid if reused else f"{node.uid}#{ctx.state.get(counter, 0)}"
                if interrupt_id not in ctx.resume_inputs:
                    return RequestInput(interrupt_id=interrupt_id, message=node.uid), None
                reply = self.answer(node, ctx.resume_inputs[interrupt_id])
                if not reused:
                    ctx.state[counter] = ctx.state.get(counter, 0) + 1
                return None, reply

            async def pause(ctx, node_input: dict):
                request, reply = asked(ctx)
                yield request if request is not None else self.emitted(
                    ctx, await self.checked(node, payload, node_input, ctx, reply))

            def respond(ctx, node_input: dict):
                request, reply = asked(ctx)
                return request if request is not None else self.emitted(
                    ctx, self.settled(node, payload, node_input, ctx, reply))
            return self.stateful(styled(respond, style) if style else pause, name=self.name(node),
                                 rerun_on_resume=True, retry_config=retry, timeout=self.timeout)

        async def run(ctx, node_input: dict):
            return self.emitted(ctx, await self.checked(node, payload, node_input, ctx))

        def call(ctx, node_input: dict):
            return self.emitted(ctx, self.settled(node, payload, node_input, ctx))
        return self.stateful(styled(call, style) if style else run, name=self.name(node),
                             rerun_on_resume=node.op in RUN_NODE, retry_config=retry, timeout=self.timeout)

    @staticmethod
    def relay(name):
        def run(node_input: dict):
            return node_input
        return FunctionNode(func=run, name=name)

    def leaf(self, node: Node) -> tuple:
        """An action's native nodes, run in turn. A request may pause in a node that does not rerun on
        resume, whose output ADK documents to be the answer; the node after it adds the answer to the state
        the pause received, which the pause leaves in the session. Its pauses are counted as they are asked."""
        if node.op != "request" or self.option.get("adk.request") != "answer":
            return (self.action(node),)
        payload, reused = ACTIONS[node.op](node, self), self.option.get("adk.interrupt_ids") == "reused"
        counter, saved = key(("pause", *node.uid.split("."))), key(("asked", *node.uid.split(".")))
        style = self.style(node)

        def ask(ctx, node_input: dict):
            asked = ctx.state.get(counter, 0)
            ctx.state[counter], ctx.state[saved] = asked + 1, node_input
            return RequestInput(interrupt_id=node.uid if reused else f"{node.uid}#{asked}", message=node.uid)

        async def pause(ctx, node_input: dict):
            yield ask(ctx, node_input)

        async def answered(ctx, node_input):
            return self.emitted(ctx, await self.checked(node, payload, ctx.state[saved], ctx,
                                                        self.answer(node, node_input)))

        def respond(ctx, node_input):
            return self.emitted(ctx, self.settled(node, payload, ctx.state[saved], ctx, self.answer(node, node_input)))
        return (self.stateful(styled(ask, style) if style else pause, name=self.name(node, "pause"),
                              rerun_on_resume=False, timeout=self.timeout),
                FunctionNode(func=styled(respond, style) if style else answered, name=self.name(node),
                             timeout=self.timeout))

    def emit(self, node: Node):
        if node.op in ACTIONS:
            nodes = self.leaf(node)
            self.edges.extend(zip(nodes, nodes[1:]))
            return nodes[0], nodes[-1]
        return COMPOSITES[node.op](self, node)

    def compile(self, node: Node, name: str, retry: RetryConfig | None = None) -> Workflow:
        """The exit node's output is the workflow's output; ADK records it in output_for."""
        entry, _ = self.emit(node)
        if self.root and self.option.get("adk.binding") == "fields":
            # Input-bound nodes take the fields of a dict: a state-bound relay decodes the run's message first.
            first, entry = entry, self.relay(self.name(node, "input"))
            self.edges.append((entry, first))
        self.edges.append((START, entry))
        return Workflow(name=name, edges=self.edges, retry_config=retry, timeout=self.timeout,
                        max_concurrency=self.option.get("adk.concurrency"))
