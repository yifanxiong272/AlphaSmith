"""Programs as LlamaIndex Workflows of generated steps.

Every node becomes steps over event types of its own, so the workflow's event routing is
the program's control flow: a choice routes to one of two events, a loop sends its body's
event back, a parallel or map fans out to events that one step joins, a recovery is a
`catch_error` handler for a step running its body as a nested workflow, or, by option and
always if the body may pause, for the body's own steps, and a retried leaf has a retry
policy. A fan-out either returns a list of events, which a list-typed step receives, or
sends each event with `ctx.send_event`, which a step gathers with `ctx.collect_events` in a buffer of its own
activation; a list-typed step receives every event once the fan-out's stream closes, or, by
option, takes as many as the fan-out can send (`Collect(Take(n))`). An event carries the state
and a stack of frames: the counters of enclosing loops, the positions of map instances, the
activations of fan-outs and the state each enclosing recovery started from. Retried composites
and, by option, subgraphs that cannot pause run as nested workflows inside one step; a pause
inside a nested workflow would replay it, so a subgraph that may pause is inlined.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import prod
from typing import Annotated, Any, get_args

from pydantic import BaseModel, ConfigDict, Field
from uuid import uuid4

from llama_index.core.storage.kvstore import SimpleKVStore
from workflows import Context, Workflow, catch_error, step
from workflows.collect import Collect, Take
from workflows.context import PickleSerializer
from workflows.context.state_store import DictState
from workflows.decorators import WorkflowGraphCheck
from workflows.events import StartEvent, StepFailedEvent, StopEvent
from workflows.resource import Resource
from workflows.retry_policy import (retry_if_exception, retry_policy, stop_after_attempt, wait_exponential_jitter,
                                   wait_fixed, wait_none)

from ...analysis import LOOPS, Analysis, pauses
from ...contracts import InjectedFailure, SchemaViolation
from ...events import Trace
from ...execution import Replies
from ...functions import FUNCTIONS, MAP_LIMIT, chosen, combined, instances
from ...ir import Node
from ...models import render
from ...tools import arguments
from ..native import address_key, checked_span, checked_update, declared, joined
from .events import Answer, Ask, Progress, event
from .tools import invoke_tool, model_run


# --- Atoms, the run's start and stop events, and the heap in the run state --------------------------------------------

HEAP = "agentsmith"  # The key-value collection holding every heap cell.
RECOVERED = "agentsmith:recovered"  # Run-state key: the recovery activations already handled.
ASKED = "agentsmith:asked:"  # Run-state key prefix: the state a request was made from, by its activation.


Payload = Callable[[dict, Any], Any]  # (state, heap) -> update, possibly awaitable


def _function(factory):
    def action(node, compiler) -> Payload:
        function = factory(node)

        async def payload(state, heap):
            return function(state)
        return payload
    action.__name__ = factory.__name__
    return action


def _invoke(node, compiler) -> Payload:
    call, tool = node.params["call"], invoke_tool(node)

    async def payload(state, heap):
        output = await tool.acall(**arguments(call["args"], state))
        if output.is_error:
            raise SchemaViolation(f"{node.uid}: the tool reported an error: {output.content}")
        return {call["dst"]: output.raw_output}
    return payload


def _model(node, compiler) -> Payload:
    agent = node.params["agent"]
    run = model_run(agent, *compiler.agent)

    async def payload(state, heap):
        answer = await run(compiler.replies.upcoming(node.uid), render({name: state[name] for name in agent["prompt"]}))
        compiler.replies.delivered(node.uid)
        return {agent["dst"]: answer}
    return payload


def _flaky(node, compiler) -> Payload:
    field_ = node.params["field"]

    async def payload(state, heap):
        if compiler.replies.next(node.uid):
            raise InjectedFailure(f"{node.uid}:user")
        return {field_: state[field_]}
    return payload


class Begin(StartEvent):
    """A start event declaring the state it carries, given to `run(start_event=...)`."""
    state: dict[str, Any]


class End(StopEvent):
    """A stop event declaring the state it carries; a run that stops with it returns the event itself."""
    state: dict[str, Any]


def started(workflow: Workflow, state: dict, typed: bool, **kwargs):
    """A run of `workflow` from `state`: by keywords, which make its StartEvent, or by a typed start event."""
    return workflow.run(start_event=Begin(state=state), **kwargs) if typed else workflow.run(state=state, **kwargs)


def ended(result):
    """The state a run returned: its StopEvent's result, or the field of the typed stop event it returned."""
    return result.state if isinstance(result, End) else result


class Heap(BaseModel):
    """A typed run state: the heap's cells in a declared field; other keys (a recovery's record) are extra fields."""
    model_config = ConfigDict(extra="allow")
    cells: dict[str, Any] = Field(default_factory=dict)


class DictHeap(DictState):
    """A typed run state that is also a DictState: the cells in a declared field, other keys dynamic ones."""
    cells: dict[str, Any] = Field(default_factory=dict)


# The run state's model under each typed `llamaindex.heap`; "typed-path" reaches its field by store paths.
STATES = {"typed": Heap, "typed-dict": DictHeap, "typed-path": Heap}


async def write(heap, cell: str, value, typed=False, by_path=False):
    """Write a heap cell: into the resource's collection, or into the run's Context store, where it is a key
    of its own (an address holds no dot, which would nest a store path) or, in a typed state, an entry of
    its declared field, edited in place (`edit_state`) or set by its store path (`cells.<cell>`)."""
    if isinstance(heap, Context) and typed and not by_path:
        async with heap.store.edit_state() as state:
            state.cells[cell] = value
    elif isinstance(heap, Context):
        await heap.store.set(("cells." if typed else "") + cell, value)
    else:
        await heap.aput(cell, {"value": value}, collection=HEAP)


async def read(heap, cell: str, default=None, typed=False, by_path=False):
    if isinstance(heap, Context) and typed and not by_path:
        return (await heap.store.get_state()).cells.get(cell, default)
    if isinstance(heap, Context):
        return await heap.store.get(("cells." if typed else "") + cell, default=default)
    item = await heap.aget(cell, collection=HEAP)
    return default if item is None else item["value"]


def _store(node, compiler) -> Payload:
    cell = address_key((*node.uid.split("."), "value"))

    async def payload(state, heap):
        await write(heap, cell, state[node.params["src"]], compiler.typed, compiler.paths)
        return {node.params["dst"]: await read(heap, cell, typed=compiler.typed, by_path=compiler.paths)}
    return payload


def _put(node, compiler) -> Payload:
    cell = address_key((node.params["namespace"], node.params["key"]))

    async def payload(state, heap):
        await write(heap, cell, state[node.params["src"]], compiler.typed, compiler.paths)
        return {}
    return payload


def _get(node, compiler) -> Payload:
    cell = address_key((node.params["namespace"], node.params["key"]))

    async def payload(state, heap):
        return {node.params["dst"]: await read(heap, cell, node.params["default"], compiler.typed, compiler.paths)}
    return payload


ACTIONS: dict[str, Callable[[Node, Any], Payload]] = {
    **{name: _function(factory) for name, factory in FUNCTIONS.items()},
    "invoke": _invoke, "model": _model, "flaky": _flaky, "store": _store, "put": _put, "get": _get,
    "request": lambda node, compiler: None,  # Answered by the workflow's own wait; see Compiler.request.
}


# --- The compiler: a workflow tree to the framework's workflow --------------------------------------------------------

MEMORY = {"store", "put", "get"}


def inlined(body: Node, recovery: str) -> bool:
    """Whether a recovery's body runs as steps of the enclosing workflow: by option, or since a pause
    would replay a nested run."""
    return recovery == "inline" or pauses(body) > 0


@dataclass
class Compiler:
    analysis: Analysis
    trace: Trace
    replies: Replies
    heap: SimpleKVStore | None  # The heap's resource; none: the run's Context store holds the cells.
    typed: type | None = None  # That store's state model, if typed (`STATES`), holding the cells in a declared field.
    paths: bool = False  # Whether that field is reached by store paths rather than edited (`edit_state`).
    workers: int = 4
    nested: bool = False  # Subgraphs that cannot pause run as nested workflows.
    recovery: str = "nested"  # A recovery whose body cannot pause covers one nested run of it, or its inlined steps.
    agent: tuple = ("function", True)  # The agent loop of model nodes, and whether its LLM streams.
    join: str = "list"  # How fan-outs are joined: a returned list, received whole or taken, or collected events;
    # "slots" joins a parallel by a step with a parameter per branch, and a map from a returned list.
    resource: str = "sync"  # Whether the heap's resource factory is a plain function or an awaiting async one.
    validation: bool | str = True  # Whether workflows validate before they run; "graph": all but the graph checks.
    serializer: str = "json"  # The serializer of saved contexts: the default JSON one, or the pickle fallback.
    wait: str = "none"  # A retried step's wait before its next attempt: none, a negligible fixed delay or backoff.
    progress: bool = False  # Whether each action also writes its resulting state to the run's event stream.
    timeout: float | None = None  # The workflows' and waits' timeout, which never fires.
    runs: int | None = None  # Runs a workflow instance takes at once.
    events: bool = False  # Runs start and stop with typed events (`Begin`, `End`) rather than StartEvent and StopEvent.
    asking: bool = False  # Requests are returned by one step and answered to another, rather than awaited in one.
    prefix: str = "r"
    steps: list = field(default_factory=list)  # (function, retry policy)
    handlers: list = field(default_factory=list)  # (function, the steps it covers)
    catching: list = field(default_factory=list)  # Recoveries whose body is being compiled, innermost last.

    def name(self, node: Node, role: str) -> str:
        return f"{self.prefix}__{node.uid.replace('.', '_')}__{role}"

    def event(self, node: Node, role: str):
        return event("E_" + self.name(node, role))

    def add(self, name: str, function, annotations: dict, retry=None):
        function.__name__ = function.__qualname__ = name
        function.__annotations__ = annotations
        self.steps.append((function, retry))
        if self.catching:
            self.catching[-1][1].append(name)

    def resources(self) -> dict:
        """The heap as an injected resource, from a plain factory or from an async one that awaits, or the
        run's context, whose store holds the cells."""
        if self.heap is None:
            return {"heap": Context[self.typed] if self.typed else Context}

        async def heap():
            await asyncio.sleep(0)
            return self.heap
        factory = heap if self.resource == "async" else lambda: self.heap
        return {"heap": Annotated[SimpleKVStore, Resource(factory)]}

    def collected(self, events, size: int):
        """A list-typed parameter receiving a fan-out of at most `size` events."""
        return Annotated[list[events], Collect(Take(size))] if self.join == "take" else list[events]

    def child(self, node: Node, prefix: str) -> Callable[[], Workflow]:
        """A nested workflow running `node` from a state to a state; its steps are its own."""
        return replace(self, prefix=prefix, steps=[], handlers=[], catching=[]).compile(node)

    def compile(self, root: Node) -> Callable[[], Workflow]:
        entry = event("E_" + self.prefix + "__entry")

        async def start(ev):
            return entry(state=dict(ev.state), frames=[])
        self.add(self.prefix + "__start", start, {"ev": Begin if self.events else StartEvent, "return": entry})
        last = self.emit(root, entry)

        async def stop(ev):
            return End(state=ev.state) if self.events else StopEvent(result=ev.state)
        self.add(self.prefix + "__stop", stop, {"ev": last, "return": End if self.events else StopEvent})
        workflow = type(self.prefix + "_workflow", (Workflow,), {})
        for function, retry in self.steps:
            step(workflow=workflow, num_workers=self.workers, retry_policy=retry)(function)
        # Every recovery may run once per iteration of every enclosing loop, retry and map.
        bound = prod(item.params["count"] if item.op in LOOPS else item.params["attempts"] if item.op == "retry"
                     else MAP_LIMIT for item in root.walk() if item.op in {*LOOPS, "retry", "map"})
        for function, covered in self.handlers:
            workflow.add_step(catch_error(for_steps=covered, max_recoveries=bound)(function))
        skipped = set(get_args(WorkflowGraphCheck)) if self.validation == "graph" else None
        serializer = PickleSerializer() if self.serializer == "pickle" else None
        return lambda: workflow(timeout=self.timeout, disable_validation=not self.validation, skip_graph_checks=skipped,
                                serializer=serializer, num_concurrent_runs=self.runs)

    def emit(self, node: Node, entry) -> Any:
        """Lower `node` to steps taking `entry` events; return the event type they end with."""
        if node.op == "request":
            return self.request(node, entry)
        if node.op in ACTIONS:
            return self.leaf(node, entry)
        return COMPOSITES[node.op](self, node, entry)

    def leaf(self, node: Node, entry, retry=None):
        done, payload = self.event(node, "done"), ACTIONS[node.op](node, self)
        contract = self.analysis.node_contracts[node.uid]
        uses_heap = node.op in MEMORY

        async def run(ev, heap=None, ctx=None):
            state = dict(ev.state)
            if self.trace.delay:
                await asyncio.sleep(self.trace.delay(node.uid, state))
            with checked_span(node.uid, contract, self.trace, state):
                update = checked_update(node.uid, contract, await payload(state, heap))
            if self.progress:  # The run's context: its own parameter, or the heap's when the store holds the cells.
                (ctx or heap).write_event_to_stream(Progress(uid=node.uid, state={**state, **update}))
            return done(state={**state, **update}, frames=ev.frames)
        self.add(self.name(node, "run"), run, {"ev": entry, **(self.resources() if uses_heap else {}),
                                               **({"ctx": Context} if self.progress and not (
                                                   uses_heap and self.heap is None) else {}), "return": done}, retry)
        return done

    def request(self, node: Node, entry, retry=None):
        """A pause for the node's reply: its step waits for the answer (`wait_for_event`), or, by option, returns
        the request (an `InputRequiredEvent`) after saving its state in the run's store, and a step taking every
        answer (a `HumanResponseEvent`) continues from that state with the answer to its own request."""
        done, contract = self.event(node, "done"), self.analysis.node_contracts[node.uid]

        def waiter(ev) -> str:  # One activation per loop iteration.
            return ".".join([node.uid, *(str(frame["count"]) for frame in ev.frames if "count" in frame)])

        async def answered(state, frames, value):
            state = dict(state)
            if self.trace.delay:
                await asyncio.sleep(self.trace.delay(node.uid, state))
            with checked_span(node.uid, contract, self.trace, state):
                update = checked_update(node.uid, contract, {node.params["dst"]: value})
            return done(state={**state, **update}, frames=frames)

        if not self.asking:
            async def run(ctx: Context, ev):  # The code before the wait may replay, the rest runs once.
                key = waiter(ev)
                answer = await ctx.wait_for_event(Answer, waiter_event=Ask(uid=node.uid, waiter=key), waiter_id=key,
                                                  requirements={"waiter": key}, timeout=self.timeout)
                return await answered(ev.state, ev.frames, answer.value)
            self.add(self.name(node, "run"), run, {"ctx": Context, "ev": entry, "return": done}, retry)
            return done

        async def ask(ctx: Context, ev):
            key = waiter(ev)
            await ctx.store.set(ASKED + key.replace(".", ":"), {"uid": node.uid, "state": ev.state, "frames": ev.frames})
            return Ask(uid=node.uid, waiter=key)
        self.add(self.name(node, "ask"), ask, {"ctx": Context, "ev": entry, "return": Ask}, retry)

        async def answer(ctx: Context, ev):
            asked = await ctx.store.get(ASKED + ev.waiter.replace(".", ":"), default=None)
            if asked is None or asked["uid"] != node.uid:  # Another request's answer.
                return None
            return await answered(asked["state"], asked["frames"], ev.value)
        self.add(self.name(node, "answer"), answer, {"ctx": Context, "ev": Answer, "return": done | None})
        return done


# --- Composites: one recipe per composite, which lays out its children with the framework's own control flow ----------

def _sequence(c: Compiler, node: Node, entry):
    return c.emit(node.children[1], c.emit(node.children[0], entry))


def _choice(c: Compiler, node: Node, entry):
    left, right, done = c.event(node, "left"), c.event(node, "right"), c.event(node, "done")

    async def route(ev):
        return (left if chosen(node, ev.state) else right)(state=ev.state, frames=ev.frames)
    c.add(c.name(node, "route"), route, {"ev": entry, "return": left | right})
    ends = c.emit(node.children[0], left), c.emit(node.children[1], right)

    async def join(ev):
        return done(state=ev.state, frames=ev.frames)
    c.add(c.name(node, "join"), join, {"ev": ends[0] | ends[1], "return": done})
    return done


def frame_of(node: Node, frames: list) -> tuple[list, dict]:
    if not frames or frames[-1].get("uid") != node.uid:
        raise SchemaViolation(f"{node.uid}: an event lost the frame of its loop")
    return frames[:-1], frames[-1]


def _looping(c: Compiler, node: Node, entry, enters: Callable[[dict], bool], again: Callable[[dict, int], bool]):
    body, done = c.event(node, "body"), c.event(node, "done")

    async def start(ev):
        if not enters(ev.state):
            return done(state=ev.state, frames=ev.frames)
        return body(state=ev.state, frames=[*ev.frames, {"uid": node.uid, "count": 0}])
    c.add(c.name(node, "start"), start, {"ev": entry, "return": body | done})
    end = c.emit(node.children[0], body)

    async def tick(ev):
        outer, frame = frame_of(node, ev.frames)
        count = frame["count"] + 1
        if again(ev.state, count):
            return body(state=ev.state, frames=[*outer, {**frame, "count": count}])
        return done(state=ev.state, frames=outer)
    c.add(c.name(node, "tick"), tick, {"ev": end, "return": body | done})
    return done


def _repeat(c: Compiler, node: Node, entry):
    return _looping(c, node, entry, lambda state: True, lambda state, count: count < node.params["count"])


def _loop(c: Compiler, node: Node, entry):
    bound = node.params["count"]
    return _looping(c, node, entry, lambda state: bound > 0 and chosen(node, state),
                    lambda state, count: count < bound and chosen(node, state))


def _parallel(c: Compiler, node: Node, entry):
    if c.join == "collect":
        return _parallel_collected(c, node, entry)
    if c.join == "slots":
        return _parallel_slots(c, node, entry)
    left, right, done = c.event(node, "left"), c.event(node, "right"), c.event(node, "done")

    async def fork(ev):
        return [left(state=ev.state, frames=ev.frames), right(state=ev.state, frames=ev.frames)]
    c.add(c.name(node, "fork"), fork, {"ev": entry, "return": list[left | right]})
    ends = c.emit(node.children[0], left), c.emit(node.children[1], right)
    outputs = [c.analysis.node_contracts[child.uid].outputs for child in node.children]

    async def join(events):  # Never inside a recovery's inlined body, which gathers by `collect_events`.
        branches = {type(item): item for item in events}
        if len(events) != 2 or set(branches) != set(ends):
            raise SchemaViolation(f"{node.uid}: join received {[type(item).__name__ for item in events]}")
        state = joined(node.uid, [branches[end].state for end in ends], outputs)
        return done(state=state, frames=branches[ends[0]].frames)
    c.add(c.name(node, "join"), join, {"events": c.collected(ends[0] | ends[1], 2), "return": done})
    return done


def _parallel_collected(c: Compiler, node: Node, entry):
    """Both branches are sent as events and gathered in a buffer of this activation of the parallel,
    so that activations in concurrent map instances never share one."""
    left, right, done = c.event(node, "left"), c.event(node, "right"), c.event(node, "done")

    async def fork(ctx: Context, ev):
        frames = [*ev.frames, {"uid": node.uid, "fork": uuid4().hex}]
        for branch in (left, right):
            ctx.send_event(branch(state=ev.state, frames=frames))
    c.add(c.name(node, "fork"), fork, {"ctx": Context, "ev": entry, "return": left | right | None})
    ends = c.emit(node.children[0], left), c.emit(node.children[1], right)
    outputs = [c.analysis.node_contracts[child.uid].outputs for child in node.children]

    async def join(ctx: Context, ev):
        outer, frame = frame_of(node, ev.frames)
        events = ctx.collect_events(ev, list(ends), buffer_id=f"{node.uid}:{frame['fork']}")
        if events is None:  # The other branch has not arrived, or failed for an enclosing recovery.
            return None
        return done(state=joined(node.uid, [item.state for item in events], outputs), frames=outer)
    c.add(c.name(node, "join"), join, {"ctx": Context, "ev": ends[0] | ends[1], "return": done | None})
    return done


def _parallel_slots(c: Compiler, node: Node, entry):
    """Both branches are sent as events and joined by a step taking each branch's last event as a parameter of
    its own, which the runtime calls once both have arrived; it pairs them in arrival order, so no activations
    of the parallel may run at once (none under a map)."""
    left, right, done = c.event(node, "left"), c.event(node, "right"), c.event(node, "done")

    async def fork(ctx: Context, ev):
        for branch in (left, right):
            ctx.send_event(branch(state=ev.state, frames=ev.frames))
    c.add(c.name(node, "fork"), fork, {"ctx": Context, "ev": entry, "return": left | right | None})
    ends = c.emit(node.children[0], left), c.emit(node.children[1], right)
    outputs = [c.analysis.node_contracts[child.uid].outputs for child in node.children]

    async def join(first, second):
        return done(state=joined(node.uid, [first.state, second.state], outputs), frames=first.frames)
    c.add(c.name(node, "join"), join, {"first": ends[0], "second": ends[1], "return": done})
    return done


def _map(c: Compiler, node: Node, entry):
    """Instances carry their position in a frame, since the body may rewrite the index field."""
    if c.join == "collect":
        return _map_collected(c, node, entry)
    instance, before, done = c.event(node, "instance"), c.event(node, "before"), c.event(node, "done")
    body = node.children[0]
    outputs = c.analysis.node_contracts[body.uid].outputs

    async def fan(ev):
        # The state before the map travels beside the instances, so that no instance still folds.
        return [before(state=ev.state, frames=ev.frames),
                *(instance(state=item, frames=[*ev.frames, {"uid": node.uid, "index": position}])
                  for position, item in enumerate(instances(node, ev.state)))]
    c.add(c.name(node, "fan"), fan, {"ev": entry, "return": list[instance | before]})
    end = c.emit(body, instance)

    async def fold(events):
        firsts = [item for item in events if isinstance(item, before)]
        results = [item for item in events if isinstance(item, end)]
        if len(firsts) != 1 or len(firsts) + len(results) != len(events):
            raise SchemaViolation(f"{node.uid}: the fold received {[type(item).__name__ for item in events]}")
        results.sort(key=lambda item: frame_of(node, item.frames)[1]["index"])
        positions = [frame_of(node, item.frames)[1]["index"] for item in results]
        state = firsts[0].state
        expected = list(range(len(instances(node, state))))
        if positions != expected:
            raise SchemaViolation(f"{node.uid}: the fold received the instances {positions}")
        return done(state={**state, **combined(node.uid, outputs, [item.state for item in results])},
                    frames=firsts[0].frames)
    c.add(c.name(node, "fold"), fold, {"events": c.collected(end | before, 1 + MAP_LIMIT), "return": done})
    return done


def _map_collected(c: Compiler, node: Node, entry):
    """The state before the map and every instance are sent as events and gathered in a buffer of
    this activation of the map, whose frame says how many instances it waits for."""
    instance, before, done = c.event(node, "instance"), c.event(node, "before"), c.event(node, "done")
    body = node.children[0]
    outputs = c.analysis.node_contracts[body.uid].outputs

    async def fan(ctx: Context, ev):
        starts = instances(node, ev.state)
        activation = {"uid": node.uid, "fan": uuid4().hex, "of": len(starts)}
        ctx.send_event(before(state=ev.state, frames=[*ev.frames, activation]))
        for position, item in enumerate(starts):
            ctx.send_event(instance(state=item, frames=[*ev.frames, {**activation, "index": position}]))
    c.add(c.name(node, "fan"), fan, {"ctx": Context, "ev": entry, "return": instance | before | None})
    end = c.emit(body, instance)

    async def fold(ctx: Context, ev):
        outer, frame = frame_of(node, ev.frames)
        events = ctx.collect_events(ev, [before, *[end] * frame["of"]], buffer_id=f"{node.uid}:{frame['fan']}")
        if events is None:  # Instances are missing, or one failed for an enclosing recovery.
            return None
        results = sorted(events[1:], key=lambda item: frame_of(node, item.frames)[1]["index"])
        positions = [frame_of(node, item.frames)[1]["index"] for item in results]
        if positions != list(range(frame["of"])):
            raise SchemaViolation(f"{node.uid}: the fold received the instances {positions}")
        return done(state={**events[0].state, **combined(node.uid, outputs, [item.state for item in results])},
                    frames=outer)
    c.add(c.name(node, "fold"), fold, {"ctx": Context, "ev": end | before, "return": done | None})
    return done


def _subgraph(c: Compiler, node: Node, entry):
    if not c.nested or pauses(node):
        return c.emit(node.children[0], entry)
    return _nested(c, node, entry, c.child(node.children[0], c.name(node, "workflow")), "run")


def _nested(c: Compiler, node: Node, entry, workflow: Callable[[], Workflow], role: str, retry=None):
    done = c.event(node, "done")

    async def run(ev):
        return done(state=ended(await started(workflow(), dict(ev.state), c.events)), frames=ev.frames)
    c.add(c.name(node, role), run, {"ev": entry, "return": done}, retry)
    return done


# A retried step's wait strategies: none, a negligible fixed delay, or a negligible jittered exponential backoff.
WAITS = {"none": wait_none, "fixed": lambda: wait_fixed(0.001),
         "backoff": lambda: wait_exponential_jitter(initial=0.001, exp_base=2, max=0.004, jitter=0.001)}


def _retry(c: Compiler, node: Node, entry):
    """Up to `attempts` runs of the body from the retry's own state, on its declared failures only."""
    body = node.children[0]
    raises = c.analysis.node_contracts[body.uid].raises
    policy = retry_policy(retry=retry_if_exception(lambda exc: declared(exc, raises)),
                          stop=stop_after_attempt(node.params["attempts"]),
                          wait=WAITS[c.wait]())
    if body.op == "request":  # A request never fails, so its step's policy never retries it.
        return c.request(body, entry, policy)
    if body.op in ACTIONS:  # A leaf's own step retries.
        return c.leaf(body, entry, policy)
    if pauses(body) and not (raises and node.params["attempts"] > 1):
        return c.emit(body, entry)  # A retry that cannot take effect runs its body once, where it can wait.
    return _nested(c, node, entry, c.child(body, c.name(node, "workflow")), "attempt", policy)


def _recover(c: Compiler, node: Node, entry):
    """The body's steps are covered by a `catch_error` handler, which continues with the handler
    subtree from the state the recovery started from. A body that cannot pause runs, by option, as
    one nested workflow, which fails once whatever fails inside it; a body that may pause is always
    inlined. A failed member of a parallel or map inside an inlined body leaves its collection
    partial, so inlined bodies gather by `collect_events`, and its siblings' failures find the
    activation handled."""
    body, handler = node.children
    start, rescue, done = c.event(node, "body"), c.event(node, "handler"), c.event(node, "done")
    raises = c.analysis.node_contracts[body.uid].raises

    async def enter(ev):
        activation = uuid4().hex  # Siblings of a failure in a parallel or map fail in the same activation.
        return start(state=ev.state, frames=[*ev.frames, {"uid": node.uid, "state": ev.state, "activation": activation}])
    c.add(c.name(node, "enter"), enter, {"ev": entry, "return": start})
    covered: list[str] = []
    c.catching.append((node.uid, covered))
    if inlined(body, c.recovery):  # Each of its steps covered.
        body_end = c.emit(body, start)
    else:  # One nested run, so that a failure inside its parallels and maps fails it once.
        body_end = _nested(c, body, start, c.child(body, c.name(body, "workflow")), "run")
    c.catching.pop()

    async def caught(ctx: Context, ev: StepFailedEvent):
        if not declared(ev.exception, raises):
            raise ev.exception
        frames = ev.input_event.frames
        position = max(index for index, frame in enumerate(frames) if frame.get("uid") == node.uid)
        # The handler runs once per activation: a sibling's failure in the same one is already handled.
        handled = await ctx.store.get(RECOVERED, default=[])
        if frames[position]["activation"] in handled:
            return None
        await ctx.store.set(RECOVERED, [*handled, frames[position]["activation"]])
        return rescue(state=frames[position]["state"], frames=frames[:position])
    caught.__name__ = caught.__qualname__ = c.name(node, "caught")
    caught.__annotations__ = {"ctx": Context, "ev": StepFailedEvent, "return": rescue}
    c.handlers.append((caught, covered))
    handler_end = c.emit(handler, rescue)

    async def leave(ev):
        frames = frame_of(node, ev.frames)[0] if isinstance(ev, body_end) else ev.frames
        return done(state=ev.state, frames=frames)
    c.add(c.name(node, "leave"), leave, {"ev": body_end | handler_end, "return": done})
    return done


COMPOSITES = {"sequence": _sequence, "choice": _choice, "repeat": _repeat, "loop": _loop, "parallel": _parallel,
              "map": _map, "subgraph": _subgraph, "retry": _retry, "recover": _recover}
