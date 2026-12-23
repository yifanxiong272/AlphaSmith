"""Native options, runtime resources and invocation lifecycle for LangGraph."""

from __future__ import annotations

import asyncio
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

import aiosqlite
from langgraph.cache.memory import InMemoryCache
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.encrypted import EncryptedSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, GraphOutput, TimeoutPolicy

from ...analysis import Analysis, approvals, resumes
from ...contracts import SchemaViolation
from ...execution import Defect, ExecutionContext, Replies, avoids, expired, settings
from ...ir import Case, Registry
from ...specs.core import MAP_LIMIT, flaky_before, handled_flaky
from ..native import Schedule, component, recursion_bound, resumptions, slowed
from .actions import ACTIONS, ActionFactory
from .functional import FunctionalCompiler
from .lowering import COMPOSITES, Compiler, child_graphs


def waiting(node, own: bool = False) -> int:
    """The most Functional API tasks that can wait on child tasks at once while `node` runs inline or,
    with `own`, as its own task, which waits on its children unless it is a leaf; a retry runs its body
    in its own task, and a map runs up to MAP_LIMIT instances. Siblings that keep running after a handled
    failure are not counted: the rare stall they cause is detected as any other."""
    if not node.children:
        return 0
    if own or node.op == "retry":
        return 1 + waiting(node.children[0] if node.op == "retry" else node)
    if node.op == "parallel":
        return sum(waiting(child, own=True) for child in node.children)
    if node.op == "map":
        return MAP_LIMIT * waiting(node.children[0], own=True)
    if node.op == "subgraph":
        return waiting(node.children[0], own=True)
    if node.op == "recover":  # The body is a task; the handler runs inline after it.
        return max(waiting(node.children[0], own=True), waiting(node.children[1]))
    return max(waiting(child) for child in node.children)  # Children run inline, one at a time.


@dataclass(frozen=True)
class RunContext:
    """The invocation context: model scripts in occurrence order and the agent-loop and model options."""
    replies: Replies
    agent: str
    model_stream: bool
    approval: str | None  # How create_agent's HumanInTheLoopMiddleware asks to approve tool calls, if it does.


def retried_pause(node, pausing=frozenset({"request"})) -> bool:
    """Whether a retry handles a flaky failure that may run before a pause in its body: a functional retry, a task,
    replays from its first attempt once the pause is answered, running the failure again."""
    return flaky_before(node, node, [item.uid for item in node.children[0].walk() if item.op in pausing])


def deadlocks(backend, case: Case) -> bool:
    """Whether a Functional API run deadlocks (langgraph-15): a task waiting on its child tasks keeps its
    max_concurrency slot, so the run deadlocks once waiting tasks leave too few slots: fewer than three more (sync)
    or two (async). Without a limit, synchronous runs take their tasks' threads from Python's default pool. A
    static bound: it holds of every case that deadlocks, and of some that do not."""
    option = backend.effective(case)
    asynchronous = option["langgraph.api"].startswith("a")
    limit, spare = option["langgraph.max_concurrency"], 2 if asynchronous else 3
    if limit is None and not asynchronous:
        limit = min(32, (getattr(os, "process_cpu_count", os.cpu_count)() or 1) + 4)  # ThreadPoolExecutor's default.
    functional = option["langgraph.authoring"] == "functional"
    return functional and limit is not None and waiting(case.program.root) + spare > limit


# The known defects of LangGraph (`execution.Defect`); `effective` and `deadlocks` hold what avoids each.
DEFECTS = (
    Defect("langgraph-15", "A Functional API run deadlocks once its waiting tasks hold every slot of "
           "max_concurrency or of the thread pool. A limit of 1 takes no effect there, and a workflow whose waiting "
           "tasks would exceed the slots is drawn again.", stalls=deadlocks),
    Defect("langgraph-20", "A synchronous stream that waits for its output in a task of its own (stream_events, "
           "or every stream mode with subgraphs) deadlocks under a max_concurrency of 1. The limit takes no effect "
           "there."),
    Defect("langgraph-22", "Resuming a retried subgraph continues the attempt that failed and discards the answer "
           "to the retried attempt's pause. A model inside a retried body that handles a failure asks no approval "
           "of its tool calls."),
)


@dataclass
class LangGraphBackend:
    actions: dict[str, ActionFactory] | None = None
    composites: dict[str, Callable] | None = None
    name: str = "langgraph"
    defects = DEFECTS
    avoid: frozenset[str] | None = None  # The issues of the known defects to avoid; None, all of them.
    # Framework-specific conditions (specs/core.py) its documented behavior needs: its graph API runs in synchronized
    # steps, its functional recoveries replay a handled failure when a pause or a failed call is resumed, a
    # child graph without a checkpointer runs again from its start when a failed call is resumed.
    conditions = frozenset({"composite-reads", "recovered-flaky-without-pause", "resumed-recovered-failures",
                            "resumed-nested"})
    options = {
        "langgraph.lowering": ("structured", "direct-return"),  # How a subgraph tail returns to its parent.
        "langgraph.routing": ("edges", "command"),  # Choice, repeat and loop routing: conditional edges, or Command(goto).
        "langgraph.cache": (False, True),  # A cache, whose writes LangGraph scans every step, with a policy or not.
        # The run's documented entry points: the event streams return the root run's final state and
        # interrupts, from LangChain's v2 events (asynchronous only) or the v3 run stream (experimental).
        "langgraph.api": ("invoke", "stream", "ainvoke", "astream", "astream_events", "stream_events"),
        "langgraph.version": ("v1", "v2"),  # Invoke and stream outputs: plain values, or GraphOutput and StreamPart.
        "langgraph.checkpointer": (False, True),  # Always present when the program pauses.
        # The checkpointer's storage: memory, or a SQLite file reopened on every restart (the asynchronous
        # saver for the async APIs). Both store the same serialized checkpoints behind one saver interface.
        "langgraph.saver": ("memory", "sqlite"),
        # Checkpoints serialized as by default, or encrypted by EncryptedSerializer with an application's
        # cipher: every checkpoint write and read goes through the cipher, and a restore reads the same saver.
        "langgraph.serde": ("default", "encrypted"),
        "langgraph.durability": ("async", "sync", "exit"),
        "langgraph.agent": ("graph", "create_agent"),  # The documented loop, or LangChain's agent factory.
        "langgraph.model_stream": (False, True),  # Whether the model streams its replies, which LangChain merges.
        # create_agent runs every tool call at once, or after its approval: HumanInTheLoopMiddleware interrupts once
        # per model turn or once per call, and the application approves every call it lists.
        "langgraph.tool_approval": ("none", "batched", "per_call"),
        "langgraph.authoring": ("graph", "functional"),  # StateGraph, or the Functional API's entrypoint and tasks.
        "langgraph.breakpoints": ("none", "before", "after"),  # Static interrupts at every node, continued unchanged.
        "langgraph.stream_modes": ("values", "all"),  # Stream the state alone, or every mode of every subgraph.
        "langgraph.max_concurrency": (None, 4, 1),  # Run-time limit on concurrently executing tasks.
        "langgraph.resume": ("live", "restore"),  # Resume the compiled graph, or a fresh one over its checkpoints.
        # Answer interrupts on the thread, from its latest checkpoint, or on that checkpoint named by its id
        # (`checkpoint_id`, read from get_state()), which LangGraph resumes as without an id. Continuing with no
        # input from a named checkpoint replays it instead, rerunning its finished tasks, so those runs name none.
        "langgraph.checkpoint": ("thread", "id"),
        "langgraph.answers": ("all", "one"),  # Answer every pending interrupt in one resumption, or one per resumption.
        "langgraph.interrupts": ("result", "state"),  # Pending interrupts from the invocation's result, or get_state().
        "langgraph.subgraph_checkpointer": ("inherit", "per-thread", "none"),  # Child graphs' compile(checkpointer=).
        "langgraph.defer": (False, True),  # Join and exit nodes deferred until nothing else is pending.
        "langgraph.step_timeout": (None, 3600),  # A step timeout that never fires: single tasks leave the inline path.
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "langgraph.schedule": ("as-is", "perturbed"),
        # Writes to persistent storage (the checkpointer and the store) run at once, or each after a short delay.
        "langgraph.storage": ("as-is", "slow"),
        # A TimeoutPolicy that never fires on every node running a component (async APIs: LangGraph times async
        # nodes only, so graph actions run as async nodes): each attempt runs as its own asyncio task beside a
        # watchdog, and under an idle timeout every callback event of the node and its descendants refreshes it.
        "langgraph.timeout": (None, "run", "idle"),
        # A map's instances report to a reducer channel: a BinaryOperatorAggregate, or a DeltaChannel (beta), whose
        # checkpoints keep only its writes, replayed through the reducer when a checkpoint is read.
        "langgraph.collector": ("reducer", "delta"),
        # A map clears its collection by a write the reducer reads as a reset, or by an Overwrite bypassing it.
        "langgraph.reset": ("none", "overwrite"),
    }

    def __post_init__(self):
        self.actions = dict(ACTIONS) if self.actions is None else self.actions
        self.composites = dict(COMPOSITES) if self.composites is None else self.composites
        self.version = version("langgraph")

    def check_registry(self, registry: Registry):
        for name, spec in registry.items():
            table = self.actions if spec.arity == 0 else self.composites
            if name not in table:
                raise ValueError(f"missing lowering: {name}")

    @property
    def bindings(self):
        return {**self.actions, **self.composites}

    def effective(self, case: Case) -> dict[str, Any]:
        """The requested options, except where the program decides the native path; an option with no
        effect on this program is None, so that only options that took effect are counted."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = [node.op for node in nodes]
        # Approval pauses where some model calls a tool, and never beside a flaky atom a recovery handles, since
        # resuming replays a failure a functional recovery handled (`recovered-flaky-without-pause`, as for a
        # request). Nor, while langgraph-22 stands, inside a retry that handles one, where resuming a retried subgraph
        # continues its failed attempt.
        calling = [uid for uid, bound in approvals(case.program.root, case.inputs.replies).items() if bound]
        retried = avoids(self, "langgraph-22")
        gated = (option["langgraph.tool_approval"] != "none" and option["langgraph.agent"] == "create_agent" and calling
                 and not any(flaky_before(node, case.program.root, calling) if node.op == "recover" else
                             retried and handled_flaky(node) and "model" in {item.op for item in node.children[0].walk()}
                             for node in nodes if node.op in {"retry", "recover"}))
        pausing = {"request", "model"} if gated else {"request"}  # The components that may pause.
        if pausing & set(ops) or option["langgraph.breakpoints"] != "none" or case.inputs.resumes:
            option["langgraph.checkpointer"] = True  # Pauses and resuming a failed call need one.
        # A functional retry is a task, which a resumed run replays from its first attempt where its body paused,
        # running again a failure the retry handled (as Microsoft's functional workflows do, which declare
        # `retried-flaky-without-pause`), so such a program runs as a graph, whose retries keep it.
        if any(node.op == "retry" and retried_pause(node, pausing) for node in nodes):
            option["langgraph.authoring"] = "graph"
        graph, children = option["langgraph.authoring"] == "graph", child_graphs(case.program.root)
        # While they stand, a limit of 1 deadlocks every run of the Functional API (langgraph-15) and every synchronous
        # stream that waits for its output in a task of its own (subgraphs, messages or custom modes, and
        # stream_events; langgraph-20), so these runs take no limit.
        waited = option["langgraph.api"] == "stream_events" or (
            option["langgraph.api"] == "stream" and option["langgraph.stream_modes"] == "all")
        if option["langgraph.max_concurrency"] == 1 and (
                not graph and avoids(self, "langgraph-15") or waited and avoids(self, "langgraph-20")):
            option["langgraph.max_concurrency"] = None
        # Map instances run one body graph side by side, which a per-thread namespace cannot tell apart,
        # and a child graph without a checkpointer cannot pause (breakpoints stop the root graph only).
        persistence = option["langgraph.subgraph_checkpointer"]
        if persistence == "per-thread" and "map" in ops or persistence == "none" and any(
                item.op in pausing for child in children for item in child.walk()):
            option["langgraph.subgraph_checkpointer"] = "inherit"
        inert = {"langgraph.lowering": not graph or "subgraph" not in ops,
                 "langgraph.routing": not graph or not {"choice", "repeat", "loop"} & set(ops),
                 "langgraph.stream_modes": option["langgraph.api"] not in {"stream", "astream"},
                 "langgraph.version": option["langgraph.api"] not in {"invoke", "stream", "ainvoke", "astream"},
                 "langgraph.durability": not option["langgraph.checkpointer"],
                 "langgraph.saver": not option["langgraph.checkpointer"],
                 "langgraph.serde": not option["langgraph.checkpointer"],
                 "langgraph.storage": not option["langgraph.checkpointer"] and not {"store", "put", "get"} & set(ops),
                 "langgraph.timeout": option["langgraph.api"] not in {"ainvoke", "astream", "astream_events"},
                 "langgraph.agent": "model" not in ops, "langgraph.model_stream": "model" not in ops,
                 "langgraph.tool_approval": not gated,
                 "langgraph.resume": not pausing & set(ops) and option["langgraph.breakpoints"] == "none"
                                     and not case.inputs.resumes,
                 "langgraph.checkpoint": not pausing & set(ops),
                 # Pauses pending together: beside each other, or approvals of one model turn.
                 "langgraph.answers": not gated and not any(node.op == "parallel" and all(
                     "request" in {item.op for item in child.walk()} for child in node.children)
                     for node in nodes),
                 # Graph steps run one task each without a fan-out or a model's tool calls.
                 "langgraph.max_concurrency": graph and not {"parallel", "map", "model"} & set(ops),
                 "langgraph.interrupts": not pausing & set(ops),
                 "langgraph.subgraph_checkpointer": not graph or not option["langgraph.checkpointer"] or not children,
                 "langgraph.defer": not graph or not set(ops) & set(self.composites) - {"sequence"},
                 "langgraph.collector": not graph or "map" not in ops, "langgraph.reset": not graph or "map" not in ops}
        return {key: None if inert.get(key) else value for key, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[dict[str, Any]]:
        # Each execution owns fresh resources; the calls of one case share them.
        option = context.config = self.effective(case)
        if option["langgraph.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        root, trace = case.program.root, context.trace
        ops = {node.op for node in root.walk()}

        def storage(cls):
            """A storage class, slowed if the case asks for slow storage."""
            return slowed(cls, *WRITES[cls]) if option["langgraph.storage"] == "slow" else cls
        store = storage(InMemoryStore)() if ops & {"store", "put", "get"} else None
        if store is not None:
            def read_heap():
                return {address: item.value["value"] for address in analysis.contract.memory.schema
                        if (item := store.get(address[:-1], address[-1])) is not None}
            context.read_heap = read_heap
        cache = _ObservedCache(trace) if option["langgraph.cache"] else None
        breakpoints = option["langgraph.breakpoints"]
        checkpointed = option["langgraph.checkpointer"]
        replies, api = context.replies, option["langgraph.api"]
        asynchronous = api.startswith("a")
        serde = EncryptedSerializer(Masked()) if option["langgraph.serde"] == "encrypted" else None
        memory = storage(InMemorySaver)(serde=serde) if option["langgraph.saver"] == "memory" else None
        timeout = TIMEOUTS.get(option["langgraph.timeout"])
        directory, connections = tempfile.mkdtemp(prefix="agentsmith-langgraph-"), []

        def close(loop):
            """Close the database connections opened so far, as an application closes its saver."""
            while connections:
                connection = connections.pop()
                if asynchronous:
                    loop.run(connection.close())
                else:
                    connection.close()

        def saver(loop):
            """The checkpointer as a (re)started application opens it: the same memory, or the same file,
            whose previous connection the restarted application no longer holds."""
            if not checkpointed or memory is not None:
                return memory
            close(loop)
            path = os.path.join(directory, "checkpoints.sqlite")
            if asynchronous:
                async def connect():  # The saver binds the running loop.
                    return storage(AsyncSqliteSaver)(await aiosqlite.connect(path), serde=serde)
                checkpointer = loop.run(connect())
                connections.append(checkpointer.conn)
                return checkpointer
            connections.append(sqlite3.connect(path, check_same_thread=False))
            return storage(SqliteSaver)(connections[-1], serde=serde)

        def build(loop):
            """The program's graph over the case's checkpointer, store and cache, as an application builds
            it at start and again after a restart."""
            checkpointer = saver(loop)
            if option["langgraph.authoring"] == "functional":
                workflow = FunctionalCompiler(case.program, analysis, self.actions, trace, store=store, cache=cache,
                                              asynchronous=asynchronous, timeout=timeout).compile(
                                                  checkpointer=checkpointer, context_schema=RunContext)
                workflow.step_timeout = option["langgraph.step_timeout"]
                return workflow
            return Compiler(case.program, analysis, self.actions, self.composites, trace, store=store,
                            cache=cache, lowering=option["langgraph.lowering"], routing=option["langgraph.routing"],
                            asynchronous=asynchronous, defer=bool(option["langgraph.defer"]),
                            child_checkpointer=CHECKPOINTERS.get(option["langgraph.subgraph_checkpointer"]),
                            step_timeout=option["langgraph.step_timeout"], timeout=timeout,
                            delta=option["langgraph.collector"] == "delta",
                            overwrite=option["langgraph.reset"] == "overwrite").compile(
                                root, checkpointer=checkpointer)
        restore = option["langgraph.resume"] == "restore"
        recursion_limit = recursion_bound(root)
        # Rounds beyond the pauses: one per breakpoint the run may stop at, and one per tool call it asks to approve.
        stops = (recursion_limit if breakpoints != "none" else 0) + (
            sum(approvals(root, case.inputs.replies).values()) if option["langgraph.tool_approval"] else 0)
        if option["langgraph.tool_approval"]:
            context.trace.protocol("approving", approvals(root, case.inputs.replies))
        every_mode = option["langgraph.stream_modes"] == "all"

        def config(index, checkpoint=None):
            # One checkpoint thread per call; cache and store are shared across calls.
            return {"recursion_limit": recursion_limit,
                    **({"max_concurrency": limit} if (limit := option["langgraph.max_concurrency"]) else {}),
                    **({"configurable": {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}}
                       if checkpointed else {})}

        run_context = RunContext(replies, option["langgraph.agent"], option["langgraph.model_stream"],
                                 option["langgraph.tool_approval"])

        def invoke(loop, payload, index, checkpoint=None):
            settings = config(index, checkpoint)
            kwargs = {"context": run_context}
            if checkpointed:
                kwargs["durability"] = option["langgraph.durability"]
            if breakpoints != "none":
                kwargs[f"interrupt_{breakpoints}"] = "*"
            if api in {"invoke", "ainvoke"}:
                kwargs["version"] = option["langgraph.version"]
                if api == "invoke":
                    return _returned(graph.invoke(payload, settings, **kwargs))
                return _returned(loop.run(graph.ainvoke(payload, settings, **kwargs)))
            # Streams emit every state channel unless asked for the graph's output channels.
            kwargs["output_keys"] = graph.output_channels
            if api == "astream_events":
                async def events():
                    return [event async for event in graph.astream_events(payload, settings, version="v2",
                                                                          **kwargs)]
                return _ended(loop.run(events()))
            if api == "stream_events":
                run = graph.stream_events(payload, settings, version="v3", **kwargs)
                return _state(run.output, run.interrupts)
            # The tasks mode, which leaves scheduling unchanged, tells the application of each task run
            # that completes.
            kwargs.update(stream_mode=["values", "tasks"], version=option["langgraph.version"])
            if every_mode:
                kwargs.update(stream_mode=STREAM_MODES, subgraphs=True)
            if api == "stream":
                return _last(graph.stream(payload, settings, **kwargs), trace)

            async def chunks():  # Read as they come, so that a run reported before a failure is not lost.
                states, stream = [], graph.astream(payload, settings, **kwargs)
                try:
                    async for chunk in stream:
                        _read(chunk, states, trace)
                except BaseException as exc:
                    if not expired(exc):  # As in _last.
                        await stream.aclose()
                    raise
                return _final(states)
            return loop.run(chunks())

        def snapshot(loop, index):
            """The thread's state as the checkpointer holds it, read the way the application runs the graph."""
            return loop.run(graph.aget_state(config(index))) if asynchronous else graph.get_state(config(index))

        def pending(loop, current, index):
            """The interrupts awaiting an answer: in the invocation's result, or as the checkpointer lists them."""
            if option["langgraph.interrupts"] == "state":
                return snapshot(loop, index).interrupts
            return (current or {}).get("__interrupt__")

        def answer(interrupts):
            values = {}
            for item in interrupts:
                value = item.value if isinstance(item.value, dict) else {}
                uid, approval = approved(value) or (value.get("request"), None)
                trace.protocol("pause", (uid, item.id))
                # Resumption maps each pending interrupt to its answer, or only the first one listed.
                if item.id not in values and (option["langgraph.answers"] != "one" or not values):
                    values[item.id] = approval or replies.next(uid)
                    trace.protocol("answer", item.id)
            return Command(resume=values)

        # The async APIs share one event loop per execution, as an application would.
        with asyncio.Runner() as loop:
            try:
                graph = build(loop)
                for index, value in enumerate(case.inputs.calls):
                    with context.call(index):
                        resumed = 0  # Failures of this call resumed so far.

                        def attempt(payload):
                            """Run, and resume the thread from its checkpoint after a failure the input resumes."""
                            nonlocal graph, resumed
                            while True:
                                checkpoint = snapshot(loop, index).config["configurable"].get("checkpoint_id") if (
                                    isinstance(payload, Command) and option["langgraph.checkpoint"] == "id") else None
                                try:
                                    return invoke(loop, payload, index, checkpoint)
                                except Exception as exc:
                                    if not resumes(exc, case, analysis, resumed):
                                        raise
                                resumed, payload = resumed + 1, None
                                if restore:
                                    graph = build(loop)

                        current = attempt(dict(value))
                        for _ in resumptions(root, stops):
                            # Before an entrypoint starts, a breakpoint leaves no return value yet.
                            if interrupts := pending(loop, current, index):
                                resume = answer(interrupts)
                            elif breakpoints != "none" and snapshot(loop, index).next:
                                resume = None  # Continue past a breakpoint unchanged.
                            else:
                                break
                            if restore:
                                graph = build(loop)  # Only what the checkpointer saved survives a restart.
                            current = attempt(resume)
                        trace.protocol("output", current)
                        trace.protocol("end", checkpointed and bool(snapshot(loop, index).next))
                        context.record(current)
            except BaseException as exc:
                # An interrupted run's checkpoint threads may still be writing to the database, and closing or
                # deleting it under them crashes the process. The worker that ran it is discarded anyway.
                if expired(exc):
                    ABANDONED.append(connections)  # Kept referenced, so that no finalizer closes them either.
                    connections, directory = [], None
                raise
            finally:
                close(loop)
                if directory is not None:
                    shutil.rmtree(directory, ignore_errors=True)
        return context.outputs


ABANDONED: list = []  # Connections of interrupted runs, until the worker that ran them is discarded.
STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"]
CHECKPOINTERS = {"inherit": None, "per-thread": True, "none": False}  # A child graph's compile(checkpointer=...).
# The writes each storage makes itself: an in-memory saver's asynchronous ones and an asynchronous SQLite saver's
# synchronous ones call the others.
WRITES = {InMemorySaver: ("put", "put_writes"), SqliteSaver: ("put", "put_writes"),
          AsyncSqliteSaver: ("aput", "aput_writes"), InMemoryStore: ("put", "aput")}
TIMEOUTS = {"run": TimeoutPolicy(run_timeout=3600), "idle": TimeoutPolicy(idle_timeout=3600)}  # Never reached.


class Masked:
    """An application's cipher for EncryptedSerializer (CipherProtocol): bytes masked with a fixed key."""

    def encrypt(self, plaintext: bytes) -> tuple[str, bytes]:
        return "masked", bytes(byte ^ 0x5A for byte in plaintext)

    def decrypt(self, ciphername: str, ciphertext: bytes) -> bytes:
        return bytes(byte ^ 0x5A for byte in ciphertext)


def approved(value: dict):
    """The model node asking, and the answer approving every call, for an interrupt of create_agent's
    HumanInTheLoopMiddleware, which describes each call by the node's identity; else None."""
    if value.get("type") == "tool_approval":  # One call.
        return value.get("description"), {"type": "approve"}
    if isinstance(calls := value.get("action_requests"), list) and calls:  # The calls of one model turn.
        asking = {call.get("description") for call in calls if isinstance(call, dict)}
        return asking.pop() if len(asking) == 1 else None, {"decisions": [{"type": "approve"} for _ in calls]}
    return None


def _state(value, interrupts):
    """A return value with the interrupts pending after it, as the v1 APIs return them."""
    if not interrupts or not (value is None or isinstance(value, dict)):
        return value
    return {**(value or {}), "__interrupt__": list(interrupts)}


def _returned(result):
    """What invoke returned: a state, or under version v2 a GraphOutput holding the state and interrupts."""
    return _state(result.value, result.interrupts) if isinstance(result, GraphOutput) else result


def _ended(events):
    """The root run's output and the interrupts its stream reported, from LangChain's v2 events."""
    root = [event for event in events if not event["parent_ids"]]
    chunks = [event["data"]["chunk"] for event in root if event["event"] == "on_chain_stream"]
    interrupts = [item for chunk in chunks if isinstance(chunk, dict) for item in chunk.get("__interrupt__", ())]
    return _state(next((event["data"]["output"] for event in root if event["event"] == "on_chain_end"), None),
                  interrupts)


def _last(chunks, trace):
    """The final state, plus interrupts from any chunk: a sibling's write may follow a pause.

    Chunks are (mode, data), or (namespace, mode, data) with every mode of every subgraph, or under
    version v2 parts naming their mode, namespace and data, a values part carrying its interrupts
    beside the state; only the root's values carry the state, and the other modes are consumed as an
    application would. A task result without error or interrupt reports a task run that completed:
    LangGraph emits it for a task that executed, not for writes replayed on resumption or served from
    the cache, and a task's id is unique to its checkpoint, step and path.
    """
    states = []
    try:
        for chunk in chunks:
            _read(chunk, states, trace)
    except BaseException as exc:
        if not expired(exc):  # Stop reading as an application does: LangGraph finishes its pending writes.
            chunks.close()
        raise
    return _final(states)


def _read(chunk, states: list, trace):
    """One streamed chunk: a root state is kept in `states`, and a task run that completed is reported."""
    if isinstance(chunk, dict):
        namespace, mode, data = chunk["ns"], chunk["type"], chunk["data"]
        data = _state(data, chunk.get("interrupts")) if mode == "values" else data
    else:
        namespace, mode, data = chunk if len(chunk) == 3 else ((), *chunk)
    if mode == "values" and not namespace:
        states.append(data)
    elif mode == "tasks" and "result" in data and data["error"] is None and not data["interrupts"]:
        trace.protocol("report", (component(data["name"]), "/".join((*namespace, data["id"]))))


def _final(states: list):
    """The final state of a run's streamed root states, with the interrupts any of them carried."""
    state, interrupts = None, []
    for position, chunk in enumerate(states):
        if chunk is None and position == 0:  # A resumed entrypoint first streams its still-empty return value.
            continue
        if not isinstance(chunk, dict):
            raise SchemaViolation("stream produced a non-state chunk")
        interrupts.extend(chunk.get("__interrupt__", ()))
        state = {key: value for key, value in chunk.items() if key != "__interrupt__"}
    if state is None:
        return {"__interrupt__": interrupts} if interrupts else None  # Paused before any state was streamed.
    return {**state, "__interrupt__": interrupts} if interrupts else state


class _ObservedCache(InMemoryCache):
    def __init__(self, trace):
        super().__init__()
        self.trace = trace

    def get(self, keys):
        keys = tuple(keys)
        values = super().get(keys)
        for key in keys:
            self.trace.cache("hit" if key in values else "miss")
        return values

    def set(self, keys):
        result = super().set(keys)
        self.trace.cache("set", len(keys))
        return result
