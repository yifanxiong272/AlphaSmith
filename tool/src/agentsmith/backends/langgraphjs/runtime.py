"""LangGraph.js, run in a Node process (`bridge`), and driven from here the way an application drives it.

Its graphs have the structure of the Python LangGraph lowering; their payloads, routing predicates
and map combinations call back here, and the driver below decides the rounds, the answers and the
restarts as the LangGraph driver does.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...analysis import Analysis, resumes
from ...contracts import InjectedFailure, SchemaViolation
from ...execution import Defect, ExecutionContext, avoids, settings
from ...functions import FUNCTIONS, chosen, combined, instances
from ...ir import Case, Registry
from ...models import ERROR, render
from ...specs.core import flaky_before, flaky_before_pause
from ...tools import arguments, build_callable, definition_type, shift_int, tool_name
from ..native import (STORAGE_DELAY, Schedule, checked_inputs, checked_span, checked_update, component, model_reply,
                      recursion_bound, resumptions, typed)
from .bridge import BRIDGE, HERE


def _function(op):
    def payload(node, state, extra, replies):
        return FUNCTIONS[op](node)(state)
    payload.__name__ = op
    return payload


def _flaky(node, state, extra, replies):
    if replies.next(node.uid):
        raise InjectedFailure(f"{node.uid}:user")
    return {node.params["field"]: state[node.params["field"]]}


def _request(node, state, extra, replies):
    return {node.params["dst"]: extra["reply"]}  # The answer LangGraph.js resumed its interrupt with.


def _put(node, state, extra, replies):
    return {}  # LangGraph.js's store took the write.


def _get(node, state, extra, replies):
    return {node.params["dst"]: extra["heap"] if "heap" in extra else node.params["default"]}


def _store(node, state, extra, replies):
    return {node.params["dst"]: extra["heap"]}  # What the store read back from its own cell.


def _invoke(node, state, extra, replies):
    return {node.params["call"]["dst"]: extra["result"]}  # What LangGraph.js's tool returned.


def _model(node, state, extra, replies):
    """The answer the agent loop ended with, text content or text blocks, as a model streamed under LangChain's v3
    protocol returns it; the run delivered its script."""
    final, content = extra["answer"], extra["answer"]["content"]
    if final["type"] != "ai" or final["tool_calls"] or not (isinstance(content, str) or isinstance(content, list) and all(
            isinstance(block, dict) and block.get("type") == "text" for block in content)):
        raise SchemaViolation("the agent loop did not end with the model's answer")
    replies.delivered(node.uid)
    text = content if isinstance(content, str) else "".join(block["text"] for block in content)
    return {node.params["agent"]["dst"]: text}


def tools_of(node) -> dict[str, dict]:
    """The definitions of a node's tools by native name: an invocation's one tool, or a model's tools."""
    if node.op == "invoke":
        return {tool_name(node.uid): node.params["call"]["tool"]}
    return {tool["name"]: tool["definition"] for tool in node.params["agent"]["tools"]}


def tool_call(node, name: str, args: dict):
    """A tool's body on the arguments LangGraph.js validated and completed."""
    return build_callable(tools_of(node)[name], name)(**args)


def intercepted(node, name: str, args: dict) -> dict:
    """A model's interceptor on a call as the model made it: the arguments to run the tool with, or the
    result that answers the call instead."""
    mode = node.params["agent"]["interceptor"]
    if mode == "zero":
        return {"result": definition_type(tools_of(node)[name])[1].python_type()}
    return {"args": shift_int(args) if mode == "shift_int" else args}


def decoded(message: dict, definitions: dict) -> tuple[str, object]:
    """A tool message's tool name and typed result, or ERROR for a tool that failed."""
    name, content = message["name"], message["content"]
    if name in definitions and message["status"] == "error":
        return name, ERROR
    if name not in definitions or message["status"] != "success" or type(content) is not str:
        raise SchemaViolation("tool node did not return a successful typed result")
    return name, typed(content, definition_type(definitions[name])[1])


def consulted(node, script: dict, messages: list[dict]):
    """The scripted model's reply to the conversation LangGraph.js's agent loop sent."""
    definitions = tools_of(node)
    prompts = [message["content"] for message in messages if message["type"] == "human"]
    if len(prompts) != 1 or not isinstance(prompts[0], str):
        raise SchemaViolation("the model did not receive exactly one prompt")
    history, results, answered = [], {}, False
    for message in messages:
        if message["type"] == "ai":
            if message["tool_calls"]:
                history.append([(call["id"], call["name"], call["args"]) for call in message["tool_calls"]])
            else:
                answered = True
        elif message["type"] == "tool":
            if message["tool_call_id"] in results:
                raise SchemaViolation("a tool call was answered twice")
            results[message["tool_call_id"]] = decoded(message, definitions)
    return model_reply(node.params["agent"], script, prompts[0], history, results, answered)


# The payload of each component LangGraph.js runs, given what the JavaScript node read or received.
PAYLOADS = {**{op: _function(op) for op in FUNCTIONS},
            "flaky": _flaky, "request": _request, "put": _put, "get": _get, "store": _store, "invoke": _invoke,
            "model": _model}


def _lowered(op):
    """A composite, which `Lowering` in js/server.mjs arranges natively."""
    def composite():
        raise NotImplementedError(op)
    composite.__name__ = f"Lowering.{op}"
    return composite


COMPOSITES = {op: _lowered(op) for op in ("sequence", "parallel", "choice", "repeat", "loop", "map", "subgraph",
                                          "recover", "retry")}


def child_graphs(root):
    """The subtrees compiled as graphs of their own: subgraph and map bodies, composite recovery and retry bodies."""
    return [node.children[0] for node in root.walk()
            if node.op in {"subgraph", "map"} or node.op in {"recover", "retry"} and node.children[0].children]


def retried_pause(node) -> bool:
    """Whether a retry handles a flaky failure that may run before a request in its body: a functional retry, a task,
    replays from its first attempt once the request is answered, running the failure again."""
    return flaky_before(node, node, [item.uid for item in node.children[0].walk() if item.op == "request"])


# The known defects of LangGraph.js (`execution.Defect`); `effective` holds what avoids each.
DEFECTS = (
    Defect("langgraphjs-14", "Under the Functional API with breakpoints after each task, the entrypoint stops at "
           "its first task call, never runs that task and leaves nothing to continue. Breakpoints come before each "
           "task there."),
)


@dataclass
class LangGraphJSBackend:
    name: str = "langgraphjs"
    defects = DEFECTS
    avoid: frozenset[str] | None = None  # The issues of the known defects to avoid; None, all of them.
    bridge = BRIDGE
    # Framework-specific conditions (specs/core.py) its documented behavior needs: it runs in synchronized steps.
    conditions = frozenset({"composite-reads"})
    ints = range(-(2**53 - 1), 2**53)  # JavaScript numbers hold integers exactly up to 2**53 - 1.
    options = {
        # `invoke`, `stream` of the states, or the documented event streams, which return the root run's final state
        # and interrupts: LangChain's v2 events, or the v3 run stream.
        "langgraphjs.api": ("invoke", "stream", "stream_events_v2", "stream_events_v3"),
        "langgraphjs.stream_modes": ("values", "all"),  # Stream the state alone, or every mode of every subgraph.
        "langgraphjs.checkpointer": (False, True),  # Always present when the program pauses or a call resumes.
        "langgraphjs.saver": ("memory", "sqlite"),  # MemorySaver, or SqliteSaver over a file reopened on restart.
        "langgraphjs.durability": ("async", "sync", "exit"),
        "langgraphjs.breakpoints": ("none", "before", "after"),  # Static interrupts at every node, continued unchanged.
        "langgraphjs.resume": ("live", "restore"),  # Resume the compiled graph, or a fresh one over its checkpoints.
        "langgraphjs.answers": ("all", "one"),  # Answer every pending interrupt in one resumption, or one per resumption.
        "langgraphjs.interrupts": ("result", "state"),  # Pending interrupts from the invocation's result, or getState().
        "langgraphjs.routing": ("edges", "command"),  # Choice, repeat and loop routing: conditional edges, or Command(goto).
        "langgraphjs.agent": ("graph", "react"),  # The documented model-and-ToolNode loop, or createReactAgent.
        "langgraphjs.model_stream": (False, True),  # Whether the model streams its replies, which LangChain merges.
        "langgraphjs.authoring": ("graph", "functional"),  # StateGraph, or the Functional API's entrypoint and tasks.
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "langgraphjs.schedule": ("as-is", "perturbed"),
        # Writes to persistent storage (the checkpointer and the store) run at once, or each after a short delay.
        "langgraphjs.storage": ("as-is", "slow"),
        # As in the Python lowering: a cache, with a policy on every node whose component a cache may skip.
        "langgraphjs.cache": (False, True),
        # A cached node's key: its whole input, as by default, or only the fields its component reads
        # (`CachePolicy.keyFunc`), as an application keys a lookup on what it depends on.
        "langgraphjs.cache_key": ("input", "reads"),
        "langgraphjs.defer": (False, True),  # Join and exit nodes deferred until nothing else is pending.
        "langgraphjs.max_concurrency": (None, 1, 4),  # Run-time limit on concurrently executing tasks.
        "langgraphjs.subgraph_checkpointer": ("inherit", "per-thread", "none"),  # Child graphs' compile({checkpointer}).
        "langgraphjs.step_timeout": (None, 3600),  # A step timeout that never fires.
        # A TimeoutPolicy that never fires on every node running a component: each attempt runs under a watchdog,
        # and under an idle timeout every callback event of the node and its descendants refreshes it.
        "langgraphjs.timeout": (None, "run", "idle"),
        # As in the Python lowering: a map's collector is a BinaryOperatorAggregate or a DeltaChannel (beta), and its
        # collection is cleared by a null the reducer reads as a reset or by an Overwrite that bypasses it.
        "langgraphjs.collector": ("reducer", "delta"),
        "langgraphjs.reset": ("none", "overwrite"),
    }

    def __post_init__(self):
        self.version = json.loads((HERE / "node_modules/@langchain/langgraph/package.json").read_text())["version"]

    @property
    def bindings(self):
        return {**PAYLOADS, **COMPOSITES}

    def check_registry(self, registry: Registry):
        unsupported = set(registry) - self.bindings.keys()
        if unsupported:
            raise ValueError(f"unsupported LangGraph.js components: {sorted(unsupported)}")

    def effective(self, case: Case) -> dict[str, Any]:
        """The requested options, except where the program decides; an option with no effect is None."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = {node.op for node in nodes}
        if "request" in ops or option["langgraphjs.breakpoints"] != "none" or case.inputs.resumes:
            option["langgraphjs.checkpointer"] = True  # Pauses and resuming a failed call need one.
        # As in the Python backend, functional recoveries replay a handled failure when a pause or a failed call is
        # resumed, and a functional retry, a task, replays from its first attempt where its body paused, running a
        # handled failure again; such programs run as a graph, whose recoveries and retries keep it.
        root = case.program.root
        if any(node.op == "recover" and (flaky_before_pause(node, root) or case.inputs.resumes and any(
                item.op in {"flaky", "model"} for item in node.children[0].walk()))
               or node.op == "retry" and retried_pause(node) for node in nodes):
            option["langgraphjs.authoring"] = "graph"
        # While langgraphjs-14 stands: breakpoints before tasks rather than after under the Functional API, under which the
        # entrypoint stops at its first task call, never runs that task, and leaves nothing to continue.
        if (option["langgraphjs.authoring"] == "functional" and option["langgraphjs.breakpoints"] == "after"
                and avoids(self, "langgraphjs-14")):
            option["langgraphjs.breakpoints"] = "before"
        # Map instances run one body graph side by side, which a per-thread namespace cannot tell apart; a child
        # graph without a checkpointer cannot pause, and runs again from its start when a failed call is resumed,
        # which the reference does not (the Python backend's `resumed-nested` condition), so such calls keep it.
        graph = option["langgraphjs.authoring"] == "graph"
        children = child_graphs(root) if graph else []
        persistence = option["langgraphjs.subgraph_checkpointer"]
        if persistence == "per-thread" and "map" in ops or persistence == "none" and (case.inputs.resumes or any(
                item.op == "request" for child in children for item in child.walk())):
            option["langgraphjs.subgraph_checkpointer"] = "inherit"
        inert = {"langgraphjs.routing": not graph or not {"choice", "repeat", "loop"} & ops,
                 "langgraphjs.agent": "model" not in ops,
                 "langgraphjs.model_stream": "model" not in ops,
                 "langgraphjs.saver": not option["langgraphjs.checkpointer"],
                 "langgraphjs.durability": not option["langgraphjs.checkpointer"],
                 "langgraphjs.storage": not option["langgraphjs.checkpointer"] and not {"store", "put", "get"} & ops,
                 "langgraphjs.resume": "request" not in ops and option["langgraphjs.breakpoints"] == "none"
                                       and not case.inputs.resumes,
                 "langgraphjs.answers": not any(node.op == "parallel" and all(
                     "request" in {item.op for item in child.walk()} for child in node.children)
                     for node in nodes),
                 "langgraphjs.interrupts": "request" not in ops,
                 "langgraphjs.defer": not graph or not ops & set(COMPOSITES) - {"sequence"},
                 "langgraphjs.cache_key": not option["langgraphjs.cache"],
                 "langgraphjs.stream_modes": option["langgraphjs.api"] != "stream",
                 "langgraphjs.max_concurrency": not {"parallel", "map", "model"} & ops,  # One task per step otherwise.
                 "langgraphjs.subgraph_checkpointer": not option["langgraphjs.checkpointer"] or not children,
                 "langgraphjs.collector": not graph or "map" not in ops, "langgraphjs.reset": not graph or "map" not in ops}
        return {key: None if inert.get(key) else value for key, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[dict[str, Any]]:
        option = context.config = self.effective(case)
        if option["langgraphjs.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        root, trace, replies = case.program.root, context.trace, context.replies
        nodes = {node.uid: node for node in root.walk()}
        checkpointed, breakpoints = option["langgraphjs.checkpointer"], option["langgraphjs.breakpoints"]
        restore = option["langgraphjs.resume"] == "restore"

        recursion_limit = recursion_bound(root)

        def handle(message):
            if message["call"] == "cache":  # LangGraph.js's cache was read or written.
                return trace.cache(message["operation"], message["items"])
            if message["call"] == "report":  # A task run the stream reports finished, without telling whether it failed.
                return trace.protocol("report", (component(message["name"]), message["run"]))
            node = nodes[message["uid"]]
            state, contract = message.get("state"), analysis.node_contracts[node.uid]
            if message["call"] == "delay":
                return trace.delay(node.uid, state)
            if message["call"] == "chosen":
                return chosen(node, state)
            if message["call"] == "instances":
                return instances(node, state)
            if message["call"] == "combine":
                return combined(node.uid, analysis.node_contracts[node.children[0].uid].outputs, message["updates"])
            if message["call"] == "arguments":
                return arguments(node.params["call"]["args"], checked_inputs(node.uid, contract, state))
            if message["call"] == "tool":
                return tool_call(node, message["name"], message["args"])
            if message["call"] == "intercept":
                return intercepted(node, message["name"], message["args"])
            if message["call"] == "prompt":
                read = checked_inputs(node.uid, contract, state)
                return render({field: read[field] for field in node.params["agent"]["prompt"]})
            if message["call"] == "model":
                return consulted(node, replies.upcoming(node.uid), message["messages"])
            with checked_span(node.uid, contract, trace, state):
                return checked_update(node.uid, contract, PAYLOADS[node.op](node, state, message, replies))

        def call(op, **args):
            return BRIDGE.call(op, handle, **args)

        directory = tempfile.mkdtemp(prefix="agentsmith-langgraphjs-")
        outputs = {"final": sorted(analysis.final_schema),
                   "nodes": {uid: sorted(contract.outputs) for uid, contract in analysis.node_contracts.items()},
                   "raises": {uid: sorted(contract.raises) for uid, contract in analysis.node_contracts.items()},
                   "cacheable": sorted(analysis.cacheable),
                   "reads": {uid: sorted(contract.inputs) for uid, contract in analysis.node_contracts.items()}}
        BRIDGE.failures.clear()
        try:
            call("build", program=case.program.to_dict(), outputs=outputs, options={
                "api": option["langgraphjs.api"], "stream_modes": option["langgraphjs.stream_modes"],
                "checkpointer": checkpointed, "saver": option["langgraphjs.saver"],
                "path": str(Path(directory) / "checkpoints.sqlite"), "durability": option["langgraphjs.durability"],
                "breakpoints": breakpoints, "routing": option["langgraphjs.routing"] or "edges",
                "agent": option["langgraphjs.agent"] or "graph", "authoring": option["langgraphjs.authoring"],
                "model_stream": bool(option["langgraphjs.model_stream"]),
                "schedule": trace.delay is not None, "recursion_limit": recursion_limit,
                "storage_delay": STORAGE_DELAY if option["langgraphjs.storage"] == "slow" else 0,
                "cache": bool(option["langgraphjs.cache"]), "cache_key": option["langgraphjs.cache_key"],
                "defer": bool(option["langgraphjs.defer"]),
                "max_concurrency": option["langgraphjs.max_concurrency"], "timeout": option["langgraphjs.timeout"],
                "subgraph_checkpointer": option["langgraphjs.subgraph_checkpointer"],
                "step_timeout": option["langgraphjs.step_timeout"], "collector": option["langgraphjs.collector"],
                "reset": option["langgraphjs.reset"]})
            if analysis.contract.memory.schema:
                def read_heap():
                    pairs = call("heap", addresses=[list(address) for address in analysis.contract.memory.schema])
                    return {tuple(address): value for address, value in pairs}
                context.read_heap = read_heap

            def pending(current, thread):
                """The interrupts awaiting an answer: in the invocation's result, or as the checkpointer lists them."""
                if option["langgraphjs.interrupts"] == "state":
                    return call("snapshot", thread=thread)["interrupts"]
                return current["interrupts"]

            def answer(interrupts):
                values = {}
                for item in interrupts:
                    value = item["value"] if isinstance(item["value"], dict) else {}
                    trace.protocol("pause", (value.get("request"), item["id"]))
                    # Resumption maps each pending interrupt to its answer, or only the first one listed.
                    if item["id"] not in values and (option["langgraphjs.answers"] != "one" or not values):
                        values[item["id"]] = replies.next(value.get("request"))
                        trace.protocol("answer", item["id"])
                return values

            for index, value in enumerate(case.inputs.calls):
                with context.call(index):
                    thread, resumed = str(index), 0

                    def invoke(**payload):
                        """Run, and resume the thread from its checkpoint after a failure the input resumes."""
                        nonlocal resumed
                        while True:
                            try:
                                result = call("invoke", thread=thread, **payload)
                                break
                            except Exception as exc:
                                if not resumes(exc, case, analysis, resumed):
                                    raise
                            resumed, payload = resumed + 1, {"input": None}
                            if restore:
                                call("restart")
                        return result

                    current = invoke(input=dict(value))
                    for _ in resumptions(root, recursion_limit if breakpoints != "none" else 0):
                        if interrupts := pending(current, thread):
                            resume = {"resume": answer(interrupts)}
                        elif breakpoints != "none" and call("snapshot", thread=thread)["next"]:
                            resume = {"input": None}  # Continue past a breakpoint unchanged.
                        else:
                            break
                        if restore:
                            call("restart")  # Only what the checkpointer saved survives a restart.
                        current = invoke(**resume)
                    state = current["state"]
                    trace.protocol("output", state)
                    trace.protocol("end", checkpointed and bool(call("snapshot", thread=thread)["next"]))
                    context.record(state)
            return context.outputs
        finally:
            if sys.exc_info()[0] is None or isinstance(sys.exc_info()[1], Exception):
                call("close")  # The saver's database, which the directory below holds; an expiry killed Node.
            shutil.rmtree(directory, ignore_errors=True)
