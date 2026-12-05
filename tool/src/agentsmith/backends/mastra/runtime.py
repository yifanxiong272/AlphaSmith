"""Mastra, run in a Node process over the bridge LangGraph.js uses, and driven from here the way an application
drives it: a run per call, its suspended steps resumed one at a time, after a restart from a fresh Mastra over the
same storage if the case asks, and a failure the input resumes travelled back to by time travel.

Its workflows are built in js/server.mjs; payloads, predicates, joins and map combinations call back here, through
the payload table and the tool helpers of the LangGraph.js backend, so the checks and the trace are the same.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ...analysis import Analysis, analyze, approvals, resumes
from ...execution import ExecutionContext, settings
from ...functions import chosen, combined, instances
from ...ir import Case, Registry, under
from ...specs.core import REGISTRY
from ...tools import arguments
from ..langgraphjs.bridge import Bridge
from ...models import render
from ..langgraphjs.runtime import PAYLOADS, consulted, intercepted, tool_call
from ..native import STORAGE_DELAY, Schedule, checked_inputs, checked_span, checked_update, joined, resumptions


HERE = Path(__file__).parent / "js"
BRIDGE = Bridge(HERE)


def _lowered(op):
    """A composite, which `Lowering` in js/server.mjs arranges natively."""
    def composite():
        raise NotImplementedError(op)
    composite.__name__ = f"Lowering.{op}"
    return composite


COMPOSITES = {op: _lowered(op) for op in ("sequence", "parallel", "choice", "repeat", "loop", "map", "subgraph",
                                          "recover", "retry")}
ACTIONS = PAYLOADS


def retried(nodes, contracts) -> list[str]:
    """Retries that take effect on a composite body: one that may fail, under several attempts."""
    return [node.uid for node in nodes if node.op == "retry" and node.children[0].children
            and node.params["attempts"] > 1 and contracts[node.children[0].uid].raises]


def analyze_contracts(case: Case):
    """The contracts of a case's components. The framework-specific conditions only keep or exclude a case, so the
    contracts need none of them, and a case that they exclude still runs where none is in force (`--no-conditions`)."""
    return analyze(case, under(REGISTRY, frozenset())).node_contracts


@dataclass
class MastraBackend:
    bridge = BRIDGE
    name: str = "mastra"
    # Framework-specific conditions (specs/core.py) its documented behavior needs: a composite retried body runs as a
    # nested run inside a retried step, and time travel to a failed nested workflow reruns it from its start.
    conditions = frozenset({"retried-steps", "resumed-nested"})
    ints = range(-(2**53 - 1), 2**53)  # JavaScript numbers hold integers exactly up to 2**53 - 1.
    options = {
        "mastra.engine": ("default", "evented"),  # The default execution engine, or the evented one over pubsub.
        # Workflows defined in code, or as dynamic workflows: their graphs stored by `toStorableGraph`, with tools as
        # steps, and registered by `addDynamicWorkflows`, which keeps them in Mastra's storage and loads them as a
        # fresh Mastra starts, or rehydrated from the application's copy by `rehydrateWorkflow` and `addWorkflow`.
        "mastra.definition": ("code", "stored", "rehydrated"),
        "mastra.api": ("start", "stream"),  # Run and resume by start/resume, or by stream/resumeStream read to the end.
        # Resume a suspended run on the running Mastra, or from a fresh Mastra over the same storage, by its run id.
        "mastra.resume": ("live", "restore"),
        # A suspended run's pauses as the run returns them, or read back from the storage (`getWorkflowRunById` and
        # `getWorkflowSuspendedSteps`), as an application recovering suspended runs does, each resumed at its path or
        # at the step its resume label names (`suspend(payload, { resumeLabel })`).
        "mastra.pauses": ("returned", "stored", "labels"),
        # A run's status, state, output and error as it returns them, as the workflow's onFinish callback receives
        # them, or its status, output and error as the storage keeps them (`getWorkflowRunById`).
        "mastra.outcome": ("returned", "callbacks", "stored"),
        # A dynamic workflow's JSON Schemas with undeclared fields allowed explicitly (`additionalProperties: true`), or
        # as zod exports them, the heap any object (`{ type: "object" }`): both allow every field.
        "mastra.schemas": ("open", "exported"),
        "mastra.storage": ("memory", "libsql"),  # The InMemoryStore, or a LibSQL database file.
        "mastra.latency": ("as-is", "slow"),  # Storage as it is, or on a slow disk: each write waits STORAGE_DELAY.
        # Snapshots persisted at every step, or only once a run settles: suspended, failed or done
        # (`shouldPersistSnapshot`).
        "mastra.persistence": ("every", "settled"),
        "mastra.subgraph": ("nested", "inline"),  # A subgraph as a nested workflow used as a step, or inlined.
        "mastra.concurrency": (1, 4),  # Instances of a map's foreach running at once.
        # The branches of a choice and a loop's entry on closures, or on declarative predicates (`{ predicate }`).
        "mastra.conditions": ("closure", "declarative"),
        # A retried atom by its step's retries, or as a workflow of its own whose `retryConfig` retries its steps.
        "mastra.retry": ("step", "workflow"),
        # Retries at once, or after a short delay (`retryConfig.delay`, in milliseconds).
        "mastra.retry_delay": (0, 5),
        "mastra.validation": (True, False),  # Whether workflows validate their steps' inputs (`validateInputs`).
        # The heap's cells in the workflow state (`setState`, carried to the next call by `initialState`), or in the
        # application's own store, kept across calls and restarts.
        "mastra.heap": ("state", "store"),
        # A model node's agent run inside the node's step (`generate` or `stream`), or Mastra's agent step (`.agent()`),
        # which streams it into the workflow's run.
        "mastra.model_step": ("call", "agent_step"),
        # Whether steps write progress events into the run's stream (`writer`), and streaming model nodes pipe their
        # text into it.
        "mastra.writer": (False, True),
        "mastra.model_stream": (False, True),  # Whether a model node's agent streams its run, and its model replies.
        # Model nodes' agents with input and output processors passing everything on unchanged, or none.
        "mastra.processors": (False, True),
        # Whether a model node's agent asks to approve each tool call (`requireToolApproval`): its step suspends with
        # the call, and its resume approves it (`approveToolCallGenerate` / `approveToolCall`).
        "mastra.tool_approval": (False, True),
        # The tool calls of one model turn at once, up to Mastra's default limit, or one by one (`toolCallConcurrency`).
        "mastra.tool_concurrency": (10, 1),
        # Whether the steps that suspend declare their suspend payloads and resume data (`suspendSchema`,
        # `resumeSchema`), or take any resume data.
        "mastra.pause_schemas": (False, True),
        # The two parts of a sequence run back to back, or a sleep passes between them: `.sleep` for a millisecond,
        # given as a number or by a function, or `.sleepUntil` the date a function gives, a millisecond ahead.
        "mastra.sleep": ("none", "duration", "function", "date"),
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "mastra.schedule": ("as-is", "perturbed"),
    }

    def __post_init__(self):
        self.version = json.loads((HERE / "node_modules/@mastra/core/package.json").read_text())["version"]

    @property
    def bindings(self):
        return {**ACTIONS, **COMPOSITES}

    def check_registry(self, registry: Registry):
        missing = set(registry) - set(self.bindings)
        if missing:
            raise ValueError(f"missing lowering: {sorted(missing)}")

    def effective(self, case: Case) -> dict[str, Any]:
        """The requested options, except where the program decides; an option with no effect is None."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = {node.op for node in nodes}
        contracts = analyze_contracts(case)
        # Mastra rehydrates the dynamic workflows it stores on the default engine, so an evented application keeps them.
        if option["mastra.definition"] == "stored" and option["mastra.engine"] == "evented":
            option["mastra.definition"] = "rehydrated"
        # A dynamic workflow's graph holds no closures, workflow options or retry configuration: its conditions are
        # declarative predicates, its retried atoms retried by their steps, and its inputs validated.
        if option["mastra.definition"] != "code":
            option.update({"mastra.conditions": "declarative", "mastra.retry": "step", "mastra.validation": True})
            # Nor functions: its sleeps last a literal duration.
            if option["mastra.sleep"] != "none":
                option["mastra.sleep"] = "duration"
        # Approval pauses where some model calls a tool in the node's step (an agent step asks none), and never in a
        # composite body a retry runs as a nested run (`retried-steps`, as for a request).
        calling = {uid for uid, bound in approvals(case.program.root, case.inputs.replies).items() if bound}
        retrying = set(retried(nodes, contracts))
        called = option["mastra.model_step"] == "call"
        gated = option["mastra.tool_approval"] and called and calling and not any(
            calling & {item.uid for item in node.children[0].walk()} for node in nodes if node.uid in retrying)
        suspends = "request" in ops or bool(gated)
        # A step's state updates take effect when it completes, so a step running nested runs drops their writes when it
        # fails: a retried composite body's failed attempts, and a recovery whose handler fails (after the body's writes
        # and its own). The heap keeps them: such programs keep the heap in the store.
        failing = [node for node in nodes
                   if node.uid in retrying or node.op == "recover" and contracts[node.uid].raises]
        if option["mastra.heap"] == "state" and any(
                {"put", "store"} & {item.op for item in node.walk()} for node in failing):
            option["mastra.heap"] = "store"
        inert = {"mastra.resume": not suspends, "mastra.pauses": not suspends,
                 "mastra.pause_schemas": not suspends,
                 "mastra.storage": not suspends and not case.inputs.resumes,
                 "mastra.subgraph": "subgraph" not in ops, "mastra.concurrency": "map" not in ops,
                 "mastra.sleep": "sequence" not in ops,
                 "mastra.conditions": not {"choice", "loop"} & ops,
                 # A dynamic workflow keeps no callbacks or persistence policy.
                 "mastra.outcome": option["mastra.definition"] != "code" and option["mastra.outcome"] == "callbacks",
                 "mastra.schemas": option["mastra.definition"] == "code",
                 "mastra.persistence": option["mastra.definition"] != "code",
                 "mastra.retry": not any(node.op == "retry" and not node.children[0].children
                                         and node.params["attempts"] > 1 for node in nodes),
                 # A dynamic workflow's graph keeps no retry configuration.
                 "mastra.retry_delay": option["mastra.definition"] != "code" or not any(
                     node.op == "retry" and node.params["attempts"] > 1 for node in nodes),
                 "mastra.heap": not {"put", "get", "store"} & ops, "mastra.model_step": "model" not in ops,
                 "mastra.processors": "model" not in ops,
                 "mastra.model_stream": "model" not in ops or not called,
                 "mastra.tool_approval": not gated, "mastra.tool_concurrency": not calling}
        return {name: None if inert.get(name) else value for name, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[dict[str, Any]]:
        option = context.config = self.effective(case)
        if option["mastra.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        root, trace, replies = case.program.root, context.trace, context.replies
        nodes = {node.uid: node for node in root.walk()}
        restore = option["mastra.resume"] == "restore"
        labels = option["mastra.pauses"] == "labels"  # Pauses resumed at the steps their resume labels name.

        def handle(message):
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
            if message["call"] == "join":
                return joined(node.uid, message["states"],
                              [analysis.node_contracts[child.uid].outputs for child in node.children])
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
                return checked_update(node.uid, contract, ACTIONS[node.op](node, state, message, replies))

        def call(op, **args):
            return BRIDGE.call(op, handle, **args)

        directory = tempfile.mkdtemp(prefix="agentsmith-mastra-")
        contracts = analysis.node_contracts
        outputs = {"raises": {uid: sorted(contract.raises) for uid, contract in contracts.items()},
                   "retried": retried(nodes.values(), contracts),
                   "fields": {field: dtype.value for field, dtype in analysis.final_schema.items()}}
        BRIDGE.failures.clear()
        try:
            # The options by their short names, an option with no effect at its default.
            options = {name.removeprefix("mastra."): self.options[name][0] if value is None else value
                       for name, value in option.items()}
            call("build", program=case.program.to_dict(), outputs=outputs, options={
                **options, "path": str(Path(directory) / "mastra.db"), "schedule": trace.delay is not None,
                "storage_delay": STORAGE_DELAY if option["mastra.latency"] == "slow" else 0})
            if analysis.contract.memory.schema:  # Cells of the workflow state the last run ended with.
                def read_heap():
                    pairs = call("heap", addresses=[list(address) for address in analysis.contract.memory.schema])
                    return {tuple(address): value for address, value in pairs}
                context.read_heap = read_heap

            asking = approvals(root, case.inputs.replies) if option["mastra.tool_approval"] else {}
            if asking:
                trace.protocol("approving", asking)
            for index, value in enumerate(case.inputs.calls):
                with context.call(index):
                    resumed = 0

                    def run(op, **args):
                        """Run, and travel back to the failed step after a failure the input resumes."""
                        nonlocal resumed
                        while True:
                            try:
                                return call(op, **args)
                            except Exception as exc:
                                if not resumes(exc, case, analysis, resumed):
                                    raise
                            resumed, op, args = resumed + 1, "timeTravel", {}
                            if restore:
                                call("restart")

                    current = run("start", input=dict(value))
                    for _ in resumptions(root, sum(asking.values())):
                        if current["status"] != "suspended":
                            break
                        # Each pause names its request by the payload it suspended with, as the run reports it.
                        for pause in current["pending"]:
                            trace.protocol("pause", (pause.get("request"), json.dumps([pause["path"], pause["wrap"]])))
                        if not current["pending"]:  # Suspended, yet with no step to resume.
                            trace.protocol("unresumable")
                        pause = current["pending"][0]  # Mastra resumes one suspended step at a time.
                        if labels and not pause["wrap"] and not pause.get("target"):  # Its label is gone.
                            trace.protocol("unresumable")
                        trace.protocol("answer", json.dumps([pause["path"], pause["wrap"]]))
                        # A request takes its reply; a model's pending tool call is approved.
                        data = {"approve": True} if pause["approval"] else {"value": replies.next(pause["request"])}
                        for inner in reversed(pause["wrap"]):  # Through every step forwarding the pause.
                            data = {"step": inner, "data": data}
                        if restore:
                            call("restart")  # Only what the storage saved survives a restart.
                        step = pause.get("target") if labels and not pause["wrap"] else pause["path"]
                        current = run("resume", runId=current["runId"], step=step, data=data)
                    state = current.get("state")
                    trace.protocol("output", state)
                    trace.protocol("end", current["status"] != "success")
                    context.record(state)
            return context.outputs
        finally:
            if sys.exc_info()[0] is None or isinstance(sys.exc_info()[1], Exception):
                call("close")
            shutil.rmtree(directory, ignore_errors=True)
