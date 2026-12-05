"""Microsoft Agent Framework invocation lifecycle."""

import asyncio
import json
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from types import SimpleNamespace
from importlib.metadata import version

from agent_framework import (AgentResponse, Content, FileCheckpointStorage, FunctionalWorkflowAgent,
                             InMemoryCheckpointStorage, Message, WorkflowAgent, WorkflowEvent, WorkflowRunState,
                             register_checkpoint_type)

from ...analysis import Analysis, approvals, resumes
from ...execution import ExecutionContext, settings
from ...ir import Case, Registry
from ..native import Schedule, component, resumptions, slowed
from .actions import ACTIONS, STORE
from .functional import COMPOSITES as FUNCTIONAL
from .functional import FunctionalCompiler
from .lowering import COMPOSITES, Compiler, Packet, Pause
from .memory import SharedStore
from .tools import REWRITING


for checkpointed in (Packet, Pause):  # File storage decodes only registered application types.
    register_checkpoint_type(checkpointed)


def payload(event) -> Pause | None:
    """A request's payload: an intercepted sub-workflow request carries the sub-workflow's request event."""
    data = event.data
    while isinstance(data, WorkflowEvent):
        data = data.data
    return data if isinstance(data, Pause) else None


@dataclass
class Surfaced:
    """A run of a workflow as an agent, read as the workflow's own run: its outputs are the JSON texts the agent
    answers with, its pending requests the ones the agent surfaced, its state the workflow's."""
    response: AgentResponse
    requests: list
    state: WorkflowRunState

    def get_outputs(self):
        return [Packet(json.loads(content.text), "output") for message in self.response.messages
                for content in message.contents if content.type == "text"]

    def get_request_info_events(self):
        return self.requests

    def get_final_state(self):
        return self.state


async def surfaced(workflow, stream, given, storage, message=None, responses=None, checkpoint_id=None):
    """Run a workflow as an agent (`as_agent`). A functional workflow's agent hands the input and the replies to the
    workflow as they are, and keeps the requests it surfaced; a graph workflow's agent takes the call's input as a user
    message and each reply as the function result of its request's call, both JSON text, and asks each request as a
    `request_info` call. Each run is given the storage runs are given, a restore the storage holding its checkpoint."""
    agent = workflow.as_agent(name="agentsmith")
    functional = isinstance(agent, FunctionalWorkflowAgent)
    saved = dict(checkpoint_id=checkpoint_id, checkpoint_storage=storage) if checkpoint_id else dict(
        checkpoint_storage=given)
    if functional:
        inputs, saved = message, {**saved, "responses": responses}
    elif message is not None:
        inputs = json.dumps(message.data)
    else:
        inputs = [Message("tool", [Content.from_function_result(call_id=request_id, result=json.dumps(reply))
                                   for request_id, reply in responses.items()])]
    running = agent.run(inputs, stream=stream, **saved)
    response = await (running.get_final_response() if stream else running)
    if functional:
        requests = list(agent.pending_requests.values())
        return Surfaced(response, requests,
                        WorkflowRunState.IDLE_WITH_PENDING_REQUESTS if requests else WorkflowRunState.IDLE)
    requests = [SimpleNamespace(request_id=content.call_id, data=content.arguments["request_event"]["data"])
                for message in response.messages for content in message.contents
                if content.type == "function_call" and content.name == WorkflowAgent.REQUEST_INFO_FUNCTION_NAME]
    return Surfaced(response, requests, workflow.status)


def graph_component(name):
    return name in ACTIONS or name in COMPOSITES


def cells(state: dict, nested: bool = True) -> dict:
    """Node-private heap cells in a checkpoint's committed state, optionally of nested workflows.

    Relies on the documented checkpoint layout: executor snapshots under `_executor_state`,
    and a WorkflowExecutor's own under `sub_workflow_checkpoint`.
    """
    heap = {tuple(key.removeprefix(STORE).split(":")): value for key, value in state.items() if key.startswith(STORE)}
    for snapshot in state.get("_executor_state", {}).values() if nested else ():
        child = snapshot.get("sub_workflow_checkpoint") if isinstance(snapshot, dict) else None
        if child is not None:
            heap.update(cells(child.state))
    return heap


class Reports:
    """Step runs a streamed functional run reports complete, for the monitor of `protocol`.

    A live execution of a ``@step`` emits ``executor_invoked`` with its arguments, then
    ``executor_completed``; a replay of a completed step emits ``executor_bypassed`` instead
    (``_functional.StepWrapper``), and a run that raises emits ``executor_failed``. A run is the step's
    name and its arguments other than the state: the path of loop iterations, map instances and retry
    attempts. A completion or a failure names only the step, so it belongs to one of the step's
    outstanding runs (several are outstanding side by side as map instances): once all of them finished,
    they are reported if all completed. Runs beside a failure, and runs that a pause cut short, together
    with those that completed beside them, are not reported.
    Not reported: graph executors, whose events name only the executor, which legitimately completes
    once per message, in every iteration and for every input of a join; and automatic step identity,
    under which every node runs through one step, so a nested workflow's step completes after the
    steps inside it and no completion can be attributed.
    """

    def __init__(self, trace):
        self.trace, self.outstanding, self.finished, self.failed = trace, defaultdict(list), Counter(), set()

    def __call__(self, event):
        step = event.executor_id
        if event.type == "executor_invoked":
            arguments = (event.data or {}).get("args", ()) if isinstance(event.data, dict) else ()
            identity = (step, *(repr(item) for item in arguments if not isinstance(item, dict)))
            self.outstanding[step].append(":".join(identity))
        elif event.type in ("executor_completed", "executor_failed") and self.outstanding[step]:
            self.finished[step] += 1
            if event.type == "executor_failed":
                self.failed.add(step)
            if self.finished[step] == len(self.outstanding[step]):
                runs, failed = self.outstanding.pop(step), step in self.failed
                del self.finished[step]
                self.failed.discard(step)
                for run in () if failed else runs:
                    self.trace.protocol("report", (component(step), run))


@dataclass
class MicrosoftBackend:
    name: str = "microsoft-agent-framework"
    # Framework-specific conditions (specs/core.py) its documented behavior needs: functional workflows replay a
    # handled failure when a pause or a failed call is resumed, and graph workflows rerun a nested workflow
    # from its start when a call is resumed.
    conditions = frozenset({"retried-flaky-without-pause", "recovered-flaky-without-pause", "resumed-retried-failures",
                            "resumed-recovered-failures", "resumed-nested"})
    options = {
        "microsoft.routing": ("switch-case", "conditional-edges", "targeted"),  # Choice: edge groups, or the router's send.
        "microsoft.tool_arguments": ("direct", "model"),  # Bind tool arguments directly or via the input model.
        "microsoft.stream": (False, True),
        # No storage; in-memory or file storage given to each run; or in-memory storage given to the builder.
        "microsoft.checkpoint": ("none", "memory", "file", "builder"),
        "microsoft.authoring": ("graph", "functional"),  # WorkflowBuilder, or a functional workflow of steps.
        # Answer the paused workflow; or restore its pause checkpoint with the answers, into a fresh workflow or the
        # same one; or into a fresh one that first re-emits the pending requests, then answer them.
        "microsoft.resume": ("live", "restore", "restore-in-place", "restore-two-step"),
        "microsoft.identity": ("explicit", "automatic"),  # Functional step replay keys and request ids given, or derived.
        # A sub-workflow's requests propagate to the application as its own (`propagate_request=True`), or reach
        # the parent as messages an executor there intercepts, forwards with `request_info` and answers with a
        # `SubWorkflowResponseMessage`, as `WorkflowExecutor` documents: the application answers the same requests.
        "microsoft.requests": ("propagate", "intercept"),
        # Every `yield_output` is the workflow's output, or each workflow, nested ones too, designates its return
        # executor with `output_from`, which puts the builder in explicit output mode.
        "microsoft.outputs": ("implicit", "designated"),
        # Agent tools run at once, or each first requires approval, which a `ToolApprovalMiddleware` rule grants
        # every call within the run's AgentSession: no request reaches the application, and the approved calls
        # run and answer the model as the unapproved ones do.
        "microsoft.tool_approval": ("none", "auto"),
        # The agent runs non-streaming, or streaming (`run(stream=True)`): the model then streams its answer per
        # character and each call as its name and identity, then its JSON arguments per character.
        "microsoft.model_stream": (False, True),
        # The agent runs with its own middleware only, or also inside agent, chat and function middleware that
        # each just call the next, which leaves the run, every model call and every tool call as they are.
        "microsoft.middleware": (False, True),
        # Each agent run (one conversation) has no AgentSession unless its tools need approval, or a fresh one whose
        # history the agent's automatic history provider keeps, or that and the provider loading and saving it
        # around every model call (`require_per_service_call_history_persistence`): the conversation is the same.
        "microsoft.session": ("none", "fresh", "per-call"),
        # The agent has no context providers beyond its automatic history provider, or also one whose hooks keep
        # ContextProvider's defaults: it adds nothing before or after a run, which then runs in an AgentSession.
        "microsoft.provider": (False, True),
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "microsoft.schedule": ("as-is", "perturbed"),
        # Checkpoint saves to the storage run at once, or each after a short delay.
        "microsoft.storage": ("as-is", "slow"),
        # The shared heap lives in a native collection outside the workflow, or in the workflow's state (`ctx.set_state`),
        # which checkpoints save and restores bring back, under the keys of node-private cells.
        "microsoft.heap": ("collection", "state"),
        # A workflow runs as it is, or as an agent (`as_agent`) whose caller sends the input, reads the output as its
        # answer and answers each request: as a message and function results for a graph workflow (WorkflowAgent),
        # and as they are for a functional one (FunctionalWorkflowAgent).
        "microsoft.surface": ("workflow", "agent"),
    }

    def __post_init__(self):
        self.version = version("agent-framework-core")

    @property
    def bindings(self):
        return {**FUNCTIONAL, **ACTIONS, **COMPOSITES}  # The default authoring's binding where both have one.

    def check_registry(self, registry: Registry):
        unsupported = set(registry) - self.bindings.keys()
        if unsupported:
            raise ValueError(f"unsupported Microsoft components: {sorted(unsupported)}")

    def effective(self, case: Case) -> dict:
        """The requested options, except where the program decides the native path; an option with no
        effect on this program is None, so that only options that took effect are counted."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = {node.op for node in nodes}
        if not all(graph_component(op) for op in ops):
            option["microsoft.authoring"] = "functional"  # Only it expresses recovery, retry and map (plain Python).
        functional, calls = option["microsoft.authoring"] == "functional", approvals(case.program.root, case.inputs.replies)
        inert = {"microsoft.resume": "request" not in ops,  # Nothing pauses, so nothing resumes.
                 "microsoft.routing": functional or "choice" not in ops,
                 "microsoft.tool_arguments": "invoke" not in ops,
                 # Approval asks only about calls a model makes, under middleware that keeps their arguments.
                 "microsoft.tool_approval": not any(node.op == "model" and node.params["agent"]["interceptor"]
                                                    not in REWRITING and calls[node.uid]
                                                    for node in nodes),
                 "microsoft.model_stream": "model" not in ops, "microsoft.middleware": "model" not in ops,
                 "microsoft.session": "model" not in ops, "microsoft.provider": "model" not in ops,
                 # Steps replay only on resuming, after a pause or a failure.
                 "microsoft.identity": not functional or "request" not in ops and not case.inputs.resumes,
                 "microsoft.outputs": functional,
                 # WorkflowAgent continues no restored or failed run without input: restoring a pause it re-emits
                 # nothing, resuming a failure it reports no output.
                 "microsoft.surface": not functional and (option["microsoft.resume"] == "restore-two-step"
                                                          and "request" in ops or bool(case.inputs.resumes)),
                 "microsoft.requests": functional or not any(item.op == "request" for node in nodes
                                                             if node.op == "subgraph" for item in node.walk()),
                 # State holds the heap only where it keeps every write as long as the heap must: a state is per
                 # (sub)workflow, a functional one per run, and a superstep that fails discards its pending writes.
                 "microsoft.heap": not {"put", "get"} & ops or bool({"fail", "flaky"} & ops)
                                   or (len(case.inputs.calls) > 1 if functional else
                                       any(item.op in ("put", "get") for node in nodes if node.op == "subgraph"
                                           for item in node.walk()))}
        option = {key: None if inert.get(key) else value for key, value in option.items()}
        if ("store" in ops or option["microsoft.heap"] == "state" or option["microsoft.resume"] not in (None, "live")
                or case.inputs.resumes) and option["microsoft.checkpoint"] == "none":
            option["microsoft.checkpoint"] = "memory"  # Cells in state, restores and resumed failures need checkpoints.
        if option["microsoft.checkpoint"] == "none":
            option["microsoft.storage"] = None  # Nothing is saved.
        return option

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext):
        option = context.config = self.effective(case)
        if option["microsoft.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        kind, resume = option["microsoft.checkpoint"], option["microsoft.resume"]
        # One storage per case, shared by its calls; a file storage's directory lives until the heap is read.
        directory, read = tempfile.mkdtemp() if kind == "file" else None, None  # `read` snapshots the heap.

        def read_heap():
            try:
                return asyncio.run(read()) if read else {}
            finally:
                if directory:
                    shutil.rmtree(directory, ignore_errors=True)

        context.read_heap = read_heap  # Registered first, so the directory is removed whatever fails later.
        saving = FileCheckpointStorage if directory else InMemoryCheckpointStorage
        saving = slowed(saving, "save") if option["microsoft.storage"] == "slow" else saving
        storage = None if kind == "none" else saving(directory) if directory else saving()

        async def invoke_all():
            nonlocal read
            ops = {node.op for node in case.program.root.walk()}
            store = SharedStore() if ops & {"put", "get"} and option["microsoft.heap"] != "state" else None
            if store is not None:
                await store.open()
            replies, trace = context.replies, context.trace
            functional = option["microsoft.authoring"] == "functional"

            def build():
                common = dict(routing=option["microsoft.routing"], store=store, replies=replies,
                              model_arguments=option["microsoft.tool_arguments"] == "model",
                              approval=option["microsoft.tool_approval"] == "auto",
                              model_stream=bool(option["microsoft.model_stream"]),
                              middleware=bool(option["microsoft.middleware"]),
                              session=option["microsoft.session"] or "none",
                              provider=bool(option["microsoft.provider"]),
                              agent=option["microsoft.surface"] == "agent",
                              checkpoint_storage=storage if kind == "builder" else None)
                compiler = (FunctionalCompiler(analysis, context.trace, identity=option["microsoft.identity"], **common)
                            if functional else
                            Compiler(analysis, context.trace, intercept=option["microsoft.requests"] == "intercept",
                                     designated=option["microsoft.outputs"] == "designated", **common))
                return compiler, compiler.compile(case.program.root)

            compiler, workflow = build()
            # Cells in state (node-private ones, and the shared heap under `microsoft.heap=state`) live in each
            # (sub)workflow's own committed state, read back through checkpointing: the root's from its last
            # checkpoint (a root write's superstep cannot fail), each child workflow's live via on_checkpoint_save.
            # That hook commits pending state first, which is safe for the same reason.
            # A functional workflow's state is per run, so its cells are collected after each call.
            stateful, collected = "store" in ops or option["microsoft.heap"] == "state", {}

            async def collect():
                if stateful and (latest := await storage.get_latest(workflow_name=workflow.name)) is not None:
                    collected.update(cells(latest.state, nested=False))

            async def snapshot():
                heap = await store.snapshot(analysis.contract.memory.schema) if store is not None else {}
                if stateful and functional:
                    heap.update(collected)
                elif stateful:
                    if (checkpoint_id := workflow.get_last_checkpoint_id()) is not None:
                        heap.update(cells((await storage.load(checkpoint_id)).state, nested=False))
                    for child in compiler.subworkflows:
                        heap.update(cells((await child.on_checkpoint_save())["sub_workflow_checkpoint"].state))
                return heap

            read = snapshot
            resumed, earlier = 0, set()  # Failures of the current call resumed so far; checkpoints before it.

            async def run(**kwargs):
                given = None if kind == "builder" else storage
                if option["microsoft.surface"] == "agent":
                    return await surfaced(workflow, option["microsoft.stream"], given, storage, **kwargs)
                if option["microsoft.stream"]:
                    stream = workflow.run(stream=True, checkpoint_storage=given, **kwargs)
                    reported = Reports(trace) if functional and option["microsoft.identity"] != "automatic" else None
                    async for event in stream:
                        if reported is not None:
                            reported(event)
                    return await stream.get_final_response()
                return await workflow.run(checkpoint_storage=given, **kwargs)

            async def pause_checkpoint(request_ids):
                if functional:  # The paused run's last save, or a later one of a step it ran beside the pause.
                    return (await storage.get_latest(workflow_name=workflow.name)).checkpoint_id
                return await workflow.resolve_pause_checkpoint_id(request_ids, checkpoint_storage=storage)

            def requested(result):
                """The run's pending requests, each reported with the request node its payload names."""
                pending = result.get_request_info_events()
                for event in pending:
                    trace.protocol("pause", (getattr(payload(event), "uid", None), event.request_id))
                return pending

            def answers(pending):
                responses = {}
                for event in pending:
                    responses[event.request_id] = replies.next(payload(event).uid)
                    trace.protocol("answer", event.request_id)
                return responses

            async def attempt(**kwargs):
                """Run, and resume after each failure the input resumes: from the call's latest checkpoint, in a
                fresh workflow (one whose run failed takes no new run), or from the start if none was saved."""
                nonlocal compiler, workflow, resumed
                while True:
                    try:
                        return await run(**kwargs)
                    except Exception as exc:
                        if not resumes(exc, case, analysis, resumed):
                            raise
                    resumed += 1
                    latest = await storage.get_latest(workflow_name=workflow.name)
                    compiler, workflow = build()
                    if latest is not None and latest.checkpoint_id not in earlier:
                        kwargs = {"checkpoint_id": latest.checkpoint_id}

            async def call(value):
                """The call's outputs over all of its runs, and whether its last run is unfinished."""
                nonlocal compiler, workflow, resumed, earlier
                resumed = 0
                if case.inputs.resumes:  # Checkpoints of earlier calls, which a failure of this call cannot resume.
                    earlier = {item.checkpoint_id for item in await storage.list_checkpoints(workflow_name=workflow.name)}
                result = await attempt(message=Packet(dict(value), "input"))
                produced = list(result.get_outputs())
                for _ in resumptions(case.program.root):
                    if not (pending := requested(result)):  # Nothing may stay pending unasked.
                        return produced, result.get_final_state() != WorkflowRunState.IDLE
                    if resume == "live":
                        result = await attempt(responses=answers(pending))
                        produced += result.get_outputs()
                        continue
                    if (checkpoint_id := await pause_checkpoint({event.request_id for event in pending})) is None:
                        trace.protocol("unresumable")
                    if resume != "restore-in-place":
                        compiler, workflow = build()  # As after a process restart.
                    if resume == "restore-two-step":
                        result = await attempt(checkpoint_id=checkpoint_id)  # Re-emits the pending requests.
                        produced += result.get_outputs()
                        if not (pending := requested(result)):
                            continue
                        result = await attempt(responses=answers(pending))
                    else:
                        result = await attempt(checkpoint_id=checkpoint_id, responses=answers(pending))
                    produced += result.get_outputs()

            for index, value in enumerate(case.inputs.calls):
                with context.call(index):
                    try:
                        produced, unfinished = await call(value)
                    finally:
                        if functional:
                            await collect()
                    for item in produced:
                        trace.protocol("output", item.data if isinstance(item, Packet) else item)
                    trace.protocol("end", unfinished)
                    first = produced[0] if produced else None  # No output, or another one, breaks the contract.
                    context.record(first.data if isinstance(first, Packet) else None)
            return context.outputs

        return asyncio.run(invoke_all())
