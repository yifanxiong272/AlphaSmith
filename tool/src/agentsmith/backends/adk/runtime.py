"""Google ADK invocation lifecycle: one session per case, one run per call or resume."""

import asyncio
import contextvars
import json
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass
from functools import partial
from importlib.metadata import version
from pathlib import Path
from time import monotonic

from google.adk.agents.run_config import RunConfig, StreamingMode, ToolThreadPoolConfig
from google.adk.apps.app import App, ResumabilityConfig
from google.adk.artifacts import FileArtifactService, InMemoryArtifactService
from google.adk.flows.llm_flows.functions import REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
from google.adk.plugins import BasePlugin
from google.adk.runners import Runner
from google.adk.sessions import DatabaseSessionService, InMemorySessionService
from google.adk.sessions.sqlite_session_service import SqliteSessionService
from google.genai import types

from ...analysis import LOOPS, Analysis, approvals, resumes
from ...execution import ExecutionContext, settings
from ...ir import Case, Registry
from ..native import STORAGE_DELAY, Schedule, component, resumptions, slowed
from .dynamic import DynamicCompiler
from .lowering import ACTIONS, COMPOSITES, HEAP, Compiler, coroutines, key


ROOT, USER = "agentsmith", "agentsmith"


def slow(service: type) -> type:
    """A session service on slow storage: creating a session and appending an event first wait; a partial
    event, which a streaming model yields per chunk, is not saved."""
    class Slow(slowed(service, "create_session")):
        async def append_event(self, session, event):
            if not event.partial:
                await asyncio.sleep(STORAGE_DELAY)
            return await super().append_event(session, event)
    return Slow


def confirmations(case: Case) -> dict[str, int]:
    """The most tool calls each model node may ask to confirm: none where its interceptor answers every call."""
    nodes = {node.uid: node for node in case.program.root.walk()}
    return {uid: 0 if nodes[uid].params["agent"]["interceptor"] == "zero" else bound
            for uid, bound in approvals(case.program.root, case.inputs.replies).items()}


ABANDONED: list[threading.Thread] = []  # Blocking runs a caller stopped reading, not yet ended.
GRACE = 1.0  # How long, in seconds, abandoned runs may take to close before the worker running them is retired.


async def blocking(runner, arguments):
    """`Runner.run` as a synchronous application calls it, on a thread of its own: each event as it yields it, then
    the failure it raised after them. A caller that stops reading closes the run, as `Runner.run` documents, at its
    next event, and never waits for the thread, as an application abandoning a blocking call does not."""
    loop, items, stopped = asyncio.get_running_loop(), asyncio.Queue(), threading.Event()

    def put(item) -> bool:
        try:
            loop.call_soon_threadsafe(items.put_nowait, item)
            return True
        except RuntimeError:  # The caller's loop has closed: nobody reads on.
            return False

    def drain():
        events = runner.run(**arguments)
        try:
            for event in events:
                if stopped.is_set() or not put((event, None)):
                    return
            put((None, None))
        except BaseException as exc:
            put((None, exc))
        finally:
            events.close()  # Cancels a run the caller left, and waits for it on this thread only.
    thread = threading.Thread(target=contextvars.copy_context().run, args=(drain,), daemon=True)
    thread.start()
    try:
        while (item := await items.get()) != (None, None):
            event, failure = item
            if failure is not None:
                raise failure
            yield event
    finally:
        stopped.set()
        ABANDONED.append(thread)


@dataclass
class AdkBackend:
    name: str = "adk"
    # Framework-specific conditions (specs/core.py) its documented behavior needs: a retry resumes its body from
    # the failed node.
    conditions = frozenset({"retry-restartable"})
    options = {
        "adk.sessions": ("memory", "sqlite", "database"),  # Session service holding state and events.
        # Runs awaited from `Runner.run_async`, or the blocking `Runner.run`, which runs them on a thread and event
        # loop of its own, yields their events, and raises a failure after the events before it.
        "adk.api": ("async", "sync"),
        "adk.authoring": ("graph", "dynamic"),  # Workflow edges, or orchestrators running dynamic nodes.
        "adk.resume": ("live", "restore"),  # Resume with the same runner, or a fresh one over the session.
        "adk.answers": ("all", "one"),  # Answer every pending pause in one message, or one per resumption.
        "adk.interrupt_ids": ("distinct", "reused"),  # An interrupt id per pause, or one per node, matched by count.
        "adk.concurrency": (None, 1),  # Graph-scheduled nodes and parallel-worker items at once.
        "adk.scope": ("session", "user", "app"),  # The state scope holding heap cells.
        "adk.retry": ("workflow", "node"),  # A retry's policy on a nested workflow, or on its body's single action.
        # No timeout, or one on every action node and nested workflow, far beyond any run, so it never fires.
        "adk.timeout": (None, 3600.0),
        # A retry runs its next attempt at once, or after a negligible delay growing by a jittered backoff.
        "adk.retry_delay": ("none", "backoff"),
        # A request reruns on resume and finds its reply, or pauses in a node that does not rerun, whose output
        # is the reply (rerun_on_resume=False); either way the reply is added to the state the request received.
        "adk.request": ("rerun", "answer"),
        # Synchronous function tools an LlmAgent calls, and synchronous action nodes (`adk.functions`), run on the
        # event loop, or on a pool of worker threads (`RunConfig.tool_thread_pool_config`). Every tool is a pure
        # function of its arguments, called after the before-tool callback and answered through the same
        # callbacks, and every node's update goes through its context, so where they run cannot show.
        "adk.tool_threads": (None, 4),
        # Runs stream nothing, or server-sent events (`StreamingMode.SSE`): models are asked to stream, and the
        # agent yields their partial responses before the aggregate.
        "adk.model_stream": (False, True),
        # Agent tools run at once, or each requires confirmation (`require_confirmation`): the agent asks for it
        # by a long-running `adk_request_confirmation` call, which pauses the workflow, and the application
        # confirms every call.
        "adk.tool_approval": (False, True),
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "adk.schedule": ("as-is", "perturbed"),
        # Session writes (creating the session, appending each event) run at once, or each after a short delay.
        "adk.storage": ("as-is", "slow"),
        # A plugin whose every callback keeps `BasePlugin`'s default, which leaves the run as it is, or none.
        "adk.plugin": (False, True),
        # Action nodes' functions are coroutines, plain functions or generators yielding their output once, which
        # FunctionNode documents alike; plain functions run on the tool thread pool when one is configured, and
        # a generator's steps on a thread of its own. Those whose payloads await stay coroutines.
        "adk.functions": ("async", "sync", "generator"),
        # Model nodes' agents have no agent, model and tool callbacks beyond the interceptor, or before and after
        # agent and model callbacks, a model error callback and an after-tool callback that all return None, which
        # leaves each run, model call and tool result to ADK.
        "adk.agent_callbacks": (False, True),
        # Nodes return their output (in an Event when they route), or set it and their route on their context
        # (`ctx.output`, `ctx.route`), which ADK documents as the output's source of truth and emits on return.
        "adk.emit": ("return", "context"),
        # Action nodes take the state as their input (`parameter_binding="state"`, which passes `node_input` through)
        # or its fields as keyword parameters (`parameter_binding="node_input"`, as for a node acting as a tool).
        "adk.binding": ("state", "fields"),
        # Agents keep their answer only as the run's output, or also save it in the session state (`output_key`)
        # under a key of their own, which no node reads.
        "adk.output_key": (False, True),
        # Heap cells live in the session state, or as artifacts under the same names (`save_artifact`, a new version
        # per write, `load_artifact` the latest), kept beside the sessions: in files where the sessions persist.
        # Artifacts have session and user scope, no app scope.
        "adk.heap": ("state", "artifact"),
    }

    def __post_init__(self):
        self.version = version("google-adk")

    @property
    def bindings(self):
        return {**ACTIONS, **COMPOSITES}

    def check_registry(self, registry: Registry):
        unsupported = set(registry) - self.bindings.keys()
        if unsupported:
            raise ValueError(f"unsupported ADK components: {sorted(unsupported)}")

    @staticmethod
    def abandoned() -> bool:
        """Whether a blocking run its caller stopped reading is still running after a bounded wait: it may be blocked
        reading its next event, where it cannot be closed, so the worker running it is retired."""
        deadline = monotonic() + GRACE
        for thread in ABANDONED:
            thread.join(max(0.0, deadline - monotonic()))
        ABANDONED[:] = [thread for thread in ABANDONED if thread.is_alive()]
        return bool(ABANDONED)

    def effective(self, case: Case) -> dict:
        """The requested options; one with no effect on this program is None."""
        option, nodes = settings(case, self.options), list(case.program.root.walk())
        ops = {node.op for node in nodes}
        # The components that may pause: a model, if it requires confirmation and calls a tool, which an interceptor
        # answering the call itself never runs (ADK's before-tool callback precedes the confirmation).
        calling = any(confirmations(case).values())
        asking = option["adk.tool_approval"] and calling
        pausing = {"request", "model"} if asking else {"request"}
        # Pauses pending together: beside each other, or the confirmations of one model turn.
        together = asking or any(node.op == "parallel" and all(pausing & {item.op for item in child.walk()}
                                                               for child in node.children) for node in nodes)
        # `Runner.run` takes no invocation id, so a call that may resume a failed invocation runs with `run_async`.
        if option["adk.api"] == "sync" and case.inputs.resumes:
            option["adk.api"] = "async"
        # Actions whose functions `adk.functions` writes, as `Compiler.style` does: artifacts hold the heap only where
        # the program has heap actions outside the app scope.
        artifacts = option["adk.heap"] == "artifact" and bool(HEAP & ops) and option["adk.scope"] != "app"
        styled = bool(ops & ACTIONS.keys() - coroutines(artifacts))
        inert = {"adk.resume": not pausing & ops and not case.inputs.resumes, "adk.answers": not together,
                 # One node pauses again in an invocation only under a loop of several iterations.
                 "adk.interrupt_ids": not any(node.op in LOOPS and node.params["count"] > 1 and "request" in {
                     item.op for item in node.walk()} for node in nodes),
                 "adk.request": "request" not in ops,
                 "adk.tool_threads": not calling and not (styled and option["adk.functions"] != "async"),
                 "adk.functions": not styled, "adk.agent_callbacks": "model" not in ops,
                 "adk.output_key": "model" not in ops,
                 "adk.model_stream": "model" not in ops,
                 "adk.tool_approval": not asking,
                 "adk.concurrency": not {"parallel", "map"} & ops,
                 "adk.scope": not HEAP & ops,
                 "adk.heap": not HEAP & ops or option["adk.scope"] == "app",
                 "adk.retry_delay": "retry" not in ops,
                 "adk.retry": not any(node.op == "retry" and node.children[0].op in ACTIONS for node in nodes)}
        return {key: None if inert.get(key) else value for key, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext):
        # One fresh session per case, shared by its calls; a SQLite file lives until the heap is read.
        option = context.config = self.effective(case)
        if option["adk.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        directory = tempfile.mkdtemp() if option["adk.sessions"] != "memory" else None
        path = directory and Path(directory) / "sessions.db"
        service, *location = {"memory": (InMemorySessionService,), "sqlite": (SqliteSessionService, str(path)),
                              "database": (DatabaseSessionService, f"sqlite+aiosqlite:///{path}")}[option["adk.sessions"]]
        opened = partial(slow(service) if option["adk.storage"] == "slow" else service, *location)
        try:
            sessions = opened()
        except BaseException:
            if directory:
                shutil.rmtree(directory, ignore_errors=True)
            raise
        session, scope = None, option["adk.scope"] or "session"
        artifacts = None if option["adk.heap"] != "artifact" else (
            FileArtifactService(Path(directory) / "artifacts") if directory else InMemoryArtifactService())

        async def released(work):
            """Await work on the sessions, then release a database engine's pooled connections and their threads."""
            try:
                return await work
            finally:
                if isinstance(sessions, DatabaseSessionService):
                    await sessions.close()

        async def heap():
            """The heap's cells from the session state, or from the artifacts' latest versions."""
            schema = analysis.contract.memory.schema
            if artifacts is None:
                state = (await sessions.get_session(app_name=ROOT, user_id=USER, session_id=session.id)).state
                return {address: state[key(address, scope)] for address in schema if key(address, scope) in state}
            parts = {address: await artifacts.load_artifact(app_name=ROOT, user_id=USER, session_id=session.id,
                                                            filename=key(address, scope)) for address in schema}
            return {address: json.loads(part.text) for address, part in parts.items() if part is not None}

        def read_heap():
            try:
                return asyncio.run(released(heap())) if session is not None else {}
            finally:
                if directory:
                    shutil.rmtree(directory, ignore_errors=True)

        context.read_heap = read_heap  # Registered first, so the directory is removed whatever fails later.
        compiler = DynamicCompiler if option["adk.authoring"] == "dynamic" else Compiler

        def build():
            """The program's workflow over the case's session service, as at start and after a restart."""
            node = compiler(analysis, context.trace, context.replies, option).compile(case.program.root, ROOT)
            plugins = [BasePlugin(name="agentsmith")] if option["adk.plugin"] else []
            if case.inputs.resumes or plugins:  # A failed invocation resumes only in a resumable app; plugins need one.
                resumable = ResumabilityConfig(is_resumable=True) if case.inputs.resumes else None
                app = App(name=ROOT, root_agent=node, plugins=plugins, resumability_config=resumable)
                return Runner(app=app, session_service=sessions, artifact_service=artifacts)
            return Runner(app_name=ROOT, node=node, session_service=sessions, artifact_service=artifacts)
        runner, replies = build(), context.replies

        async def restarted():
            """A fresh runner, as after a restart: only what the session service saved survives, and a
            service over a file reopens it."""
            nonlocal sessions
            if directory:
                if isinstance(sessions, DatabaseSessionService):
                    await sessions.close()
                sessions = opened()
            return build()
        # Scripted models end on their own and the program bounds how often they run, so ADK's run-level
        # safety limit on LLM calls (500 by default) is lifted, as LangGraph's recursion limit is sized to
        # the program.
        threads = option["adk.tool_threads"]
        asked = 0
        if option["adk.tool_approval"]:
            bounds = confirmations(case)
            asked = sum(bounds.values())
            context.trace.protocol("approving", bounds)
        run_config = RunConfig(max_llm_calls=sys.maxsize - 1,
                               tool_thread_pool_config=threads and ToolThreadPoolConfig(max_workers=threads),
                               streaming_mode=StreamingMode.SSE if option["adk.model_stream"] else StreamingMode.NONE)

        invocation = None  # The current invocation, which a resumed failure continues.

        async def run(message):
            nonlocal invocation
            outputs, interrupts = [], []
            # A message starts an invocation or answers its pauses; without one, the failed invocation resumes.
            begun = {"new_message": message} if message else {"invocation_id": invocation}
            arguments = {"user_id": USER, "session_id": session.id, "run_config": run_config, **begun}
            async for event in (runner.run_async(**arguments) if option["adk.api"] == "async"
                                else blocking(runner, arguments)):
                invocation = event.invocation_id
                info = event.node_info
                if event.output is not None and info and info.output_for:
                    # output_for lists the event's own node run, then every workflow run it terminates:
                    # each is a step run the application is told completed.
                    for path in info.output_for:
                        context.trace.protocol("report", (component(path.split("/")[-1]), path))
                    if any("/" not in path for path in info.output_for if path != info.path):
                        outputs.append(event.output)
                for part in (event.content.parts or []) if event.content else []:
                    call = part.function_call
                    if call and call.id in (event.long_running_tool_ids or ()):
                        # A request's pause carries its node's identity; a tool confirmation is asked by
                        # the LlmAgent the model node runs, named after the node.
                        confirming = call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME
                        interrupts.append((component(event.author) if confirming else call.id.split("#")[0], call))
            return outputs, interrupts

        resumed = 0  # Failures of the current call resumed so far.

        async def attempt(message):
            """Run, and resume the invocation after each failure the input resumes."""
            nonlocal runner, resumed
            while True:
                try:
                    return await run(message)
                except Exception as exc:
                    if not resumes(exc, case, analysis, resumed):
                        raise
                resumed, message = resumed + 1, None
                if option["adk.resume"] == "restore":
                    runner = await restarted()

        async def invoke_all():
            nonlocal session, runner, resumed, invocation
            session = await sessions.create_session(app_name=ROOT, user_id=USER)
            for index, value in enumerate(case.inputs.calls):
                with context.call(index):
                    message = types.Content(role="user", parts=[types.Part(text=json.dumps(value))])
                    produced, pending, resumed, invocation = [], [], 0, None
                    for _ in resumptions(case.program.root, asked):  # Each answers at least one pause.
                        outputs, interrupts = await attempt(message)
                        produced += outputs
                        for uid, call in interrupts:
                            context.trace.protocol("pause", (uid, call.id))
                        pending += interrupts  # A resumed run asks again only what it raised anew.
                        if not pending:
                            break
                        answered = pending[:1] if option["adk.answers"] == "one" else pending
                        pending = pending[len(answered):]
                        for _, call in answered:
                            context.trace.protocol("answer", call.id)
                        message = types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(
                            id=call.id, name=call.name, response={"confirmed": True}
                            if call.name == REQUEST_CONFIRMATION_FUNCTION_CALL_NAME else {"value": replies.next(uid)}))
                            for uid, call in answered])
                        if option["adk.resume"] == "restore":
                            runner = await restarted()
                    for output in produced:
                        context.trace.protocol("output", output)
                    context.trace.protocol("end", False)
                    context.record(produced[0] if produced else None)  # No output breaks the contract.
            return context.outputs

        return asyncio.run(released(invoke_all()))
