"""LlamaIndex Workflows invocation lifecycle."""

import asyncio
from dataclasses import dataclass
from importlib.metadata import version
from typing import Any

from llama_index.core.storage.kvstore import SimpleKVStore
from workflows import Context
from workflows.errors import WorkflowCancelledByUser
from workflows.events import StepState, StepStateChanged, WorkflowIdleEvent
from workflows.plugins import basic_runtime

from ...analysis import Analysis, pauses, resumes
from ...execution import ExecutionContext, settings
from ...ir import Case, Registry
from ..native import Schedule, address_key, resumptions
from .events import Answer, Ask
from .lowering import ACTIONS, COMPOSITES, HEAP, MEMORY, STATES, Compiler, ended, inlined, started


@dataclass
class LlamaIndexBackend:
    name: str = "llamaindex"
    # Framework-specific conditions (specs/core.py) its documented behavior needs: a retry reruns single steps, and a
    # resumed call reruns a nested workflow from its start.
    conditions = frozenset({"retried-steps", "resumed-nested"})
    options = {
        "llamaindex.api": ("run", "stream"),  # Await the handler, or consume its event stream first.
        "llamaindex.workers": (4, 1),  # Workers per step.
        "llamaindex.subgraph": ("inline", "nested"),  # Subgraph steps in the workflow, or a nested workflow.
        # A recovery whose body cannot pause covers a step running the body as a nested workflow, or the body's own steps.
        "llamaindex.recovery": ("nested", "inline"),
        # Answer the running workflow, or a fresh one from its saved context, or from a context `BasicRuntime.restore`
        # rebuilds from the run's journal (`BasicRuntime.journal`) and its state checkpoint.
        "llamaindex.resume": ("live", "restore", "journal"),
        # A FunctionAgent, one inside an AgentWorkflow, or a ReActAgent, whose model writes each call as text: it
        # takes one call per turn, so a model whose script calls several tools at once runs as a FunctionAgent.
        "llamaindex.agent": ("function", "workflow", "react"),
        "llamaindex.streaming": (True, False),  # Whether the agent streams its LLM's replies.
        # Fan-outs return a list, received whole or by `Collect(Take(n))`, or send events gathered by `collect_events`.
        # A parallel may instead be joined by a step taking each branch's last event as a parameter of its own
        # ("slots"), which LlamaIndex calls once every parameter has an event; maps then join from a list.
        "llamaindex.join": ("list", "collect", "take", "slots"),
        "llamaindex.context": ("fresh", "shared"),  # Each call runs in a new context, or all in one context.
        "llamaindex.resource": ("sync", "async"),  # The heap resource's factory: a function, or an awaiting coroutine.
        # Heap cells live in a `SimpleKVStore` resource, or in the run's Context store: as keys of their own
        # (`ctx.store.get`/`set`), or in a typed state's declared field (`Context[Heap]`, `edit_state`), the state
        # a plain Pydantic model or a DictState subclass, which keeps DictState's dynamic keys beside its fields,
        # or that field of the plain model reached by store paths (`ctx.store.set("cells.<cell>")`).
        "llamaindex.heap": ("resource", "context", "typed", "typed-dict", "typed-path"),
        # Whether workflows validate (`disable_validation`), or validate all but the graph checks (`skip_graph_checks`):
        # every lowered workflow passes the graph checks, so skipping them leaves its steps and handlers as they are.
        "llamaindex.validation": (True, False, "graph"),
        # A retry's wait: `wait_none()`, a negligible `wait_fixed`, or a negligible `wait_exponential_jitter`.
        "llamaindex.retry": ("none", "fixed", "backoff"),
        # Actions return their event only, or also write their resulting state to the run's event stream with
        # `Context.write_event_to_stream`, whether or not the application reads it.
        "llamaindex.progress": (False, True),
        # The workflow's serializer, which saves and restores a context (also between calls sharing one):
        # `JsonSerializer`, or `PickleSerializer` (JSON first, pickle as a fallback); both register the workflow's
        # declared event types.
        "llamaindex.serializer": ("json", "pickle"),
        # Components run as scheduled, or each after a short wait drawn by `Schedule`.
        "llamaindex.schedule": ("as-is", "perturbed"),
        # A workflow's and each wait's timeout (`Workflow(timeout=...)`, `wait_for_event(timeout=...)`): none, or one
        # that never fires.
        "llamaindex.timeout": (None, 3600.0),
        # Runs a workflow instance takes at once (`num_concurrent_runs`): any number, or one. Every run starts on a
        # fresh instance or after the instance's last run ended, so one never waits for another.
        "llamaindex.runs": (None, 1),
        # Runs start from keywords that make the StartEvent and stop with a StopEvent's result, or start from a
        # StartEvent subclass declaring the state (`run(start_event=...)`) and stop with a StopEvent subclass
        # declaring it, which the handler returns whole: nested workflows too.
        "llamaindex.events": ("plain", "typed"),
        # A request's step waits for its answer (`ctx.wait_for_event`), or returns the request as an
        # `InputRequiredEvent`, keeping its state in the run's store, and a step taking `HumanResponseEvent`s
        # continues from that state with the answer.
        "llamaindex.requests": ("wait", "steps"),
    }

    def __post_init__(self):
        self.version = version("llama-index-workflows")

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
        if option["llamaindex.agent"] == "react" and any(len(turn) > 1 for node in nodes if node.op == "model"
                                                         for script in case.inputs.replies.get(node.uid, ())
                                                         for turn in script["turns"]):
            option["llamaindex.agent"] = "function"
        if "request" in ops or case.inputs.resumes:
            option["llamaindex.api"] = "stream"  # A pause is seen in the stream, and a resumed run's progress saved.
        # In a recovery's inlined body, `catch_error` keeps its handler's path in the failed member's
        # stream; a fan-out in that body would leave the handler's result outside every list join
        # around it, so such programs gather by `collect_events`.
        recovered = [node.children[0] for node in nodes if node.op == "recover"]
        if any(inlined(body, option["llamaindex.recovery"]) and any(item.op in ("parallel", "map") for item in body.walk())
               for body in recovered):
            option["llamaindex.join"] = "collect"
        # A slot join pairs a parallel's branches in arrival order, so it joins no parallel under a map, whose
        # instances run activations of it at once; such programs join from a list.
        if option["llamaindex.join"] == "slots" and any(node.op == "map" and any(
                item.op == "parallel" for item in node.walk()) for node in nodes):
            option["llamaindex.join"] = "list"
        # A list join takes the events of its fan-out's stream, which an answer sent into the run does not continue
        # (`WorkflowValidationError`), so a parallel whose branch a request's step answers gathers by `collect_events`.
        if option["llamaindex.requests"] == "steps" and option["llamaindex.join"] in ("list", "take") and any(
                node.op == "parallel" and pauses(node) for node in nodes):
            option["llamaindex.join"] = "collect"
        # A Context store lives in one context, so it holds the heap only where every call runs in the same
        # context and every heap access in the root workflow's steps: a nested workflow runs in a context of its own.
        nested = [node.children[0] for node in nodes
                  if node.op == "subgraph" and option["llamaindex.subgraph"] == "nested" and not pauses(node)
                  or node.op == "recover" and not inlined(node.children[0], option["llamaindex.recovery"])
                  # A pausing composite body is inlined: `retried-steps`, which every campaign with LlamaIndex keeps,
                  # allows it only where the retry cannot take effect (`_retry` in the lowering decides by contract).
                  or node.op == "retry" and node.children[0].op not in ACTIONS and not pauses(node.children[0])]
        heaped = MEMORY & ops and (option["llamaindex.context"] == "shared" or len(case.inputs.calls) < 2) and not any(
            item.op in MEMORY for body in nested for item in body.walk())
        in_context = heaped and option["llamaindex.heap"] in ("context", *STATES)
        inert = {"llamaindex.resume": "request" not in ops,
                 "llamaindex.subgraph": not any(node.op == "subgraph" and not pauses(node)
                                               for node in nodes),
                 "llamaindex.recovery": all(pauses(body) for body in recovered),
                 "llamaindex.agent": "model" not in ops, "llamaindex.streaming": "model" not in ops,
                 "llamaindex.join": not {"parallel", "map"} & ops,
                 "llamaindex.workers": "map" not in ops,  # Only map instances run one step at once.
                 "llamaindex.context": len(case.inputs.calls) < 2,
                 "llamaindex.heap": not heaped, "llamaindex.resource": not MEMORY & ops or in_context,
                 "llamaindex.retry": "retry" not in ops, "llamaindex.requests": "request" not in ops,
                 # Restoring a context reads it back, and so does a later call in a shared context once the
                 # context holds a value (a recovery's record, an agent's memory, a heap cell, a request's state).
                 "llamaindex.serializer": ("request" not in ops or option["llamaindex.resume"] == "live")
                                          and not case.inputs.resumes
                                          and (option["llamaindex.context"] != "shared" or len(case.inputs.calls) < 2
                                               or not ({"recover", "model"} & ops or in_context
                                                       or "request" in ops and option["llamaindex.requests"] == "steps"))}
        return {name: None if inert.get(name) else value for name, value in option.items()}

    def execute(self, case: Case, analysis: Analysis, context: ExecutionContext) -> list[dict[str, Any]]:
        option = context.config = self.effective(case)
        if option["llamaindex.schedule"] == "perturbed":
            context.trace.delay = Schedule(case.digest())
        root, replies = case.program.root, context.replies
        memory = bool({node.op for node in root.walk()} & MEMORY)
        typed = STATES.get(option["llamaindex.heap"])
        heap = SimpleKVStore() if memory and option["llamaindex.heap"] not in ("context", *STATES) else None
        if heap is not None:
            context.read_heap = lambda: {address: item["value"] for address in analysis.contract.memory.schema
                                         if (item := heap.get(address_key(address), collection=HEAP)) is not None}
        elif memory:  # The store of the last run's context: the one every call shares, or the single call's.
            async def cells(store):
                schema = analysis.contract.memory.schema
                if typed:
                    held = (await store.get_state()).cells
                    values = {address: held.get(address_key(address)) for address in schema}
                else:
                    values = {address: await store.get(address_key(address), default=None) for address in schema}
                return {address: value for address, value in values.items() if value is not None}
            context.read_heap = lambda: asyncio.run(cells(handler.ctx.store)) if handler else {}

        def build():
            """The program's workflow over the case's heap, as at start and after a restart."""
            return Compiler(analysis, context.trace, replies, heap, typed=typed,
                            paths=option["llamaindex.heap"] == "typed-path",
                            workers=option["llamaindex.workers"] or self.options["llamaindex.workers"][0],
                            nested=option["llamaindex.subgraph"] == "nested",
                            recovery=option["llamaindex.recovery"] or "nested",
                            agent=(option["llamaindex.agent"], option["llamaindex.streaming"]),
                            join=option["llamaindex.join"] or "list", resource=option["llamaindex.resource"] or "sync",
                            validation=option["llamaindex.validation"], wait=option["llamaindex.retry"] or "none",
                            serializer=option["llamaindex.serializer"] or "json",
                            progress=bool(option["llamaindex.progress"]), timeout=option["llamaindex.timeout"],
                            runs=option["llamaindex.runs"],
                            events=option["llamaindex.events"] == "typed",
                            asking=option["llamaindex.requests"] == "steps").compile(root)()

        restore, journal = option["llamaindex.resume"] in ("restore", "journal"), option["llamaindex.resume"] == "journal"

        saved = None  # The context the current call's run last saved while running, to resume a failure from.
        start = None  # The context the current run started from, which its journal continues; none for a fresh one.

        async def asked(stream):
            """The next requests in a run's event stream: each as it comes, or, to be saved and restored,
            all of them once the run is idle; none once the stream ends. A run whose failure the input may
            resume is saved whenever a step finishes, as LlamaIndex documents for durable workflows."""
            nonlocal saved
            asks = []
            async for item in stream:
                if case.inputs.resumes and isinstance(item, StepStateChanged) and (
                        item.step_state == StepState.NOT_RUNNING):
                    if (snapshot := handler.ctx.to_dict())["is_running"]:
                        saved = snapshot
                if isinstance(item, Ask):
                    asks.append(item)
                    if not restore:
                        return asks
                elif isinstance(item, WorkflowIdleEvent) and asks:
                    return asks
            return asks

        async def waiting(stream):
            """Wait until a restored run is idle again, reporting the requests it raises again."""
            async for item in stream:
                if isinstance(item, Ask):
                    context.trace.protocol("pause", (item.uid, item.waiter))
                if isinstance(item, WorkflowIdleEvent):
                    return
            await handler  # A restored run that failed before it was answered fails the call.
            context.trace.protocol("unresumable")  # It ended, without failing, before it was answered.

        workflow = None  # Built once per case; every call is a new run of it.
        sharing, shared = option["llamaindex.context"] == "shared", None  # The context the calls share, if they do.

        async def call(value):
            nonlocal shared
            try:
                return await calling(value)
            finally:
                if sharing and handler is not None:  # A run refused before it started leaves no context.
                    shared = handler.ctx

        async def calling(value):
            nonlocal workflow, handler, saved, start
            start = shared.to_dict() if journal and shared is not None else None
            handler = started(workflow, dict(value), option["llamaindex.events"] == "typed",
                              **({"ctx": shared} if sharing else {}))
            if option["llamaindex.api"] == "run":
                return await handler
            stream, saved, resumed = handler.stream_events(expose_internal=True), None, 0
            for _ in resumptions(root):
                while not (asks := await asked(stream)):
                    try:
                        return await handler
                    except Exception as exc:
                        if saved is None or not resumes(exc, case, analysis, resumed):
                            raise
                    # Resume the failure from the context the run last saved while running, in a fresh workflow,
                    # as after a restart; the resumed run may pause in turn.
                    resumed += 1
                    workflow, start = build(), saved
                    handler = workflow.run(ctx=Context.from_dict(workflow, saved))
                    stream = handler.stream_events(expose_internal=True)
                for ask in asks:
                    context.trace.protocol("pause", (ask.uid, ask.waiter))
                answers = [Answer(waiter=ask.waiter, value=replies.next(ask.uid)) for ask in asks]
                if restore:
                    # The idle run waits on its requests alone. Its journal records no store writes, so the
                    # state is kept beside it by a checkpoint.
                    if journal:
                        state = basic_runtime.state_checkpoint(handler.run_id).to_dict()
                    else:
                        saved = handler.ctx.to_dict()
                    await handler.cancel_run()
                    try:  # A run that failed before it was cancelled fails the call.
                        await handler
                    except (WorkflowCancelledByUser, asyncio.CancelledError):
                        pass
                    workflow = build()  # As after a process restart: only what was serialized survives.
                    if journal:  # The run's ticks, folded onto the context it started from.
                        records = [record async for record in basic_runtime.journal(handler.run_id)]
                        saved = start = {**basic_runtime.restore(workflow, start, records).to_dict(include_state=False),
                                         "state": state}
                    handler = workflow.run(ctx=Context.from_dict(workflow, saved))
                    stream = handler.stream_events(expose_internal=True)
                    # A restored run whose steps wait for answers replays them and is answered once idle again; a
                    # journal's restore, or a run no step of which waits, is answered at once, as LlamaIndex's guide
                    # answers a restored run.
                    if not journal and option["llamaindex.requests"] == "wait":
                        await waiting(stream)
                for answer in answers:
                    context.trace.protocol("answer", answer.waiter)
                    handler.ctx.send_event(answer)

        handler = None  # The run of the current call, as it is resumed or restored.

        async def invoke_all():
            nonlocal workflow
            workflow = build()
            for index, value in enumerate(case.inputs.calls):
                with context.call(index):
                    result = ended(await call(value))
                    context.trace.protocol("output", result)
                    context.trace.protocol("end", False)
                    context.record(result)
            return context.outputs

        return asyncio.run(invoke_all())
