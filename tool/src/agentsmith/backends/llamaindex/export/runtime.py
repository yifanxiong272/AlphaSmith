"""How an exported application is built and driven, as `runtime.py` builds and drives the tool's.

The application builds its workflow at the start and again after a restart; the driver makes the calls in order, each
a run of the workflow, answers the requests in a run's event stream (to the running workflow, or to a fresh one from
the run's saved context or from its journal), and resumes a failed run from the context it last saved.
"""

from ....export import ending, indent, resuming
from ...native import address_key
from ..lowering import HEAP

STREAM = "handler.stream_events(expose_internal=True)"
RESTORED = ["handler = workflow.run(ctx=Context.from_dict(workflow, saved))", f"stream = {STREAM}"]


def build(path) -> list[str]:
    """The heap's resource, the workflows, and `build`."""
    stores = []
    if path.resource:  # The resource's factory: a function, or a coroutine that awaits.
        factory = (["async def opened():", "    await asyncio.sleep(0)", "    return store"]
                   if path.option["llamaindex.resource"] == "async" else ["def opened():", "    return store"])
        stores = ["store = SimpleKVStore()", "", "", *factory, "", ""]
    definitions = path.definitions()
    return [*stores, *definitions, "def build():",
            '    """The workflow, as it is built at the start and again after a restart."""',
            f"    return {path.root}", "", ""]


def asked(path, requests: bool, restore: bool) -> list[str]:
    """`asked`: what the application reads in a run's event stream. A run whose failure the input may resume is
    saved whenever a step ends, as LlamaIndex documents for durable workflows."""
    out = ["async def asked(stream):"]
    if requests and restore:
        out += ['    """The next requests in a run\'s event stream, once the run is idle; none once the stream '
                'ends."""']
    elif requests:
        out += ['    """The next request in a run\'s event stream; none once the stream ends."""']
    else:
        out += ['    """Read a run\'s event stream to its end."""']
    saving = (["if isinstance(item, StepStateChanged) and item.step_state == StepState.NOT_RUNNING:",
               '    if (snapshot := handler.ctx.to_dict())["is_running"]:', "        saved = snapshot"]
              if path.case.inputs.resumes else [])
    asking = (["if isinstance(item, Ask):", "    asks.append(item)", *([] if restore else ["    return asks"]),
               *(["elif isinstance(item, WorkflowIdleEvent) and asks:", "    return asks"] if restore else [])]
              if requests else [])
    return [*out, *(["    global saved"] if saving else []), "    asks = []", "    async for item in stream:",
            *indent(indent(saving + asking)), "    return asks", "", ""]


def restored(path) -> list[str]:
    """The statements that answer a restored run: the idle run is saved (its context, or the checkpoint of its
    state, which its journal does not record) and cancelled, and a workflow built anew runs from what was saved."""
    journal = path.option["llamaindex.resume"] == "journal"
    out = (["state = basic_runtime.state_checkpoint(handler.run_id).to_dict()"] if journal else
           ["saved = handler.ctx.to_dict()"])
    out += ["await handler.cancel_run()", "try:  # A run that failed before it was cancelled fails the call.",
            "    await handler", "except (WorkflowCancelledByUser, asyncio.CancelledError):", "    pass",
            "workflow = build()  # As after a restart: only what was saved survives."]
    if journal:  # The run's ticks, folded onto the context it started from.
        out += ["records = [record async for record in basic_runtime.journal(handler.run_id)]",
                "context = basic_runtime.restore(workflow, start, records).to_dict(include_state=False)",
                'saved = start = {**context, "state": state}']
    out += RESTORED
    if not journal and path.option["llamaindex.requests"] == "wait":  # Its steps replay up to their waits.
        out += ["async for item in stream:", "    if isinstance(item, WorkflowIdleEvent):", "        break",
                "else:  # A restored run that failed before it was answered fails the call.", "    await handler"]
    return out


def call(path) -> list[str]:
    """`call`: one call, a run of the workflow from the call's state to the state it returns."""
    option, inputs = path.option, path.case.inputs
    requests = "request" in {node.op for node in path.case.program.root.walk()}
    restore, journal = option["llamaindex.resume"] in ("restore", "journal"), option["llamaindex.resume"] == "journal"
    sharing = option["llamaindex.context"] == "shared"
    given = "start_event=Begin(state=dict(value))" if path.typed_events else "state=dict(value)"
    run = f"handler = workflow.run({given}{', ctx=shared' if sharing else ''})"
    out = ["async def call(value):", '    """One call: a run of the workflow, from the call\'s state to its result."""']
    if option["llamaindex.api"] == "run":
        return [*out, "    global handler", f"    {run}", "    return await handler", "", ""]
    if not requests and not inputs.resumes:
        return [*out, "    global handler", f"    {run}", f"    async for _ in {STREAM}:", "        pass",
                "    return await handler", "", ""]
    used = ["workflow", "handler", *(["saved"] if inputs.resumes or restore else []),
            *(["start"] if journal else []), *(["resumed"] if inputs.resumes else [])]
    body = [f"global {', '.join(used)}",
            *(["start = shared.to_dict() if shared is not None else None"] if journal and sharing else
              ["start = None"] if journal else []), run,
            f"stream{', saved, resumed' if inputs.resumes else ''} = {STREAM}{', None, 0' if inputs.resumes else ''}"]
    if inputs.resumes:  # From the context that the run last saved while running; the resumed run may pause in turn.
        ended = ["while not (asks := await asked(stream)):", "    try:", "        return await handler",
                 "    except Failure as failure:",
                 "        if saved is None or resumed == RESUMES or str(failure) not in RESUMABLE:",
                 "            raise", "    resumed += 1",
                 f"    workflow{', start' if journal else ''} = build(){', saved' if journal else ''}",
                 *indent(RESTORED)]
    else:
        ended = ["if not (asks := await asked(stream)):", "    return await handler"]
    answering = (["answers = [Answer(waiter=ask.waiter, value=reply(ask.uid)) for ask in asks]",
                  *(restored(path) if restore else []), "for answer in answers:", "    handler.ctx.send_event(answer)"]
                 if requests else [])
    return [*out, *indent([*body, "while True:", *indent(ended + answering)]), "", ""]


def driver(path, addresses: list) -> list[str]:
    """`main`, the calls in order, and the heap: the resource's cells, or those in the store of the last run's
    context, which every call shares or the one call has."""
    option, inputs = path.option, path.case.inputs
    sharing = option["llamaindex.context"] == "shared"
    result = "result.state" if path.typed_events else "result"
    calls = ["try:", "    result = await call(value)",
             "except Failure as failure:  # The workflow fails by design; no later call is made.",
             '    observed["failure"] = [index, [str(failure)]]', "    break"]
    if sharing:  # A run that was refused before it started leaves no context.
        calls += ["finally:", "    if handler is not None:", "        shared = handler.ctx"]
    main = [f"global workflow{', shared' if sharing else ''}", "workflow = build()",
            "for index, value in enumerate(CALLS):", *indent(calls + [f'observed["outputs"].append({result})'])]
    cells = [(list(address), address_key(address)) for address in sorted(addresses)]
    heap, read = [], 'observed["heap"] = []'
    if path.resource:
        read = (f'observed["heap"] = [[address, item["value"]] for address, cell in CELLS\n'
                f'                    if (item := store.get(cell, collection="{HEAP}")) is not None]')
    elif path.memory:
        held = ("    held = (await handler.ctx.store.get_state()).cells",
                "    values = [(address, held.get(cell)) for address, cell in CELLS]") if path.typed else (
                "    values = [(address, await handler.ctx.store.get(cell, default=None)) for address, cell in CELLS]",)
        heap = ["", "", "async def heap():", '    """The cells in the store of the last run\'s context."""', *held,
                "    return [[address, value] for address, value in values if value is not None]"]
        read = 'observed["heap"] = asyncio.run(heap()) if handler is not None else []'
    state = ["workflow = handler = None", *(["shared = None"] if sharing else [])]
    return [*resuming(path.case, path.analysis) * bool(inputs.resumes), f"CALLS = {list(inputs.calls)!r}",
            *([f"CELLS = {cells!r}  # The heap's cells, by address."] if path.memory else []),
            'observed = {"outputs": [], "failure": None}', *state, "", "", "async def main():",
            '    """The calls in order."""', *indent(main), *heap, "", "", "asyncio.run(main())", *read.split("\n")]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    option, inputs = path.option, path.case.inputs
    requests = "request" in {node.op for node in path.case.program.root.walk()}
    restore = option["llamaindex.resume"] in ("restore", "journal")
    reading = asked(path, requests, restore) if option["llamaindex.api"] == "stream" and (
        requests or inputs.resumes) else []
    return build(path) + reading + call(path) + driver(path, addresses) + ending(expected, [])
