"""How an exported application is built and driven, as `runtime.py` builds and drives the tool's.

The application owns its storage and is built again after a restart; the driver makes the calls in order, each by
the test case's API, answers each pause, goes on past breakpoints, restarts the application where the test case
does, and resumes a failed call as often as the input says. Both authoring paths share all of it.
"""

from ....export import ending, indent, resuming
from ...native import recursion_bound

STREAM_MODES = ["values", "updates", "messages", "custom", "debug", "tasks", "checkpoints"]
EVENTS = {"stream_events": "v3", "astream_events": "v2"}  # The version of events each event API is asked for.


def storage(option: dict, cls: str, *writes: str) -> str:
    """A storage class, on slow storage if the test case asks for it."""
    slow = option["langgraph.storage"] == "slow"
    return f"slowed({cls}, {', '.join(repr(write) for write in writes)})" if slow else cls


def closing(path) -> list[str]:
    """The statements that close the connections to the checkpoint database, as an application closes its saver."""
    if not path.option["langgraph.checkpointer"] or path.option["langgraph.saver"] != "sqlite":
        return []
    closed = "loop.run(connections.pop().close())" if path.asynchronous else "connections.pop().close()"
    return ["while connections:", f"    {closed}"]


def build(path, heap: bool) -> list[str]:
    """The storage, the authoring path's definitions, and `build`, which makes the application of them as it is
    made at the start and again after a restart."""
    option, asynchronous = path.option, path.asynchronous
    checkpointed, sqlite = bool(option["langgraph.checkpointer"]), option["langgraph.saver"] == "sqlite"
    serde = "serde=EncryptedSerializer(Masked())" if option["langgraph.serde"] == "encrypted" else ""
    path.heap = heap
    definitions = path.definitions()
    stores = [*([f"store = {storage(option, 'InMemoryStore', 'put', 'aput')}()"] if heap else []),
              *(["cache = InMemoryCache()"] if option["langgraph.cache"] else []),
              *([f"TIMEOUT = TimeoutPolicy({option['langgraph.timeout']}_timeout=3600)  # Never reached."]
                if option["langgraph.timeout"] else [])]
    opening = []
    if checkpointed and sqlite:  # A restarted application opens the same file over a new connection.
        stores += ['PATH = os.path.join(tempfile.mkdtemp(), "checkpoints.sqlite")', "connections = []"]
        given = f", {serde}" if serde else ""
        if asynchronous:  # The saver binds the running loop.
            cls = storage(option, "AsyncSqliteSaver", "aput", "aput_writes")
            stores += ["", "", "async def connect():", f"    return {cls}(await aiosqlite.connect(PATH){given})"]
            opening = [*closing(path), "saver = loop.run(connect())", "connections.append(saver.conn)"]
        else:
            opening = [*closing(path), "connections.append(sqlite3.connect(PATH, check_same_thread=False))",
                       f"saver = {storage(option, 'SqliteSaver', 'put', 'put_writes')}(connections[-1]{given})"]
    elif checkpointed:
        stores += [f"saver = {storage(option, 'InMemorySaver', 'put', 'put_writes')}({serde})"]
    built = path.compiled("checkpointer=saver" if checkpointed else "")
    if option["langgraph.step_timeout"]:
        built += [f"application.step_timeout = {option['langgraph.step_timeout']!r}"]
    return [*(stores + ["", ""] if stores else []), *definitions, "def build():",
            '    """The application, as it is built at the start and again after a restart."""',
            *indent(opening + built + ["return application"]), "", ""]


def run(path) -> list[str]:
    """`config` and `run`: one invocation by the test case's API, read as a state with the pauses it stopped at."""
    option = path.option
    checkpointed, breakpoints = bool(option["langgraph.checkpointer"]), option["langgraph.breakpoints"]
    api, version = option["langgraph.api"], option["langgraph.version"]
    settings = [f'"recursion_limit": {recursion_bound(path.case.program.root)}']
    if option["langgraph.max_concurrency"]:
        settings += [f'"max_concurrency": {option["langgraph.max_concurrency"]}']
    out = ["def config(index, checkpoint=None):"]
    if checkpointed:  # One checkpoint thread per call.
        out += ['    thread = {"thread_id": str(index), **({"checkpoint_id": checkpoint} if checkpoint else {})}',
                f'    return {{{", ".join(settings)}, "configurable": thread}}']
    else:
        out += [f"    return {{{', '.join(settings)}}}"]
    keywords = []
    if checkpointed and option["langgraph.durability"] not in (None, "async"):
        keywords += [f'durability="{option["langgraph.durability"]}"']
    if breakpoints != "none":
        keywords += [f'interrupt_{breakpoints}="*"']
    if api not in {"invoke", "ainvoke"}:  # A stream emits every state channel unless asked for the output channels.
        keywords += ["output_keys=application.output_channels"]
    if api in {"stream", "astream"}:  # The tasks mode leaves scheduling as it is; by option, every mode.
        every = option["langgraph.stream_modes"] == "all"
        keywords += [f"stream_mode={STREAM_MODES!r}, subgraphs=True" if every else 'stream_mode=["values", "tasks"]']
    if api in EVENTS or version == "v2":  # The events of a stream have versions of their own.
        keywords += [f'version="{EVENTS.get(api, version)}"']
    call = f"application.{api}(payload, config(index, checkpoint){''.join(', ' + word for word in keywords)})"
    state = "loop.run(application.aget_state(config(index)))" if path.asynchronous else (
        "application.get_state(config(index))")
    out += ["", "", "def snapshot(index):",
            '    """The call\'s state as the checkpointer holds it, read the way the application is run."""',
            f"    return {state}", "", "", "def run(payload, index):",
            '    """One invocation: a state, with the pauses it stopped at."""', "    checkpoint = None"]
    if option["langgraph.checkpoint"] == "id":  # A resumption names the checkpoint it resumes from.
        out += ["    if isinstance(payload, Command):",
                '        checkpoint = snapshot(index).config["configurable"].get("checkpoint_id")']
    if api in {"astream", "astream_events"}:  # Read to its end on the application's event loop.
        out += ["", "    async def chunks():", f"        return [chunk async for chunk in {call}]", ""]
        return [*out, f"    return {'final' if api == 'astream' else 'ended'}(loop.run(chunks()))", "", ""]
    if api == "stream":
        return [*out, f"    return final({call})", "", ""]
    if api == "stream_events":
        return [*out, f"    events = {call}", "    return paused(events.output, events.interrupts)", "", ""]
    call = f"loop.run({call})" if api == "ainvoke" else call
    if version == "v2":  # A GraphOutput holds the state and the pauses apart.
        return [*out, f"    result = {call}", "    return paused(result.value, result.interrupts)", "", ""]
    return [*out, f"    return {call}", "", ""]


def driver(path) -> list[str]:
    """The calls in order: each runs until it neither pauses nor stops at a breakpoint, a pause is answered by the
    node's next reply (or approved, where a model asks), and a failed call is resumed as often as the input says."""
    option, inputs = path.option, path.case.inputs
    restore = ["application = build()"] if option["langgraph.resume"] == "restore" else []
    out = ["def attempt(payload, index):",
           '    """Run, and resume the call after a failure that the input resumes."""',
           "    global application, resumed", "    while True:", "        try:",
           "            return run(payload, index)", "        except Failure as failure:",
           "            if resumed == RESUMES or str(failure) not in RESUMABLE:", "                raise",
           "        resumed, payload = resumed + 1, None", *indent(indent(restore)), "", ""]
    pending = ("snapshot(index).interrupts" if option["langgraph.interrupts"] == "state"
               else '(result or {}).get("__interrupt__")')
    answer = (['asking = approved(item.value)',
               'answers[item.id] = asking[1] if asking else reply(item.value["request"])']
              if option["langgraph.tool_approval"] not in (None, "none") else
              ['answers[item.id] = reply(item.value["request"])'])
    rounds = ["interrupts = " + pending, "if interrupts:", "    answers = {}", "    for item in interrupts:",
              "        if not answers:" if option["langgraph.answers"] == "one"
              else "        if item.id not in answers:",
              *indent(indent(indent(answer))), "    resume = Command(resume=answers)"]
    if option["langgraph.breakpoints"] != "none":
        rounds += ["elif snapshot(index).next:", "    resume = None  # Go on past a breakpoint."]
    rounds += ["else:", "    break", *restore, "result = attempt(resume, index)"]
    calls = ["application = build()", "for index, call in enumerate(CALLS):", "    resumed = 0", "    try:",
             "        result = attempt(call, index)", "        while True:", *indent(indent(indent(rounds))),
             "    except Failure as failure:  # The workflow fails by design; no later call is made.",
             '        observed["failure"] = [index, [str(failure)]]', "        break",
             '    observed["outputs"].append(result)']
    if closing(path):  # However the calls end, the application closes its database.
        calls = ["try:", *indent(calls), "finally:", *indent(closing(path))]
    if path.asynchronous:  # The application and all its calls share one event loop, as an application's would.
        calls = ["with asyncio.Runner() as loop:", *indent(calls)]
    return [*out, f"CALLS = {list(inputs.calls)!r}",
            *resuming(path.case, path.analysis), "",
            'observed = {"outputs": [], "failure": None}', *calls]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    heap = bool(addresses)
    reading = ([f"ADDRESSES = {sorted(addresses)!r}",
                'observed["heap"] = [[list(address), item.value["value"]] for address in ADDRESSES',
                "                    if (item := store.get(address[:-1], address[-1])) is not None]"]
               if heap else ['observed["heap"] = []'])
    return build(path, heap) + run(path) + driver(path) + ending(expected, reading)
