"""How an exported application is built and driven, as `runtime.py` builds and drives the tool's.

The application owns the flows' persistence; the driver makes the calls in order, each a kickoff of a new flow,
answers a pause by resuming the flow that CrewAI saved, and resumes a failed call from its newest checkpoint. The
driver awaits the flow's coroutines or, by option, calls the blocking API as a synchronous application does.
"""

from ....analysis import resumable
from ....export import ending, indent, resuming
from ..lowering import MEMORY
from ..runtime import CHECKPOINT_EVENTS

# CrewAI sends no telemetry and checks no version online, and keeps its flows' default memory in a directory of the
# application's own.
SETUP = ('for name in ("CREWAI_DISABLE_TELEMETRY", "CREWAI_DISABLE_VERSION_CHECK", "OTEL_SDK_DISABLED"):',
         '    os.environ.setdefault(name, "true")', 'os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")',
         'os.environ.setdefault("CREWAI_STORAGE_DIR", tempfile.mkdtemp())')


def build(path, avoided: list[str]) -> list[str]:
    """The persistence, the heap, the tool-call hooks and the flows."""
    option = path.option
    ops = {node.op for node in path.case.program.root.walk()}
    own = option["crewai.persistence"] == "memory"
    kind = "MemoryFlowPersistence" if own else "SQLiteFlowPersistence"
    storage = f'slowed({kind}, "save_state", "save_pending_feedback")' if option["crewai.storage"] == "slow" else kind
    # While crewai#8971 stands, the application's own persistence names its class, so that a restore finds it.
    named = 'persistence_type="MemoryFlowPersistence"' if "crewai#8971" in avoided else ""
    stores = ["event_listener.formatter.console.quiet = True  # CrewAI prints a panel for every flow event,",
              "logging.getLogger(\"crewai\").setLevel(logging.CRITICAL)  # and logs every failed listener as an error.",
              "DIRECTORY = tempfile.mkdtemp()",
              f"persistence = {storage}({named})" if own else
              f'persistence = {storage}(os.path.join(DIRECTORY, "flows.db"))',
              *(["HEAP = {}  # The application's store of heap cells, outside the flows."] if ops & MEMORY else []),
              *(["register_before_tool_call_hook(intercept_arguments)",
                 "register_after_tool_call_hook(intercept_result)"]
                if "model" in ops else []),
              *(["flow_config.input_provider = Asking()"] if option["crewai.feedback"] == "ask" else [])]
    return [*stores, "", "", *path.definitions()]


def call(path) -> list[str]:
    """`call`: one call. It kicks a new flow off, answers each pause by resuming the flow that CrewAI saved, and
    resumes a failure from the call's newest checkpoint, or from the start if none was written."""
    option, inputs, root = path.option, path.case.inputs, path.case.program.root
    synchronous, streamed = option["crewai.api"] == "sync", option["crewai.stream"]
    define, awaited, suffix = ("def", "", "") if synchronous else ("async def", "await ", "_async")
    paused = "request" in {node.op for node in root.walk()} and path.feedback == "pause"
    checkpointed = bool(inputs.resumes and resumable(root) & path.analysis.contract.raises)
    out = []
    if streamed:  # A streamed kickoff returns its session, whose result is the output once every frame was read.
        out += [f"{define} kickoff(instance, **given):",
                '    """A streamed kickoff, read to its end: its result."""', "    instance.stream = True",
                f"    session = {awaited}instance.kickoff{suffix}(**given)",
                f"    {'' if synchronous else 'async '}for _ in session:", "        pass", "    return session.result",
                "", ""]
    kickoff = "kickoff(instance" if streamed else f"instance.kickoff{suffix}("
    inputs_given = '{"f_" + name: item for name, item in value.items()}'
    first = f"{kickoff}{', ' if streamed else ''}inputs={inputs_given})"
    again = f"{kickoff})"
    flow = f"{path.root}(persistence=persistence{', checkpoint=checkpoint' if checkpointed else ''})"
    final = ["final = fields(instance)", "return {name: final[name] for name in FIELDS if name in final}"]
    body = []
    if inputs.resumes:
        body += ["global resumed", "resumed = 0"]
    if checkpointed:  # The checkpoints of this call, from which a failure of it resumes.
        events = CHECKPOINT_EVENTS[option["crewai.checkpoint_events"] or "finished"]
        settings = ["location=str(saved)", f"on_events={events!r}",
                    *(["provider=SqliteProvider()"] if option["crewai.checkpoint_provider"] == "sqlite" else []),
                    *([f"max_checkpoints={option['crewai.max_checkpoints']}"]
                      if option["crewai.max_checkpoints"] else [])]
        body += ['saved = Path(DIRECTORY) / f"call-{index}"', f"checkpoint = CheckpointConfig({', '.join(settings)})"]
    body += [f"instance = {flow}"]
    if not inputs.resumes and not paused:
        return [*out, f"{define} call(index, value):", '    """One call: a kickoff of a new flow."""',
                *indent([*body, f"{awaited}{first}", *final]), "", ""]
    body += [f"step = lambda: {first}", "while True:"]
    stepped = [f"result = {awaited}step()"]
    if inputs.resumes:
        if checkpointed:
            restore = "fork" if option["crewai.restore"] == "fork" else "from_checkpoint"
            restarted = ["latest = newest(checkpoint, saved)", "if latest is None:  # The run starts over.",
                         f"    instance = {flow}", f"    step = lambda: {first}", "else:",
                         f"    instance = {path.root}.{restore}(CheckpointConfig(restore_from=latest))",
                         "    instance.persistence, instance.checkpoint = persistence, checkpoint",
                         f"    step = lambda: {again}"]
        else:  # No failure of this workflow is resumed, so no checkpoint is written.
            restarted = [f"instance = {flow}", f"step = lambda: {first}"]
        stepped = ["try:", *indent(stepped), "except Failure as failure:",
                   "    if resumed == RESUMES or str(failure) not in RESUMABLE:", "        raise",
                   "    resumed += 1", *indent(restarted), "    continue"]
    if paused:
        pending = (f"{path.root}.from_pending(pending.flow_id, persistence"
                   f"{', checkpoint=checkpoint' if checkpointed else ''})")
        resume = f"instance.resume{suffix}(answer)"
        stepped += ["if not isinstance(result, HumanFeedbackPending):", *indent(final), "pending = result.context",
                    f"instance = {pending}", f"step = lambda answer=str(reply(pending.message)): {resume}"]
    else:
        stepped += final
    return [*out, f"{define} call(index, value):",
            '    """One call: a kickoff, each pause answered in the flow that CrewAI saved, each failure resumed."""',
            *indent([*body, *indent(stepped)]), "", ""]


def driver(path, addresses: list) -> list[str]:
    """The calls in order, then the heap; CrewAI's event handlers, checkpoint writes included, end with the last."""
    inputs = path.case.inputs
    synchronous = path.option["crewai.api"] == "sync"
    awaited = "" if synchronous else "await "
    calls = ["for index, value in enumerate(CALLS):", "    try:", f"        result = {awaited}call(index, value)",
             "    except Failure as failure:  # The workflow fails by design; no later call is made.",
             '        observed["failure"] = [index, [str(failure)]]', "        break",
             '    observed["outputs"].append(result)']
    if synchronous:
        made = ["try:", *indent(calls), "finally:", "    crewai_event_bus.flush()",
                "    shutil.rmtree(DIRECTORY, ignore_errors=True)"]
    else:
        made = ["async def main():", '    """The calls in order."""', *indent(calls), "", "", "try:",
                "    asyncio.run(main())", "finally:", "    crewai_event_bus.flush()",
                "    shutil.rmtree(DIRECTORY, ignore_errors=True)"]
    heap = ('observed["heap"] = [[list(address), value] for address, value in sorted(HEAP.items())]' if addresses else
            'observed["heap"] = []')
    return [*resuming(path.case, path.analysis) * bool(inputs.resumes), f"CALLS = {list(inputs.calls)!r}",
            f"FIELDS = {tuple(path.analysis.final_schema)!r}  # The fields of the workflow's final state.",
            'observed = {"outputs": [], "failure": None}', *([] if synchronous else ["", ""]), *made, heap]


def body(path, expected: dict, addresses: list, avoided: list[str]) -> list[str]:
    """Everything an application holds beside its setup, its parts and its imports."""
    return build(path, avoided) + call(path) + driver(path, addresses) + ending(expected, [])
