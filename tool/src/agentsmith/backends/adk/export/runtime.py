"""How an exported application is built and driven, as `runtime.py` builds and drives the tool's.

The application owns its session service and one session, and builds its runner again after a restart; the driver
makes the calls in order, each a run with the call's message, answers the pauses of each run, and resumes a failed
invocation as often as the input says. Both authorings share all of it.
"""

from ....export import ending, indent, resuming
from ..lowering import key

SERVICES = {"memory": "InMemorySessionService", "sqlite": "SqliteSessionService", "database": "DatabaseSessionService"}
LOCATIONS = {"memory": "", "sqlite": 'os.path.join(DIRECTORY, "sessions.db")',
             "database": '"sqlite+aiosqlite:///" + os.path.join(DIRECTORY, "sessions.db")'}
NAMED = 'app_name="agentsmith", user_id="agentsmith"'


def build(path) -> list[str]:
    """The services, the authoring's definitions, and `build`, which makes the runner of them as it is made at the
    start and again after a restart: only what the session service saved survives, and one over a file opens it
    again."""
    option, inputs, kind = path.option, path.case.inputs, path.option["adk.sessions"]
    service = SERVICES[kind]
    service = f"slow({service})" if option["adk.storage"] == "slow" else service
    stores = (["DIRECTORY = tempfile.mkdtemp()"] if kind != "memory" else []) + [
        f"sessions = {service}({LOCATIONS[kind]})"]
    if path.artifacts:  # Artifacts are kept beside the sessions: in files where the sessions persist.
        stores += ['artifacts = FileArtifactService(Path(DIRECTORY) / "artifacts")' if kind != "memory" else
                   "artifacts = InMemoryArtifactService()"]
    services = "session_service=sessions" + (", artifact_service=artifacts" if path.artifacts else "")
    definitions = path.definitions()
    if inputs.resumes or option["adk.plugin"]:  # A failed invocation resumes only in a resumable app.
        app = ", ".join(['name="agentsmith"', f"root_agent={path.root}()",
                         *(['plugins=[BasePlugin(name="agentsmith")]'] if option["adk.plugin"] else []),
                         *(["resumability_config=ResumabilityConfig(is_resumable=True)"] if inputs.resumes else [])])
        built = [f"return Runner(app=App({app}), {services})"]
    else:
        built = [f'return Runner(app_name="agentsmith", node={path.root}(), {services})']
    out = [*stores, "", "", *definitions, "def build():",
           '    """The runner, as it is built at the start and again after a restart."""', *indent(built), "", ""]
    if option["adk.resume"] == "restore" and kind != "memory":
        closing = ["await sessions.close()"] if kind == "database" else []
        out += ["async def restarted():", '    """A runner after a restart, over the sessions\' file opened again."""',
                "    global sessions", *indent(closing), f"    sessions = {service}({LOCATIONS[kind]})",
                "    return build()", "", ""]
    return out


def run(path) -> list[str]:
    """`run`: one run of the runner, awaited or by the blocking API on a thread, read to its end. Scripted models
    end by themselves, so ADK's bound on a run's model calls is lifted."""
    option, resumes = path.option, path.case.inputs.resumes
    settings = ["max_llm_calls=sys.maxsize - 1",
                *([f"tool_thread_pool_config=ToolThreadPoolConfig(max_workers={option['adk.tool_threads']})"]
                  if option["adk.tool_threads"] else []),
                *(["streaming_mode=StreamingMode.SSE"] if option["adk.model_stream"] else [])]
    given = 'user_id="agentsmith", session_id=session.id, run_config=RUN_CONFIG'
    out = [f"RUN_CONFIG = RunConfig({', '.join(settings)})", "", "", "async def run(message):"]
    if resumes:  # The blocking API takes no invocation to resume, so these runs are awaited.
        return [*out,
                '    """One run: its outputs and its pauses. A message starts an invocation or answers its pauses;',
                '    without one, the failed invocation resumes."""', "    global invocation",
                "    outputs, pauses = [], []",
                '    begun = {"new_message": message} if message else {"invocation_id": invocation}',
                f"    async for event in runner.run_async({given}, **begun):",
                "        invocation = event.invocation_id", "        collect(event, outputs, pauses)",
                "    return outputs, pauses", "", ""]
    out += ['    """One run, with a message that starts an invocation or answers its pauses: its outputs and its '
            'pauses."""',
            "    outputs, pauses = [], []"]
    if option["adk.api"] == "sync":
        return [*out, f"    events = await asyncio.to_thread(lambda: list(runner.run({given}, new_message=message)))",
                "    for event in events:", "        collect(event, outputs, pauses)", "    return outputs, pauses",
                "", ""]
    return [*out, f"    async for event in runner.run_async({given}, new_message=message):",
            "        collect(event, outputs, pauses)", "    return outputs, pauses", "", ""]


def restart(path) -> list[str]:
    """The statement that restarts the application, where the test case resumes in a fresh runner."""
    if path.option["adk.resume"] != "restore":
        return []
    return ["runner = build()" if path.option["adk.sessions"] == "memory" else "runner = await restarted()"]


def attempt(path) -> list[str]:
    """`attempt`, where the input resumes failed calls: a run, and after a failure the same invocation resumed."""
    return [*resuming(path.case, path.analysis), "", "", "async def attempt(message):",
            '    """Run, and resume the invocation after a failure that the input resumes."""',
            "    global runner, resumed", "    while True:", "        try:", "            return await run(message)",
            "        except Failure as failure:", "            if resumed == RESUMES or str(failure) not in RESUMABLE:",
            "                raise", "        resumed, message = resumed + 1, None", *indent(indent(restart(path))),
            "", ""]


def driver(path, addresses: list) -> list[str]:
    """`main`, the calls in order, and `heap`, which reads the heap's cells from the session state or from the
    artifacts' latest versions."""
    option, inputs = path.option, path.case.inputs
    ops = {node.op for node in path.case.program.root.walk()}
    runs = "attempt" if inputs.resumes else "run"
    call = ["message = types.Content(role=\"user\", parts=[types.Part(text=json.dumps(value))])"]
    if "request" in ops or option["adk.tool_approval"]:  # A run may pause; a resumed run asks only what is new.
        answered = ("answered, pending = pending[:1], pending[1:]" if option["adk.answers"] == "one" else
                    "answered, pending = pending, []")
        rounds = [f"outputs, pauses = await {runs}(message)", "produced += outputs", "pending += pauses",
                  "if not pending:", "    break", answered,
                  'message = types.Content(role="user", parts=[answer(call) for call in answered])', *restart(path)]
        call += ["produced, pending = [], []", "while True:", *indent(rounds)]
    else:
        call += [f"produced, _ = await {runs}(message)"]
    if inputs.resumes:
        call = ["resumed, invocation = 0, None", *call]
    calls = ["try:", *indent(call),
             "except Failure as failure:  # The workflow fails by design; no later call is made.",
             '    observed["failure"] = [index, [str(failure)]]', "    break",
             'observed["outputs"].append(produced[0])']
    shared = f"global session, runner{', resumed, invocation' if inputs.resumes else ''}"
    main = [f"session = await sessions.create_session({NAMED})", "runner = build()",
            "for index, value in enumerate(CALLS):", *indent(calls)]
    scope = option["adk.scope"] or "session"
    cells = [(list(address), key(tuple(address), scope)) for address in sorted(addresses)]
    if path.artifacts:
        reading = [f"parts = [(address, await artifacts.load_artifact({NAMED}, session_id=session.id, filename=cell))",
                   "         for address, cell in CELLS]",
                   "return [[address, json.loads(part.text)] for address, part in parts if part is not None]"]
    else:
        reading = [f"state = (await sessions.get_session({NAMED}, session_id=session.id)).state",
                   "return [[address, state[cell]] for address, cell in CELLS if cell in state]"]
    if option["adk.sessions"] == "database":  # Either way, the engine's pooled connections are released.
        main = ["try:", *indent(main), "finally:", "    await sessions.close()"]
        reading = ["try:", *indent(reading), "finally:", "    await sessions.close()"]
    heap = ["", "", "async def heap():",
            '    """The heap, as the session service or the artifact service holds it."""', *indent(reading)]
    started = ["asyncio.run(main())", 'observed["heap"] = asyncio.run(heap())' if cells else 'observed["heap"] = []']
    if option["adk.sessions"] != "memory":
        started = ["try:", *indent(started), "finally:", "    shutil.rmtree(DIRECTORY, ignore_errors=True)"]
    return [f"CALLS = {list(inputs.calls)!r}",
            *([f"CELLS = {cells!r}  # The heap's cells, by address."] if cells else []),
            'observed = {"outputs": [], "failure": None}', "", "", "async def main():",
            '    """The calls in order, in one session."""', *indent([shared, *main]), *(heap if cells else []),
            "", "", *started]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    resumed = attempt(path) if path.case.inputs.resumes else []
    return build(path) + run(path) + resumed + driver(path, addresses) + ending(expected, [])
