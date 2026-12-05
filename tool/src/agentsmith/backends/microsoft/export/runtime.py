"""How an exported application is built and driven, as `runtime.py` builds and drives the tool's.

The application owns its storage and is built again after a restart; the driver makes the calls in order, answers
each run's requests (to the paused workflow, or to its pause checkpoint restored), and resumes a failed call from its
latest checkpoint as often as the input says. Both authoring paths share all of it.
"""

from ....export import ending, indent, resuming


def build(path) -> list[str]:
    """The storage, the authoring path's definitions, and `build`, which makes the application of them as it is
    made at the start and again after a restart."""
    option, kind = path.option, path.option["microsoft.checkpoint"]
    cls = "FileCheckpointStorage" if kind == "file" else "InMemoryCheckpointStorage"
    cls = f'slowed({cls}, "save")' if option["microsoft.storage"] == "slow" else cls
    stores = []
    if kind == "file":  # File storage decodes only the application types that are registered.
        stores += ["register_checkpoint_type(Packet)", "register_checkpoint_type(Pause)",
                   "DIRECTORY = tempfile.mkdtemp()", f"storage = {cls}(DIRECTORY)"]
    elif kind != "none":
        stores += [f"storage = {cls}()"]
    if path.collection:
        stores += ["store = SharedStore()"]
    return [*(stores + ["", ""] if stores else []), *path.definitions(), "def build():",
            '    """The application, as it is built at the start and again after a restart."""',
            *indent(path.compiled() + ["return application"]), "", ""]


def run(path) -> list[str]:
    """`run`: one run of the application, with an input, with the answers to its requests, or from a checkpoint.
    Storage that the builder was not given is given to each run."""
    option, kind = path.option, path.option["microsoft.checkpoint"]
    given = "storage" if kind in {"memory", "file"} else None
    out = ["async def run(**given):",
           '    """One run: with an input, with answers to its requests, or from a checkpoint."""']
    if path.agent:
        storage = "storage" if kind != "none" else None
        return [*out, f"    return await surfaced(application, {bool(option['microsoft.stream'])}, {given}, {storage}, "
                      "**given)", "", ""]
    saving = f"checkpoint_storage={given}, " if given else ""
    if option["microsoft.stream"]:
        return [*out, f"    stream = application.run(stream=True, {saving}**given)", "    async for _ in stream:",
                "        pass", "    return await stream.get_final_response()", "", ""]
    return [*out, f"    return await application.run({saving}**given)", "", ""]


def attempt(path) -> list[str]:
    """`attempt`, where the input resumes failed calls: a run, resumed after a failure from the call's latest
    checkpoint in an application built anew (one whose run failed takes no new run), or from the start if the call
    saved none."""
    return [*resuming(path.case, path.analysis), "", "",
            "async def attempt(**given):",
            '    """Run, and resume the call after a failure that the input resumes."""',
            "    global application, resumed", "    while True:", "        try:",
            "            return await run(**given)", "        except Failure as failure:",
            "            if resumed == RESUMES or str(failure) not in RESUMABLE:", "                raise",
            "        resumed += 1", "        latest = await storage.get_latest(workflow_name=application.name)",
            "        application = build()", "        if latest is not None and latest.checkpoint_id not in earlier:",
            '            given = {"checkpoint_id": latest.checkpoint_id}', "", ""]


def rounds(path, runs: str) -> list[str]:
    """What a call does while its last run has requests pending: answer each by its node's next reply."""
    option, resume = path.option, path.option["microsoft.resume"]
    answers = "{event.request_id: reply(paused(event).uid) for event in pending}"
    if resume == "live":
        return [f"result = await {runs}(responses={answers})", "produced += result.get_outputs()"]
    if option["microsoft.authoring"] == "functional":  # The paused run's last save.
        out = ["checkpoint = (await storage.get_latest(workflow_name=application.name)).checkpoint_id"]
    else:
        out = ["checkpoint = await application.resolve_pause_checkpoint_id(",
               "    {event.request_id for event in pending}, checkpoint_storage=storage)"]
    if resume != "restore-in-place":
        out += ["application = build()  # As after a restart."]
    if resume == "restore-two-step":
        return [*out, f"result = await {runs}(checkpoint_id=checkpoint)  # Emits the pending requests again.",
                "produced += result.get_outputs()", "if pending := result.get_request_info_events():",
                f"    result = await {runs}(responses={answers})", "    produced += result.get_outputs()"]
    return [*out, f"result = await {runs}(checkpoint_id=checkpoint, responses={answers})",
            "produced += result.get_outputs()"]


def driver(path, addresses: list) -> list[str]:
    """`main`: the calls in order, then the heap. Cells in the workflow's state are read from checkpoints: a
    functional workflow's state lasts one run, so its cells are read after each call."""
    option, inputs = path.option, path.case.inputs
    functional, kind = option["microsoft.authoring"] == "functional", option["microsoft.checkpoint"]
    stateful = path.stateful
    runs = "attempt" if inputs.resumes else "run"
    call = [f'result = await {runs}(message=Packet(dict(value), "input"))', "produced = list(result.get_outputs())"]
    if option["microsoft.resume"]:  # The workflow has nodes that pause.
        call += ["while pending := result.get_request_info_events():", *indent(rounds(path, runs))]
    calls = ["try:", *indent(call),
             "except Failure as failure:  # The workflow fails by design; no later call is made.",
             '    observed["failure"] = [index, [str(failure)]]', "    break"]
    if stateful and functional:
        calls += ["finally:", "    latest = await storage.get_latest(workflow_name=application.name)",
                  "    if latest is not None:", "        heap.update(cells(latest.state, nested=False))"]
    if inputs.resumes:  # A failure of this call is not resumed from an earlier call's checkpoint.
        calls = ["resumed = 0", "earlier = {item.checkpoint_id for item in "
                 "await storage.list_checkpoints(workflow_name=application.name)}", *calls]
    shared = "await store.snapshot(ADDRESSES)" if path.collection else "{}"
    listed = 'observed["heap"] = [[list(address), value] for address, value in sorted(heap.items())]'
    if stateful and functional:
        reading = [f"heap = {{**{shared}, **heap}}", listed]
    elif stateful or path.collection:
        reading = [f"heap = {shared}", *(path.cells() if stateful else []), listed]
    else:
        reading = ['observed["heap"] = []']
    main = [f"global application{', resumed, earlier' if inputs.resumes else ''}",
            *(["await store.open()"] if path.collection else []), "application = build()",
            *(["heap = {}"] if stateful and functional else []), "for index, value in enumerate(CALLS):",
            *indent(calls + ['observed["outputs"].append(produced[0].data)']), *reading]
    started = ["asyncio.run(main())"]
    if kind == "file":
        started = ["try:", "    asyncio.run(main())", "finally:", "    shutil.rmtree(DIRECTORY, ignore_errors=True)"]
    return [f"CALLS = {list(inputs.calls)!r}",
            *([f"ADDRESSES = {sorted(addresses)!r}"] if path.collection else []),
            'observed = {"outputs": [], "failure": None}', "", "", "async def main():",
            '    """The calls in order, then the heap."""', *indent(main), "", "", *started]


def body(path, expected: dict, addresses: list) -> list[str]:
    """Everything an application holds beside its parts and imports."""
    resuming = attempt(path) if path.case.inputs.resumes else []
    return build(path) + run(path) + resuming + driver(path, addresses) + ending(expected, [])
